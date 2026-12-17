"""L2: each CUDA kernel against the plain PyTorch reference (forge/model/layers.py, the paged runner and the
reference sampler). Tolerances frozen before the first kernel (docs/METHOD.md, section 2): fp32 rtol = atol =
1e-5; BF16 rtol 1.6e-2, atol 1e-2 and relative Frobenius error < 1e-2.

Shapes cover the edge cases: length 1, block boundaries (15, 16, 17), the split-K
partition boundaries (255, 256, 257 and 511, 512, 513), the longest context (8192), GQA groups of 1, 4
and 8, head_dim 64 and 128. Run: python -m pytest -m gpu tests/kernels (needs the GPU and a built forge/_ops.so).
"""

from __future__ import annotations

import importlib
import math

import pytest
import torch

from forge.model.layers import apply_rope, attention, rms_norm, rope_cos_sin, swiglu
from forge.reference.sampling import filter_logits

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

forge_ops = importlib.import_module("forge.ops")  # after the GPU check: loading the ops needs CUDA

try:
    OPS = forge_ops.load()
except ImportError as e:  # pragma: no cover - a GPU machine without a build
    pytest.skip(str(e), allow_module_level=True)

DEV = "cuda"
DTYPES = [torch.float32, torch.bfloat16]


def close(got: torch.Tensor, want: torch.Tensor, dtype: torch.dtype, atol_scale: float = 1.0) -> None:
    got, want = got.float(), want.float()
    if dtype == torch.float32:
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5 * atol_scale)
    else:
        torch.testing.assert_close(got, want, rtol=1.6e-2, atol=1e-2 * atol_scale)
        frob = (got - want).norm() / want.norm().clamp(min=1e-12)
        assert frob < 1e-2, f"relative Frobenius error {frob:.3e}"


def rand(*shape, dtype, scale=1.0, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(*shape, generator=g, device=DEV, dtype=torch.float32) * scale).to(dtype)


# ---- RMSNorm --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", DTYPES)
# hidden 1001 and fp32 8192 take the scalar kernel; the rest take the 16-byte vector kernel
@pytest.mark.parametrize("rows,hidden", [(1, 4096), (7, 1024), (33, 128), (300, 4096), (3, 1001), (2, 8192)])
def test_rms_norm(dtype, rows, hidden):
    x, w = rand(rows, hidden, dtype=dtype, scale=3.0), rand(hidden, dtype=dtype, seed=1)
    close(OPS.rms_norm(x, w, 1e-6), rms_norm(x, w, 1e-6), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("rows,hidden", [(1, 4096), (64, 4096), (5, 1024), (3, 1001), (2, 8192)])
def test_fused_add_rms_norm(dtype, rows, hidden):
    x, res, w = (
        rand(rows, hidden, dtype=dtype),
        rand(rows, hidden, dtype=dtype, seed=2),
        rand(hidden, dtype=dtype, seed=3),
    )
    want_h = res + x
    want = rms_norm(want_h, w, 1e-6)
    got_res = res.clone()
    got = OPS.fused_add_rms_norm(x, got_res, w, 1e-6)
    close(got_res, want_h, dtype)  # residual updated in place
    close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_rms_norm_misaligned_input_takes_the_scalar_path(dtype):
    rows, hidden = 4, 4096
    x = rand(rows * hidden + 1, dtype=dtype, scale=3.0)[1:].view(rows, hidden)  # contiguous, not 16-byte aligned
    w = rand(hidden, dtype=dtype, seed=1)
    close(OPS.rms_norm(x, w, 1e-6), rms_norm(x, w, 1e-6), dtype)


# ---- q/k norm + RoPE ----------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("tokens,hq,hkv,d", [(1, 32, 8, 128), (5, 32, 8, 128), (64, 16, 8, 128), (9, 4, 2, 64)])
def test_qk_norm_rope(dtype, tokens, hq, hkv, d):
    theta, eps = 1_000_000.0, 1e-6
    q, k = rand(tokens, hq, d, dtype=dtype, scale=2.0), rand(tokens, hkv, d, dtype=dtype, seed=4)
    qw, kw = rand(d, dtype=dtype, seed=5), rand(d, dtype=dtype, seed=6)
    positions = torch.tensor([0, 1, 8191, 4097, 3][:tokens] + list(range(10, 10 + max(0, tokens - 5))), device=DEV)
    cos, sin = rope_cos_sin(positions[None], d, theta, dtype)
    want_q = apply_rope(rms_norm(q, qw, eps)[None].transpose(1, 2), cos, sin).transpose(1, 2)[0]
    want_k = apply_rope(rms_norm(k, kw, eps)[None].transpose(1, 2), cos, sin).transpose(1, 2)[0]
    got_q, got_k = q.clone(), k.clone()
    OPS.qk_norm_rope(got_q, got_k, qw, kw, positions, theta, eps)
    close(got_q, want_q, dtype)
    close(got_k, want_k, dtype)


# ---- SwiGLU ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 12288), (37, 3072), (128, 12288)])
def test_silu_mul(dtype, shape):
    g, u = rand(*shape, dtype=dtype, scale=4.0), rand(*shape, dtype=dtype, seed=7)
    close(OPS.silu_mul(g, u), swiglu(g, u), dtype)


# ---- paged decode attention --------------------------------------------------------------------------
def make_cache(num_blocks, block_size, hkv, d, dtype, seed=0):
    return rand(num_blocks, block_size, hkv, d, dtype=dtype, seed=seed), rand(
        num_blocks, block_size, hkv, d, dtype=dtype, seed=seed + 1
    )


def reference_decode(q, k_cache, v_cache, tables, lens):
    """The paged runner's path: gather each sequence's keys through its table, SDPA for one query."""
    bs = k_cache.shape[1]
    kc, vc = k_cache.reshape(-1, *k_cache.shape[2:]), v_cache.reshape(-1, *v_cache.shape[2:])
    outs = []
    for s, length in enumerate(lens):
        slots = torch.tensor([tables[s][p // bs] * bs + p % bs for p in range(length)], device=DEV)
        ks, vs = kc[slots].transpose(0, 1)[None], vc[slots].transpose(0, 1)[None]
        outs.append(attention(q[s][None, :, None], ks, vs, None, causal=False)[0, :, 0])
    return torch.stack(outs)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "lens,hq,hkv,d",
    [
        ([1, 15, 16, 17], 32, 8, 128),  # block boundaries, GQA 4 (Qwen3-8B)
        ([255, 256, 257, 511, 512, 513, 1500], 32, 8, 128),  # split-K partition boundaries (256 tokens)
        ([8192], 32, 8, 128),  # longest context: 32 partitions
        ([3, 700], 8, 8, 128),  # no GQA
        ([40, 1025], 16, 2, 64),  # GQA 8, head_dim 64
    ],
)
def test_paged_decode_attention(dtype, lens, hq, hkv, d):
    bs = 16
    need = [math.ceil(n / bs) for n in lens]
    num_blocks = sum(need) + 7
    k_cache, v_cache = make_cache(num_blocks, bs, hkv, d, dtype)
    perm = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(0)).tolist()  # scattered blocks
    tables, i = [], 0
    for n in need:
        tables.append(perm[i : i + n])
        i += n
    max_blocks = max(need)
    table_t = torch.zeros(len(lens), max_blocks, dtype=torch.int32, device=DEV)
    for s, t in enumerate(tables):
        table_t[s, : len(t)] = torch.tensor(t, dtype=torch.int32)
    q = rand(len(lens), hq, d, dtype=dtype, seed=9)
    lens_t = torch.tensor(lens, dtype=torch.int32, device=DEV)
    got = OPS.paged_decode_attention(q, k_cache, v_cache, table_t, lens_t, max(lens), 1.0 / math.sqrt(d))
    want = reference_decode(q, k_cache, v_cache, tables, lens)
    close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_write_kv(dtype):
    k_cache, v_cache = make_cache(10, 16, 8, 128, dtype)
    kc0, vc0 = k_cache.clone(), v_cache.clone()
    k, v = rand(5, 8, 128, dtype=dtype, seed=20), rand(5, 8, 128, dtype=dtype, seed=21)
    slots = torch.tensor([0, 17, 159, 16, 80], device=DEV)
    OPS.write_kv(k, v, k_cache, v_cache, slots)
    kc0.view(-1, 8, 128)[slots] = k
    vc0.view(-1, 8, 128)[slots] = v
    assert torch.equal(k_cache, kc0) and torch.equal(v_cache, vc0)


# ---- prefill attention -------------------------------------------------------------------------------
def reference_prefill(q, k_cache, v_cache, tables, chunks):
    """chunks: [(start, n)] per sequence; q packs the chunks' rows in order. Causal with an offset, fp32."""
    bs, out, row = k_cache.shape[1], [], 0
    for table, (start, n) in zip(tables, chunks, strict=True):
        length = start + n
        slots = torch.tensor([table[p // bs] * bs + p % bs for p in range(length)], device=DEV)
        ks = k_cache.view(-1, *k_cache.shape[2:])[slots].float().transpose(0, 1)[None]
        vs = v_cache.view(-1, *v_cache.shape[2:])[slots].float().transpose(0, 1)[None]
        qs = q[row : row + n].float().transpose(0, 1)[None]
        mask = torch.ones(n, length, dtype=torch.bool, device=DEV).tril(diagonal=start)
        out.append(attention(qs, ks, vs, mask[None, None], causal=False)[0].transpose(0, 1))
        row += n
    return torch.cat(out).to(q.dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "chunks,hq,hkv,d",
    [
        ([(0, 2)], 32, 8, 128),
        ([(0, 17)], 32, 8, 128),
        ([(0, 64), (0, 65)], 8, 8, 128),  # one tile of queries, one past it; GQA group 1
        ([(15, 1), (100, 37)], 32, 8, 128),  # a one-token chunk and a chunk after cached tokens
        ([(0, 300), (511, 130)], 32, 4, 128),  # group 8, a chunk crossing the 512 boundary
        ([(8192 - 200, 200)], 32, 8, 128),  # the longest context
        ([(16, 48), (0, 9)], 16, 2, 64),  # head_dim 64
    ],
)
def test_prefill_attention(dtype, chunks, hq, hkv, d):
    bs = 16
    need = [math.ceil((s + n) / bs) for s, n in chunks]
    num_blocks = sum(need) + 5
    k_cache, v_cache = make_cache(num_blocks, bs, hkv, d, dtype)
    perm = torch.randperm(num_blocks, generator=torch.Generator().manual_seed(1)).tolist()
    tables, i = [], 0
    for n in need:
        tables.append(perm[i : i + n])
        i += n
    table_t = torch.zeros(len(chunks), max(need), dtype=torch.int32, device=DEV)
    for s, t in enumerate(tables):
        table_t[s, : len(t)] = torch.tensor(t, dtype=torch.int32)
    rows = sum(n for _, n in chunks)
    q = rand(rows, hq, d, dtype=dtype, seed=11)
    cu = torch.tensor([0] + [sum(n for _, n in chunks[: j + 1]) for j in range(len(chunks))], dtype=torch.int32)
    starts = torch.tensor([s for s, _ in chunks], dtype=torch.int32)
    got = OPS.prefill_attention(
        q, k_cache, v_cache, table_t, cu.to(DEV), starts.to(DEV), max(n for _, n in chunks), 1.0 / math.sqrt(d)
    )
    close(got, reference_prefill(q, k_cache, v_cache, tables, chunks), dtype)


# ---- FP8 quantization and GEMM ----------------------------------------------------------------------
@pytest.mark.parametrize("rows,k", [(1, 4096), (33, 12288), (64, 64)])
def test_quantize_fp8_per_token_matches_reference_bit_for_bit(rows, k):
    from forge.model.layers import quantize_per_token

    x = rand(rows, k, dtype=torch.bfloat16, scale=4.0, seed=3)
    x[0, :5] = torch.tensor([0.0, 1e4, -1e4, 1e-8, -0.5], dtype=torch.bfloat16)  # saturation and tiny values
    q, s = OPS.quantize_fp8_per_token(x)
    q_ref, s_ref = quantize_per_token(x)
    assert torch.equal(s, s_ref)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


def fp8_weights(n, k, seed):
    w = rand(n, k, dtype=torch.float32, seed=seed)
    sw = w.abs().amax(dim=1) / 448.0
    return (w / sw[:, None]).to(torch.float8_e4m3fn), sw


@pytest.mark.parametrize("m", [1, 7, 16, 33, 64])
@pytest.mark.parametrize("n,k", [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288), (100, 64)])
def test_fp8_gemm_matches_fp8linear_reference(m, n, k):
    w, sw = fp8_weights(n, k, seed=5)
    x = rand(m, k, dtype=torch.bfloat16, seed=6)
    xq, sx = OPS.quantize_fp8_per_token(x)
    got = OPS.fp8_gemm(xq, sx.view(-1), w, sw).float()
    want = ((xq.float() * sx) @ (w.float() * sw[:, None]).t()).to(torch.bfloat16).float()
    frob = (got - want).norm() / want.norm()
    assert frob < 2e-2, f"relative Frobenius error {frob:.3e}"


def test_fp8_gemm_rows_do_not_depend_on_batch_size():
    w, sw = fp8_weights(4096, 4096, seed=7)
    x = rand(33, 4096, dtype=torch.bfloat16, seed=8)
    xq, sx = OPS.quantize_fp8_per_token(x)
    batch = OPS.fp8_gemm(xq, sx.view(-1), w, sw)
    alone = OPS.fp8_gemm(xq[5:6].contiguous(), sx[5:6].reshape(-1).contiguous(), w, sw)
    assert torch.equal(batch[5:6], alone)


def test_fp8_gemm_rejects_more_than_64_rows():
    w, sw = fp8_weights(64, 64, seed=9)
    xq, sx = OPS.quantize_fp8_per_token(rand(65, 64, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="at most 64 rows"):
        OPS.fp8_gemm(xq, sx.view(-1), w, sw)


needs_cutlass = pytest.mark.skipif(not OPS.cutlass_available(), reason="built without the CUTLASS sm_120a GEMM")


@needs_cutlass
@pytest.mark.parametrize("m", [1, 65, 128, 300, 2048])
@pytest.mark.parametrize("n,k", [(4096, 4096), (12288, 4096), (4096, 12288), (264, 192)])
def test_fp8_gemm_cutlass_matches_fp8linear_reference(m, n, k):
    w, sw = fp8_weights(n, k, seed=10)
    x = rand(m, k, dtype=torch.bfloat16, seed=11)
    xq, sx = OPS.quantize_fp8_per_token(x)
    got = OPS.fp8_gemm_cutlass(xq, sx.view(-1), w, sw).float()
    want = ((xq.float() * sx) @ (w.float() * sw[:, None]).t()).to(torch.bfloat16).float()
    frob = (got - want).norm() / want.norm()
    assert frob < 2e-2, f"relative Frobenius error {frob:.3e}"


@needs_cutlass
def test_fp8_gemm_cutlass_rejects_unaligned_shapes():
    w, sw = fp8_weights(100, 64, seed=12)  # n % 8 != 0
    xq, sx = OPS.quantize_fp8_per_token(rand(70, 64, dtype=torch.bfloat16))
    with pytest.raises(RuntimeError, match="n % 8 == 0"):
        OPS.fp8_gemm_cutlass(xq, sx.view(-1), w, sw)


# ---- sampling ---------------------------------------------------------------------------------------------
def sample(logits, temperature=0.0, top_k=0, top_p=1.0, seeds=None, offsets=None):
    n = logits.shape[0]
    t = torch.full((n,), temperature, device=DEV)
    k = torch.full((n,), top_k, dtype=torch.int32, device=DEV)
    p = torch.full((n,), top_p, device=DEV)
    s = seeds if seeds is not None else torch.zeros(n, dtype=torch.long, device=DEV)
    o = offsets if offsets is not None else torch.arange(n, device=DEV)
    return OPS.sample(logits.contiguous(), t, k, p, s, o)


def test_greedy_equals_argmax_and_takes_the_first_tie():
    logits = rand(64, 151_936, dtype=torch.float32, scale=5.0)
    logits[3, 100] = logits[3, 7] = logits[3].max() + 1  # tie: index 7 must win
    got = sample(logits)
    assert got.tolist() == torch.argmax(logits, dim=-1).tolist()
    assert got[3].item() == 7


@pytest.mark.parametrize(
    "temperature,top_k,top_p", [(1.0, 0, 1.0), (0.7, 0, 1.0), (1.0, 5, 1.0), (1.0, 0, 0.8), (1.3, 12, 0.9)]
)
def test_sampled_distribution_matches_reference(temperature, top_k, top_p):
    """20,000 draws from one 40-token distribution: empirical frequencies vs the reference's probabilities."""
    n, vocab = 20_000, 40
    base = rand(1, vocab, dtype=torch.float32, scale=1.5, seed=11)
    want = torch.softmax(filter_logits(base[0] / temperature, top_k, top_p), dim=-1)
    got = sample(base.expand(n, vocab), temperature, top_k, top_p)
    freq = torch.bincount(got, minlength=vocab).float() / n
    assert (freq[want == 0] == 0).all(), "sampled a token the reference filters out"
    # 5 standard errors per token (Bonferroni-safe for 40 tokens at this n)
    se = (want * (1 - want) / n).sqrt()
    assert ((freq - want).abs() <= 5 * se + 1e-4).all(), (freq - want).abs().max().item()


def test_samples_depend_only_on_seed_and_offset():
    logits = rand(8, 151_936, dtype=torch.float32, scale=2.0, seed=12)
    seeds = torch.arange(100, 108, device=DEV)
    offsets = torch.full((8,), 5, device=DEV)
    a = sample(logits, 1.0, 50, 0.95, seeds, offsets)
    # same row 2 in a different batch: same token
    b = sample(logits[2:3].clone(), 1.0, 50, 0.95, seeds[2:3].clone(), offsets[2:3].clone())
    assert a[2].item() == b[0].item()
    top50 = torch.topk(logits, 50, dim=-1).indices
    assert all(a[i].item() in top50[i].tolist() for i in range(8)), "top-k ignored on the full vocabulary"
