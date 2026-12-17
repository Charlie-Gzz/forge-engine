"""Time each CUDA kernel against the PyTorch reference it replaces, at Qwen3-8B shapes.

python -m tests.kernels.bench_kernels      (dev container, GPU otherwise idle) -> results/kernels.json

CUDA-event timing, median of 50 runs after 10 warm-ups, L2 cache flushed before each run, BF16. Shapes:
1, 16 and 64 decode tokens and a 2,048-token prefill chunk; decode attention for 1 to 64 sequences at
contexts of 512 to 8,192 tokens; FP8 projections of Qwen3-8B; prefill chunks after 0 to 6,144 cached tokens.
Memory-bound kernels also report achieved bandwidth (bytes read + written / time).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import statistics
from pathlib import Path

import torch

from forge import ops as forge_ops
from forge.model.layers import FP8Linear, apply_rope, attention, rms_norm, rope_cos_sin, swiglu
from forge.reference.sampling import SamplingParams, sample_one

OUT = Path(__file__).resolve().parents[2] / "results" / "kernels.json"
HIDDEN, INTER, HQ, HKV, D, BLOCK = 4096, 12288, 32, 8, 128, 16
DT = torch.bfloat16
DEV = "cuda"


_FLUSH: torch.Tensor | None = None


def flush_l2() -> None:
    """Overwrite a buffer 4x the RTX 5080's 64 MB L2, so every timed call starts from DRAM, as it does
    inside the model (each layer's weights and cache are touched once per step)."""
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(256 * 2**20, dtype=torch.uint8, device=DEV)
    _FLUSH.zero_()


def timed(fn, warmup: int = 10, iters: int = 50) -> float:
    """Median milliseconds per call, L2 flushed before each call (outside the timed region)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        flush_l2()
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def row(name: str, shape: str, ours, ref, bytes_moved: int | None = None) -> dict:
    t_ours, t_ref = timed(ours), timed(ref)
    r = {"kernel": name, "shape": shape, "forge_ms": round(t_ours, 4), "pytorch_ms": round(t_ref, 4),
         "speedup": round(t_ref / t_ours, 2)}  # fmt: skip
    if bytes_moved:
        r["forge_gb_s"] = round(bytes_moved / (t_ours * 1e-3) / 1e9, 1)
    print(json.dumps(r), flush=True)
    return r


def bench_norms(ops, tokens: int) -> list[dict]:
    x = torch.randn(tokens, HIDDEN, device=DEV, dtype=DT)
    res = torch.randn(tokens, HIDDEN, device=DEV, dtype=DT)
    w = torch.randn(HIDDEN, device=DEV, dtype=DT)
    nbytes = 2 * tokens * HIDDEN * 2
    res_ours = res.clone()
    return [
        row("rms_norm", f"{tokens}x{HIDDEN}", lambda: ops.rms_norm(x, w, 1e-6), lambda: rms_norm(x, w, 1e-6), nbytes),
        row(
            "fused_add_rms_norm",
            f"{tokens}x{HIDDEN}",
            lambda: ops.fused_add_rms_norm(x, res_ours, w, 1e-6),
            lambda: rms_norm(res + x, w, 1e-6),
            2 * nbytes,
        ),  # fmt: skip
    ]


def bench_silu(ops, tokens: int) -> dict:
    g, u = torch.randn(tokens, INTER, device=DEV, dtype=DT), torch.randn(tokens, INTER, device=DEV, dtype=DT)
    return row(
        "silu_mul", f"{tokens}x{INTER}", lambda: ops.silu_mul(g, u), lambda: swiglu(g, u), 3 * tokens * INTER * 2
    )


def bench_rope(ops, tokens: int) -> dict:
    q = torch.randn(tokens, HQ, D, device=DEV, dtype=DT)
    k = torch.randn(tokens, HKV, D, device=DEV, dtype=DT)
    qw, kw = torch.randn(D, device=DEV, dtype=DT), torch.randn(D, device=DEV, dtype=DT)
    pos = torch.arange(tokens, device=DEV) + 1000

    def ref():
        cos, sin = rope_cos_sin(pos[None], D, 1e6, DT)
        apply_rope(rms_norm(q, qw, 1e-6)[None].transpose(1, 2), cos, sin)
        apply_rope(rms_norm(k, kw, 1e-6)[None].transpose(1, 2), cos, sin)

    return row("qk_norm_rope", f"{tokens} tokens", lambda: ops.qk_norm_rope(q, k, qw, kw, pos, 1e6, 1e-6), ref,
               2 * tokens * (HQ + HKV) * D * 2)  # fmt: skip


def bench_decode(ops, seqs: int, ctx: int) -> dict:
    blocks_per = math.ceil(ctx / BLOCK)
    nb = seqs * blocks_per
    kc = torch.randn(nb, BLOCK, HKV, D, device=DEV, dtype=DT)
    vc = torch.randn(nb, BLOCK, HKV, D, device=DEV, dtype=DT)
    tables = torch.arange(nb, dtype=torch.int32, device=DEV).view(seqs, blocks_per)
    lens = torch.full((seqs,), ctx, dtype=torch.int32, device=DEV)
    q = torch.randn(seqs, HQ, D, device=DEV, dtype=DT)
    scale = 1 / math.sqrt(D)

    def ref():  # the reference runner's gather + SDPA, one sequence at a time
        for s in range(seqs):
            slots = (tables[s].long()[:, None] * BLOCK + torch.arange(BLOCK, device=DEV)).flatten()[:ctx]
            ks = kc.view(-1, HKV, D)[slots].transpose(0, 1)[None]
            vs = vc.view(-1, HKV, D)[slots].transpose(0, 1)[None]
            attention(q[s][None, :, None], ks, vs, None, causal=False)

    return row("paged_decode_attention", f"{seqs} seqs x {ctx} ctx",
               lambda: ops.paged_decode_attention(q, kc, vc, tables, lens, ctx, scale), ref,
               2 * seqs * ctx * HKV * D * 2)  # fmt: skip


def bench_sample(ops, n: int, label: str, t: float, k: int, p: float) -> dict:
    logits = torch.randn(n, 151_936, device=DEV) * 3
    temps = torch.full((n,), t, device=DEV)
    ks = torch.full((n,), k, dtype=torch.int32, device=DEV)
    ps = torch.full((n,), p, device=DEV)
    seeds, offs = torch.arange(n, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV)
    params = SamplingParams(temperature=t, top_k=k, top_p=p)
    gen = torch.Generator(device=DEV).manual_seed(0)

    def ref():
        return [sample_one(logits[i], params, None if params.greedy else gen) for i in range(n)]

    return row("sample", f"{n} rows, {label}", lambda: ops.sample(logits, temps, ks, ps, seeds, offs).tolist(), ref)


def bench_fp8_linear(ops, tokens: int, n: int, k: int) -> dict:
    """Forge quantization + FP8 GEMM against FP8Linear's fast path (torch quantization + cuBLASLt _scaled_mm).
    Up to 64 tokens Forge's own GEMM; above, the CUTLASS sm_120a GEMM (the runner's split)."""
    w = torch.randn(n, k, device=DEV)
    sw = w.abs().amax(dim=1) / 448.0
    lin = FP8Linear((w / sw[:, None]).to(torch.float8_e4m3fn).contiguous(), sw, DT, "scaled_mm")
    x = torch.randn(tokens, k, device=DEV, dtype=DT)
    sw_flat = lin.scale.view(-1)

    gemm = ops.fp8_gemm if tokens <= 64 else ops.fp8_gemm_cutlass

    def ours():
        xq, sx = ops.quantize_fp8_per_token(x)
        return gemm(xq, sx.view(-1), lin.weight, sw_flat)

    if tokens <= 64:  # weight-bandwidth-bound: report GB/s of weight read
        return row("fp8_linear", f"{tokens} tokens, {n}x{k}", ours, lambda: lin(x), n * k)
    r = row("fp8_linear_cutlass", f"{tokens} tokens, {n}x{k}", ours, lambda: lin(x))  # compute-bound: TFLOPS
    flops = 2 * tokens * n * k
    r["forge_tflops"] = round(flops / (r["forge_ms"] * 1e-3) / 1e12, 1)
    r["pytorch_tflops"] = round(flops / (r["pytorch_ms"] * 1e-3) / 1e12, 1)
    return r


def bench_prefill(ops, start: int, n: int) -> dict:
    ctx = start + n
    blocks = math.ceil(ctx / BLOCK)
    kc = torch.randn(blocks, BLOCK, HKV, D, device=DEV, dtype=DT)
    vc = torch.randn(blocks, BLOCK, HKV, D, device=DEV, dtype=DT)
    table = torch.arange(blocks, dtype=torch.int32, device=DEV)[None]
    cu = torch.tensor([0, n], dtype=torch.int32, device=DEV)
    q_start = torch.tensor([start], dtype=torch.int32, device=DEV)
    q = torch.randn(n, HQ, D, device=DEV, dtype=DT)
    scale = 1 / math.sqrt(D)
    mask = torch.ones(n, ctx, dtype=torch.bool, device=DEV).tril(diagonal=start)[None, None]

    def ref():  # path without the prefill kernel: gather the sequence's keys, SDPA with a causal (offset) mask
        slots = torch.arange(ctx, device=DEV)
        ks = kc.view(-1, HKV, D)[slots].transpose(0, 1)[None]
        vs = vc.view(-1, HKV, D)[slots].transpose(0, 1)[None]
        qs = q.transpose(0, 1)[None]
        if start == 0:
            return attention(qs, ks, vs, None, causal=True)
        return attention(qs, ks, vs, mask, causal=False)

    return row("prefill_attention", f"{n} new tokens after {start}",
               lambda: ops.prefill_attention(q, kc, vc, table, cu, q_start, n, scale), ref)  # fmt: skip


def main() -> int:
    ops = forge_ops.load()
    torch.manual_seed(0)
    rows: list[dict] = []
    for tokens in (1, 16, 64, 2048):
        rows += bench_norms(ops, tokens)
        rows.append(bench_silu(ops, tokens))
        rows.append(bench_rope(ops, tokens))
    for seqs, ctx in ((1, 512), (1, 8192), (16, 2048), (64, 512), (64, 2048)):
        rows.append(bench_decode(ops, seqs, ctx))
    for n in (1, 64):
        rows.append(bench_sample(ops, n, "greedy", 0.0, 0, 1.0))
        rows.append(bench_sample(ops, n, "t=0.8, top_k=50, top_p=0.95", 0.8, 50, 0.95))
    # Qwen3-8B projections: q and o (4096x4096), k and v (1024x4096), gate and up (12288x4096), down (4096x12288)
    for tokens in (1, 16, 64) + ((128, 512, 2048) if ops.cutlass_available() else ()):
        for n, k in ((4096, HIDDEN), (1024, HIDDEN), (INTER, HIDDEN), (HIDDEN, INTER)):
            rows.append(bench_fp8_linear(ops, tokens, n, k))
    for start, n in ((0, 512), (0, 2048), (4096, 512), (6144, 2048)):
        rows.append(bench_prefill(ops, start, n))
    OUT.write_text(json.dumps({
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "dtype": "bfloat16",
        "method": "CUDA events, median of 50 calls after 10 warm-ups, 256 MB written before each call to flush L2; "
                  "reference = the PyTorch code the kernel replaces",
        "rows": rows}, indent=1) + "\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
