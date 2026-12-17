"""CPU checks on a tiny randomly initialized Qwen3-shaped model (runs in CI, no downloads)."""

import pytest
import torch
from transformers import Qwen3Config as HFConfig
from transformers import Qwen3ForCausalLM

from forge.model.layers import FP8Linear, quantize_per_token, rms_norm
from forge.model.qwen3 import Qwen3
from forge.model.weights import Qwen3Config
from tests.model import golden

TINY = dict(
    vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False,
    max_position_embeddings=256,
)  # fmt: skip


@pytest.fixture(scope="module")
def pair():
    torch.manual_seed(0)
    hf_cfg = HFConfig(**TINY)
    hf_cfg._attn_implementation = "sdpa"
    hf = Qwen3ForCausalLM(hf_cfg).float().eval()
    # Non-trivial norm weights, so a missing norm would show up.
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.uniform_(0.5, 1.5)
    cfg = Qwen3Config(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_layers=2, num_heads=4, num_kv_heads=2,
        head_dim=16, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False, fp8=False,
    )  # fmt: skip
    tensors = {k: v.detach().clone() for k, v in hf.state_dict().items()}
    return hf, Qwen3(cfg, tensors, torch.float32, fp8_mode="reference")


def ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(0, 97, (1, n), generator=torch.Generator().manual_seed(seed))


def test_logits_match_transformers(pair):
    hf, forge = pair
    x = ids(20, 1)
    pos = torch.arange(20)[None]
    with torch.no_grad():
        expected = hf(input_ids=x).logits
    torch.testing.assert_close(forge.forward(x, pos), expected, rtol=1e-5, atol=1e-5)


def test_cached_decode_equals_full_forward(pair):
    _, forge = pair
    x = ids(12, 2)
    full = forge.forward(x, torch.arange(12)[None])
    cache = forge.new_cache(1, 16)
    parts = [forge.forward(x[:, :5], torch.arange(5)[None], cache)]
    parts.append(forge.forward(x[:, 5:8], torch.arange(5, 8)[None], cache))  # chunk after a cached prefix
    for t in range(8, 12):
        parts.append(forge.forward(x[:, t : t + 1], torch.tensor([[t]]), cache))
    torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-5, atol=1e-5)


def test_left_padding_does_not_change_logits(pair):
    _, forge = pair
    a, b = ids(7, 3)[0].tolist(), ids(11, 4)[0].tolist()
    x, pos, mask = golden.left_pad([a, b], "cpu")
    batched = forge.forward(x, pos, key_mask=mask)
    alone = forge.forward(torch.tensor([a]), torch.arange(7)[None])
    assert torch.isfinite(batched).all()
    torch.testing.assert_close(batched[0, -7:], alone[0], rtol=1e-5, atol=1e-5)


def test_greedy_matches_argmax_of_full_forward(pair):
    _, forge = pair
    prompt = ids(6, 5)[0].tolist()
    out = forge.generate_greedy(prompt, 5)
    seq = prompt + out
    logits = forge.forward(torch.tensor([seq]), torch.arange(len(seq))[None])
    assert logits[0, len(prompt) - 1 : -1].argmax(-1).tolist() == out


def test_rms_norm_unit_rms():
    x = torch.randn(3, 64) * 5
    y = rms_norm(x, torch.ones(64), 1e-6)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(3), rtol=1e-4, atol=1e-4)


def test_quantize_per_token_roundtrip_error_is_small():
    x = torch.randn(8, 256)
    xq, s = quantize_per_token(x)
    assert xq.dtype == torch.float8_e4m3fn and s.shape == (8, 1)
    err = (xq.float() * s - x).abs().max(dim=-1).values / x.abs().max(dim=-1).values
    assert (err < 2**-3).all()  # e4m3 has 3 mantissa bits: relative step at most 1/8 of the row max


def test_fp8_linear_reference_matches_dequantized_math():
    torch.manual_seed(1)
    w = torch.randn(32, 64)
    sw = w.abs().amax(-1, keepdim=True) / 448.0
    wq = (w / sw).to(torch.float8_e4m3fn)
    x = torch.randn(5, 64)
    lin = FP8Linear(wq, sw, torch.float32, mode="reference")
    xq, sx = quantize_per_token(x)
    expected = (xq.float() * sx) @ (wq.float() * sw).t()
    torch.testing.assert_close(lin(x), expected, rtol=1e-6, atol=1e-6)
    assert ((lin(x) - x @ w.t()).norm() / (x @ w.t()).norm()) < 0.1  # close to the unquantized product
