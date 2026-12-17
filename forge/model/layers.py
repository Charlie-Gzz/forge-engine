"""Qwen3 building blocks in plain PyTorch: the readable reference every faster path is tested against.

The math follows the published Qwen3 architecture: RMSNorm computed in fp32, rotary embeddings in the
"rotate half" layout with cos/sin built in fp32, grouped-query attention with per-head q/k RMSNorm,
and a SwiGLU MLP. Linear layers are either dense (BF16/fp32) or FP8 with per-output-channel weight
scales and per-token dynamic activation scales.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

FP8_MAX = 448.0  # largest finite float8_e4m3fn value


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, computed in fp32 and cast back before the weight multiply."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


def rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """cos and sin for each position, shape (*positions.shape, head_dim), built in fp32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    freqs = positions.float()[..., None] * inv_freq
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, heads, T, head_dim); cos/sin: (B, T, head_dim)."""
    cos, sin = cos[:, None], sin[:, None]
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class DenseLinear:
    """y = x @ W^T (no bias in Qwen3)."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def quantize_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamic symmetric FP8 quantization, one scale per token (row). Returns (x_fp8, scale fp32 (..., 1))."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / FP8_MAX
    xq = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return xq, scale


class FP8Linear:
    """FP8 weights (out, in) with one scale per output channel; activations quantized per token.

    mode="scaled_mm": torch._scaled_mm on FP8 tensor cores (fast path, proven on sm_120 at setup).
    mode="reference": dequantize both sides and multiply in fp32 (slow, exact up to fp32 summation).
    """

    def __init__(self, weight_fp8: torch.Tensor, weight_scale: torch.Tensor, out_dtype: torch.dtype, mode: str):
        assert weight_fp8.dtype == torch.float8_e4m3fn
        self.weight = weight_fp8
        self.scale = weight_scale.float().reshape(-1, 1)  # (out, 1)
        self.out_dtype = out_dtype
        self.mode = mode

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        xq, sx = quantize_per_token(x.reshape(-1, shape[-1]))
        if self.mode == "scaled_mm":
            y = torch._scaled_mm(xq, self.weight.t(), scale_a=sx, scale_b=self.scale.t(), out_dtype=self.out_dtype)
        else:
            y = ((xq.float() * sx) @ (self.weight.float() * self.scale).t()).to(self.out_dtype)
        return y.reshape(*shape[:-1], -1)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, causal: bool):
    """q: (B, Hq, T, D); k, v: (B, Hkv, S, D). GQA by repeating k/v heads. mask: bool (B, 1, T, S), True = attend."""
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up
