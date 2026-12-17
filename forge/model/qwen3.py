"""Qwen3 dense model in plain PyTorch with a contiguous KV cache (the reference model).

Usage:
    model = Qwen3.load(path, device="cuda", dtype=torch.bfloat16)
    logits = model.forward(input_ids, positions)                  # no cache: full sequence
    cache = model.new_cache(batch=1, max_len=512)
    logits = model.forward(prompt_ids, positions, cache=cache)    # prefill, then one token at a time
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from forge.model.layers import DenseLinear, FP8Linear, apply_rope, attention, rms_norm, rope_cos_sin, swiglu
from forge.model.weights import Qwen3Config, load_tensors


@dataclass
class ContiguousKVCache:
    """One (B, kv_heads, max_len, head_dim) buffer per layer for keys and for values."""

    k: list[torch.Tensor]
    v: list[torch.Tensor]
    length: int = 0  # tokens written so far (same for every sequence in the batch)


@dataclass
class Layer:
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    q_proj: DenseLinear | FP8Linear
    k_proj: DenseLinear | FP8Linear
    v_proj: DenseLinear | FP8Linear
    o_proj: DenseLinear | FP8Linear
    gate_proj: DenseLinear | FP8Linear
    up_proj: DenseLinear | FP8Linear
    down_proj: DenseLinear | FP8Linear


class Qwen3:
    def __init__(
        self,
        cfg: Qwen3Config,
        tensors: dict[str, torch.Tensor],
        dtype: torch.dtype,
        fp8_mode: str,
        reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        """reduce: applied to the o_proj and down_proj outputs before the residual add. Tensor parallelism
        (forge.model.tp) passes an all-reduce there; a single GPU leaves it None."""
        self.cfg = cfg
        self.dtype = dtype
        self.reduce = reduce

        def linear(name: str):
            w = tensors[f"{name}.weight"]
            if w.dtype == torch.float8_e4m3fn:
                return FP8Linear(w, tensors[f"{name}.weight_scale"], dtype, fp8_mode)
            return DenseLinear(w)

        self.embed = tensors["model.embed_tokens.weight"]
        self.norm = tensors["model.norm.weight"]
        self.lm_head = self.embed if cfg.tie_word_embeddings else tensors["lm_head.weight"]
        self.layers: list[Layer] = []
        for i in range(cfg.num_layers):
            p = f"model.layers.{i}"
            self.layers.append(
                Layer(
                    input_norm=tensors[f"{p}.input_layernorm.weight"],
                    post_attn_norm=tensors[f"{p}.post_attention_layernorm.weight"],
                    q_norm=tensors[f"{p}.self_attn.q_norm.weight"],
                    k_norm=tensors[f"{p}.self_attn.k_norm.weight"],
                    q_proj=linear(f"{p}.self_attn.q_proj"),
                    k_proj=linear(f"{p}.self_attn.k_proj"),
                    v_proj=linear(f"{p}.self_attn.v_proj"),
                    o_proj=linear(f"{p}.self_attn.o_proj"),
                    gate_proj=linear(f"{p}.mlp.gate_proj"),
                    up_proj=linear(f"{p}.mlp.up_proj"),
                    down_proj=linear(f"{p}.mlp.down_proj"),
                )
            )

    @classmethod
    def load(cls, path: Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16, fp8_mode: str = "scaled_mm"):
        cfg = Qwen3Config.from_dir(path)
        return cls(cfg, load_tensors(path, device, dtype), dtype, fp8_mode)

    def new_cache(self, batch: int, max_len: int) -> ContiguousKVCache:
        c = self.cfg
        shape = (batch, c.num_kv_heads, max_len, c.head_dim)
        dev = self.embed.device
        return ContiguousKVCache(
            k=[torch.zeros(shape, dtype=self.dtype, device=dev) for _ in range(c.num_layers)],
            v=[torch.zeros(shape, dtype=self.dtype, device=dev) for _ in range(c.num_layers)],
        )

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        key_mask: torch.Tensor | None = None,
        last_only: bool = False,
        attn_backend: Callable | None = None,
        logits_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids, positions: (B, T). key_mask: bool (B, S) over all keys (cached + new), False = padding.

        Returns logits (B, T, vocab) in the model dtype, or (B, 1, vocab) with last_only=True.
        With a cache, the new keys and values are
        written at [cache.length, cache.length + T) and attention covers everything written so far.

        attn_backend(layer_index, q, k, v) -> o replaces the built-in attention (the paged runner uses
        it; q is (B, Hq, T, D), k and v are (B, Hkv, T, D) after RoPE). logits_index selects which of
        the T positions get logits (shape (B, len(logits_index), vocab)).
        """
        c = self.cfg
        B, T = input_ids.shape
        start = cache.length if cache is not None else 0
        S = start + T
        cos, sin = rope_cos_sin(positions, c.head_dim, c.rope_theta, self.dtype)
        mask = None
        if key_mask is not None:
            causal = torch.ones(T, S, dtype=torch.bool, device=input_ids.device).tril(diagonal=start)
            mask = causal[None, None] & key_mask[:, None, None, :]
            # Every query sees at least itself: a padding row with no visible key would give NaN,
            # which then leaks into real rows through 0 * NaN in the next layer.
            itself = torch.zeros(T, S, dtype=torch.bool, device=input_ids.device)
            itself[torch.arange(T), start + torch.arange(T)] = True
            mask = mask | itself[None, None]
        causal_only = mask is None and T > 1 and start == 0

        h = self.embed[input_ids]
        for i, layer in enumerate(self.layers):
            x = rms_norm(h, layer.input_norm, c.rms_norm_eps)
            q = rms_norm(layer.q_proj(x).view(B, T, c.num_heads, c.head_dim), layer.q_norm, c.rms_norm_eps)
            k = rms_norm(layer.k_proj(x).view(B, T, c.num_kv_heads, c.head_dim), layer.k_norm, c.rms_norm_eps)
            v = layer.v_proj(x).view(B, T, c.num_kv_heads, c.head_dim)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            if attn_backend is not None:
                o = attn_backend(i, q, k, v)
            else:
                if cache is not None:
                    cache.k[i][:, :, start:S] = k
                    cache.v[i][:, :, start:S] = v
                    k, v = cache.k[i][:, :, :S], cache.v[i][:, :, :S]
                mask_i = mask
                if T > 1 and start > 0 and mask is None:
                    # Chunk after a cached prefix: explicit causal mask with the offset.
                    mask_i = torch.ones(T, S, dtype=torch.bool, device=h.device).tril(diagonal=start)[None, None]
                o = attention(q, k, v, mask_i, causal=causal_only)
            attn_out = layer.o_proj(o.transpose(1, 2).reshape(B, T, c.num_heads * c.head_dim))
            h = h + (attn_out if self.reduce is None else self.reduce(attn_out))
            x = rms_norm(h, layer.post_attn_norm, c.rms_norm_eps)
            mlp_out = layer.down_proj(swiglu(layer.gate_proj(x), layer.up_proj(x)))
            h = h + (mlp_out if self.reduce is None else self.reduce(mlp_out))
        if cache is not None:
            cache.length = S
        if last_only:
            h = h[:, -1:]
        elif logits_index is not None:
            h = h[:, logits_index]
        h = rms_norm(h, self.norm, c.rms_norm_eps)
        return torch.nn.functional.linear(h, self.lm_head)

    @torch.inference_mode()
    def generate_greedy(
        self, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int] | None = None
    ) -> list[int]:
        """Batch-1 greedy decoding with the contiguous cache. Stops early on a stop id (included)."""
        dev = self.embed.device
        cache = self.new_cache(1, len(prompt_ids) + max_new_tokens)
        ids = torch.tensor([prompt_ids], device=dev)
        pos = torch.arange(len(prompt_ids), device=dev)[None]
        logits = self.forward(ids, pos, cache)
        out: list[int] = []
        for _ in range(max_new_tokens):
            tok = int(logits[0, -1].argmax())
            out.append(tok)
            if stop_ids and tok in stop_ids:
                break
            ids = torch.tensor([[tok]], device=dev)
            pos = torch.tensor([[cache.length]], device=dev)
            logits = self.forward(ids, pos, cache)
        return out
