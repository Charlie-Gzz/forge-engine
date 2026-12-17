"""Load Qwen3 safetensors checkpoints (BF16, or FP8 per-channel in the compressed-tensors layout)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    fp8: bool  # linear layers stored as FP8 with per-channel scales

    @classmethod
    def from_dir(cls, path: Path) -> Qwen3Config:
        c = json.loads((path / "config.json").read_text())
        quant = c.get("quantization_config")
        if quant is not None:
            group = quant["config_groups"]["group_0"]
            supported = (
                quant.get("format") == "float-quantized"
                and group["weights"]["strategy"] == "channel"
                and group["weights"]["num_bits"] == 8
                and group["input_activations"]["strategy"] == "token"
                and group["input_activations"]["dynamic"]
            )
            if not supported:
                raise ValueError(f"unsupported quantization config in {path}")
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_layers=c["num_hidden_layers"],
            num_heads=c["num_attention_heads"],
            num_kv_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            rms_norm_eps=c["rms_norm_eps"],
            rope_theta=float(c.get("rope_theta", 1_000_000)),
            tie_word_embeddings=bool(c.get("tie_word_embeddings", False)),
            fp8=quant is not None,
        )


def load_tensors(path: Path, device: str | torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Every tensor in the checkpoint, on `device`. FP8 tensors keep their dtype; the rest become `dtype`."""
    out: dict[str, torch.Tensor] = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device="cpu") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if t.dtype != torch.float8_e4m3fn and not name.endswith("weight_scale"):
                    t = t.to(dtype)
                out[name] = t.to(device)
    return out
