"""transformers-based references for L3 (independent of Forge's model code).

For the FP8 checkpoint, transformers needs the `compressed-tensors` package, which is not an allowed
dependency for this build. Instead, transformers' own Qwen3 modules are built from the config and every
Linear inside the decoder layers is swapped for `FP8RefLinear` below, which holds the checkpoint's FP8
weights and per-channel scales and applies the checkpoint's documented scheme (per-token dynamic FP8
activations), all in fp32. It deliberately does not import anything from `forge`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

# Never fetch kernel code from the Hub at run time (downloaded code is untrusted).
os.environ["USE_HUB_KERNELS"] = "0"

E4M3_MAX = 448.0


class FP8RefLinear(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight)  # float8_e4m3fn (out, in)
        self.register_buffer("scale", scale.float().reshape(-1, 1))  # (out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        sx = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / E4M3_MAX
        xq = (xf / sx).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        w = self.weight.float() * self.scale
        return ((xq.float() * sx) @ w.t()).to(x.dtype)


def dense_model(path: Path, dtype: torch.dtype, device: str = "cuda", **kwargs):
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=dtype, attn_implementation="sdpa", use_kernels=False, **kwargs
    )
    if "device_map" not in kwargs:
        model = model.to(device)
    return model.eval()


def fp8_model(path: Path, device: str = "cuda") -> Qwen3ForCausalLM:
    cfg_dict = json.loads((path / "config.json").read_text())
    cfg_dict.pop("quantization_config")
    cfg = Qwen3Config(**cfg_dict)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    tensors: dict[str, torch.Tensor] = {}
    for file in sorted(path.glob("*.safetensors")):
        with safe_open(str(file), framework="pt", device=device) as f:
            for name in f.keys():
                tensors[name] = f.get_tensor(name)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, torch.nn.Linear) and f"{full}.weight_scale" in tensors:
                setattr(
                    module, child_name, FP8RefLinear(tensors.pop(f"{full}.weight"), tensors.pop(f"{full}.weight_scale"))
                )
    rest = {k: v.to(torch.bfloat16) for k, v in tensors.items()}
    missing, unexpected = model.load_state_dict(rest, strict=False, assign=True)
    # The FP8 buffers were set directly above, so only they may be reported missing.
    leftover = [m for m in missing if not m.endswith(("proj.weight", "proj.scale"))]
    if unexpected or leftover:
        raise RuntimeError(f"FP8 reference load: missing={leftover[:5]} unexpected={unexpected[:5]}")
    model.model.rotary_emb = Qwen3RotaryEmbedding(config=cfg).to(device)
    on_meta = [n for n, t in [*model.named_parameters(), *model.named_buffers()] if t.is_meta]
    if on_meta:
        raise RuntimeError(f"FP8 reference load: tensors left on meta: {on_meta[:5]}")
    return model.eval()


def logits_fn(model):
    @torch.inference_mode()
    def fn(ids, pos, mask):
        return model(input_ids=ids, position_ids=pos, attention_mask=mask.long()).logits

    return fn


def greedy_fn(model, new_tokens: int):
    """Plain argmax loop over transformers' KV cache: no logits processors, no early stop."""

    @torch.inference_mode()
    def fn(prompt_ids: list[int]) -> list[int]:
        dev = model.model.embed_tokens.weight.device
        out = model(input_ids=torch.tensor([prompt_ids], device=dev), use_cache=True)
        tokens: list[int] = []
        for _ in range(new_tokens):
            tok = int(out.logits[0, -1].argmax())
            tokens.append(tok)
            out = model(input_ids=torch.tensor([[tok]], device=dev), cache=out.cache, use_cache=True)
        return tokens

    return fn
