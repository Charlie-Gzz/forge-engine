"""L3 evaluations of Forge against the cached transformers references (shared by tests and the report)."""

from __future__ import annotations

import torch
import yaml

from forge.model.qwen3 import Qwen3
from tests.model import golden, refs

THRESHOLDS = refs.REPO / "config" / "l3_thresholds.yaml"


def thresholds(mode: str) -> dict:
    return yaml.safe_load(THRESHOLDS.read_text())[mode]


def load_forge(model_key: str, mode: str, fp8_mode: str = "scaled_mm") -> Qwen3:
    dtype = torch.float32 if mode == "fp32" else torch.bfloat16
    return Qwen3.load(refs.model_dir(model_key), dtype=dtype, fp8_mode=fp8_mode)


def forge_logits_fn(model: Qwen3):
    return lambda ids, pos, mask: model.forward(ids, pos, key_mask=mask)


def greedy_streams(model: Qwen3, ref: golden.RefSet) -> dict:
    """Free-running greedy vs the reference continuation: how many prompts match exactly, first flips."""
    flips = []
    for prompt, cont in zip(ref.prompt_ids, ref.cont_ids, strict=True):
        ours = model.generate_greedy(prompt, golden.NEW_TOKENS)
        flips.append(golden.first_divergence(ours, cont))
    identical = sum(f is None for f in flips)
    return {"prompts": len(flips), "identical": identical, "first_flip_positions": [f for f in flips if f is not None]}


def evaluate(model_key: str, mode: str, fp8_mode: str = "scaled_mm") -> dict:
    """All L3 numbers for one model and mode: vs reference (batch 1), batch invariance, greedy streams."""
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = refs.reference(model_key, mode)
    model = load_forge(model_key, mode, fp8_mode)
    fn = forge_logits_fn(model)
    alone = golden.scored_logits(fn, ref, batch=1, device="cuda")
    batched = golden.scored_logits(fn, ref, batch=golden.BATCH, device="cuda")
    result = {
        "model": model_key,
        "mode": mode,
        "fp8_mode": fp8_mode if mode == "fp8" else None,
        "vs_reference": golden.compare(ref.logits, alone),
        "batch_invariance": golden.compare(alone, batched),
        "greedy": greedy_streams(model, ref),
    }
    del model
    refs.free_gpu()
    return result


def passes(metrics: dict, mode: str) -> bool:
    t = thresholds(mode)
    return metrics["top1_disagree_pct"] <= t["top1_disagree_pct_max"] and metrics["mean_kl"] <= t["mean_kl_max"]
