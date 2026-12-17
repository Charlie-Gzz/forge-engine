"""L3 golden-test helpers (method frozen 2026-12-10: docs/METHOD.md, section 1).

Reference continuations are generated once per (model, mode) and cached under /cache/l3_refs, keyed by
model revision, prompt-file hash and library versions, so test runs only compute the candidate side.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

HERE = Path(__file__).parent
PROMPTS_FILE = HERE / "prompts.json"
REF_DIR = Path("/cache/l3_refs")
NEW_TOKENS = 64
BATCH = 8

# fn(input_ids (B, T), positions (B, T), key_mask (B, T) bool) -> logits (B, T, vocab)
LogitsFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def prompts() -> list[str]:
    return json.loads(PROMPTS_FILE.read_text())["prompts"]


def prompts_hash() -> str:
    return hashlib.sha256(PROMPTS_FILE.read_bytes()).hexdigest()[:12]


@dataclass
class RefSet:
    """Per prompt: prompt ids, the reference's greedy continuation, and its logits at those positions."""

    prompt_ids: list[list[int]]
    cont_ids: list[list[int]]
    logits: torch.Tensor  # (num_prompts, NEW_TOKENS, vocab) fp32 on CPU

    def sequences(self) -> list[list[int]]:
        return [p + c for p, c in zip(self.prompt_ids, self.cont_ids, strict=True)]


def left_pad(seqs: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.zeros(len(seqs), width, dtype=torch.long)
    mask = torch.zeros(len(seqs), width, dtype=torch.bool)
    for i, s in enumerate(seqs):
        ids[i, width - len(s) :] = torch.tensor(s)
        mask[i, width - len(s) :] = True
    pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
    return ids.to(device), pos.to(device), mask.to(device)


def scored_logits(fn: LogitsFn, ref: RefSet, batch: int, device) -> torch.Tensor:
    """Teacher-forced logits at the NEW_TOKENS positions that predict the continuation.

    batch=1: each sequence alone. batch=8: each sequence inside a left-padded batch with the next 7
    sequences (cyclic), so every prompt is scored next to different neighbours.
    """
    seqs = ref.sequences()
    out = []
    for i, seq in enumerate(seqs):
        group = [seq] + [seqs[(i + j) % len(seqs)] for j in range(1, batch)]
        ids, pos, mask = left_pad(group, device)
        logits = fn(ids, pos, mask)[0]  # row 0 is the sequence under test
        end = ids.shape[1]
        out.append(logits[end - NEW_TOKENS - 1 : end - 1].float().cpu())
    return torch.stack(out)


def compare(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict:
    """Top-1 agreement and KL(reference || candidate) per position, in fp32."""
    ref_lp = torch.log_softmax(ref_logits.float(), -1)
    cand_lp = torch.log_softmax(cand_logits.float(), -1)
    kl = (ref_lp.exp() * (ref_lp - cand_lp)).sum(-1)
    agree = (ref_logits.argmax(-1) == cand_logits.argmax(-1)).float()
    return {
        "positions": int(agree.numel()),
        "top1_disagree_pct": round(100 * (1 - agree.mean().item()), 4),
        "mean_kl": float(kl.mean()),
        "p99_kl": float(kl.flatten().quantile(0.99)),
        "max_kl": float(kl.max()),
    }


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first differing token, or None if equal over the shorter length."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None


def ref_path(model_key: str, revision: str, mode: str) -> Path:
    import tokenizers
    import transformers

    tag = (
        f"{model_key}_{revision[:10]}_{mode}_{prompts_hash()}_tf{transformers.__version__}_tok{tokenizers.__version__}"
    )
    return REF_DIR / f"{tag}.pt"


def build_refset(fn: LogitsFn, greedy: Callable[[list[int]], list[int]], prompt_ids: list[list[int]], device) -> RefSet:
    conts = [greedy(p) for p in prompt_ids]
    ref = RefSet(prompt_ids, conts, torch.empty(0))
    ref.logits = scored_logits(fn, ref, batch=1, device=device)
    return ref


def save_refset(ref: RefSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt_ids": ref.prompt_ids, "cont_ids": ref.cont_ids, "logits": ref.logits}, path)


def load_refset(path: Path) -> RefSet | None:
    if not path.exists():
        return None
    d = torch.load(path)
    return RefSet(d["prompt_ids"], d["cont_ids"], d["logits"])
