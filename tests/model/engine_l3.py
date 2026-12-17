"""L3 for the paged reference engine: the paged path against transformers and against the contiguous reference model.

Scoring goes through ReferenceRunner the way the engine uses it: each sequence's prompt is written to
paged KV first, then the 64 continuation positions are computed in a second step that reads it back.
"""

from __future__ import annotations

import torch

from forge.model.qwen3 import Qwen3
from forge.reference.engine import Engine
from forge.reference.runner import ReferenceRunner, SeqBatchItem
from forge.reference.scheduler import SchedulerConfig
from tests.model import golden, l3, refs

BLOCK = 16
# Engine configurations under test: the Python reference, the C++ host core, Forge's CUDA
# kernels (eager) and everything together with decode CUDA graphs.
PATHS = {
    "reference": {},
    "cpp-host": {"kv_backend": "cpp", "scheduler_backend": "cpp"},
    "cuda": {"kernels": "cuda"},
    "full": {"kv_backend": "cpp", "scheduler_backend": "cpp", "kernels": "cuda", "cuda_graphs": True},
}


def make_runner(model: Qwen3, num_blocks: int, path: str):
    if PATHS[path].get("kernels") == "cuda":
        from forge.runner_cuda import KernelRunner

        return KernelRunner(model, num_blocks, BLOCK, cuda_graphs=PATHS[path].get("cuda_graphs", False))
    return ReferenceRunner(model, num_blocks, BLOCK)


def paged_scored_logits(model: Qwen3, ref: golden.RefSet, together: bool, path: str = "reference") -> torch.Tensor:
    """Teacher-forced logits at the NEW_TOKENS scored positions, through paged KV.

    together=True: all sequences in one batch per step (a busy batch). False: one sequence at a time.
    """
    seqs = ref.sequences()
    sizes = [-(-len(s) // BLOCK) for s in seqs]
    runner = make_runner(model, sum(sizes), path)
    # Interleave block ids across sequences so tables are not contiguous ranges.
    order = [(i, j) for j in range(max(sizes)) for i in range(len(seqs)) if j < sizes[i]]
    tables: list[list[int]] = [[] for _ in seqs]
    for bid, (i, _) in enumerate(order):
        tables[i].append(bid)
    groups = [list(range(len(seqs)))] if together else [[i] for i in range(len(seqs))]
    out: list[torch.Tensor | None] = [None] * len(seqs)
    for group in groups:
        first = []
        for i in group:
            p = len(ref.prompt_ids[i])
            first.append(SeqBatchItem(seqs[i][: p - 1], 0, tables[i], True))
        runner.execute(first)
        second = []
        for i in group:
            p = len(ref.prompt_ids[i])
            second.append(SeqBatchItem(seqs[i][p - 1 : -1], p - 1, tables[i], True))
        logits = runner.execute(second, all_logits=True)
        for k, i in enumerate(group):
            out[i] = logits[k * golden.NEW_TOKENS : (k + 1) * golden.NEW_TOKENS].cpu()
        del logits
    return torch.stack(out)


def contiguous_scored_logits(model: Qwen3, ref: golden.RefSet) -> torch.Tensor:
    return golden.scored_logits(l3.forge_logits_fn(model), ref, batch=1, device="cuda")


def engine_greedy(model: Qwen3, ref: golden.RefSet, budget: int = 256, path: str = "reference") -> dict:
    """All prompts at once through the engine (chunked prefill, continuous batching), greedy, 64 tokens."""
    total = sum(-(-(len(p) + golden.NEW_TOKENS) // BLOCK) for p in ref.prompt_ids)
    engine = Engine(
        model, total, BLOCK, scheduler=SchedulerConfig(max_batched_tokens=budget), clock=lambda: 0, **PATHS[path]
    )
    ids = [engine.add_request(p, golden.NEW_TOKENS, ignore_eos=True) for p in ref.prompt_ids]
    engine.run_until_done()
    flips = [golden.first_divergence(engine.request(i).output, c) for i, c in zip(ids, ref.cont_ids, strict=True)]
    return {
        "prompts": len(flips),
        "identical": sum(f is None for f in flips),
        "first_flip_positions": [f for f in flips if f is not None],
        "graph_replays": getattr(engine.runner, "graph_replays", 0),
        "steps": engine.scheduler.step_index,
    }


def evaluate(model_key: str, mode: str, fp8_mode: str = "scaled_mm", path: str = "reference") -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = refs.reference(model_key, mode)
    model = l3.load_forge(model_key, mode, fp8_mode)
    together = paged_scored_logits(model, ref, together=True, path=path)
    alone = paged_scored_logits(model, ref, together=False, path=path)
    contiguous = contiguous_scored_logits(model, ref)
    # Gated as in docs/METHOD.md, section 1: (b) paged alone vs the reference, (c) busy batch vs alone.
    # busy_vs_reference stacks both noise sources; it is reported, not gated (docs/METHOD.md, section 1).
    result = {
        "model": model_key,
        "mode": mode,
        "path": path,
        "fp8_mode": fp8_mode if mode == "fp8" else None,
        "vs_reference": golden.compare(ref.logits, alone),
        "batch_invariance": golden.compare(alone, together),
        "busy_vs_reference": golden.compare(ref.logits, together),
        "paged_vs_contiguous": golden.compare(contiguous, alone),
        "paged_max_abs_diff_vs_contiguous": float((contiguous - alone).abs().max()),
        "engine_greedy": engine_greedy(model, ref, path=path),
    }
    del model
    refs.free_gpu()
    return result
