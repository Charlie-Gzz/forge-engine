"""Bigger model on one GPU: an L3 subset and one step-timing point.

    python -m bench.big_model --model DIR --label NAME --out FILE [--compare-model DIR --compare-label NAME]
        [--prompts N]

Run on a Modal RTX PRO 6000 (sm_120, the same kernels as the RTX 5080) by modal_runs/big_model.py.

1. Reference: transformers' Qwen3 with the checkpoint's FP8 linears applied in fp32 (tests/model/hf_reference.py,
   no Forge code). Greedy 64 tokens per frozen L3 prompt, then the logits that predicted them.
2. L3 subset through the full engine path (C++ KV cache and scheduler, Forge kernels, decode CUDA graphs), gated
   as tests/model/test_engine_l3.py gates the 8B: paged alone vs the reference and a busy batch vs alone, both
   within the frozen FP8 thresholds (config/l3_thresholds.yaml, from the 8B noise floor), and graphs replayed.
   Free-running greedy streams are reported, not gated (FP8 near-ties flip some, as on the 8B).
3. One timing point: prefill of 2048 tokens, decode steps at batch 1 and 32 with 1024 tokens cached, CUDA
   events, median after warm-up. --compare-model times a second checkpoint the same way on the same card.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
import time
from pathlib import Path

import torch

from forge.model.qwen3 import Qwen3
from forge.reference.runner import SeqBatchItem
from forge.runner_cuda import KernelRunner
from tests.model import engine_l3, golden, hf_reference, l3, refs

BLOCK = 16
DECODE_BATCHES = (1, 32)
CONTEXT = 1024  # tokens already in the cache when decode steps are timed
PREFILL_TOKENS = 2048
WARM, STEPS = 4, 32


def build_reference(path: Path, prompts: int) -> golden.RefSet:
    model = hf_reference.fp8_model(path)
    ref = golden.build_refset(
        hf_reference.logits_fn(model),
        hf_reference.greedy_fn(model, golden.NEW_TOKENS),
        refs.hf_prompt_ids(path)[:prompts],
        device="cuda",
    )
    del model
    refs.free_gpu()
    return ref


def l3_subset(model: Qwen3, ref: golden.RefSet) -> dict:
    alone = engine_l3.paged_scored_logits(model, ref, together=False, path="full")
    together = engine_l3.paged_scored_logits(model, ref, together=True, path="full")
    out = {
        "prompts": len(ref.prompt_ids),
        "vs_reference": golden.compare(ref.logits, alone),
        "batch_invariance": golden.compare(alone, together),
        "engine_greedy": engine_l3.engine_greedy(model, ref, path="full"),
        "thresholds": l3.thresholds("fp8"),
    }
    out["passed"] = (
        l3.passes(out["vs_reference"], "fp8")
        and l3.passes(out["batch_invariance"], "fp8")
        and out["engine_greedy"]["graph_replays"] > 0
    )
    return out


def timed(fn, reps: int) -> float:
    """Median milliseconds of fn() over reps calls (CUDA events)."""
    times = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def timings(model: Qwen3, filler: list[int]) -> dict:
    per_seq = math.ceil((CONTEXT + WARM + STEPS + 1) / BLOCK)
    pre_blocks = math.ceil(PREFILL_TOKENS / BLOCK)
    blocks = max(DECODE_BATCHES) * per_seq + pre_blocks
    runner = KernelRunner(model, blocks, BLOCK, cuda_graphs=True, max_model_len=max(CONTEXT + WARM + STEPS + 1, 2048))
    chunk = (filler * (PREFILL_TOKENS // len(filler) + 1))[:PREFILL_TOKENS]
    pre_table = list(range(blocks - pre_blocks, blocks))

    def prefill():
        runner.execute([SeqBatchItem(chunk, 0, pre_table, True)])

    timed(prefill, 2)
    out = {"prefill_tokens": PREFILL_TOKENS, "context": CONTEXT, "prefill_ms": timed(prefill, 5)}
    out["prefill_tok_s"] = PREFILL_TOKENS / out["prefill_ms"] * 1000
    for b in DECODE_BATCHES:
        tables = [list(range(i * per_seq, (i + 1) * per_seq)) for i in range(b)]
        for t in tables:
            runner.execute([SeqBatchItem(chunk[:CONTEXT], 0, t, False)])
        pos = [CONTEXT]

        def step(tables=tables, pos=pos):
            runner.execute([SeqBatchItem([chunk[pos[0] % CONTEXT]], pos[0], t, True) for t in tables])
            pos[0] += 1

        timed(step, WARM)
        ms = timed(step, STEPS)
        out[f"decode_b{b}_ms"] = ms
        out[f"decode_b{b}_tok_s"] = b / ms * 1000
    out["graph_replays"] = runner.graph_replays
    return out


def weight_gib(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.glob("*.safetensors")) / 2**30, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--compare-model", type=Path)
    ap.add_argument("--compare-label", default="compare")
    ap.add_argument("--prompts", type=int, default=len(golden.prompts()))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    seconds: dict[str, float] = {}
    t = time.monotonic()
    ref = build_reference(args.model, args.prompts)
    seconds["reference"] = round(time.monotonic() - t, 1)

    t = time.monotonic()
    model = Qwen3.load(args.model, dtype=torch.bfloat16, fp8_mode="scaled_mm")
    seconds["load"] = round(time.monotonic() - t, 1)
    t = time.monotonic()
    subset = l3_subset(model, ref)
    seconds["l3_subset"] = round(time.monotonic() - t, 1)
    filler = [tok for p in ref.sequences() for tok in p]
    t = time.monotonic()
    timing = {"model": args.label, "weights_gib": weight_gib(args.model), **timings(model, filler)}
    seconds["timing"] = round(time.monotonic() - t, 1)
    del model
    refs.free_gpu()
    result = {
        "recorded_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": torch.cuda.get_device_name(),
        "l3_subset": subset,
        "timing": [timing],
        "peak_gib_before_compare": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    if args.compare_model:
        t = time.monotonic()
        other = Qwen3.load(args.compare_model, dtype=torch.bfloat16, fp8_mode="scaled_mm")
        result["timing"].append(
            {"model": args.compare_label, "weights_gib": weight_gib(args.compare_model), **timings(other, filler)}
        )
        del other
        refs.free_gpu()
        seconds["compare"] = round(time.monotonic() - t, 1)
    result["seconds"] = seconds
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "l3_subset"}, indent=1))
    print("l3_subset passed:", subset["passed"], subset["vs_reference"], subset["batch_invariance"])


if __name__ == "__main__":
    main()
