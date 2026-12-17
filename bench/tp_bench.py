"""TP=1 vs TP=2 on two GPUs of the same type, through Forge's C++/CUDA kernel runner.

    python -m torch.distributed.run --standalone --nproc-per-node 2 -m bench.tp_bench --model DIR --out FILE

Phase 1 (rank 0 alone, the whole model on GPU 0): greedy-decode 64 tokens for each frozen L3 prompt, score
those sequences (logits for the 64 generated positions), and time prefill and decode steps.
Phase 2 (both ranks, half of every projection each): score the same sequences and time the same steps.
Correctness: TP=2 vs TP=1 logits must be within the frozen L3 FP8 thresholds (top-1 disagreement, mean KL).

Both phases use the same runner settings: Forge FP8 GEMM for steps of up to 64 tokens, cuBLASLt above that,
the paged prefill and decode attention kernels, no CUDA graphs (NCCL calls are not captured here).
Timings: CUDA events, median of the measured steps after warm-up steps.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
from pathlib import Path

import torch
import torch.distributed as dist

from forge.model.qwen3 import Qwen3
from forge.model.tokenizer import ChatTokenizer
from forge.model.tp import load_tp_model
from forge.model.weights import Qwen3Config, load_tensors
from forge.reference.runner import SeqBatchItem
from forge.runner_cuda import KernelRunner

PROMPTS = Path(__file__).resolve().parents[1] / "tests" / "model" / "prompts.json"
NEW_TOKENS = 64
BLOCK = 16
DECODE_BATCHES = (1, 8, 32)
CONTEXT = 1024  # tokens already in the cache when decode steps are timed
PREFILL_TOKENS = 2048
WARM, STEPS = 4, 32
MAX_LEN = max(CONTEXT + WARM + STEPS + 1, PREFILL_TOKENS)


def blocks_needed() -> int:
    per_seq = math.ceil((CONTEXT + WARM + STEPS + 1) / BLOCK)
    return max(DECODE_BATCHES) * per_seq + math.ceil(PREFILL_TOKENS / BLOCK)


def greedy(runner: KernelRunner, prompt: list[int], table: list[int]) -> list[int]:
    seq = list(prompt)
    logits = runner.execute([SeqBatchItem(seq, 0, table, True)])
    for _ in range(NEW_TOKENS):
        seq.append(int(logits[0].argmax()))
        logits = runner.execute([SeqBatchItem([seq[-1]], len(seq) - 1, table, True)])
    return seq


def score(runner: KernelRunner, seqs: list[list[int]]) -> torch.Tensor:
    """Logits that predicted the generated tokens: (prompts, NEW_TOKENS, vocab) fp32 on the CPU."""
    table = list(range(math.ceil(max(map(len, seqs)) / BLOCK)))
    out = []
    for seq in seqs:
        logits = runner.execute([SeqBatchItem(seq, 0, table, True)], all_logits=True)
        out.append(logits[len(seq) - NEW_TOKENS - 1 : len(seq) - 1].cpu())
    return torch.stack(out)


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


def timings(runner: KernelRunner, filler: list[int]) -> dict:
    """Prefill of one fresh PREFILL_TOKENS chunk; decode steps at each batch size with CONTEXT cached tokens."""
    out: dict = {}
    pre_table = list(range(blocks_needed() - math.ceil(PREFILL_TOKENS / BLOCK), blocks_needed()))
    chunk = (filler * (PREFILL_TOKENS // len(filler) + 1))[:PREFILL_TOKENS]

    def prefill():
        runner.execute([SeqBatchItem(chunk, 0, pre_table, True)])

    timed(prefill, 2)
    out["prefill_ms"] = timed(prefill, 5)
    out["prefill_tok_s"] = PREFILL_TOKENS / out["prefill_ms"] * 1000
    for b in DECODE_BATCHES:
        ms = decode_ms(runner, b, chunk[:CONTEXT])
        out[f"decode_b{b}_ms"] = ms
        out[f"decode_b{b}_tok_s"] = b / ms * 1000
    return out


def decode_ms(runner: KernelRunner, batch: int, ctx: list[int]) -> float:
    """Median decode step time for `batch` sequences that each hold ctx in the cache."""
    per_seq = math.ceil((CONTEXT + WARM + STEPS + 1) / BLOCK)
    tables = [list(range(i * per_seq, (i + 1) * per_seq)) for i in range(batch)]
    for t in tables:
        runner.execute([SeqBatchItem(ctx, 0, t, False)])
    pos = [len(ctx)]

    def step():
        runner.execute([SeqBatchItem([ctx[pos[0] % len(ctx)]], pos[0], t, True) for t in tables])
        pos[0] += 1

    timed(step, WARM)
    return timed(step, STEPS)


def compare(ref: torch.Tensor, cand: torch.Tensor) -> dict:
    """Top-1 agreement and KL(TP=1 || TP=2) per position, in fp32 (the L3 metrics)."""
    ref_lp, cand_lp = torch.log_softmax(ref.float(), -1), torch.log_softmax(cand.float(), -1)
    kl = (ref_lp.exp() * (ref_lp - cand_lp)).sum(-1)
    agree = (ref.argmax(-1) == cand.argmax(-1)).float()
    return {"positions": agree.numel(), "top1_disagree_pct": round(100 * (1 - agree.mean().item()), 4),
            "mean_kl": float(kl.mean()), "max_kl": float(kl.max())}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--thresholds", type=Path, default=PROMPTS.parents[2] / "config" / "l3_thresholds.yaml")
    args = ap.parse_args()

    # Rank 1 waits in the first collective while rank 0 runs all of phase 1 (several minutes on an L4).
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=25))
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    tok = ChatTokenizer(args.model)
    prompts = [tok.encode_chat([{"role": "user", "content": p}]) for p in json.loads(PROMPTS.read_text())["prompts"]]
    settings = {"new_tokens": NEW_TOKENS, "block": BLOCK, "context": CONTEXT, "prefill_tokens": PREFILL_TOKENS,
                "decode_batches": list(DECODE_BATCHES), "warm_steps": WARM, "timed_steps": STEPS,
                "cuda_graphs": False}  # fmt: skip
    result: dict = {"world": world, "gpu": torch.cuda.get_device_name(rank), "settings": settings}

    seqs: list[list[int]] = []
    ref_logits = None
    if rank == 0:  # phase 1: TP=1
        cfg = Qwen3Config.from_dir(args.model)
        model = Qwen3(cfg, load_tensors(args.model, dev, torch.bfloat16), torch.bfloat16, "scaled_mm")
        runner = KernelRunner(model, blocks_needed(), BLOCK, cuda_graphs=False, max_model_len=MAX_LEN)
        seqs = [greedy(runner, p, list(range(math.ceil((len(p) + NEW_TOKENS + 1) / BLOCK)))) for p in prompts]
        ref_logits = score(runner, seqs)
        result["tp1"] = timings(runner, prompts[0])
        del runner, model
        torch.cuda.empty_cache()
    box = [seqs]
    dist.broadcast_object_list(box, src=0)
    seqs = box[0]

    model = load_tp_model(args.model, dev, torch.bfloat16, "scaled_mm")  # phase 2: TP=world
    runner = KernelRunner(model, blocks_needed(), BLOCK, cuda_graphs=False, max_model_len=MAX_LEN)
    tp_logits = score(runner, seqs)
    tp_timings = timings(runner, prompts[0])
    if rank == 0:
        import yaml

        limits = yaml.safe_load(args.thresholds.read_text())["fp8"]
        m = compare(ref_logits, tp_logits)
        m["within_l3_fp8_thresholds"] = (
            m["top1_disagree_pct"] <= limits["top1_disagree_pct_max"] and m["mean_kl"] <= limits["mean_kl_max"]
        )
        result[f"tp{world}"] = tp_timings
        result["tp_vs_tp1"] = m
        result["thresholds"] = limits
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps(result, indent=1))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
