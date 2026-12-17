"""Glass box overhead: engine throughput with the glass box on and off, same engine, same requests.

python -m bench.glassbox_overhead [--model qwen3-8b-fp8] [--repeats 3]      (dev container, GPU otherwise idle)

One engine is built as the server builds it (C++ KV cache manager and scheduler, CUDA kernels, CUDA
graphs). Each run adds the same closed batch of requests at once and runs until done; runs alternate
on, off, on, off, ... so drift hits both equally. "Off" skips the drain and the timelines; the scheduler
still records into its ring, which is always on (its cost is in both numbers). Also reported: host time
per step spent in the glass box (drain, timelines, spans, explanations of finished requests).
Writes results/glassbox_overhead.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from forge.obs.events import GlassBox
from forge.server.engine_client import EngineConfig, build_engine, warm_up

OUT = Path(__file__).resolve().parents[1] / "results" / "glassbox_overhead.json"


def workload(n: int, prompt_len: int, vocab: int, seed: int = 0) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(1000, vocab - 1000) for _ in range(prompt_len)] for _ in range(n)]


def run_once(engine, prompts: list[list[int]], out_len: int, glass_box: bool) -> dict:
    engine.box = GlassBox() if glass_box else None
    spent = [0.0]
    observe = engine._observe

    def timed(*args):
        t = time.perf_counter()
        observe(*args)
        spent[0] += time.perf_counter() - t

    engine._observe = timed
    rids = [engine.add_request(p, out_len, ignore_eos=True) for p in prompts]
    steps0 = engine.scheduler.step_index
    start = time.perf_counter()
    engine.run_until_done()
    if glass_box:  # what the server does for every finished request
        t = time.perf_counter()
        for rid in rids:
            engine.explain(rid)
        spent[0] += time.perf_counter() - t
    wall = time.perf_counter() - start
    del engine._observe
    steps = engine.scheduler.step_index - steps0
    for rid in rids:
        del engine.scheduler.requests[rid]
    return {
        "glass_box": glass_box,
        "wall_s": round(wall, 4),
        "output_tok_s": round(len(prompts) * out_len / wall, 1),
        "steps": steps,
        "glass_box_us_per_step": round(1e6 * spent[0] / steps, 1) if glass_box else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b-fp8")
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--out-len", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    cfg = EngineConfig(model=args.model, kv_backend="cpp", scheduler_backend="cpp", kernels="cuda")
    engine, info = build_engine(cfg)
    warm_up(engine)
    prompts = workload(args.requests, args.prompt_len, info["vocab_size"])
    run_once(engine, prompts[:8], 16, True)  # first-run effects (allocator, graphs) out of the timing
    runs = []
    for _ in range(args.repeats):
        for on in (True, False):
            runs.append(run_once(engine, prompts, args.out_len, on))
            print(json.dumps(runs[-1]), flush=True)
    on = statistics.median(r["output_tok_s"] for r in runs if r["glass_box"])
    off = statistics.median(r["output_tok_s"] for r in runs if not r["glass_box"])
    result = {
        "model": args.model,
        "requests": args.requests,
        "prompt_len": args.prompt_len,
        "out_len": args.out_len,
        "repeats": args.repeats,
        "median_output_tok_s_on": on,
        "median_output_tok_s_off": off,
        "overhead_pct": round(100 * (off - on) / off, 2),
        "median_glass_box_us_per_step": statistics.median(r["glass_box_us_per_step"] for r in runs if r["glass_box"]),
        "target_pct": 2.0,
        "runs": runs,
        "engine": {k: info[k] for k in ("kv_backend", "scheduler_backend", "kernels", "cuda_graphs", "num_blocks")},
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"glass box overhead: {result['overhead_pct']}% ({off} -> {on} tok/s); wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
