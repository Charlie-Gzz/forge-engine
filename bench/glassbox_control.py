"""Glass box false-alarm control: requests with nothing wrong must be told "nothing unusual".

python -m bench.glassbox_control [--model qwen3-8b-fp8] [--requests 200]     (dev container, GPU otherwise idle)

Chat prompts from the frozen chat workload, real model, the engine as the server builds it. Two
conditions with no real cause for delay: (1) one request at a time; (2) a steady 8 at a time (a new
request is added whenever one finishes; 8 is far below the 64 seats and the KV cache). The prefix cache
is off so "Fast: ... cached" cannot appear either. Every explanation other than "Nothing unusual" counts
as a false alarm; all of them are listed. Writes results/glassbox_control.json.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
from pathlib import Path

from forge.dev import local_path
from forge.model.tokenizer import ChatTokenizer
from forge.obs.events import GlassBox
from forge.obs.explain import NOTHING
from forge.server.engine_client import EngineConfig, build_engine, forget_finished, warm_up

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "glassbox_control.json"


def chat_prompts(tok: ChatTokenizer, n: int) -> list[tuple[list[int], int]]:
    reqs = json.loads(gzip.open(ROOT / "bench" / "workloads" / "chat.json.gz").read())["requests"][:n]
    return [(tok.encode_chat(r["messages"]), r["max_tokens"]) for r in reqs]


def run(engine, prompts, concurrency: int) -> list[dict]:
    engine.box = GlassBox()  # each condition has its own typical speed
    pending = collections.deque(prompts)
    live: set[int] = set()
    results = []
    while pending or live:
        while pending and len(live) < concurrency:
            prompt, max_tokens = pending.popleft()
            live.add(engine.add_request(prompt, max_tokens, ignore_eos=True))
        for out in engine.step():
            if out.finished:
                live.discard(out.request_id)
                e = engine.explain(out.request_id)
                results.append({"explanation": e["explanation"], **{k: e["summary"][k] for k in KEEP}})
        forget_finished(engine)
    return results


KEEP = ("prompt_tokens", "output_tokens", "queue_wait_ms", "ttft_ms", "prefill_ms", "decode_tok_s", "mean_batch")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-8b-fp8")
    ap.add_argument("--requests", type=int, default=200)
    args = ap.parse_args(argv)
    cfg = EngineConfig(model=args.model, kv_backend="cpp", scheduler_backend="cpp", kernels="cuda", prefix_cache=False)
    engine, _ = build_engine(cfg)
    warm_up(engine)
    prompts = chat_prompts(ChatTokenizer(local_path(args.model)), args.requests)
    out = {"model": args.model, "requests": args.requests, "prefix_cache": False, "conditions": {}}
    for name, conc in (("one_at_a_time", 1), ("steady_8", 8)):
        rows = run(engine, prompts, conc)
        alarms = [r for r in rows if r["explanation"] != NOTHING]
        out["conditions"][name] = {
            "concurrency": conc,
            "requests": len(rows),
            "false_alarms": len(alarms),
            "false_alarm_rate": round(len(alarms) / len(rows), 4),
            "alarms": alarms,
        }
        print(f"{name}: {len(alarms)} false alarms in {len(rows)} requests", flush=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
