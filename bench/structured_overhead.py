"""Structured-output overhead (method fixed before any measurement: docs/METHOD.md, section 6).

    python -m bench.structured_overhead [--reps 3]

The full C++/CUDA engine (`forge_cpp`), B requests sent at once (B = 1, 8, 32), greedy, max_tokens 64,
the 12 prompts of the frozen schema suite cycled. Two modes with the same prompts: no `response_format`,
and each prompt's JSON Schema. Per (mode, B, repetition): median TPOT over the requests, output tokens/s
over the burst, mean output length, and the host time spent filling token masks per constrained token
(the engine's `grammar_fill_s` counter). Writes results/structured_overhead.json.

Caveat, stated in the result: constrained answers end when the JSON is complete, so their lengths differ
from the free-text answers; TPOT (time per token after the first) is the fairer speed comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx

from bench.baselines import engines as E
from bench.loadgen.client import Result, send
from bench.run import RESULTS, utc
from tests.model.schema_suite import CASES

BATCHES = (1, 8, 32)
MAX_TOKENS = 64
MODES = ("free", "json_schema")


def body(case: tuple[str, dict, str], mode: str, model: str) -> dict:
    name, schema, prompt = case
    b = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": MAX_TOKENS,
         "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, **E.NO_THINKING}  # fmt: skip
    if mode == "json_schema":
        b["response_format"] = {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}
    return b


async def burst(url: str, model: str, mode: str, n: int) -> tuple[list[Result], float]:
    results = [Result(id=i, lane="interactive", phase="measure", scheduled=0.0) for i in range(n)]
    async with httpx.AsyncClient(timeout=httpx.Timeout(300.0)) as http:
        t0 = time.perf_counter()
        await asyncio.gather(*(send(http, url, body(CASES[i % len(CASES)], mode, model), r, t0)
                               for i, r in enumerate(results)))  # fmt: skip
    return results, time.perf_counter() - t0


def grammar_fill_s() -> float:
    s = httpx.get(f"http://127.0.0.1:{E.PORT}/forge/stats", timeout=5).json()["engine"]
    return float(s.get("grammar_fill_s", 0.0))


def measure(spec: E.EngineSpec, reps: int) -> list[dict]:
    url = f"http://127.0.0.1:{E.PORT}/v1/chat/completions"
    rows = []
    for rep in range(reps):
        for b in BATCHES:
            for mode in MODES:
                fill0 = grammar_fill_s()
                results, wall = asyncio.run(burst(url, spec.model, mode, b))
                fill = grammar_fill_s() - fill0
                ok = [r for r in results if r.status == "ok"]
                tokens = sum(max(r.output_tokens, 0) for r in ok)
                tpots = [r.tpot for r in ok if r.tpot is not None]
                fill_us = round(1e6 * fill / tokens, 2) if mode == "json_schema" and tokens else None
                rows.append({
                    "rep": rep + 1, "batch": b, "mode": mode, "requests": b, "ok": len(ok),
                    "tpot_median_ms": round(1000 * statistics.median(tpots), 3) if tpots else None,
                    "output_tok_s": round(tokens / wall, 1), "mean_output_tokens": round(tokens / max(len(ok), 1), 1),
                    "hit_max_tokens": sum(r.output_tokens >= MAX_TOKENS for r in ok),
                    "mask_fill_us_per_token": fill_us,
                })  # fmt: skip
                print(rows[-1], flush=True)
    return rows


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.structured_overhead")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args(argv)
    spec = E.ENGINES["forge_cpp"]
    startup = E.start(spec)
    try:
        facts = E.loaded_facts(spec)
        asyncio.run(burst(f"http://127.0.0.1:{E.PORT}/v1/chat/completions", spec.model, "json_schema", 4))  # warm-up
        rows = measure(spec, a.reps)
    finally:
        E.stop(spec)
    out = {"recorded_utc": utc(), "engine": spec.name, "engine_facts": facts, "startup_s": startup,
           "batches": list(BATCHES), "max_tokens": MAX_TOKENS, "modes": list(MODES), "rows": rows,
           "caveat": "constrained answers stop when the JSON is complete, so lengths differ; compare TPOT"}  # fmt: skip
    (RESULTS / "structured_overhead.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
