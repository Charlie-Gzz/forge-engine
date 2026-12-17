"""Energy meter calibration: idle power and the dynamic joules per prefill and per decode token.

python -m bench.energy_calibrate [--repeats 3]          (host; starts the forge_cpp container itself)

Method frozen before this ran (docs/METHOD.md, section 9): the forge_cpp engine with `--steps-log`; host power
at 50 ms; after a 20 s settle or warm-up, 60 s windows of
  idle:      no requests                                     -> P_idle (median power)
  prefill:   1,024-token random prompts, max_tokens 1, 16 in flight -> e_p = (E - P_idle T) / prefill tokens
  decode:    64 in flight, 16-token prompts, 1,024 tokens out      -> e_d = (E - P_idle T - e_p N_p) / decode tokens
  decode_8:  the same with 8 in flight (sensitivity only)
Token counts come from the engine's steps log, clipped to the window (a step counts by its overlap).
Writes results/energy_calibration.json; the frozen weights are then copied into config/energy.yaml.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import replace
from pathlib import Path

import httpx

from bench.baselines import engines as E
from bench.power import PowerSampler, server_clock_offset
from forge.obs.energy import PowerTrace

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "energy_calibration.json"
STEPS = REPO / "workdirs" / "energy" / "steps.jsonl"  # mounted at /work in the container
URL = f"http://127.0.0.1:{E.PORT}"
WARM_S, WINDOW_S = 20.0, 60.0


async def keep_busy(stop_at: float, in_flight: int, prompt_len: int, max_tokens: int, seed: int) -> int:
    """Keep `in_flight` completions running until wall time `stop_at`; returns how many finished."""
    rng = random.Random(seed)
    done = 0

    async def one(http: httpx.AsyncClient) -> None:
        nonlocal done
        while time.time() < stop_at:
            prompt = [rng.randrange(1000, 150000) for _ in range(prompt_len)]
            body = {"model": "qwen3-8b-fp8", "prompt": prompt, "max_tokens": max_tokens, "ignore_eos": True}
            r = await http.post(f"{URL}/v1/completions", json=body)
            r.raise_for_status()
            done += 1

    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10)) as http:
        await asyncio.gather(*(one(http) for _ in range(in_flight)))
    return done


def tokens_in(a: float, b: float, offset: float) -> tuple[float, float]:
    """Prefill and decode tokens of the steps inside host-time window [a, b], weighted by overlap."""
    n_p = n_d = 0.0
    for line in STEPS.read_text(encoding="utf-8").splitlines():
        s = json.loads(line)
        t0, t1 = s["t0"] - offset, s["t1"] - offset
        overlap = max(0.0, min(t1, b) - max(t0, a))
        if overlap <= 0:
            continue
        frac = overlap / (t1 - t0) if t1 > t0 else 1.0
        n_p += frac * sum(p for _, p, _ in s["items"])
        n_d += frac * sum(d for _, _, d in s["items"])
    return n_p, n_d


def phase(sampler: PowerSampler, name: str, in_flight: int, prompt_len: int, max_tokens: int, seed: int) -> dict:
    start = time.time()
    a, b = start + WARM_S, start + WARM_S + WINDOW_S
    if in_flight:
        asyncio.run(keep_busy(b, in_flight, prompt_len, max_tokens, seed))
    time.sleep(max(0.0, b - time.time()) + 1.0)
    trace = PowerTrace(sampler.between(a, b))
    watts = [w for t, w in sampler.samples if a <= t <= b]
    return {"phase": name, "window": [a, b], "energy_j": trace.energy(a, b), "median_w": statistics.median(watts),
            "samples": len(watts)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)
    base = E.ENGINES["forge_cpp"]
    i = base.args.index("--host")
    steps_in_container = f"/work/{STEPS.relative_to(REPO).as_posix()}"
    spec = replace(
        base, name="forge_cpp_energy", args=[*base.args[:i], "--steps-log", steps_in_container, *base.args[i:]]
    )
    STEPS.parent.mkdir(parents=True, exist_ok=True)
    STEPS.write_text("")
    rows = []
    with PowerSampler() as sampler:
        E.start(spec)
        try:
            clock = server_clock_offset(URL)
            for r in range(args.repeats):
                for name, conc, plen, mt in (("idle", 0, 0, 0), ("prefill", 16, 1024, 1), ("decode", 64, 16, 1024),
                                             ("decode_8", 8, 16, 1024)):  # fmt: skip
                    row = phase(sampler, name, conc, plen, mt, seed=r * 10 + len(rows))
                    row["repeat"] = r
                    row["prefill_tokens"], row["decode_tokens"] = tokens_in(*row["window"], clock["offset_s"])
                    rows.append(row)
                    print(json.dumps({k: v for k, v in row.items() if k != "window"}), flush=True)
        finally:
            E.save_log(spec, "energy_calibration")
            E.stop(spec)
    per = {}
    for r in range(args.repeats):
        got = {x["phase"]: x for x in rows if x["repeat"] == r}
        idle_w = got["idle"]["median_w"]
        dyn = {k: v["energy_j"] - idle_w * WINDOW_S for k, v in got.items()}
        e_p = dyn["prefill"] / got["prefill"]["prefill_tokens"]
        e_d = (dyn["decode"] - e_p * got["decode"]["prefill_tokens"]) / got["decode"]["decode_tokens"]
        e_d8 = (dyn["decode_8"] - e_p * got["decode_8"]["prefill_tokens"]) / got["decode_8"]["decode_tokens"]
        per[r] = {"idle_w": idle_w, "e_prefill_j": e_p, "e_decode_j": e_d, "e_decode_batch8_j": e_d8}
    med = {k: statistics.median(p[k] for p in per.values()) for k in per[0]}
    result = {"method": "docs/METHOD.md section 9 (fixed 2026-12-11 21:03 UTC)", "power_source": sampler.source,
              "clock": clock, "median": med, "per_repeat": per, "phases": rows}  # fmt: skip
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(med, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
