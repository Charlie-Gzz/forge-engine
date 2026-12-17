"""Host time of the scheduler and the KV cache manager: Python reference vs the C++ core.

python -m tests.differential.host_overhead [--repeats 5]     (in the dev container, machine otherwise idle)

Scheduler: the seeded L1D event sequences, scaled to engine-like sizes (64 sequences, 2,048-token
budget, 1,312 blocks of 16), replayed with a fake model; time per schedule() + update() pair.
Three backends: all Python, C++ KV under the Python scheduler, all C++ (through the Python adapter,
which is how the engine calls it). KV: each operation kind of the KV op sequences, per call.
Logs are disabled, as in the server. Reports the median over repeats -> results/host_overhead.json.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

from forge import core
from forge.cpp_backend import CppScheduler
from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager
from forge.reference.scheduler import Lane, Request, Scheduler, SchedulerConfig
from tests.differential.events import STEP_MS, Arrive, Cancel, Tick, fake_token, generate, generate_kv_ops

OUT = Path(__file__).resolve().parents[2] / "results" / "host_overhead.json"
CFG = SchedulerConfig(max_batched_tokens=2048, max_seqs=64, aging_ms=5000)
NUM_BLOCKS, BLOCK = 1312, 16


def scale(events, factor: int = 8):
    """Engine-sized prompts: each prompt token repeated `factor` times (same sharing structure)."""
    out = []
    for e in events:
        if isinstance(e, Arrive):
            prompt = tuple(t for t in e.prompt for _ in range(factor))
            out.append(Arrive(e.id, prompt, e.max_tokens * 4, e.lane, e.ignore_eos))
        else:
            out.append(e)
    return out


def make(backend: str):
    _core = core.load()
    if backend == "python":
        log = DecisionLog(enabled=False)
        return Scheduler(KVCacheManager(NUM_BLOCKS, BLOCK, True, log), CFG, log)
    log = _core.DecisionLog(False)
    kv = _core.KVCacheManager(NUM_BLOCKS, BLOCK, True, log)
    return CppScheduler(kv, CFG, log) if backend == "cpp" else Scheduler(kv, CFG, log)


def time_scheduler(backend: str, events) -> tuple[float, int]:
    """Total seconds in schedule()+update(), and the number of steps."""
    s = make(backend)
    produced: dict[int, int] = defaultdict(int)
    now, spent, steps = 0, 0.0, 0

    def step():
        nonlocal now, spent, steps
        t = time.perf_counter()
        plan = s.schedule(now)
        sampled = {}
        for it in plan.items:
            if it.sample:
                sampled[it.request_id] = fake_token(it.request_id, produced[it.request_id])
                produced[it.request_id] += 1
        s.update(plan, sampled)
        spent += time.perf_counter() - t
        steps += 1
        now += STEP_MS

    for e in events:
        if isinstance(e, Arrive):
            try:
                s.add(Request(e.id, list(e.prompt), e.max_tokens, Lane(e.lane), now, frozenset({1}), e.ignore_eos))
            except ValueError:
                pass
        elif isinstance(e, Cancel):
            s.cancel(e.id)
        elif isinstance(e, Tick):
            now += e.ms
        else:
            step()
    while s.has_work():
        step()
    return spent, steps


def time_kv(kind: str, ops) -> dict[str, list[float]]:
    """Seconds per call for each KV op kind (same token contents as replay_kv)."""
    import random

    _core = core.load()
    kv = (KVCacheManager(256, BLOCK, True, DecisionLog(enabled=False)) if kind == "python"
          else _core.KVCacheManager(256, BLOCK, True, _core.DecisionLog(False)))  # fmt: skip
    rng = random.Random(0)
    base = [rng.randrange(2, 6) for _ in range(64 * BLOCK)]
    tokens: dict[int, list[int]] = {}
    per: dict[str, list[float]] = defaultdict(list)

    def timed(name, fn, *args):
        t = time.perf_counter()
        r = fn(*args)
        per[name].append(time.perf_counter() - t)
        return r

    for op in ops:
        if op.kind == "start":
            tokens[op.seq] = base[: rng.randint(1, 40) * 8]
            timed("lookup", kv.lookup, op.seq, tokens[op.seq])
        elif op.kind == "grow":
            seq = tokens[op.seq]
            seq += [rng.randrange(2, 6) for _ in range(op.arg * 8)]
            if not timed("allocate", kv.allocate, op.seq, len(seq)):
                del seq[-op.arg * 8 :]
        elif op.kind == "commit":
            timed("commit", kv.commit, op.seq, tokens[op.seq])
        elif op.kind == "free":
            timed("free", kv.free, op.seq)
            del tokens[op.seq]
        elif op.kind == "fork":
            timed("fork", kv.fork, op.seq, op.arg)
            tokens[op.arg] = list(tokens[op.seq])
    return per


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seeds", type=int, default=10)
    a = p.parse_args(argv)
    events = [scale(generate(seed, n_events=1500)) for seed in range(a.seeds)]
    sched: dict[str, list[float]] = {}
    steps = {}
    for backend in ("python", "cpp-kv", "cpp"):
        runs = []
        for _ in range(a.repeats):
            total, n = 0.0, 0
            for ev in events:
                t, k = time_scheduler(backend, ev)
                total, n = total + t, n + k
            runs.append(1e6 * total / n)
            steps[backend] = n
        sched[backend] = runs
        print(f"scheduler {backend}: {statistics.median(runs):.1f} us per step ({steps[backend]} steps)", flush=True)
    assert len(set(steps.values())) == 1, f"backends took different step counts: {steps}"
    ops = [generate_kv_ops(seed, n_ops=2000) for seed in range(a.seeds)]
    kv: dict[str, dict[str, float]] = {}
    for kind in ("python", "cpp"):
        merged: dict[str, list[float]] = defaultdict(list)
        for _ in range(a.repeats):
            for o in ops:
                for name, xs in time_kv(kind, o).items():
                    merged[name] += xs
        kv[kind] = {name: round(1e6 * statistics.median(xs), 3) for name, xs in sorted(merged.items())}
        print(f"kv {kind} (median us per call): {kv[kind]}", flush=True)
    med = {b: round(statistics.median(r), 2) for b, r in sched.items()}
    result = {
        "what": "host time per scheduler step (schedule + update) and per KV call, microseconds, median over repeats",
        "scheduler_config": {"max_batched_tokens": 2048, "max_seqs": 64, "num_blocks": NUM_BLOCKS, "block_size": BLOCK},
        "steps_per_repeat": steps["python"],
        "repeats": a.repeats,
        "scheduler_us_per_step": med,
        "scheduler_us_per_step_all": {b: [round(x, 2) for x in r] for b, r in sched.items()},
        "speedup_vs_python": {b: round(med["python"] / med[b], 2) for b in med},
        "kv_us_per_call": kv,
        "python": platform.python_version(),
        "note": "C++ scheduler times include the Python adapter (syncing Request objects), as the engine uses it.",
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["scheduler_us_per_step"]), json.dumps(result["speedup_vs_python"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
