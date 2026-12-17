"""Record the replay site's runs from the real forge_cpp server.

python -m bench.record_replay [--only quiet,busy,pressure,lanes]   (host; starts the container itself)

Each scenario starts a fresh forge_cpp container with `--steps-log` and `--kv-log`, samples GPU power on
the host (bench.power), sends a slice of a frozen workload with the benchmark's load generator, waits for
it to drain, then saves the glass box's raw record (GET /forge/trace?format=raw). Three warm-up requests
from the end of the workload go first; their ids are below `first_rid` and the builder drops them.
Output: results/replays/<name>/ (run.json, record.json, steps.jsonl, kv.jsonl, power.jsonl);
bench/replay_build.py turns each into site/replays/<name>.js.

The scenarios are frozen here before the first recording (docs/METHOD.md, section 10). Rates are multiples of the
measured capacity C of each workload (results/capacity.json), as in the benchmark.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path

import httpx
import yaml

from bench.baselines import engines as E
from bench.loadgen import runner
from bench.power import PowerSampler, server_clock_offset
from bench.replay_build import next_api_id
from bench.run import load_workload

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "replays"
WORK = REPO / "workdirs" / "replays"  # mounted at /work in the container; the server writes its logs here
URL = f"http://127.0.0.1:{E.PORT}"
ENGINE_FACTS = ("num_blocks", "block_size", "kv_tokens", "kv_backend", "scheduler_backend", "kernels", "cuda_graphs")


@dataclass(frozen=True)
class Scenario:
    workload: str
    capacity: str  # which measured capacity the rate is a multiple of
    multiple: float
    span_s: float  # arrivals are spread over this many seconds
    drain_s: float  # then wait this long at most for the last requests
    title: str
    blurb: str
    num_blocks: int | None = None  # None: the benchmark's KV cache (20,992 tokens)
    batch_concurrency: int = 0  # > 0: a closed-loop batch job runs underneath (mixed lanes)


SCENARIOS = {
    "quiet": Scenario(
        "chat", "chat", 0.1, 15.0, 60.0, "Quiet",
        "Chat traffic at 0.1 C (about 2 requests per second). Several requests run at once, but none waits in "
        "the queue.",
    ),
    "busy": Scenario(
        "shared_prefix", "no_sharing", 0.75, 15.0, 90.0, "Busy, shared prompts",
        "Requests that share long system prompts at 0.75 C. The prefix cache serves the shared blocks, so the "
        "prefix tree lights up and many prompts skip most of their prefill.",
    ),
    "pressure": Scenario(
        "long_prompt", "long_prompt", 0.75, 20.0, 120.0, "Memory pressure",
        "About 4,000-token prompts at 0.75 C with the KV cache cut to 10,240 tokens (640 blocks). Requests "
        "wait for memory, and running ones are paused and later recomputed when the cache runs out.",
        num_blocks=640,
    ),
    "lanes": Scenario(
        "mixed_lanes", "chat", 0.5, 15.0, 20.0, "Mixed lanes",
        "Interactive chat at 0.5 C over a batch job that keeps 16 requests in flight. Interactive requests go "
        "first; batch requests fill the rest of each step and are the first to be paused if interactive "
        "ones need room. The batch job is cut off when the recording ends.",
        batch_concurrency=16,
    ),
}  # fmt: skip


def server_spec(name: str, sc: Scenario) -> E.EngineSpec:
    base = E.ENGINES["forge_cpp"]
    args = list(base.args)
    if sc.num_blocks is not None:
        args[args.index("--num-blocks") + 1] = str(sc.num_blocks)
    i = args.index("--host")
    logs = f"/work/{(WORK / name).relative_to(REPO).as_posix()}"
    args[i:i] = ["--steps-log", f"{logs}/steps.jsonl", "--kv-log", f"{logs}/kv.jsonl"]
    return replace(base, name="forge_cpp_replay", args=args)


def raw_record() -> dict:
    r = httpx.get(f"{URL}/forge/trace", params={"format": "raw"}, timeout=30)
    r.raise_for_status()
    return r.json()


def record(name: str, sc: Scenario, capacity: dict) -> None:
    rate = round(sc.multiple * capacity[sc.capacity]["capacity_rps"], 4)
    reqs = load_workload(sc.workload)
    inter = [r for r in reqs if r["lane"] == "interactive"]
    batch = [r for r in reqs if r["lane"] == "batch"]
    part = runner.level_slice(inter, 0, rate, sc.span_s)
    warm = [{**r, "at": 0.0} for r in inter[-3:]]
    spec = server_spec(name, sc)
    target = runner.Target(URL, spec.model, spec.extra)
    work = WORK / name
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    with PowerSampler() as sampler:
        E.start(spec)
        try:
            facts = E.loaded_facts(spec)
            clock = server_clock_offset(URL)
            asyncio.run(runner.open_loop(target, warm, 0.0, 0.0, 60.0))
            first_rid = next_api_id(raw_record()["requests"])
            t_start = time.time()
            if sc.batch_concurrency:
                results = asyncio.run(runner.mixed(target, part, batch, sc.batch_concurrency, 0.0, sc.span_s,
                                                   sc.drain_s))  # fmt: skip
            else:
                results = asyncio.run(runner.open_loop(target, part, 0.0, sc.span_s, sc.drain_s))
            time.sleep(1.0)  # let cancelled batch requests reach the engine before the record is taken
            rec = raw_record()
            t_end = time.time()
        finally:
            E.save_log(spec, f"replay_{name}")
            E.stop(spec)
    dest = OUT / name
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("steps.jsonl", "kv.jsonl"):
        shutil.copyfile(work / f, dest / f)
    (dest / "record.json").write_text(json.dumps(rec, separators=(",", ":")), encoding="utf-8")
    power = sampler.between(t_start, t_end)
    (dest / "power.jsonl").write_text("".join(json.dumps([round(t, 4), round(w, 2)]) + "\n" for t, w in power))
    statuses: dict[str, int] = {}
    for res in results:
        statuses[res.status] = statuses.get(res.status, 0) + 1
    cal = yaml.safe_load((REPO / "config" / "energy.yaml").read_text(encoding="utf-8")).get("calibration")
    run = {
        "name": name,
        "title": sc.title,
        "blurb": sc.blurb,
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_start)),
        "engine": {k: facts.get(k) for k in ENGINE_FACTS},
        "workload": sc.workload,
        "rate_rps": rate,
        "multiple_of_c": sc.multiple,
        "span_s": sc.span_s,
        "batch_concurrency": sc.batch_concurrency,
        "first_rid": first_rid,
        "client_statuses": statuses,
        "clock": clock,
        "power_source": sampler.source,
        "calibration": cal,  # None until the energy calibration is frozen into config/energy.yaml
    }
    (dest / "run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
    print(f"{name}: {len(part)} requests at {rate} rps, {statuses}, {len(power)} power samples", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(SCENARIOS))
    args = ap.parse_args(argv)
    capacity = json.loads((REPO / "results" / "capacity.json").read_text(encoding="utf-8"))
    for name in args.only.split(","):
        record(name, SCENARIOS[name], capacity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
