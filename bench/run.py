"""Benchmark driver (runs on the Windows host; starts engine containers with the docker CLI).

    uv run --python 3.12 --no-project --with httpx==0.29.0 --with nvidia-ml-py==13.620.70 \
        --with pyyaml==6.0.4 python -m bench.run <command> ...

Commands:
    smoke    <engine>                         a few requests: checks lengths, prompt tokens, lanes
    probe    [--workloads chat,...]            capacity C per workload on vLLM (defaults)
    suite    --engines a,b --workloads x,y     every point, 3 runs, resumable
    natural  --engines a,b                    one extra run per engine with natural stopping

Layout of one point: results/runs/<suite>/<engine>__<workload>__L<k>__r<n>/ with run.json,
requests.jsonl.gz and summary.json. A point whose folder already has run.json is skipped, also when it
failed: a failed run counts as a failed run.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml

from bench.baselines import engines as E
from bench.loadgen import metrics, runner
from bench.loadgen.gpu import GpuSampler

REPO = Path(__file__).resolve().parents[1]
WORKLOADS = REPO / "bench" / "workloads"
RESULTS = REPO / "results"
CFG = yaml.safe_load((REPO / "config" / "bench.yaml").read_text())
SLO = yaml.safe_load((REPO / "config" / "slo.yaml").read_text())
REQ_SLO = SLO["request"]


def utc() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{utc()}] {msg}", flush=True)


def load_workload(name: str) -> list[dict]:
    with gzip.open(WORKLOADS / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["requests"]


def workload_sha(name: str) -> str:
    return json.loads((WORKLOADS / "manifest.json").read_text())[name]["sha256_file"]


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "forge", "bench", "config"],
                           capture_output=True, text=True, cwd=REPO).stdout.strip()  # fmt: skip
    return out.stdout.strip() + ("+dirty" if dirty else "")


def target(spec: E.EngineSpec, natural: bool = False) -> runner.Target:
    extra = dict(spec.extra)
    if natural:
        extra["ignore_eos"] = False
    return runner.Target(f"http://127.0.0.1:{E.PORT}", spec.model, extra)


# ---- engine idle check between levels -------------------------------------------------------------
def busy(spec: E.EngineSpec) -> int | None:
    """Requests still running or queued in the engine (None if the engine doesn't say)."""
    base = f"http://127.0.0.1:{E.PORT}"
    try:
        if spec.name.startswith("forge"):
            s = httpx.get(base + "/forge/stats", timeout=5).json()["engine"]
            return s["running"] + s["waiting"]
        if spec.name.startswith("vllm"):
            text = httpx.get(base + "/metrics", timeout=5).text
            n = 0.0
            for line in text.splitlines():
                if line.startswith(("vllm:num_requests_running", "vllm:num_requests_waiting")):
                    n += float(line.rsplit(" ", 1)[1])
            return int(n)
        slots = httpx.get(base + "/slots", timeout=5).json()
        return sum(bool(s.get("is_processing")) for s in slots)
    except (httpx.HTTPError, ValueError, KeyError):
        return None


COUNTERS = ("steps", "preemptions", "spec_steps", "proposed", "accepted", "grammar_rejects")


def engine_counters(spec: E.EngineSpec) -> dict | None:
    """Forge's cumulative engine counters (/forge/stats), or None for other engines or on failure."""
    if not spec.name.startswith("forge"):
        return None
    try:
        s = httpx.get(f"http://127.0.0.1:{E.PORT}/forge/stats", timeout=5).json()["engine"]
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    return {k: s[k] for k in COUNTERS if isinstance(s.get(k), int | float)}


def counter_delta(before: dict | None, after: dict | None) -> dict | None:
    """Counters over the whole point (warm-up, measured window and drain), with speculation's acceptance rate."""
    if not before or not after:
        return None
    d = {k: after[k] - before[k] for k in after if k in before}
    if d.get("proposed"):
        d["acceptance_rate"] = round(d["accepted"] / d["proposed"], 4)
    return d


def wait_idle(spec: E.EngineSpec, timeout_s: float = 120) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        n = busy(spec)
        if n == 0 or n is None:
            break
        time.sleep(1)
    time.sleep(2)
    return round(time.monotonic() - t0, 1)


# ---- one point ----------------------------------------------------------------------------------
def summarize_point(mode: str, results: list, t_run: float, gpu: GpuSampler, win: dict) -> dict:
    """Per-lane metrics plus GPU memory and energy over the measured window."""
    out: dict = {}
    if mode == "closed":
        out["batch"] = metrics.summarize(results, "batch", None, REQ_SLO)
        ok = [r for r in results if r.status == "ok"]
        start = t_run + min((r.sent for r in results if r.sent >= 0), default=0)
        end = t_run + max((r.done for r in ok), default=0)
    else:
        out["interactive"] = metrics.summarize(results, "interactive", win["measure_s"], REQ_SLO)
        if mode == "mixed":
            out["batch"] = metrics.summarize(results, "batch", None, REQ_SLO)
        start, end = t_run + win["warmup_s"], t_run + win["warmup_s"] + win["measure_s"]
    # Tokens generated inside [start, end] by any request: each finished request's output tokens (from usage)
    # are spread over its content chunks. Chunks undercount tokens when a token has no visible text (the
    # special tokens generated past end-of-sequence with ignore_eos), so chunks alone are not used.
    lanes: dict[str, float] = {}
    for r in results:
        if r.status != "ok" or not r.chunk_times or r.output_tokens <= 0:
            continue
        inside = sum(start - t_run <= t <= end - t_run for t in r.chunk_times)
        lanes[r.lane] = lanes.get(r.lane, 0.0) + r.output_tokens * inside / len(r.chunk_times)
    lanes = {k: round(v) for k, v in lanes.items()}
    energy = gpu.energy_j(start, end)
    total = sum(lanes.values())
    out["window"] = {
        "seconds": round(end - start, 2),
        "tokens_streamed": lanes,
        "tokens_per_s": {k: round(v / (end - start), 1) for k, v in lanes.items()} if end > start else None,
        "gpu_peak_mib": gpu.peak_mib(start, end),
        "gpu_mean_power_w": None if (p := gpu.mean_power_w(start, end)) is None else round(p, 1),
        "gpu_energy_j": None if energy is None else round(energy, 1),
        "j_per_token": round(energy / total, 4) if energy and total else None,
    }
    out["gpu_peak_mib_run"] = gpu.peak_mib()
    pts = sorted(r.prompt_tokens for r in results if r.prompt_tokens >= 0)
    out["prompt_tokens_sum"] = sum(pts)
    return out


async def run_traffic(mode: str, tgt: runner.Target, reqs: list, batch: list, wl: dict, win: dict, t0: float):
    if mode == "open":
        return await runner.open_loop(tgt, reqs, win["warmup_s"], win["measure_s"], win["drain_s"], t0)
    if mode == "closed":
        return await runner.closed_loop(tgt, reqs, wl["concurrency"], wl["timeout_s"], t0)
    return await runner.mixed(tgt, reqs, batch, wl["batch_concurrency"], win["warmup_s"], win["measure_s"],
                              win["drain_s"], t0)  # fmt: skip


def run_point(out: Path, spec: E.EngineSpec, tgt: runner.Target, wl_name: str, wl: dict, mode: str,
              reqs: list, batch: list, meta: dict, win: dict) -> dict:  # fmt: skip
    """Send one point's traffic, save everything, return the summary (status inside)."""
    out.mkdir(parents=True, exist_ok=True)
    run = {**meta, "engine": spec.name, "workload": wl_name, "workload_sha256": workload_sha(wl_name), "mode": mode,
           "window": win, "slo": REQ_SLO, "requests_sent": len(reqs) + len(batch), "started_utc": utc(),
           "commit": git_commit(), "status": "running"}  # fmt: skip
    (out / "run.json").write_text(json.dumps(run, indent=1))
    before = engine_counters(spec)
    with GpuSampler() as gpu:
        t0 = time.perf_counter()
        try:
            results = asyncio.run(run_traffic(mode, tgt, reqs, batch, wl, win, t0))
            status = "ok"
        except Exception as e:  # the tool failing during a point is a failed point
            results, status = [], f"failed: {type(e).__name__}: {e}"[:300]
    alive = E.running(spec)
    if not alive:
        status = "failed: engine container exited"
    with gzip.open(out / "requests.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_json()) + "\n")
    summary = summarize_point(mode, results, t0, gpu, win) if results else {}
    summary["status"] = status
    summary["errors_sample"] = sorted({r.error for r in results if r.error})[:5]
    if (delta := counter_delta(before, engine_counters(spec) if alive else None)) is not None:
        summary["engine_counters"] = delta
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    run.update(status=status, finished_utc=utc())
    (out / "run.json").write_text(json.dumps(run, indent=1))
    return summary


# ---- capacity ------------------------------------------------------------------------------------
def capacity() -> dict:
    path = RESULTS / "capacity.json"
    if not path.exists():
        sys.exit("results/capacity.json is missing: run `python -m bench.run probe` first")
    return json.loads(path.read_text())


def fleet_ok(s: dict) -> bool:
    t, i = s["ttft_ms"]["p95"], s["itl_ms"]["p95"]
    return (t not in (None, "inf") and t <= 1000 * SLO["fleet"]["p95_ttft_s"]
            and i not in (None, "inf") and i <= 1000 * SLO["fleet"]["p95_itl_s"])  # fmt: skip


class ProbeStep:
    """One probe measurement at a given rate, each with fresh prompts (restart when they run out)."""

    def __init__(self, spec: E.EngineSpec, name: str, suite: str, win: dict):
        self.spec, self.name, self.suite, self.win = spec, name, suite, win
        self.reqs = [r for r in load_workload(name) if r["lane"] == "interactive"]
        self.offset, self.steps = 0, []

    def __call__(self, rate: float) -> bool:
        span = (self.win["warmup_s"], self.win["measure_s"])
        try:
            part = runner.level_requests(self.reqs, self.offset, rate, *span)
        except ValueError:  # out of prompts: restart (empty prefix cache) and start over
            E.start(self.spec)
            self.offset = 0
            part = runner.level_requests(self.reqs, self.offset, rate, *span)
        self.offset += len(part)
        out = RESULTS / "runs" / self.suite / f"probe__{self.name}__{rate:.3f}"
        s = run_point(out, self.spec, target(self.spec), self.name, {}, "open", part, [], {"rate_rps": rate},
                      self.win)  # fmt: skip
        si = s.get("interactive", {})
        ok = s.get("status") == "ok" and fleet_ok(si)
        ttft, itl = si.get("ttft_ms", {}).get("p95"), si.get("itl_ms", {}).get("p95")
        log(f"probe {self.name} {rate:.3f} rps: p95 TTFT {ttft} ms, p95 ITL {itl} ms -> {'ok' if ok else 'over'}")
        self.steps.append({"rate": rate, "ok": ok, "ttft_p95_ms": ttft, "itl_p95_ms": itl})
        wait_idle(self.spec)
        return ok


def probe(workloads: list[str], suite: str) -> None:
    """Find C per workload on vLLM (defaults): geometric ramp until the fleet SLO breaks, then bisect."""
    pc = CFG["capacity_probe"]
    spec = E.ENGINES[pc["engine"]]
    win = {k: pc[k] for k in ("warmup_s", "measure_s", "drain_s")}
    path = RESULTS / "capacity.json"
    cap = json.loads(path.read_text()) if path.exists() else {}
    for name in workloads:
        if name in cap:
            continue
        startup = E.start(spec)
        facts = E.loaded_facts(spec)
        measure = ProbeStep(spec, name, suite, win)
        lo, hi, rate = 0.0, None, pc["start_rps"]
        while hi is None:
            if measure(rate):
                lo, rate = rate, rate * pc["factor"]
            else:
                hi = rate
        for _ in range(pc["bisect_steps"]):
            mid = (lo + hi) / 2
            if measure(mid):
                lo = mid
            else:
                hi = mid
        E.stop(spec)
        cap[name] = {"capacity_rps": round(lo, 3), "first_over_rps": round(hi, 3),
                     "steps": measure.steps, "engine": spec.name, "engine_facts": facts, "startup_s": startup,
                     "window": win, "probed_utc": utc()}  # fmt: skip
        RESULTS.mkdir(exist_ok=True)
        path.write_text(json.dumps(cap, indent=1))
        log(f"capacity {name}: {lo:.3f} rps")


# ---- the suite -----------------------------------------------------------------------------------
def levels_for(name: str, wl: dict, cap: dict, extra_levels: dict) -> list[tuple[int, float, float]]:
    """(index, multiple of C, rate in requests/s) for each load level."""
    if wl["mode"] == "closed":
        return [(0, 0.0, 0.0)]
    mults = list(wl["levels"]) + extra_levels.get(name, [])
    c = cap[wl["capacity"]]["capacity_rps"]
    return [(k, m, round(m * c, 4)) for k, m in enumerate(mults)]


def run_engine_workload(suite: str, spec: E.EngineSpec, name: str, run_idx: int, cap: dict, extra: dict,
                        natural: bool = False, only_level: float | None = None) -> None:  # fmt: skip
    wl = CFG["workloads"][name]
    mode = wl["mode"]
    win = dict(CFG["window"])
    reqs = load_workload(name)
    levels = levels_for(name, wl, cap, extra)
    tag = "natural" if natural else f"r{run_idx}"
    todo = [(k, m, rate) for k, m, rate in levels if only_level is None or m == only_level]
    dirs = {k: RESULTS / "runs" / suite / f"{spec.name}__{name}__L{k}__{tag}" for k, _, _ in todo}
    if all((dirs[k] / "run.json").exists() for k in dirs):
        return
    idle_mib = GpuSampler().read()
    startup = E.start(spec)
    try:
        facts = E.loaded_facts(spec)
        log(f"{spec.name} up in {startup} s for {name} {tag}")
        inter = [r for r in reqs if r["lane"] == "interactive"]
        batch_reqs = [r for r in reqs if r["lane"] == "batch"]
        offset = 0
        for k, m, rate in levels:
            wrapped = False
            if mode == "closed":
                part, batch = batch_reqs, []
            else:
                try:
                    part = runner.level_requests(inter, offset, rate, win["warmup_s"], win["measure_s"])
                except ValueError:  # an extension level the frozen workload has no new prompts for:
                    offset, wrapped = 0, True  # reuse its prompts from the start in a fresh engine
                    try:
                        part = runner.level_requests(inter, offset, rate, win["warmup_s"], win["measure_s"])
                    except ValueError as e:  # more prompts than the whole workload: record, don't crash
                        if k in dirs and not (dirs[k] / "run.json").exists():
                            dirs[k].mkdir(parents=True, exist_ok=True)
                            (dirs[k] / "run.json").write_text(json.dumps(
                                {"engine": spec.name, "workload": name, "level": k, "multiple_of_c": m,
                                 "rate_rps": rate, "run": tag, "status": f"not_run: {e}"}, indent=1))  # fmt: skip
                            log(f"{spec.name} {name} L{k}: not run ({e})")
                        continue
                offset += len(part)  # every level gets its own prompts, the same ones in every run
                batch = batch_reqs if mode == "mixed" else []
            if k not in dirs or (dirs[k] / "run.json").exists():
                continue
            if wrapped or not E.running(spec):
                E.start(spec)  # a restart also empties every cache
            meta = {"level": k, "multiple_of_c": m, "rate_rps": rate, "run": tag, "engine_facts": facts,
                    "startup_s": startup, "gpu_used_mib_before_engine": idle_mib[0] if idle_mib else None,
                    "natural_stop": natural, "prompts_reused_after_restart": wrapped}  # fmt: skip
            s = run_point(dirs[k], spec, target(spec, natural), name, wl, mode, part, batch, meta, win)
            main = s.get("interactive") or s.get("batch") or {}
            log(f"{spec.name} {name} L{k} ({m}C = {rate} rps) {tag}: {s['status']}; p95 TTFT "
                f"{main.get('ttft_ms', {}).get('p95')} ms, {main.get('output_tok_s')} tok/s, "
                f"goodput {main.get('goodput_rps')}")  # fmt: skip
            if E.running(spec):
                wait_idle(spec)
    finally:
        E.stop(spec)  # never leave an engine holding the port for the next chunk


def extend_levels(suite_name: str, wl: str, cap: dict) -> bool:
    """Frozen extension rule: if vLLM (defaults) still meets the fleet SLO at a workload's top level in
    run 1, add a level at +0.25 C (at most 2). Saved in capacity.json so every engine and run uses it."""
    spec = CFG["workloads"][wl]
    if spec["mode"] == "closed":
        return False
    extra = cap.setdefault("_extra_levels", {}).setdefault(wl, [])
    if len(extra) >= CFG["extension"]["max_extra"]:
        return False
    levels = list(spec["levels"]) + extra
    top = RESULTS / "runs" / suite_name / f"vllm_default__{wl}__L{len(levels) - 1}__r1" / "summary.json"
    if not top.exists():
        return False
    s = json.loads(top.read_text())
    if s.get("status") != "ok" or not fleet_ok(s["interactive"]):
        return False
    extra.append(round(levels[-1] + CFG["extension"]["step"], 2))
    (RESULTS / "capacity.json").write_text(json.dumps(cap, indent=1))
    log(f"extension rule: vLLM met the SLO at the top {wl} level; added {extra[-1]} C")
    return True


def suite(engines: list[str], workloads: list[str], runs: list[int], name: str) -> None:
    cap = capacity()
    for r in runs:
        for wl in workloads:
            for eng in engines:
                run_engine_workload(name, E.ENGINES[eng], wl, r, cap, cap.get("_extra_levels", {}))
                while eng == "vllm_default" and r == 1 and extend_levels(name, wl, cap):
                    run_engine_workload(name, E.ENGINES[eng], wl, r, cap, cap["_extra_levels"])


def smoke(engine: str) -> None:
    """A handful of requests per workload: exact lengths, prompt tokens, lanes, and the stream works."""
    spec = E.ENGINES[engine]
    startup = E.start(spec)
    facts = E.loaded_facts(spec)
    log(f"{engine} up in {startup} s: {json.dumps(facts)[:600]}")
    report = {"engine": engine, "startup_s": startup, "facts": facts, "workloads": {}}
    for name in CFG["workloads"]:
        reqs = [r for r in load_workload(name) if r["lane"] == "interactive"][:3]
        reqs += [r for r in load_workload(name) if r["lane"] == "batch"][:1]
        reqs = [{**r, "at": 0.0} for r in reqs]
        res = asyncio.run(runner.open_loop(target(spec), reqs, 1, 1, 600))
        report["workloads"][name] = [
            {"id": r.id, "lane": r.lane, "status": r.status, "error": r.error, "prompt_tokens": r.prompt_tokens,
             "expected_prompt": q["prompt_tokens"], "output_tokens": r.output_tokens,
             "expected_output": r.expected_output, "chunks": len(r.chunk_times),
             "ttft_ms": None if r.ttft is None else round(1000 * r.ttft, 1)}
            for r, q in zip(res, reqs, strict=True)
        ]  # fmt: skip
        for row in report["workloads"][name]:
            log(f"{name}: {row}")
    E.stop(spec)
    out = RESULTS / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{engine}.json").write_text(json.dumps(report, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.run")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("engine", choices=E.ENGINES)
    s = sub.add_parser("probe")
    s.add_argument("--workloads", default="chat,no_sharing,long_prompt")
    s.add_argument("--suite", default="probe")
    s = sub.add_parser("suite")
    s.add_argument("--engines", default=",".join(CFG["engines"]))
    s.add_argument("--workloads", default=",".join(CFG["workloads"]))
    s.add_argument("--runs", default="1,2,3")
    s.add_argument("--name", default="m4")
    s = sub.add_parser("natural")
    s.add_argument("--engines", default=",".join(CFG["engines"]))
    s.add_argument("--name", default="m4")
    a = p.parse_args(argv)
    if a.cmd == "smoke":
        smoke(a.engine)
    elif a.cmd == "probe":
        probe(a.workloads.split(","), a.suite)
    elif a.cmd == "suite":
        suite(a.engines.split(","), a.workloads.split(","), [int(x) for x in a.runs.split(",")], a.name)
    else:
        cap = capacity()
        nat = CFG["natural_stop"]
        for eng in a.engines.split(","):
            run_engine_workload(a.name, E.ENGINES[eng], nat["workload"], 0, cap, {}, True, nat["level"])


if __name__ == "__main__":
    main()
