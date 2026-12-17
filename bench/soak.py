"""L5 soak: hours of steady chat traffic on one engine, checked for drift (thresholds frozen with the benchmark method).

python -m bench.soak [--engine forge_py] [--suite m4] [--hours 2]

Rate: 0.5 x the engine's own chat capacity, i.e. the highest chat level whose median p95 TTFT and median
p95 ITL over the suite's runs meet the fleet SLO (0.1 C if none does). Traffic is the chat workload
in 60-second slices at that exact rate (runner.level_slice), wrapping to the start of the workload when
it runs out, so prompts repeat after about 6,000 requests.

Checks (docs/METHOD.md, section 11), first window = minutes 5 to 20, last window = the final 15:
p95 TTFT ratio last/first <= 1.25, output tok/s ratio >= 0.90, GPU memory growth <= 256 MiB, engine
container memory growth <= 256 MiB, zero errors, all KV blocks free at the end.
Writes results/soak/<suite>__<engine>/{run.json, summary.json, requests.jsonl.gz, memory.jsonl}.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import statistics
import subprocess
import threading
import time

import httpx

from bench import run as R
from bench.baselines import engines as E
from bench.loadgen import runner
from bench.loadgen.gpu import GpuSampler
from bench.loadgen.metrics import INF, percentile

LIMITS = {"p95_ttft_ratio_max": 1.25, "tok_s_ratio_min": 0.90, "gpu_growth_mib_max": 256, "mem_growth_mib_max": 256}
WARMUP_S, WINDOW_S, SLICE_S, DRAIN_S = 300, 900, 60, 300


def soak_rate(engine: str, suite: str, cap: dict) -> tuple[float, float]:
    """(multiple of C the engine meets the fleet SLO at, soak rate in req/s)."""
    by_level: dict[float, list[dict]] = {}
    for p in sorted((R.RESULTS / "runs" / suite).glob(f"{engine}__chat__L*__r*/summary.json")):
        s = json.loads(p.read_text())
        run = json.loads((p.parent / "run.json").read_text())
        if s.get("status") == "ok":
            by_level.setdefault(run["multiple_of_c"], []).append(s["interactive"])
    met = 0.0
    for mult, points in sorted(by_level.items()):

        def med(key, pts=points):
            vals = [INF if (v := q[key]["p95"]) in (None, "inf") else v for q in pts]
            return statistics.median(vals)

        if (
            med("ttft_ms") <= 1000 * R.SLO["fleet"]["p95_ttft_s"]
            and med("itl_ms") <= 1000 * R.SLO["fleet"]["p95_itl_s"]
        ):
            met = mult
    met = met or 0.1
    return met, 0.5 * met * cap["chat"]["capacity_rps"]  # results/capacity.json: {"chat": {"capacity_rps": ...}}


def schedule(requests: list[dict], rate: float, total_s: float) -> list[dict]:
    """Back-to-back 60 s slices at exactly `rate`, wrapping around the workload. Ids stay unique."""
    out, start = [], 0
    for k in range(round(total_s / SLICE_S)):
        n = max(1, round(rate * SLICE_S))
        if start + n + 1 >= len(requests):
            start = 0
        seg = runner.level_slice(requests, start, rate, SLICE_S)
        start += len(seg)
        out += [{**r, "id": k * 100_000 + r["id"], "at": r["at"] + k * SLICE_S} for r in seg]
    return out


def parse_mem_usage(text: str) -> float | None:
    """MiB used from `docker stats` MemUsage, e.g. "1.25GiB / 31.2GiB"."""
    used = text.split("/")[0].strip()
    for unit, mib in (("GiB", 1024), ("MiB", 1), ("KiB", 1 / 1024), ("kB", 1000 / 2**20), ("B", 1 / 2**20)):
        if used.endswith(unit):
            return float(used[: -len(unit)]) * mib
    return None


class MemorySampler:
    """`docker stats` for the engine container every 30 s (MiB), in a thread. With stats_url, also PyTorch's
    allocated and reserved GPU memory from the engine, when it reports them (the diagnostic soak,
    docs/METHOD.md, section 11)."""

    def __init__(self, container: str, t0: float, interval_s: float = 30, stats_url: str | None = None):
        self.container, self.t0, self.interval, self.stats_url = container, t0, interval_s, stats_url
        self.samples: list[tuple[float, float]] = []
        self.allocator: list[tuple[float, float, float]] = []  # (t, allocated MiB, reserved MiB)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _read(self) -> float | None:
        out = subprocess.run(["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", self.container],
                             capture_output=True, text=True, timeout=60).stdout.strip()  # fmt: skip
        return parse_mem_usage(out) if out else None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                v = self._read()
            except (subprocess.SubprocessError, ValueError):
                v = None
            if v is not None:
                self.samples.append((time.perf_counter() - self.t0, v))
            if self.stats_url:
                self._read_allocator()
            self._stop.wait(self.interval)

    def _read_allocator(self) -> None:
        try:
            eng = httpx.get(self.stats_url, timeout=10).json().get("engine", {})
        except (httpx.HTTPError, ValueError):
            return
        if "torch_allocated_mib" in eng:
            t = time.perf_counter() - self.t0
            self.allocator.append((t, eng["torch_allocated_mib"], eng["torch_reserved_mib"]))

    def __enter__(self) -> MemorySampler:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=90)

    def mean(self, a: float, b: float) -> float | None:
        vals = [v for t, v in self.samples if a <= t <= b]
        return sum(vals) / len(vals) if vals else None


def window_stats(results: list, a: float, b: float, t_run: float, gpu: GpuSampler) -> dict:
    """Requests scheduled in [a, b): p95 TTFT; tokens streamed inside [a, b] by any request."""
    sched = [r for r in results if a <= r.scheduled < b]
    ttfts = [INF if r.status != "ok" or r.ttft is None else r.ttft for r in sched]
    p95 = percentile(ttfts, 95)
    tokens = 0.0
    for r in results:
        if r.status == "ok" and r.chunk_times and r.output_tokens > 0:
            inside = sum(a <= t <= b for t in r.chunk_times)
            tokens += r.output_tokens * inside / len(r.chunk_times)
    return {
        "from_s": a,
        "to_s": b,
        "requests": len(sched),
        "p95_ttft_ms": None if p95 is None else ("inf" if p95 == INF else round(1000 * p95, 2)),
        "tok_s": round(tokens / (b - a), 1),
        "gpu_peak_mib": gpu.peak_mib(t_run + a, t_run + b),
    }


def soak(engine: str, suite: str, hours: float, out_name: str | None = None) -> int:
    spec = E.ENGINES[engine]
    cap = R.capacity()
    mult, rate = soak_rate(engine, suite, cap)
    total_s = hours * 3600
    reqs = schedule(R.load_workload("chat"), rate, total_s)
    out = R.RESULTS / "soak" / (out_name or f"{suite}__{engine}")
    out.mkdir(parents=True, exist_ok=True)
    run = {"engine": engine, "suite": suite, "hours": hours, "capacity_multiple_met": mult, "rate_rps": round(rate, 4),
           "requests_sent": len(reqs), "limits": LIMITS, "started_utc": R.utc(), "commit": R.git_commit(),
           "workload_sha256": R.workload_sha("chat"), "status": "running"}  # fmt: skip
    (out / "run.json").write_text(json.dumps(run, indent=1))
    R.log(f"soak {engine}: {hours} h at {rate:.3f} req/s (0.5 x {mult} C), {len(reqs)} requests")
    E.stop(spec)
    try:
        E.start(spec)
    except Exception as e:  # a soak whose engine does not start is a failed soak, on record
        run.update(status=f"failed: {type(e).__name__}: {e}"[:300], finished_utc=R.utc())
        (out / "run.json").write_text(json.dumps(run, indent=1))
        raise
    try:
        run["engine_facts"] = E.loaded_facts(spec)
        tgt = R.target(spec)
        with GpuSampler(interval_s=1.0) as gpu:
            t0 = time.perf_counter()
            url = f"http://127.0.0.1:{E.PORT}/forge/stats" if engine.startswith("forge") else None
            with MemorySampler(E.container_name(spec), t0, stats_url=url) as mem:
                results = asyncio.run(runner.open_loop(tgt, reqs, WARMUP_S, total_s - WARMUP_S, DRAIN_S, t0))
                R.wait_idle(spec)
                stats = httpx.get(f"http://127.0.0.1:{E.PORT}/forge/stats", timeout=10).json() if engine.startswith(
                    "forge") else {}  # fmt: skip
        alive = E.running(spec)
        E.save_log(spec, f"soak_{suite}")
    finally:
        E.stop(spec)

    first = window_stats(results, WARMUP_S, WARMUP_S + WINDOW_S, t0, gpu)
    last = window_stats(results, total_s - WINDOW_S, total_s, t0, gpu)
    m_first, m_last = mem.mean(WARMUP_S, WARMUP_S + WINDOW_S), mem.mean(total_s - WINDOW_S, total_s)
    kv = stats.get("engine", {})
    errors = sum(r.status != "ok" for r in results)

    def ratio(x, y):
        return None if x in (None, "inf") or y in (None, "inf") or not x else round(y / x, 4)

    checks = {
        "p95_ttft_ratio": ratio(first["p95_ttft_ms"], last["p95_ttft_ms"]),
        "tok_s_ratio": ratio(first["tok_s"], last["tok_s"]),
        "gpu_growth_mib": None if None in (first["gpu_peak_mib"], last["gpu_peak_mib"])
        else last["gpu_peak_mib"] - first["gpu_peak_mib"],
        "mem_growth_mib": None if None in (m_first, m_last) else round(m_last - m_first, 1),
        "errors": errors,
        "kv_all_free": (kv.get("kv_blocks_free") == kv.get("kv_blocks_total") and kv.get("kv_live_sequences") == 0)
        if kv else None,
        "engine_alive": alive,
    }  # fmt: skip
    passed = {
        "p95_ttft_ratio": checks["p95_ttft_ratio"] is not None
        and checks["p95_ttft_ratio"] <= LIMITS["p95_ttft_ratio_max"],
        "tok_s_ratio": checks["tok_s_ratio"] is not None and checks["tok_s_ratio"] >= LIMITS["tok_s_ratio_min"],
        "gpu_growth_mib": checks["gpu_growth_mib"] is not None
        and checks["gpu_growth_mib"] <= LIMITS["gpu_growth_mib_max"],
        "mem_growth_mib": checks["mem_growth_mib"] is not None
        and checks["mem_growth_mib"] <= LIMITS["mem_growth_mib_max"],
        "errors": errors == 0,
        "kv_all_free": checks["kv_all_free"] is True,
        "engine_alive": alive,
    }  # fmt: skip
    summary = {"first_window": first, "last_window": last, "container_mem_mib": {"first": m_first, "last": m_last},
               "checks": checks, "passed": passed, "pass": all(passed.values()),
               "errors_sample": sorted({r.error for r in results if r.error})[:5]}  # fmt: skip
    with gzip.open(out / "requests.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in results:  # chunk times dropped: 2 hours of them is too much for the repo
            f.write(json.dumps({k: v for k, v in r.to_json().items() if k != "chunk_times"}) + "\n")
    with (out / "memory.jsonl").open("w", encoding="utf-8") as f:
        for t, v in mem.samples:
            f.write(json.dumps({"t_s": round(t, 1), "container_mib": round(v, 1)}) + "\n")
        for t, mib, _ in gpu.samples[::30]:
            f.write(json.dumps({"t_s": round(t - t0, 1), "gpu_mib": mib}) + "\n")
        for t, alloc, reserved in mem.allocator:
            row = {"t_s": round(t, 1), "torch_allocated_mib": alloc, "torch_reserved_mib": reserved}
            f.write(json.dumps(row) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    run.update(status="pass" if summary["pass"] else "fail", finished_utc=R.utc())
    (out / "run.json").write_text(json.dumps(run, indent=1))
    R.log(f"soak {engine}: {'PASS' if summary['pass'] else 'FAIL'} {json.dumps(checks)}")
    return 0 if summary["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", default="forge_py", choices=sorted(E.ENGINES))
    p.add_argument("--suite", default="m4")
    p.add_argument("--hours", type=float, default=2.0)
    p.add_argument("--out-name", help="results/soak/<name> (default <suite>__<engine>); diagnostic runs use their own")
    a = p.parse_args(argv)
    return soak(a.engine, a.suite, a.hours, a.out_name)


if __name__ == "__main__":
    raise SystemExit(main())
