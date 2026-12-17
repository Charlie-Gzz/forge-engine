"""Recompute the headline benchmark numbers from the raw request files, sharing no code with the project.

    python checks/recompute_headlines.py [--suite m4] [--engines forge_cpp,vllm_default]

Standard library only, and nothing imported from bench/ or forge/: it reads results/runs/<suite>/*/requests.jsonl.gz
and run.json, applies the metric definitions written in docs/METHOD.md (section 3) from scratch, takes the
median over runs, and compares with results/<suite>_points.json, the file the charts, README and site use.
Exit code 1 if any number differs by more than the tolerance (chunk times are stored rounded to 10 us, so ITL
and TPOT can move in the last digits).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL_TOL = 2e-3
ABS_TOL = 0.05  # published tok/s are rounded to 0.1, so up to 0.05 apart by rounding alone


def pct(values: list[float], q: float) -> float:
    """q-th percentile, linear between closest ranks; infinite if it touches an unfinished request."""
    xs = sorted(values)
    k = (len(xs) - 1) * q / 100.0
    below, above = xs[math.floor(k)], xs[math.ceil(k)]
    if math.isinf(above):
        return math.inf
    return below + (above - below) * (k - math.floor(k))


def point_metrics(requests: list[dict], run: dict, lane: str) -> dict:
    measured = [r for r in requests if r["phase"] == "measure" and r["lane"] == lane]
    done = [r for r in measured if r["status"] == "ok"]
    ttft = [r["first"] - r["sent"] if r["status"] == "ok" and r["first"] >= 0 else math.inf for r in measured]
    tpot = {id(r): (r["chunk_times"][-1] - r["first"]) / (r["output_tokens"] - 1) for r in done
            if r["output_tokens"] >= 2}  # fmt: skip
    start = min(r["sent"] for r in measured if r["sent"] >= 0)
    span = max(r["done"] for r in done) - start if done else None  # None: no request finished in this run
    # open-loop arrivals (the interactive lane, also inside the mixed workload): the measured window;
    # the closed-loop batch lane: the makespan
    window = span if lane == "batch" else run["window"]["measure_s"]
    slo = run["slo"]
    met = [r for r in done if 0 <= r["first"] and r["first"] - r["sent"] <= slo["ttft_s"]
           and tpot.get(id(r), 0.0) <= slo["tpot_s"]]  # fmt: skip
    return {
        "ttft_p95_ms": 1000 * pct(ttft, 95),
        "output_tok_s": sum(max(r["output_tokens"], 0) for r in done) / span if span else None,
        "goodput_rps": len(met) / window if window else 0.0,
    }


def recompute(suite: str, engines: set[str]) -> dict[tuple, dict]:
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for d in sorted((ROOT / "results" / "runs" / suite).iterdir()):
        if not (d / "run.json").exists() or not (d / "requests.jsonl.gz").exists():
            continue
        run = json.loads((d / "run.json").read_text())
        if run["engine"] not in engines or run.get("natural_stop"):  # failed runs count, as in the published medians
            continue
        with gzip.open(d / "requests.jsonl.gz", "rt", encoding="utf-8") as f:
            requests = [json.loads(line) for line in f if line.strip()]
        lane = "batch" if run["workload"] == "batch" else "interactive"
        key = (run["engine"], run["workload"], run["multiple_of_c"], lane)
        runs[key].append(point_metrics(requests, run, lane))
    out: dict[tuple, dict] = {}
    for k, rs in runs.items():
        vals = {m: [r[m] for r in rs if r[m] is not None] for m in rs[0]}
        out[k] = {m: statistics.median(v) if v else None for m, v in vals.items()}
    return out


def close(a: float, b: float) -> bool:
    if math.isinf(a) or math.isinf(b):
        return math.isinf(a) and math.isinf(b)
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="m4")
    ap.add_argument("--engines", default="", help="comma-separated; default: every engine in the published file")
    a = ap.parse_args()
    published = json.loads((ROOT / "results" / f"{a.suite}_points.json").read_text())
    engines = set(a.engines.split(",")) if a.engines else {p["engine"] for p in published}
    mine = recompute(a.suite, engines)
    checked = bad = 0
    for p in published:
        key = (p["engine"], p["workload"], p["multiple_of_c"], p["lane"])
        if key not in mine or p["natural_stop"]:
            continue
        for metric, value in mine[key].items():
            cell = p.get(metric)
            if not cell or value is None:
                if bool(cell) != (value is not None):
                    bad += 1
                    print(f"MISMATCH {key} {metric}: one side has no value (recomputed {value}, published {cell})")
                continue
            theirs = math.inf if cell["median"] == "inf" else float(cell["median"])
            checked += 1
            if not close(value, theirs):
                bad += 1
                print(f"MISMATCH {key} {metric}: recomputed {value:.4f}, published {theirs:.4f}")
    print(f"{checked} numbers checked, {bad} mismatches ({len(mine)} points recomputed from raw requests)")
    return 1 if bad or not checked else 0


if __name__ == "__main__":
    sys.exit(main())
