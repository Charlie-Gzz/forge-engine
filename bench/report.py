"""Aggregate benchmark points: median with min and max over runs, spread flag (docs/METHOD.md, section 3).

    python -m bench.report [--suite m4]   ->  results/<suite>_points.json and a Markdown table on stdout

One row per (engine, workload, level, lane). Metrics with "inf" in any run (requests that never finished)
report "inf" as the median when most runs had it. Spread = (max - min) / median, flagged over 10%.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
INF = float("inf")
METRICS = {
    "ttft_p50_ms": ("ttft_ms", "p50"),
    "ttft_p95_ms": ("ttft_ms", "p95"),
    "ttft_p99_ms": ("ttft_ms", "p99"),
    "itl_p50_ms": ("itl_ms", "p50"),
    "itl_p95_ms": ("itl_ms", "p95"),
    "itl_p99_ms": ("itl_ms", "p99"),
    "tpot_mean_ms": ("tpot_ms_mean",),
    "output_tok_s": ("output_tok_s",),
    "goodput_rps": ("goodput_rps",),
    "slo_met_frac": ("slo_met_frac",),
}


def get(d: dict, path: tuple) -> float | None:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    if d == "inf":
        return INF
    return None if d is None else float(d)


def stat(values: list[float | None]) -> dict | None:
    xs = [v for v in values if v is not None]
    if not xs:
        return None
    med = statistics.median(xs)
    lo, hi = min(xs), max(xs)
    finite = med not in (INF,) and hi != INF and med != 0
    spread = (hi - lo) / abs(med) if finite else None

    def enc(v):
        return "inf" if v == INF else round(v, 3)

    return {"median": enc(med), "min": enc(lo), "max": enc(hi), "n": len(xs),
            "spread": None if spread is None else round(spread, 3),
            "flag_spread": spread is not None and spread > 0.10}  # fmt: skip


def load_notes(suite: str) -> dict[str, str]:
    """Things that happened during a point that a reader should know (results/runs/<suite>/notes.json)."""
    path = RESULTS / "runs" / suite / "notes.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load(suite: str) -> list[dict]:
    notes = load_notes(suite)
    rows = []
    for d in sorted((RESULTS / "runs" / suite).glob("*__*__L*__*")):
        if d.name.startswith("probe__") or not (d / "run.json").exists():
            continue
        run = json.loads((d / "run.json").read_text())
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        rows.append({"dir": d.name, "run": run, "summary": summ, "note": notes.get(d.name)})
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        run = r["run"]
        key = (run["engine"], run["workload"], run["level"], run.get("multiple_of_c"), run.get("rate_rps"),
               bool(run.get("natural_stop")))  # fmt: skip
        groups[key].append(r)
    out = []
    for (engine, workload, level, mult, rate, natural), rs in sorted(groups.items(), key=lambda kv: kv[0]):
        failed = [r["dir"] for r in rs if r["summary"].get("status") != "ok"]
        lanes = sorted({lane for r in rs for lane in ("interactive", "batch") if lane in r["summary"]})
        for lane in lanes:
            summaries = [r["summary"][lane] for r in rs if lane in r["summary"]]
            row = {"engine": engine, "workload": workload, "level": level, "multiple_of_c": mult, "rate_rps": rate,
                   "natural_stop": natural, "lane": lane, "runs": len(rs), "failed_runs": failed}  # fmt: skip
            for name, path in METRICS.items():
                row[name] = stat([get(s, path) for s in summaries])
            row["gpu_peak_mib"] = stat([get(r["summary"], ("window", "gpu_peak_mib")) for r in rs])
            row["j_per_token"] = stat([get(r["summary"], ("window", "j_per_token")) for r in rs])
            row["length_mismatch"] = sum(s.get("length_mismatch", 0) for s in summaries)
            row["incomplete"] = sum(s.get("incomplete", 0) for s in summaries)
            row["errors"] = sum(s.get("errors", 0) for s in summaries)
            row["notes"] = {r["dir"]: r["note"] for r in rs if r.get("note")}
            out.append(row)
    return out


# Ablation chart (docs/METHOD.md, section 4: chart metric per point). (workload, multiple of C, metric,
# higher is better, label). Here and not in bench.charts so the arithmetic is tested without matplotlib (CI has none).
ABLATION_POINTS = [
    ("chat", 0.25, "itl_p50_ms", False, "chat 0.25C\nITL p50"),
    ("chat", 0.75, "output_tok_s", True, "chat 0.75C\noutput tok/s"),
    ("shared_prefix", 0.25, "ttft_p95_ms", False, "shared prefix 0.25C\nTTFT p95"),
    ("long_prompt", 0.25, "ttft_p95_ms", False, "long prompt 0.25C\nTTFT p95"),
    ("batch", 0.0, "output_tok_s", True, "batch job\noutput tok/s"),  # closed loop: level 0, lane "batch"
]
FEATURES = {  # ablation engine -> the feature it switches off
    "forge_cpp__py_kv_scheduler": "C++ KV manager + scheduler",
    "forge_cpp__py_scheduler": "C++ scheduler",
    "forge_cpp__ref_kernels": "Forge CUDA kernels (all)",
    "forge_cpp__no_fp8_gemm": "Forge FP8 GEMM (decode)",
    "forge_cpp__no_cutlass_gemm": "CUTLASS FP8 GEMM (prefill)",
    "forge_cpp__no_prefill_kernel": "prefill attention kernel",
    "forge_cpp__no_graphs": "CUDA graphs",
    "forge_cpp__no_prefix_cache": "prefix cache",
    "forge_cpp__no_glass_box": "glass box tracing",
}


def ablation_point(points: list[dict], engine: str, workload: str, mult: float) -> dict | None:
    lane = "batch" if workload == "batch" else "interactive"
    return next((p for p in points if p["engine"] == engine and p["workload"] == workload and p["lane"] == lane
                 and p["multiple_of_c"] == mult and not p["natural_stop"]), None)  # fmt: skip


def ablation_factors(points: list[dict]) -> dict:
    """{(engine, point index): (factor, low, high) or "dnf"}. factor > 1: the engine is worse with the feature
    off (the feature helps). low and high use the off configuration's min and max against the full median."""
    out: dict = {}
    for j, (workload, mult, metric, higher, _) in enumerate(ABLATION_POINTS):
        full = ablation_point(points, "forge_cpp", workload, mult)
        f = get(full[metric], ("median",)) if full and full[metric] else None
        if not f or f == INF:
            continue
        for eng in FEATURES:
            p = ablation_point(points, eng, workload, mult)
            if not p:
                continue
            vals = [get(p[metric], (k,)) for k in ("median", "min", "max")] if p[metric] else []
            if not vals or INF in vals or 0 in vals:  # no value: the point ran but no request finished
                out[(eng, j)] = "dnf"
                continue
            fac = [f / v if higher else v / f for v in vals]
            out[(eng, j)] = (fac[0], min(fac[1:]), max(fac[1:]))
    return out


def markdown(points: list[dict]) -> str:
    def m(cell):
        return "-" if cell is None else f"{cell['median']}{' *' if cell['flag_spread'] else ''}"

    lines = ["| engine | workload | level | lane | TTFT p50 | TTFT p95 | TTFT p99 | ITL p95 | tok/s | goodput | "
             "peak MiB | fail |", "|" + "---|" * 12]  # fmt: skip
    for p in points:
        lvl = f"{p['multiple_of_c']}C" if p["multiple_of_c"] else "closed"
        lines.append(f"| {p['engine']} | {p['workload']}{' (natural)' if p['natural_stop'] else ''} | {lvl} | "
                     f"{p['lane']} | {m(p['ttft_p50_ms'])} | {m(p['ttft_p95_ms'])} | {m(p['ttft_p99_ms'])} | "
                     f"{m(p['itl_p95_ms'])} | {m(p['output_tok_s'])} | {m(p['goodput_rps'])} | "
                     f"{m(p['gpu_peak_mib'])} | {len(p['failed_runs'])}{' +' if p.get('notes') else ''} |")  # fmt: skip
    notes = sorted({(d, n) for p in points for d, n in p.get("notes", {}).items()})
    foot = "".join(f"- `{d}`: {n}\n" for d, n in notes)
    return "\n".join(lines) + "\n\n`*` = spread over 10% across runs. `+` = a run of this point has a note:\n" + foot


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.report")
    p.add_argument("--suite", default="m4")
    a = p.parse_args(argv)
    points = aggregate(load(a.suite))
    (RESULTS / f"{a.suite}_points.json").write_text(json.dumps(points, indent=1))
    print(markdown(points))


if __name__ == "__main__":
    main()
