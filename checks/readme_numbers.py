"""Check every headline number in README.md against the raw result files.

    python checks/readme_numbers.py

Standard library only; nothing imported from bench/ or forge/. Benchmark numbers are recomputed from the raw
request files (results/runs/), the rest read from the result file that recorded them. Each number is formatted
the way the README prints it, and the script fails if the README does not contain that text. Energy is the one
exception to "recomputed": the runs keep the window's energy, not the raw power samples, so it is read from
each run's summary and only the median over runs is taken here.
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recompute_headlines import point_metrics  # noqa: E402  (same folder: also independent of the project)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def runs(suite: str):
    for d in sorted((RESULTS / "runs" / suite).iterdir()):
        if (d / "run.json").exists() and (d / "requests.jsonl.gz").exists():
            run = json.loads((d / "run.json").read_text())
            if not run.get("natural_stop"):
                yield d, run


def requests(d: Path) -> list[dict]:
    with gzip.open(d / "requests.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def suite_medians(suite: str) -> dict[tuple, dict]:
    """(engine, workload, multiple of C) -> median over runs of TTFT p95, tok/s, goodput, mean TPOT, J/token."""
    per = defaultdict(list)
    for d, run in runs(suite):
        lane = "batch" if run["workload"] == "batch" else "interactive"
        reqs = requests(d)
        m = point_metrics(reqs, run, lane)
        done = [r for r in reqs if r["phase"] == "measure" and r["lane"] == lane and r["status"] == "ok"]
        tpots = [(r["chunk_times"][-1] - r["first"]) / (r["output_tokens"] - 1)
                 for r in done if r["output_tokens"] >= 2]  # fmt: skip
        m["tpot_mean_ms"] = 1000 * statistics.mean(tpots) if tpots else None
        summary = json.loads((d / "summary.json").read_text())
        m["j_per_token"] = summary.get("window", {}).get("j_per_token")
        per[(run["engine"], run["workload"], run["multiple_of_c"])].append(m)
    return {k: {m: statistics.median([r[m] for r in rs if r[m] is not None] or [float("nan")]) for m in rs[0]}
            for k, rs in per.items()}  # fmt: skip


def claims() -> list[tuple[str, str]]:
    m4 = suite_medians("m4")
    fc, vd = "forge_cpp", "vllm_default"
    ttft = lambda e, w, c: m4[(e, w, c)]["ttft_p95_ms"]  # noqa: E731
    sp = lambda e, c: ttft(e, "shared_prefix", c)  # noqa: E731
    tok = {e: m4[(e, "batch", 0.0)]["output_tok_s"] for e in (fc, vd, "llamacpp", "forge_py")}
    cap = load("capacity.json")
    big = load("big_model_rtx_pro_6000.json")["result"]
    big_l3 = big["l3_subset"]["vs_reference"]
    big_ms = {t["model"]: t["decode_b1_ms"] for t in big["timing"]}
    good = {e: max(v["goodput_rps"] for (en, w, _), v in m4.items() if en == e and w == "chat") for e in (fc, vd)}
    joule = {e: m4[(e, "chat", 1.25)]["j_per_token"] for e in (fc, vd)}
    joule_light = {e: m4[(e, "chat", 0.1)]["j_per_token"] for e in (fc, vd)}
    light = [ttft(fc, "chat", c) for c in (0.1, 0.25)], [ttft(vd, "chat", c) for c in (0.1, 0.25)]

    l3 = load("l3_engine_report.json")
    full = next(r for r in l3["runs"] if r["model"] == "qwen3-8b-fp8" and r["path"] == "full")["vs_reference"]
    limit = l3["thresholds"]["fp8"]
    host = load("host_overhead.json")["scheduler_us_per_step"]

    spec = suite_medians("m10_spec_fit")
    s = spec[("forge_cpp_spec_fit", "chat", 0.1)]["tpot_mean_ms"]
    p = spec[("forge_cpp_kv836", "chat", 0.1)]["tpot_mean_ms"]

    rows = load("structured_overhead.json")["rows"]
    by = defaultdict(list)
    for r in rows:
        by[(r["batch"], r["mode"])].append(r["tpot_median_ms"])
    ratios = [statistics.median(by[(b, "json_schema")]) / statistics.median(by[(b, "free")]) for b in (1, 8, 32)]
    valid = load("structured_output.json")

    tp = load("tp_L4x2.json")["result"]
    steps = ("prefill_tok_s", "decode_b1_tok_s", "decode_b8_tok_s", "decode_b32_tok_s")
    tp_x = [tp["tp2"][k] / tp["tp1"][k] for k in steps]
    cases = load("ncu_kernels.json")["cases"]
    t = lambda name: sum(k["us"] for k in cases[name])  # noqa: E731
    shapes = ("4096x4096", "12288x4096", "4096x12288")
    gemm_x = [t(f"fp8_linear 64 tokens {sh}") / t(f"fp8_gemm_cublas 64 tokens {sh}") for sh in shapes]

    return [
        ("batch tokens/s", f"{tok[fc]:,.0f} vs {tok[vd]:,.0f}"),
        ("llama.cpp batch tokens/s", f"llama.cpp {tok['llamacpp']:,.0f}"),
        ("batch share of vLLM", f"{100 * tok[fc] / tok[vd]:.0f}%"),
        ("chat goodput", f"{good[fc]:.1f} vs {good[vd]:.1f}"),
        ("goodput share of vLLM", f"{100 * good[fc] / good[vd]:.0f}%"),
        ("light-load TTFT, Forge", f"{min(light[0]):.0f} to {max(light[0]):.0f} ms"),
        ("light-load TTFT, vLLM", f"vLLM {min(light[1]):.0f} to {max(light[1]):.0f} ms"),
        ("chat 0.5 C TTFT", f"{ttft(fc, 'chat', 0.5) / 1000:.1f} s | vLLM {ttft(vd, 'chat', 0.5):.0f} ms"),
        (
            "shared prefix wins",
            f"{sp(fc, 1.0):.0f} and {sp(fc, 1.25):.0f} ms | vLLM {sp(vd, 1.0):.0f} and {sp(vd, 1.25):.0f} ms",
        ),
        (
            "prefix cache",
            f"p95 TTFT {ttft(fc, 'shared_prefix', 1.25):.0f} ms | "
            f"{ttft(fc, 'no_sharing', 1.25) / 1000:.1f} s without sharing",
        ),
        ("energy at full load", f"{joule[fc]:.3f} J of GPU board energy"),
        ("energy against vLLM", f"{100 * (joule[fc] / joule[vd] - 1):.0f}% more than vLLM ({joule[vd]:.3f} J)"),
        (
            "correctness",
            f"at {full['top1_disagree_pct']:.1f}% of 1,024 scored positions (mean KL {full['mean_kl']:.3f})",
        ),
        ("energy at light load", f"{joule_light[fc]:.2f} J | vLLM {joule_light[vd]:.2f} J"),
        ("correctness limits", f"({limit['top1_disagree_pct_max']:.1f}%, {limit['mean_kl_max']:.3f})"),
        ("host step", f"{host['cpp']:.0f} µs (C++) | {host['python']:.0f} µs"),
        ("host ratio", f"{host['python'] / host['cpp']:.0f}x less"),
        ("structured output", f"{min(ratios):.2f} to {max(ratios):.2f}x of free-text speed"),
        ("structured valid", f"{valid['valid']} of {valid['outputs']} valid"),
        ("speculative", f"{100 * (1 - s / p):.0f}% less time per token"),
        ("tensor parallelism", f"{min(tp_x):.1f}x to {max(tp_x):.1f}x of one L4"),
        ("kernels vs cuBLAS", f"{min(gemm_x):.1f}x to {max(gemm_x):.1f}x slower"),
        (
            "priority lanes",
            f"TTFT {ttft(fc, 'mixed_lanes', 0.5) / 1000:.1f} s at 0.5 C, "
            f"{ttft(fc, 'mixed_lanes', 0.75) / 1000:.1f} s at 0.75 C | "
            f"{ttft('forge_cpp__no_lanes', 'mixed_lanes', 0.5) / 1000:.1f} s and "
            f"{ttft('forge_cpp__no_lanes', 'mixed_lanes', 0.75) / 1000:.1f} s without lanes",
        ),
        (
            "capacity C per workload",
            f"{cap['chat']['capacity_rps']:.1f} requests/s on chat | "
            f"{cap['no_sharing']['capacity_rps']:.1f} on shared prefix and no sharing | "
            f"{cap['long_prompt']['capacity_rps']:.2f} on long prompt | "
            f"at 1.25 C ({1.25 * cap['no_sharing']['capacity_rps']:.1f} requests/s)",
        ),
        (
            "against the Python version, batch",
            f"{tok[fc] / tok['forge_py']:.1f}x faster on batch work ({tok[fc]:,.0f} vs {tok['forge_py']:,.0f} tokens/s)"
            f" | {tok['forge_py']:,.0f} tokens/s | {tok[fc] / tok['forge_py']:.1f}x faster |",
        ),
        (
            "against the Python version, light chat TTFT",
            f"is {ttft(fc, 'chat', 0.1):.0f} ms against {ttft('forge_py', 'chat', 0.1) / 1000:.1f} s"
            f" | {ttft(fc, 'chat', 0.1):.0f} ms | {ttft('forge_py', 'chat', 0.1) / 1000:.1f} s |",
        ),
        (
            "14B on RTX PRO 6000",
            f"{big_l3['top1_disagree_pct']:.1f}% top-1 disagreement, mean KL {big_l3['mean_kl']:.3f}; "
            f"{big_ms['qwen3-14b-fp8']:.1f} ms per token at batch 1 | "
            f"the 8B on the same card, {big_ms['qwen3-8b-fp8']:.1f} ms",
        ),
    ]


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    found = claims()
    bad = 0
    for label, text in found:
        missing = [part for part in text.split(" | ") if part not in readme]
        bad += bool(missing)
        print(f"{'ok     ' if not missing else 'MISSING'} {label}: {text}")
    print(f"{bad} of {len(found)} README numbers not found as recomputed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
