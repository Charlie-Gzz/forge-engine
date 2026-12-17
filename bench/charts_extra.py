"""Charts 5 to 7 and 9 to 11 (prefix caching, kernels, speculative decoding, energy, tensor
parallelism, correctness), in the look of bench/charts.py.

    python -m bench.charts_extra [--only prefix|energy|tp|correctness|spec|kernels]      (in the dev container)

Each chart reads committed result files only and skips itself when its file is missing.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics

import matplotlib.pyplot as plt
import matplotlib.ticker
import yaml

from bench.charts import FOOT, MUTED, PANEL, REPO, STYLE, TEXT, mono, save, series, setup, title

RESULTS = REPO / "results"


def window_median(engine: str, workload: str, mult: float, key: str) -> float:
    """Median over the suite's runs of one measured-window value, unrounded (the points file keeps 3 decimals)."""
    vals = []
    for d in (RESULTS / "runs" / "m4").glob(f"{engine}__{workload}__*"):
        run = json.loads((d / "run.json").read_text())
        if run["multiple_of_c"] == mult and not run.get("natural_stop"):
            vals.append(json.loads((d / "summary.json").read_text())["window"][key])
    return statistics.median(vals)


TP_FILE = RESULTS / "tp_L4x2.json"
BIG_FILE = RESULTS / "big_model_rtx_pro_6000.json"
NAMES = {
    "qwen3-0.6b": "Qwen3-0.6B",
    "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3-8b-fp8": "Qwen3-8B",
    "qwen3-14b-fp8": "Qwen3-14B",
}


def chart_prefix() -> None:
    """Chart 5: p95 TTFT with 8 shared 1,000-token documents vs unique documents of the same length."""
    points = json.loads((RESULTS / "m4_points.json").read_text())
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.7, bottom=0.17)
    curves = {}
    for workload, ls, what in (("shared_prefix", "-", "shared documents"), ("no_sharing", ":", "unique documents")):
        data = series(points, workload, "ttft_p95_ms")
        for eng in ("forge_cpp", "vllm_default"):
            st = STYLE[eng]
            pts = [(x, y) for x, y, _, _ in data.get(eng, []) if y not in (None, math.inf)]
            curves[(eng, workload)] = dict(pts)
            ax.plot(*zip(*pts, strict=True), color=st["color"], marker=st["marker"], ls=ls, lw=2, ms=7, zorder=3,
                    label=f"{st['label']}, {what}")  # fmt: skip
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("offered load (requests per second)")
    ax.set_ylabel("p95 time to first token (ms, log axis)")
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.05, 0.8), ncol=2, fontsize=8.5, labelcolor=TEXT)
    shared, unique = curves[("forge_cpp", "shared_prefix")], curves[("forge_cpp", "no_sharing")]
    top = max(set(shared) & set(unique))
    title(
        fig,
        f"Prefix caching: Forge's p95 TTFT at {top:.1f} req/s is {shared[top]:,.0f} ms with shared prompts, "
        f"{unique[top] / 1000:,.1f} s without",
        "Same prompt lengths and arrivals; only whether the 1,000-token system prompt repeats (8 documents) or not.",
        FOOT.replace("median of 3 runs, bars = min to max", "median of 3 runs")
        + ". Two sharing levels (all or none), not a sweep",
    )
    save(fig, "prefix_cache")


def chart_energy() -> None:
    """Chart 9: GPU board energy per output token across chat load, one line per engine."""
    points = json.loads((RESULTS / "m4_points.json").read_text())
    data = series(points, "chat", "j_per_token")
    price = yaml.safe_load((REPO / "config" / "energy.yaml").read_text())["price"]["usd_per_kwh"]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.7, bottom=0.17)
    for eng in [e for e in STYLE if e in data]:
        st = STYLE[eng]
        xs, ys = [r for r, *_ in data[eng]], [m for _, m, _, _ in data[eng]]
        ax.plot(xs, ys, color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=7, label=st["label"], zorder=3)
    ax.set_xlabel("offered load (requests per second)")
    ax.set_ylabel("J per output token (GPU board)")
    ax.set_ylim(0, None)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.05, 0.8), ncol=3, fontsize=8.5, labelcolor=TEXT)

    top = max(p["multiple_of_c"] for p in points if p["workload"] == "chat")
    ours, vllm = (window_median(e, "chat", top, "j_per_token") for e in ("forge_cpp", "vllm_default"))
    usd_per_m = ours * 1e6 / 3.6e6 * price
    title(
        fig,
        f"At full load Forge C++ uses {ours:.4f} J per output token, {100 * (ours / vllm - 1):.0f}% more than vLLM "
        f"({vllm:.4f} J)",
        # "\$": a bare dollar sign starts matplotlib's math mode
        rf"Energy per token falls as batches fill. At \${price}/kWh, {ours:.3f} J is \${usd_per_m:.4f} of "
        "electricity per million output tokens.",
        FOOT.replace("median of 3 runs, bars = min to max", "chat workload, median of 3 runs")
        + "; GPU board power only (NVML)",
    )
    save(fig, "energy")


def chart_tp() -> None:
    """Chart 10: TP=2 vs TP=1 on two L4s, speedup per measured step."""
    if not TP_FILE.exists():
        return
    d = json.loads(TP_FILE.read_text())
    r = d["result"]
    rows = [("Prefill, 2,048 tokens", "prefill_tok_s")]
    rows += [(f"Decode, batch {b}", f"decode_b{b}_tok_s") for b in r["settings"]["decode_batches"]]
    fig, ax = plt.subplots(figsize=(8, 4.4), dpi=200)
    fig.subplots_adjust(left=0.24, right=0.96, top=0.74, bottom=0.25)
    y = list(range(len(rows)))[::-1]
    ups = []
    for yi, (_, key) in zip(y, rows, strict=True):
        one, two = r["tp1"][key], r["tp2"][key]
        up = two / one
        ups.append(up)
        ax.barh(yi, up - 1, left=1, height=0.55, color=STYLE["forge_cpp"]["color"], edgecolor=PANEL, lw=2)
        ax.annotate(f"{up:.2f}x", (up, yi), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=TEXT, fontfamily=mono()["family"])  # fmt: skip
        # absolute numbers in a column right of the ideal line, so no text crosses it
        ax.text(2.06, yi, f"{one:,.0f} to {two:,.0f} tok/s", va="center", fontsize=9, color=MUTED, **mono())
    ax.axvline(2, color=MUTED, lw=1, ls="--")
    ax.text(2.02, len(rows) - 0.45, "ideal 2x", ha="left", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_yticks(y, [name for name, _ in rows])
    ax.set_xlim(1, 2.75)
    ax.set_xticks([1, 1.25, 1.5, 1.75, 2])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_xlabel("TP=2 throughput / TP=1 throughput")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    c = r["tp_vs_tp1"]
    lim = r["thresholds"]["top1_disagree_pct_max"]
    s = r["settings"]
    title(
        fig,
        f"Two L4 GPUs run Qwen3-8B {min(ups):.1f}x to {max(ups):.1f}x faster than one, not 2x",
        "Each layer is split across both GPUs, which add up their partial results twice per layer over PCIe.",
        f"Modal 2x NVIDIA L4 24 GB, Qwen3-8B FP8-dynamic, Forge kernels, no CUDA graphs; median of "
        f"{s['timed_steps']} steps, {s['context']:,} tokens cached.\nTP=2 vs TP=1: {c['top1_disagree_pct']:.2f}% top-1 "
        f"disagreement (limit {lim:.2f}%)",
    )
    save(fig, "tensor_parallel")


def correctness_rows() -> list[dict]:
    """One row per (model, precision): the Python reference engine and the full C++/CUDA engine vs transformers."""
    runs = json.loads((RESULTS / "l3_engine_report.json").read_text())["runs"]
    out = []
    for model, mode in [("qwen3-0.6b", "bf16"), ("qwen3-1.7b", "bf16"), ("qwen3-8b-fp8", "fp8")]:
        by_path = {r["path"]: r for r in runs if r["model"] == model and r["mode"] == mode}
        out.append({"label": f"{NAMES[model]} {mode.upper()}", "mode": mode, "python": by_path["reference"],
                    "cpp": by_path["full"]})  # fmt: skip
    if BIG_FILE.exists():
        big = json.loads(BIG_FILE.read_text()).get("result")
        if big:
            s = big["l3_subset"]
            row = {"vs_reference": s["vs_reference"], "engine_greedy": s["engine_greedy"]}
            out.append({"label": "Qwen3-14B FP8\n(RTX PRO 6000)", "mode": "fp8", "python": None, "cpp": row})
    return out


def chart_correctness() -> None:
    """Chart 11: L3 top-1 disagreement and mean KL vs transformers, against the noise floor and frozen limits."""
    rows = correctness_rows()
    limits = yaml.safe_load((REPO / "config" / "l3_thresholds.yaml").read_text())
    floors = json.loads((RESULTS / "l3_noise_floor.json").read_text())["floors"]
    metrics = [("top1_disagree_pct", "top1_disagree_pct_max", "top-1 disagreement (%)"),
               ("mean_kl", "mean_kl_max", "mean KL (nats, log axis)")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.7, bottom=0.2, wspace=0.08)
    y = list(range(len(rows)))[::-1]
    py, cpp = STYLE["forge_py"], STYLE["forge_cpp"]
    over = []
    for ax, (key, lim_key, label) in zip(axes, metrics, strict=True):
        for yi, row in zip(y, rows, strict=True):
            lim, floor = limits[row["mode"]][lim_key], floors[row["mode"]][key]
            ax.plot([floor, floor], [yi - 0.32, yi + 0.32], color=MUTED, lw=2.2, ls=(0, (1, 1.5)), zorder=2)
            ax.plot([lim, lim], [yi - 0.32, yi + 0.32], color=TEXT, lw=1.6, zorder=2)
            for st, v, dy in ((py, row["python"], 0.12), (cpp, row["cpp"], -0.12)):
                if v is None:
                    continue
                x = abs(v["vs_reference"][key])
                ax.scatter(x, yi + dy, s=64, color=st["color"], marker=st["marker"], edgecolors=PANEL, lw=1.5, zorder=3)
                if x > lim:
                    over.append((row["label"].split("\n")[0], st is cpp))
        if key == "mean_kl":
            ax.set_xscale("log")
            ax.set_xlim(0.0006, 0.04)
        else:
            ax.set_xlim(0, None)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [r["label"] for r in rows], fontsize=9.5)
    for st, name in ((py, "Python reference engine"), (cpp, "C++/CUDA engine (Forge kernels, graphs)")):
        axes[0].scatter([], [], s=64, color=st["color"], marker=st["marker"], label=name)
    axes[0].plot([], [], color=MUTED, lw=2.2, ls=(0, (1, 1.5)), label="noise floor: transformers vs itself in a batch")
    axes[0].plot([], [], color=TEXT, lw=1.6, label="frozen limit")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.05, 0.81), ncol=2, fontsize=8.5, labelcolor=TEXT)
    cpp_over = sorted({name for name, is_cpp in over if is_cpp})
    if not over:
        main = "Every engine path stays within the frozen accuracy limits"
    elif cpp_over and len(cpp_over) == len(set(n for n, _ in over)):
        main = f"Within the frozen limits everywhere except {', '.join(cpp_over)} on the CUDA kernels"
    else:
        main = f"Over a frozen limit: {', '.join(sorted({n for n, _ in over}))}"
    positions = rows[0]["cpp"]["vs_reference"]["positions"]
    title(
        fig,
        main,
        f"Logits vs transformers on {positions:,} scored positions (16 prompts x 64 tokens). Limits were fixed from "
        "the noise floor before any engine ran.",
        "RTX 5080 16 GB. BF16 rows vs a BF16 reference, FP8 rows vs an fp32 reference applying the checkpoint's FP8 "
        "scheme.\nQwen3-14B: Modal RTX PRO 6000, C++/CUDA engine only; its floor and limits are the 8B's (not "
        "re-measured on the 14B).",
    )
    save(fig, "correctness")


SPEC_SERIES = (  # (suite, engine, label, color, marker, line style)
    ("m10_spec_fit", "forge_cpp_kv836", "Forge C++/CUDA, 836 KV blocks", STYLE["forge_cpp"]["color"], "o", "-"),
    ("m10_spec_fit", "forge_cpp_spec_fit", "+ speculative decoding, 836 KV blocks", "#00a888", "D", "-"),
    ("m10_spec", "forge_cpp_spec", "speculative, 1312 blocks (did not fit: memory paged out)", MUTED, "x", ":"),
)


def spec_points(suite: str, engine: str) -> dict[float, list[dict]]:
    """{multiple of C: [interactive summary + engine counters, one per run]} from a suite's result folders."""
    out: dict[float, list[dict]] = {}
    for d in sorted((RESULTS / "runs" / suite).glob(f"{engine}__chat__L*__r*")):
        if not (d / "summary.json").exists():
            continue
        run, s = json.loads((d / "run.json").read_text()), json.loads((d / "summary.json").read_text())
        if suite == "m10_spec_fit" and s["gpu_peak_mib_run"] >= SPEC_PEAK_LIMIT_MIB:
            continue  # invalid by the rule fixed before the post-fix runs (docs/METHOD.md, section 5)
        out.setdefault(run["multiple_of_c"], []).append({**s["interactive"], **s.get("engine_counters", {})})
    return out


def _ms(v) -> float:
    return math.inf if v in ("inf", None) else float(v)


def chart_spec() -> None:
    """Chart 7: speculative decoding by load, with and without it at the same KV cache size."""
    data = {(suite, eng): spec_points(suite, eng) for suite, eng, *_ in SPEC_SERIES}
    if not all(data[(s, e)] for s, e, *_ in SPEC_SERIES[:2]):
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.71, bottom=0.2, wspace=0.25)
    meds: dict = {}
    metrics = (("tpot_ms_mean", "mean time per output token (ms)"), ("ttft_ms", "p95 time to first token (ms, log)"))
    for ax, (key, ylabel) in zip(axes, metrics, strict=True):
        for suite, eng, label, color, marker, ls in SPEC_SERIES:
            pts = data[(suite, eng)]
            xs, med, lo, hi = [], [], [], []
            for x in sorted(pts):
                vals = sorted(_ms(r[key]["p95"] if key == "ttft_ms" else r[key]) for r in pts[x])
                xs.append(x)
                med.append(vals[len(vals) // 2])
                lo.append(vals[0])
                hi.append(vals[-1])
            ok = [i for i, m in enumerate(med) if m != math.inf]
            meds[(eng, key)] = dict(zip(xs, med, strict=True))
            ax.errorbar([xs[i] for i in ok], [med[i] for i in ok],
                        yerr=[[med[i] - lo[i] for i in ok], [(hi[i] - med[i]) if hi[i] != math.inf else 0 for i in ok]],
                        color=color, marker=marker, ls=ls, lw=2, ms=7, capsize=3, elinewidth=1, label=label,
                        zorder=3)  # fmt: skip
        if key == "ttft_ms":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        else:
            ax.set_ylim(0, None)
        ax.set_xticks(sorted(data[SPEC_SERIES[0][:2]]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.set_xlabel("offered load (C = vLLM's chat capacity, 19.2 req/s)")
        ax.set_ylabel(ylabel)
        ax.set_axisbelow(True)
        x0 = min(meds[("forge_cpp_spec_fit", key)])
        a, b = meds[("forge_cpp_kv836", key)][x0], meds[("forge_cpp_spec_fit", key)][x0]
        digits, y_text = (1, 1.5) if key == "tpot_ms_mean" else (0, 1500)  # empty areas of each panel
        ax.text(x0 + 0.02, y_text, f"at {x0:g}x: {a:.{digits}f} ms without,\n{b:.{digits}f} ms with speculation",
                fontsize=8.5, color=TEXT, fontfamily=mono()["family"], va="bottom")  # fmt: skip
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.05, 0.835), ncol=2, fontsize=8.5, labelcolor=TEXT)
    plain, spec = (data[SPEC_SERIES[i][:2]] for i in (0, 1))
    acc = {x: statistics.median(r["acceptance_rate"] for r in spec[x] if r.get("acceptance_rate")) for x in spec}
    t_plain = {x: statistics.median(_ms(r["tpot_ms_mean"]) for r in plain[x]) for x in plain}
    t_spec = {x: statistics.median(_ms(r["tpot_ms_mean"]) for r in spec[x]) for x in spec}
    lo_x = min(t_spec)
    dropped = sorted(set(plain) - set(spec))
    title(
        fig,
        f"Speculative decoding saves {1 - t_spec[lo_x] / t_plain[lo_x]:.0%} per token at {lo_x:g}x load, "
        "and costs most of the KV cache",
        f"Qwen3-0.6B drafts 4 tokens when at most 8 requests decode; {min(acc.values()):.0%} to "
        f"{max(acc.values()):.0%} of draft tokens accepted. Not drawn at "
        f"{' and '.join(f'{x:g}x' for x in dropped)}: it hit the memory ceiling again.",
        "RTX 5080 16 GB, Qwen3-8B FP8, chat, median of 3 runs, bars = min to max. KV blocks that fit with the "
        "measured reserves: 1,702; 154 with the draft.\nDotted: the first "
        "run at 1312 blocks (did not fit in 16 GB with the draft; the driver paged GPU memory to system RAM; "
        "no p95 TTFT at 0.75x: requests unfinished).",
    )
    save(fig, "speculative")


SPEC_PEAK_LIMIT_MIB = 16_000  # a post-fix point at or above this GPU peak is invalid (fixed before the runs)


NCU_FILE = RESULTS / "ncu_kernels.json"
KERNEL_ROWS = (  # (case in ncu_kernels.json, label, implementation)
    ("fused_add_rms_norm 64x4096", "Add + RMSNorm, 64 tokens", "forge"),
    ("silu_mul 64x12288", "SiLU and multiply, 64 tokens", "forge"),
    ("qk_norm_rope 64 tokens", "QK norm + RoPE, 64 tokens", "forge"),
    ("paged_decode_attention 1 seqs x 8192", "Decode attention, 1 seq x 8,192", "forge"),
    ("paged_decode_attention 64 seqs x 2048", "Decode attention, 64 seqs x 2,048", "forge"),
    ("fp8_linear 1 tokens 12288x4096", "FP8 GEMM 12288x4096, 1 token", "forge"),
    ("fp8_gemm_cublas 1 tokens 12288x4096", "FP8 GEMM 12288x4096, 1 token", "cublas"),
    ("fp8_linear 64 tokens 12288x4096", "FP8 GEMM 12288x4096, 64 tokens", "forge"),
    ("fp8_gemm_cublas 64 tokens 12288x4096", "FP8 GEMM 12288x4096, 64 tokens", "cublas"),
    ("fp8_linear_cutlass 2048 tokens 12288x4096", "FP8 GEMM 12288x4096, 2,048 tokens", "cutlass"),
    ("fp8_gemm_cublas 2048 tokens 12288x4096", "FP8 GEMM 12288x4096, 2,048 tokens", "cublas"),
    ("prefill_attention 2048 after 0", "Prefill attention, 2,048 tokens", "forge"),
    ("prefill_attention 2048 after 6144", "Prefill attention, 2,048 after 6,144", "forge"),
    ("sample 64 rows top-k/top-p", "Sampler, 64 rows, top-k + top-p", "forge"),
)
IMPL = {  # fixed per implementation
    "forge": (STYLE["forge_cpp"]["color"], "Forge kernel"),
    "cutlass": ("#00a888", "CUTLASS GEMM inside Forge"),
    "cublas": ("#d28e05", "cuBLAS (torch._scaled_mm), GEMM only"),
}


def kernel_point(case: list[dict], work: dict, peaks: dict) -> dict:
    """Whole op (all its kernels): time, and percent of the peak that limits it at the measured clock."""
    t_us = sum(k["us"] for k in case)
    nbytes = sum(k["dram_gb_s"] * k["us"] * 1e3 for k in case)
    bw_pct = 100 * nbytes / (t_us * 1e3) / peaks["memory_bandwidth_gb_s"]
    out = {"us": t_us, "pct": bw_pct, "of": "bandwidth"}
    if work["peak"]:
        clock = sum(k["sm_clock_mhz"] * k["us"] for k in case) / t_us
        peak = {"fp8": peaks["fp8_tensor_tflops_fp32_acc"], "bf16": peaks["bf16_tensor_tflops_fp32_acc"]}[work["peak"]]
        comp_pct = 100 * work["flops"] / (t_us * 1e-6) / 1e12 / (peak * clock / peaks["boost_clock_mhz"])
        if comp_pct > bw_pct:
            out.update(pct=comp_pct, of=f"{work['peak'].upper()} compute")
    return out


def chart_kernels() -> None:
    """Chart 6: each kernel's percent of the RTX 5080 peak that limits it (Nsight Compute, measured clocks)."""
    if not NCU_FILE.exists():
        return
    d = json.loads(NCU_FILE.read_text())
    if "work" not in d:
        return
    peaks = yaml.safe_load((REPO / "config" / "gpu_peaks.yaml").read_text())["rtx_5080"]
    rows = [(label, impl, kernel_point(d["cases"][c], d["work"][c], peaks)) for c, label, impl in KERNEL_ROWS
            if c in d["cases"]]  # fmt: skip
    fig, ax = plt.subplots(figsize=(10, 7), dpi=200)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.8, bottom=0.16)
    y = list(range(len(rows)))[::-1]
    for yi, (_, impl, p) in zip(y, rows, strict=True):
        ax.barh(yi, p["pct"], height=0.7, color=IMPL[impl][0], edgecolor=PANEL, lw=2)
        ax.text(p["pct"] + 1, yi, f"{p['pct']:.0f}% of {p['of']}, {p['us']:,.0f} us", va="center", fontsize=8.5,
                color=TEXT, fontfamily=mono()["family"])  # fmt: skip
    ax.set_yticks(y, [label for label, *_ in rows], fontsize=9)
    ax.set_xlim(0, 132)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("percent of the limiting peak (memory bandwidth, or tensor compute)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in IMPL.values()]
    fig.legend(handles, [n for _, n in IMPL.values()], loc="upper left", bbox_to_anchor=(0.05, 0.86), ncol=3,
               fontsize=8.5, labelcolor=TEXT, frameon=False)  # fmt: skip
    pts = {(label, impl): p for label, impl, p in rows}
    mem = [p["pct"] for (_, impl), p in pts.items() if impl == "forge" and p["of"] == "bandwidth"]
    shapes = ("4096x4096", "12288x4096", "4096x12288")  # all three 64-token shapes, not only the one drawn
    ratios = [sum(k["us"] for k in d["cases"][f"fp8_linear 64 tokens {s}"])
              / sum(k["us"] for k in d["cases"][f"fp8_gemm_cublas 64 tokens {s}"]) for s in shapes]  # fmt: skip
    title(
        fig,
        KERNEL_TITLE.format(mem=max(mem), lo=min(ratios), hi=max(ratios)),
        "Each bar is one operation at Qwen3-8B shapes, all its kernels together, against whichever peak limits it.",
        "RTX 5080, Nsight Compute 2025.3, clocks free, caches flushed per kernel. Peaks: NVIDIA spec (960 GB/s; "
        "225.1 FP8, 112.6 BF16 dense TFLOPS at 2,617 MHz)\nscaled to the measured SM clock. Forge GEMM rows include "
        "quantizing the activations; cuBLAS rows are the GEMM alone. Title ratio: all three 64-token shapes.",
    )
    save(fig, "kernels")


KERNEL_TITLE = (
    "Forge's kernels reach up to {mem:.0f}% of peak bandwidth; cuBLAS is {lo:.1f}x to {hi:.1f}x faster at 64 tokens"
)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.charts_extra")
    p.add_argument("--only", choices=["prefix", "energy", "tp", "correctness", "spec", "kernels"])
    a = p.parse_args(argv)
    setup()
    charts = (
        ("prefix", chart_prefix),
        ("energy", chart_energy),
        ("tp", chart_tp),
        ("correctness", chart_correctness),
        ("spec", chart_spec),
        ("kernels", chart_kernels),
    )
    for name, fn in charts:
        if a.only in (None, name):
            fn()
    print("charts in", REPO / "assets" / "charts")


if __name__ == "__main__":
    main()
