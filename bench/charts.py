"""Benchmark charts from results/<suite>_points.json (made by bench.report). PNG (1600 px wide) and SVG.

    python -m bench.charts [--suite m4]      (in the dev container; fonts from /cache/fonts)

Design: dark panels, Inter for text, JetBrains Mono for numbers, one fixed color per
engine (validated for color-vision deficiency on the panel color), marker shape and line style as a
second cue, direct labels at line ends, takeaway titles computed from the data.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib import font_manager

from bench import report as R

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "assets" / "charts"
FONTS = Path("/cache/fonts")

BG, PANEL, BORDER, TEXT, MUTED = "#0B0F17", "#131A26", "#1F2937", "#E5E7EB", "#9CA3AF"
# Fixed per engine (color follows the engine). Order validated with the dataviz palette checker on #131A26:
# indigo, orange, aqua, yellow, magenta. vLLM matched also gets a dashed line (orange and yellow are close).
STYLE = {
    "forge_cpp": dict(color="#818CF8", marker="o", ls="-", label="Forge (C++/CUDA)"),
    "vllm_default": dict(color="#e76624", marker="s", ls="-", label="vLLM 0.34 (defaults)"),
    "llamacpp": dict(color="#00a888", marker="^", ls="-", label="llama.cpp (Q8_0)"),
    "vllm_matched": dict(color="#d28e05", marker="D", ls="--", label="vLLM 0.34 (Forge's limits)"),
    "forge_py": dict(color="#e24d8b", marker="v", ls="-", label="Forge (Python reference)"),
}
SHORT = {"forge_cpp": "Forge C++", "vllm_default": "vLLM", "llamacpp": "llama.cpp",
         "vllm_matched": "vLLM (Forge's limits)", "forge_py": "Forge Python"}  # for sentences in titles  # fmt: skip
FOOT = "RTX 5080 16 GB, Qwen3-8B FP8-dynamic (llama.cpp: Q8_0 GGUF), median of 3 runs, bars = min to max"


def setup() -> None:
    plt.switch_backend("Agg")  # files only, no window
    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": "Inter" if "Inter" in have else "DejaVu Sans",
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "axes.edgecolor": BORDER, "axes.labelcolor": MUTED, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": BORDER, "grid.linewidth": 0.8,
        "axes.grid": True, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 11, "axes.titlesize": 12, "legend.frameon": False,
    })  # fmt: skip


def mono() -> dict:
    have = {f.name for f in font_manager.fontManager.ttflist}
    return {"family": "JetBrains Mono" if "JetBrains Mono" in have else "DejaVu Sans Mono"}


def val(cell, key="median"):
    if cell is None:
        return None
    v = cell[key]
    return math.inf if v == "inf" else v


def series(points, workload, metric, lane="interactive"):
    """{engine: [(rate, median, min, max), ...]} for one workload and metric, natural-stop runs excluded."""
    out: dict[str, list] = {}
    for p in points:
        if p["workload"] != workload or p["lane"] != lane or p["natural_stop"] or p[metric] is None:
            continue
        out.setdefault(p["engine"], []).append((p["rate_rps"], val(p[metric]), val(p[metric], "min"),
                                                val(p[metric], "max")))  # fmt: skip
    return {k: sorted(v) for k, v in out.items()}


def fit(fig, t, max_frac: float = 0.92, smallest: float = 8.0) -> None:
    """Shrink a figure text until it fits in max_frac of the figure width (computed titles vary in length)."""
    renderer = fig.canvas.get_renderer()
    while t.get_window_extent(renderer).x1 > fig.bbox.width * max_frac and t.get_fontsize() > smallest:
        t.set_fontsize(t.get_fontsize() - 0.5)


def title(fig, main: str, sub: str, foot: str = FOOT) -> None:
    fit(fig, fig.text(0.06, 0.95, main, fontsize=14, fontweight="semibold", color=TEXT, va="top"))
    fit(fig, fig.text(0.06, 0.895, sub, fontsize=11, color=MUTED, va="top"))
    fit(fig, fig.text(0.06, 0.025, foot, fontsize=9, color=MUTED))


def line_panel(ax, data: dict, ylabel: str, log: bool = False, ceiling: float | None = None) -> None:
    """One line per engine; unfinished points (inf) drawn as hollow markers at the ceiling."""
    for eng in [e for e in STYLE if e in data]:
        st = STYLE[eng]
        xs = [r for r, *_ in data[eng]]
        ys = [m for _, m, _, _ in data[eng]]
        finite = [(x, y, lo, hi) for x, y, lo, hi in data[eng] if y is not None and y != math.inf]
        if finite:
            fx, fy, flo, fhi = zip(*finite, strict=True)
            yerr_hi = [(h - y) if h != math.inf else 0 for y, h in zip(fy, fhi, strict=True)]
            ax.errorbar(fx, fy, yerr=[[y - lo for y, lo in zip(fy, flo, strict=True)], yerr_hi],
                        color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=8, capsize=3,
                        elinewidth=1, label=st["label"], zorder=3)  # fmt: skip
        if ceiling is not None:
            inf_x = [x for x, y in zip(xs, ys, strict=True) if y == math.inf]
            ax.scatter(inf_x, [ceiling] * len(inf_x), marker=st["marker"], s=70, facecolors="none",
                       edgecolors=st["color"], linewidths=1.6, zorder=4)  # fmt: skip
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("offered load (requests per second)")


def legend_top(fig, ax, y: float = 0.835) -> None:
    """One legend for all engines, in a row under the subtitle (five series: too many for labels at the
    line ends, which collide where lines meet)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.05, y), ncol=3, fontsize=8.5,
               labelcolor=TEXT, handlelength=2.4, columnspacing=1.4)  # fmt: skip


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200)
    fig.savefig(OUT / f"{name}.svg", metadata={"Date": None})
    plt.close(fig)


def ratio_at_top(data: dict, a: str, b: str) -> tuple[float, float] | None:
    """(rate, a/b) at the highest rate both engines have a finite value for."""
    if a not in data or b not in data:
        return None
    da = {r: m for r, m, _, _ in data[a] if m not in (None, math.inf)}
    db = {r: m for r, m, _, _ in data[b] if m not in (None, math.inf)}
    common = sorted(set(da) & set(db))
    if not common or not db[common[-1]]:
        return None
    r = common[-1]
    return r, da[r] / db[r]


def chart_chat(points) -> None:
    ttft = series(points, "chat", "ttft_p95_ms")
    tput = series(points, "chat", "output_tok_s")
    good = series(points, "chat", "goodput_rps")
    if not ttft:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.6), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.70, bottom=0.17, wspace=0.3)
    finite = [m for v in ttft.values() for _, m, _, hi in v for m in (m, hi) if m not in (None, math.inf)]
    ceiling = max(finite) * 2 if finite else 1e4
    line_panel(a1, {k: [(r, m / 1000 if m not in (None, math.inf) else m, lo / 1000 if lo != math.inf else lo,
                         hi / 1000 if hi != math.inf else hi) for r, m, lo, hi in v] for k, v in ttft.items()},
               "p95 time to first token (s)", log=True, ceiling=ceiling / 1000)  # fmt: skip
    a1.axhline(2.0, color=MUTED, lw=1, ls=":")
    a1.text(a1.get_xlim()[0], 2.0, " SLO 2 s", color=MUTED, fontsize=8, va="bottom")
    line_panel(a2, tput, "output tokens per second")
    rt = ratio_at_top(tput, "forge_cpp", "vllm_default")
    main = "Chat: p95 time to first token and throughput by offered load"
    if rt:
        main = f"Chat: Forge (C++/CUDA) gets {rt[1]:.0%} of vLLM's throughput at {rt[0]:.0f} req/s"
    title(fig, main, "p95 TTFT (left, log scale; hollow = requests left unfinished) and output tokens/s (right)")
    legend_top(fig, a1, 0.845)
    save(fig, "m4_chat_latency_throughput")

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.70, bottom=0.17)
    line_panel(ax, good, "goodput (requests/s within the SLO)")
    ax.plot(ax.get_xlim(), ax.get_xlim(), color=MUTED, lw=1, ls=":", zorder=1)
    best = {e: max(m for _, m, _, _ in v if m is not None) for e, v in good.items()}
    lead = max(best, key=best.get)
    main = f"Goodput peaks at {best[lead]:.1f} req/s for {SHORT[lead]}"
    if "forge_cpp" in best and lead != "forge_cpp":
        main += f" and {best['forge_cpp']:.1f} req/s for Forge (C++/CUDA)"
    title(fig, main, "Requests per second with TTFT <= 2 s and TPOT <= 100 ms; dotted = every offered request met it")
    legend_top(fig, ax, 0.845)
    save(fig, "m4_chat_goodput")


def chart_workloads(points) -> None:
    """p95 TTFT per workload and level, one group per (workload, level), one bar per engine."""
    groups = []
    for wl in ("shared_prefix", "no_sharing", "long_prompt", "mixed_lanes"):
        levels = sorted({p["multiple_of_c"] for p in points if p["workload"] == wl and not p["natural_stop"]})
        groups += [(wl, lv) for lv in levels]
    if not groups:
        return
    engines = [e for e in STYLE if any(p["engine"] == e for p in points)]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.68, bottom=0.2)
    w = 0.8 / len(engines)
    ys_by: dict[str, list[float]] = {}
    for i, eng in enumerate(engines):
        xs, ys = [], []
        for g, (wl, lv) in enumerate(groups):
            p = next((p for p in points if (p["engine"], p["workload"], p["multiple_of_c"], p["lane"]) ==
                      (eng, wl, lv, "interactive") and not p["natural_stop"]), None)  # fmt: skip
            v = val(p["ttft_p95_ms"]) if p else None
            if v is not None:
                xs.append(g + (i - (len(engines) - 1) / 2) * w)
                ys.append(v / 1000)
        ys_by[eng] = ys
        st = STYLE[eng]
        finite = [(x, y) for x, y in zip(xs, ys, strict=True) if y != math.inf]
        if finite:
            ax.bar([x for x, _ in finite], [y for _, y in finite], width=w * 0.9, color=st["color"],
                   label=st["label"], edgecolor=PANEL, linewidth=1)  # fmt: skip
        for x, y in zip(xs, ys, strict=True):
            if y == math.inf:
                ax.text(
                    x,
                    0.02,
                    "DNF",
                    rotation=90,
                    color=st["color"],
                    fontsize=7,
                    ha="center",
                    va="bottom",
                    transform=ax.get_xaxis_transform(),
                )  # just inside the plot, whatever the y range
    ax.set_yscale("log")
    ax.axhline(2.0, color=MUTED, lw=1, ls=":")
    # two-level x axis: the load level under each group, the workload name once under its groups
    ax.set_xticks(range(len(groups)), [f"{lv}C" for _, lv in groups], fontsize=8)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    start = 0
    for g in range(1, len(groups) + 1):
        if g == len(groups) or groups[g][0] != groups[start][0]:
            mid = (start + g - 1) / 2
            ax.text(mid, -0.13, groups[start][0].replace("_", " "), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, color=TEXT)  # fmt: skip
            if g < len(groups):
                ax.axvline(g - 0.5, color=MUTED, lw=0.8, alpha=0.5)
            start = g
    ax.set_ylabel("p95 TTFT (s, log)")
    legend_top(fig, ax, 0.80)
    misses = {e: sum(1 for y in ys_by[e] if y > 2.0) for e in ys_by}
    n = len(groups)
    main = f"Forge (C++/CUDA) misses the 2 s p95 TTFT target at {misses.get('forge_cpp', 0)} of {n} points"
    if "vllm_default" in misses:
        main += f", vLLM at {misses['vllm_default']}"
    others = ", ".join(f"{SHORT[e]} {misses[e]}" for e in misses if e not in ("forge_cpp", "vllm_default"))
    title(fig, main, f"By workload and load (C = vLLM's capacity); DNF = unfinished. Misses: {others}")
    save(fig, "m4_workloads_ttft")


def lane_point(points, engine: str, level: float, lane: str):
    return next((p for p in points if (p["engine"], p["workload"], p["multiple_of_c"], p["lane"]) ==
                 (engine, "mixed_lanes", level, lane) and not p["natural_stop"]), None)  # fmt: skip


def chart_lanes(points) -> None:
    """Chart 8 (docs/METHOD.md, section 7): interactive p95 TTFT and the batch job's throughput, lanes on vs off."""
    on, off = "forge_cpp", "forge_cpp__no_lanes"
    levels = sorted({p["multiple_of_c"] for p in points if p["workload"] == "mixed_lanes" and p["engine"] == off})
    levels = [lv for lv in levels if lane_point(points, on, lv, "interactive")]
    if not levels:
        return
    color = STYLE[on]["color"]
    looks = {on: dict(color=color, edgecolor=PANEL, label="lanes on"),
             off: dict(color=PANEL, edgecolor=color, hatch="////", label="lanes off (no lane sent)")}  # fmt: skip
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.2), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.72, bottom=0.2, wspace=0.35)
    w = 0.38
    vals: dict[tuple, float | None] = {}
    for ax, lane, metric, scale in ((a1, "interactive", "ttft_p95_ms", 1000), (a2, "batch", "output_tok_s", 1)):
        for i, eng in enumerate((on, off)):
            for g, lv in enumerate(levels):
                p = lane_point(points, eng, lv, lane)
                v = val(p[metric]) if p and p[metric] is not None else None
                vals[(eng, lv, lane)] = v
                if v is None or v == math.inf:
                    continue
                lo, hi = val(p[metric], "min"), val(p[metric], "max")
                x = g + (i - 0.5) * w
                look = looks[eng] if g == 0 else {k: x for k, x in looks[eng].items() if k != "label"}
                ax.bar(x, v / scale, width=w * 0.92, linewidth=1.2, **look)
                if hi != math.inf:
                    ax.errorbar(x, v / scale, yerr=[[(v - lo) / scale], [(hi - v) / scale]], color=MUTED, lw=1,
                                capsize=3)  # fmt: skip
                label_y = (hi if hi != math.inf else v) / scale  # above the error bar
                ax.annotate(f"{v / scale:.2f}" if scale > 1 else f"{v:.0f}", (x, label_y), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=8, color=TEXT, zorder=5,
                            fontfamily=mono()["family"],
                            bbox=dict(boxstyle="square,pad=0.15", fc=PANEL, ec="none"))  # fmt: skip
        ax.set_xticks(range(len(levels)), [f"{lv}C" for lv in levels])
        ax.set_xlabel("chat load (C = vLLM's chat capacity)")
    a1.set_ylabel("interactive p95 TTFT (s)")
    a1.axhline(2.0, color=MUTED, lw=1, ls=":")
    a2.set_ylabel("batch job output tokens/s")
    a1.set_ylim(0, max(2.3, a1.get_ylim()[1]))
    a2.set_ylim(0, a2.get_ylim()[1] * 1.08)
    fig.legend(*a1.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.06, 0.86), ncol=2, fontsize=9)
    top = levels[-1]
    t_on, t_off = vals.get((on, top, "interactive")), vals.get((off, top, "interactive"))
    b_on, b_off = vals.get((on, top, "batch")), vals.get((off, top, "batch"))
    main, sub = "Priority lanes: interactive TTFT with and without lanes", ""
    if t_on and t_off and math.inf not in (t_on, t_off):
        main = f"Interactive p95 TTFT at {top}C: {t_on / 1000:.2f} s with lanes, {t_off / 1000:.2f} s without"
        if abs(t_on / t_off - 1) < 0.1:
            main = f"Lanes barely change interactive p95 TTFT at {top}C: {t_on / 1000:.2f} s vs {t_off / 1000:.2f} s"
    if b_on and b_off:
        sub = f"Batch job throughput with lanes: {b_on / b_off - 1:+.0%}. "
    title(fig, main, sub + "Chat traffic over a batch job of 16 requests.",
          "RTX 5080 16 GB, Qwen3-8B FP8-dynamic, Forge C++/CUDA; median of 3 runs, bars = min to max; "
          "dotted = 2 s target; C = 19.2 req/s")  # fmt: skip
    save(fig, "lanes_ttft_batch")


def chart_ablation(points) -> None:
    """Chart 4: one feature off at a time, each frozen point's metric as a factor vs the full engine."""
    factors = R.ablation_factors(points)
    if not factors:
        return
    engines = [e for e in R.FEATURES if any((e, j) in factors for j in range(len(R.ABLATION_POINTS)))]
    fig, axes = plt.subplots(1, len(R.ABLATION_POINTS), figsize=(11, 5.4), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.74, bottom=0.15, wspace=0.12)
    finite = [v[k] for v in factors.values() if v != "dnf" for k in range(3)]
    lo, hi = min(0.8, min(finite) / 1.15), max(1.25, max(finite) * 3.2)  # room for the label after the largest bar
    runs = sorted({p["output_tok_s"]["n"] for p in points if p["engine"] in R.FEATURES and p["output_tok_s"]})
    helps, costs = STYLE["forge_cpp"]["color"], STYLE["forge_py"]["color"]
    y = list(range(len(engines)))[::-1]
    for j, ax in enumerate(axes):
        for yi, eng in zip(y, engines, strict=True):
            v = factors.get((eng, j))
            if v is None:
                ax.text(1, yi, "not run", ha="center", va="center", fontsize=7.5, color=MUTED)
                continue
            if v == "dnf":
                ax.text(1.02, yi, "did not finish", ha="left", va="center", fontsize=7.5, color=TEXT)
                continue
            fac, flo, fhi = v
            ax.barh(yi, fac - 1, left=1, height=0.62, color=helps if fac >= 1 else costs, edgecolor=PANEL, lw=1)
            ax.errorbar(fac, yi, xerr=[[fac - flo], [fhi - fac]], color=MUTED, lw=0.9, capsize=2)
            pct = round(100 * (fac - 1))
            text = f"{fac:.2f}x" if fac >= 1.995 or fac < 0.5 else (f"{pct:+d}%" if pct else "0%")
            # labels always right of the 1x line, so a bar to the left never pushes text into the axis labels
            ax.annotate(text, (max(fhi, fac, 1.0), yi), xytext=(3, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=7.5, color=TEXT, fontfamily=mono()["family"])  # fmt: skip
        ax.axvline(1, color=TEXT, lw=1)
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(R.ABLATION_POINTS[j][4], fontsize=9.5, color=TEXT, loc="left")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y, [R.FEATURES[e] for e in engines], fontsize=9)
    best = max(((v[0], e, j) for (e, j), v in factors.items() if v != "dnf"), default=None)
    main = "One feature off at a time: what each part of the C++/CUDA engine is worth"
    if best:
        fac, eng, j = best
        what = R.ABLATION_POINTS[j][4].replace("\n", " ")
        main = f"Without {R.FEATURES[eng].replace(' (all)', '')}, {what} is {fac:.1f}x worse: the largest single effect"
    if runs == [1]:
        run_text = "one run per configuration so far"
    else:
        run_text = f"median of {'/'.join(map(str, runs))} runs, whiskers = min to max with the feature off"
    title(
        fig,
        main,
        "Factor vs the full engine. Right of the line: worse with the feature off (the feature helps); "
        "left: better off (the feature costs).",
        f"RTX 5080 16 GB, Qwen3-8B FP8-dynamic, Forge C++/CUDA; {run_text}; log axis",
    )
    save(fig, "ablation")


def chart_host(path: Path) -> None:
    """Host time per scheduler step and per KV call, Python reference vs C++ (results/host_overhead.json)."""
    h = json.loads(path.read_text())
    py, cpp = STYLE["forge_py"]["color"], STYLE["forge_cpp"]["color"]
    steps = h["scheduler_us_per_step"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 4.2), dpi=200, gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.2, right=0.95, top=0.76, bottom=0.24, wspace=0.75)

    # left: one scheduler step (schedule + update), bars from zero, values written at the bar ends
    rows = [("Python scheduler\n+ Python KV", steps["python"], py),
            ("Python scheduler\n+ C++ KV", steps["cpp-kv"], MUTED),
            ("C++ scheduler\n+ C++ KV", steps["cpp"], cpp)]  # fmt: skip
    y = list(range(len(rows)))[::-1]
    a1.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.55, edgecolor=PANEL, linewidth=2)
    for yi, (_, v, _) in zip(y, rows, strict=True):
        a1.text(v + 8, yi, f"{v:.0f} µs", va="center", fontsize=10, color=TEXT, **mono())
    a1.set_yticks(y, [r[0] for r in rows])
    a1.set_xlim(0, steps["python"] * 1.3)
    a1.set_xlabel("µs per step")
    a1.set_axisbelow(True)
    a1.grid(axis="y", visible=False)
    a1.set_title("Scheduler step", loc="left", color=TEXT)

    # right: per KV call, dot plot on a log axis (dots, not bars, because the axis does not start at zero)
    kv = h["kv_us_per_call"]
    ops = sorted(kv["python"], key=lambda o: kv["python"][o])
    for i, op in enumerate(ops):
        a2.plot([kv["cpp"][op], kv["python"][op]], [i, i], color=BORDER, linewidth=2, zorder=1)
        a2.scatter(kv["python"][op], i, s=60, color=py, marker="v", zorder=3, edgecolors=PANEL, linewidths=1.5)
        a2.scatter(kv["cpp"][op], i, s=60, color=cpp, marker="o", zorder=3, edgecolors=PANEL, linewidths=1.5)
    a2.set_xscale("log")
    a2.set_yticks(range(len(ops)), ops)
    a2.set_xlabel("µs per call (log scale)")
    a2.set_axisbelow(True)
    a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a2.grid(axis="y", visible=False)
    a2.set_title("KV cache manager calls", loc="left", color=TEXT)
    a2.scatter([], [], s=60, color=py, marker="v", label="Python")
    a2.scatter([], [], s=60, color=cpp, marker="o", label="C++")
    a2.legend(loc="lower right", fontsize=9, labelcolor=MUTED)

    speedup = steps["python"] / steps["cpp"]
    fig.text(0.03, 0.95, f"The C++ host core needs {speedup:.0f}x less CPU time per step than Python",
             fontsize=15, fontweight="semibold", color=TEXT, va="top")  # fmt: skip
    fig.text(0.03, 0.885, f"{steps['python']:.0f} µs vs {steps['cpp']:.0f} µs per scheduler step; the prefix-cache "
             f"lookup alone drops from {kv['python']['lookup']:.0f} µs to {kv['cpp']['lookup']:.1f} µs",
             fontsize=11, color=MUTED, va="top")  # fmt: skip
    c = h["scheduler_config"]
    fig.text(0.03, 0.02, f"Replayed scheduler workload, {h['steps_per_repeat']:,} steps, median of {h['repeats']} "
             f"repeats. Engine sizes: {c['num_blocks']:,} KV blocks of {c['block_size']} tokens,\n"
             f"{c['max_batched_tokens']:,}-token step budget, {c['max_seqs']} sequences. Host CPU time only "
             "(no GPU work).", fontsize=8.5, color=MUTED, linespacing=1.5)  # fmt: skip
    save(fig, "host_overhead")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.charts")
    p.add_argument("--suite", default="m4")
    p.add_argument("--only", choices=["suite", "host", "ablation"], help="draw one group of charts")
    a = p.parse_args(argv)
    setup()
    ablation = REPO / "results" / "m9_ablation_points.json"
    if a.only in (None, "ablation") and ablation.exists():
        chart_ablation(json.loads(ablation.read_text()))
        if a.only == "ablation":
            return
    if a.only in (None, "suite"):
        points = json.loads((REPO / "results" / f"{a.suite}_points.json").read_text())
        chart_chat(points)
        chart_workloads(points)
        chart_lanes(points)
    host = REPO / "results" / "host_overhead.json"
    if a.only in (None, "host") and host.exists():
        chart_host(host)
    print("charts in", OUT)


if __name__ == "__main__":
    main()
