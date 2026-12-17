"""The GitHub social preview image (1280x640): logo, name, one-line pitch and three numbers from the results.

    python -m bench.social_preview      (in the dev container; fonts from /cache/fonts)

Every number is read from results/, none typed. Writes assets/social_preview.png.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from bench.charts import REPO, setup

BG, PANEL, BORDER, TEXT, MUTED, ACCENT = "#0B0F17", "#131A26", "#1F2937", "#E5E7EB", "#9CA3AF", "#818CF8"
RESULTS = REPO / "results"
# The logo (site/logo.svg) on its 32x32 grid: (x, y, size, color, alpha), y measured from the top.
LOGO = [(13, 2, 6, ACCENT, 1), (13, 24, 6, ACCENT, 1), (2, 13, 6, ACCENT, 1), (24, 13, 6, ACCENT, 1),
        (12, 12, 8, TEXT, 1), (6, 6, 4, ACCENT, 0.55), (22, 22, 4, ACCENT, 0.55)]  # fmt: skip


def numbers() -> list[tuple[str, str]]:
    points = json.loads((RESULTS / "m4_points.json").read_text())
    batch = {p["engine"]: p["output_tok_s"]["median"] for p in points if p["workload"] == "batch"}
    host = json.loads((RESULTS / "host_overhead.json").read_text())["scheduler_us_per_step"]
    l3 = json.loads((RESULTS / "l3_engine_report.json").read_text())
    full = next(r for r in l3["runs"] if r["model"] == "qwen3-8b-fp8" and r["path"] == "full")["vs_reference"]
    limit = l3["thresholds"]["fp8"]["top1_disagree_pct_max"]
    cpu = f"less CPU per scheduler step\nC++ {host['cpp']:.0f} µs, Python {host['python']:.0f} µs"
    tok = f"output tokens/s, batch\n(vLLM {batch['vllm_default']:,.0f}, llama.cpp {batch['llamacpp']:,.0f})"
    agree = f"top-1 disagreement with\ntransformers (limit {limit:.1f}%)"
    return [
        (f"{host['python'] / host['cpp']:.0f}x", cpu),
        (f"{batch['forge_cpp']:,.0f}", tok),
        (f"{full['top1_disagree_pct']:.1f}%", agree),
    ]


def main() -> None:
    setup()
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1280)
    ax.set_ylim(640, 0)
    ax.axis("off")
    scale, x0, y0 = 3.0, 80, 70
    for x, y, s, color, alpha in LOGO:
        ax.add_patch(FancyBboxPatch((x0 + x * scale, y0 + y * scale), s * scale, s * scale,
                                    boxstyle=f"round,pad=0,rounding_size={s * scale * 0.2}", fc=color, ec="none",
                                    alpha=alpha))  # fmt: skip
    ax.text(200, 118, "Forge", color=TEXT, fontsize=54, fontweight=600, va="center")
    ax.text(80, 228, "An LLM inference server with a C++ core and its own CUDA kernels", color=TEXT, fontsize=25)
    ax.text(80, 272, "Qwen3-8B FP8 on one RTX 5080, measured against vLLM and llama.cpp; it explains every request",
            color=MUTED, fontsize=17)  # fmt: skip
    for i, (big, small) in enumerate(numbers()):
        left = 80 + i * 380
        ax.add_patch(FancyBboxPatch((left, 340), 350, 210, boxstyle="round,pad=0,rounding_size=14", fc=PANEL,
                                    ec=BORDER, lw=1.5))  # fmt: skip
        ax.text(left + 28, 410, big, color=ACCENT, fontsize=46, fontweight=600, va="center")
        ax.text(left + 28, 495, small, color=MUTED, fontsize=15, va="center", linespacing=1.4)
    out = REPO / "assets" / "social_preview.png"
    fig.savefig(out, facecolor=BG, metadata={"Software": None})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
