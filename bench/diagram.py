"""Architecture diagram: assets/architecture.png (2,200 px wide) and .svg, drawn with matplotlib so it shares
the charts' fonts and colors.

    python -m bench.diagram      (in the dev container; fonts from /cache/fonts)

Layers are told apart by a text tag in every box header (Python, C++, CUDA), not by color alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from bench.charts import BG, BORDER, MUTED, PANEL, STYLE, TEXT, mono, setup

OUT = Path(__file__).resolve().parents[1] / "assets"
ACCENT = STYLE["forge_cpp"]["color"]
TAG = {"Python": BORDER, "C++": ACCENT, "CUDA": ACCENT, "GPU": BORDER, "": BORDER}


def box(ax, x, y, w, h, title, lines=(), tag="", fill=PANEL, size=9.5):
    """A rounded panel: title (and its layer tag) at the top, one item per line below."""
    edge = TAG[tag]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge,
                                lw=1.6 if tag in ("C++", "CUDA") else 1.0))  # fmt: skip
    ax.text(x + 1.2, y + h - 1.6, title, fontsize=size + 1, fontweight="semibold", color=TEXT, va="top")
    if tag:
        ax.text(x + w - 1.2, y + h - 1.6, tag, fontsize=size - 1, color=ACCENT if tag in ("C++", "CUDA") else MUTED,
                va="top", ha="right", fontfamily=mono()["family"])  # fmt: skip
    for i, line in enumerate(lines):
        ax.text(x + 1.2, y + h - 5.0 - 2.6 * i, line, fontsize=size - 0.5, color=MUTED, va="top")


def arrow(ax, a, b, label="", dy=0.8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, label, fontsize=8, color=MUTED, ha="center")


def main() -> None:
    setup()
    fig = plt.figure(figsize=(11, 6.2), dpi=200)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 62)
    ax.axis("off")
    ax.text(3, 59.5, "Forge: one request's path", fontsize=14, fontweight="semibold", color=TEXT, va="top")
    ax.text(3, 56.2, "An OpenAI-compatible server; the per-step decisions run in C++, the GPU work in Forge's "
            "own CUDA kernels.", fontsize=10, color=MUTED, va="top")  # fmt: skip

    box(ax, 3, 36, 14, 14, "Client", ["OpenAI SDK, curl,", "Bulwark, Switchyard"])
    box(ax, 21, 32, 22, 18, "API process", ["FastAPI: chat and completions", "streaming (SSE), JSON schema",
                                            "/metrics, /forge/events"], tag="Python")  # fmt: skip
    arrow(ax, (17, 43), (21, 43), "HTTP", dy=1.0)

    # engine process: the big panel
    ax.add_patch(FancyBboxPatch((47, 4), 60, 46, boxstyle="round,pad=0,rounding_size=1.5", fc=BG, ec=BORDER,
                                lw=1.0, ls="--"))  # fmt: skip
    ax.text(48.5, 48.6, "Engine process", fontsize=10.5, fontweight="semibold", color=TEXT, va="top")
    arrow(ax, (43, 41), (49, 41), "requests", dy=1.0)
    arrow(ax, (49, 37), (43, 37), "tokens", dy=-2.4)
    box(ax, 49, 36, 56, 9.5, "Engine loop: schedule, run the model, sample, update",
        ["speculative decoding (Qwen3-0.6B draft), structured output masks"], tag="Python")  # fmt: skip

    box(ax, 49, 15, 26, 19, "Host core (forge._core)", ["scheduler: batching, chunked", "prefill, lanes, pauses",
                                                         "KV cache manager + prefix cache", "event ring (glass box)",
                                                         "grammar engine (xgrammar)"], tag="C++")  # fmt: skip
    box(ax, 77, 15, 28, 19, "Kernels (torch.ops.forge)", ["RMSNorm, QK-norm + RoPE, SiLU", "paged decode attention",
                                                          "prefill attention (tensor cores)",
                                                          "FP8 GEMM (own) + CUTLASS (prefill)",
                                                          "sampler, verify, token mask"], tag="CUDA")  # fmt: skip
    arrow(ax, (62, 36), (62, 34))
    arrow(ax, (91, 36), (91, 34))
    box(ax, 49, 5.5, 56, 7.8, "GPU memory", ["FP8 weights, paged KV cache (blocks of 16 tokens), CUDA graphs"],
        tag="GPU")  # fmt: skip
    arrow(ax, (91, 15), (91, 13.3))

    box(ax, 3, 10, 40, 16.5, "Watching it", ["glass box: why each request waited (events)",
                                             "replay page: queue, prefill, decode, KV blocks",
                                             "energy meter: joules per request (NVML)",
                                             "Prometheus metrics, Fallwatch rules"], tag="")  # fmt: skip
    arrow(ax, (49, 20), (43, 20), "events", dy=1.0)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "architecture.png", dpi=200)
    fig.savefig(OUT / "architecture.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
