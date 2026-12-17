"""Write site/results.html from the result files (every number on the page is computed here, none typed).

    python -m bench.site_results

Reads results/m4_points.json (the frozen suite), results/m9_ablation_points.json and
results/host_overhead.json when present, copies the charts it shows from assets/charts/ to site/charts/,
and fills one section per chart with a sentence computed from the same numbers the chart draws.
"""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

from bench import report as R

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "site"
CHARTS = REPO / "assets" / "charts"
NAMES = {"forge_cpp": "Forge (C++/CUDA)", "forge_py": "Forge (Python reference)",
         "vllm_default": "vLLM 0.34 (defaults)", "vllm_matched": "vLLM 0.34 (Forge's limits)",
         "llamacpp": "llama.cpp (Q8_0)"}  # fmt: skip
SETUP = ("One RTX 5080 (16 GB), Qwen3-8B FP8-dynamic (llama.cpp: Q8_0), every engine with the same 8,192-token "
         "context and 20,992 KV tokens, the same prompts and arrival times, median of 3 runs.")  # fmt: skip


def point(points: list[dict], engine: str, workload: str, mult: float, lane: str = "interactive") -> dict | None:
    return next((p for p in points if p["engine"] == engine and p["workload"] == workload and p["lane"] == lane
                 and p["multiple_of_c"] == mult and not p["natural_stop"]), None)  # fmt: skip


def med(p: dict | None, metric: str) -> float | None:
    return R.get(p[metric], ("median",)) if p and p.get(metric) else None


def chat_levels(points: list[dict]) -> list[float]:
    return sorted({p["multiple_of_c"] for p in points if p["workload"] == "chat" and p["engine"] == "forge_cpp"})


def headline(points: list[dict]) -> list[tuple[str, str]]:
    """(label, value) tiles: Forge C++/CUDA next to vLLM on the chat workload."""
    levels = chat_levels(points)
    tiles = []
    best = {e: max((med(point(points, e, "chat", m), "goodput_rps") or 0) for m in levels)
            for e in ("forge_cpp", "vllm_default")}  # fmt: skip
    goodput = f"{best['forge_cpp']:.1f} vs {best['vllm_default']:.1f} req/s"
    tiles.append(("Peak goodput, Forge C++/CUDA vs vLLM", goodput))
    top = max(m for m in levels if med(point(points, "forge_cpp", "chat", m), "output_tok_s"))
    f, v = (med(point(points, e, "chat", top), "output_tok_s") for e in ("forge_cpp", "vllm_default"))
    if f and v:
        tiles.append((f"Throughput at {top}C, Forge vs vLLM", f"{f:,.0f} vs {v:,.0f} tok/s"))
    light = min(levels)
    f, v = (med(point(points, e, "chat", light), "ttft_p95_ms") for e in ("forge_cpp", "vllm_default"))
    if f and v:
        tiles.append((f"p95 TTFT at {light}C, Forge vs vLLM", f"{f:,.0f} vs {v:,.0f} ms"))
    f, p = (med(point(points, e, "chat", top), "output_tok_s") for e in ("forge_cpp", "forge_py"))
    if f and p:
        tiles.append((f"C++/CUDA path vs Python reference at {top}C", f"{f / p:.1f}x the tokens/s"))
    return tiles


def verdict(points: list[dict]) -> str:
    """Where vLLM's chat p95 TTFT is more than 10% lower than Forge C++/CUDA's, and where it is not."""
    behind, close = [], []
    for m in chat_levels(points):
        f, v = (med(point(points, e, "chat", m), "ttft_p95_ms") for e in ("forge_cpp", "vllm_default"))
        if f is None or v is None:
            continue
        (behind if f > 1.1 * v else close).append(f"{m}C")
    out = f"Chat p95 TTFT: vLLM is more than 10% faster at {len(behind)} of {len(behind) + len(close)} load levels"
    out += f" ({', '.join(behind)})" if behind else ""
    out += f"; Forge (C++/CUDA) is faster or within 10% at {', '.join(close)}." if close else "."
    return out


def chat_table(points: list[dict]) -> str:
    """Every engine at every chat level: p95 TTFT, p95 ITL, output tok/s, goodput (medians of 3 runs)."""
    rows = []
    for e in NAMES:
        for m in chat_levels(points):
            p = point(points, e, "chat", m)
            if not p:
                continue
            cells = []
            for metric, fmt in (("ttft_p95_ms", "{:,.0f}"), ("itl_p95_ms", "{:,.1f}"), ("output_tok_s", "{:,.0f}"),
                                ("goodput_rps", "{:.2f}")):  # fmt: skip
                x = med(p, metric)
                cells.append("did not finish" if x == R.INF else "-" if x is None else fmt.format(x))
            rows.append(f"<tr><td>{html.escape(NAMES[e])}</td><td>{m}C ({p['rate_rps']:.2f} req/s)</td>"
                        + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")  # fmt: skip
    head = ("<tr><th>engine</th><th>load</th><th>p95 TTFT (ms)</th><th>p95 ITL (ms)</th><th>output tok/s</th>"
            "<th>goodput (req/s)</th></tr>")  # fmt: skip
    return f"<table>{head}{''.join(rows)}</table>"


def figure(name: str, caption: str) -> str:
    src = CHARTS / f"{name}.svg"
    if not src.exists():
        return ""
    (SITE / "charts").mkdir(exist_ok=True)
    shutil.copy(src, SITE / "charts" / src.name)
    return (f'<figure class="panel wide"><img src="charts/{src.name}" alt="{html.escape(caption)}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")  # fmt: skip


def page(points: list[dict], host: dict | None, ablation: list[dict] | None) -> str:
    tiles = "".join(f'<div class="tile"><div class="label">{html.escape(k)}</div><div class="value">{html.escape(v)}'
                    "</div></div>" for k, v in headline(points))  # fmt: skip
    sections = [
        figure(
            "m4_chat_latency_throughput",
            "Chat workload: p95 time to first token (log scale) and output "
            "tokens per second by offered load, five engines.",
        ),
        figure(
            "m4_chat_goodput",
            "Goodput: requests per second that met the SLO (TTFT at most 2 s, time per output token at most 100 ms).",
        ),
        figure(
            "m4_workloads_ttft",
            "p95 time to first token on the other workloads (shared prefix, no sharing, long prompt) by load level.",
        ),
    ]
    if host:
        s = host["scheduler_us_per_step"]
        sections.append(figure("host_overhead", f"Host CPU time per scheduler step: {s['python']:.0f} µs in Python, "
                               f"{s['cpp']:.0f} µs in C++ ({s['python'] / s['cpp']:.0f}x less)."))  # fmt: skip
    if ablation:
        sections.append(figure("ablation", "One feature switched off at a time, five benchmark points: how much worse "
                               "(or better) the engine is without it."))  # fmt: skip
    sections.append(figure("lanes_ttft_batch", "Priority lanes: interactive p95 TTFT and batch-job throughput, "
                           "with and without lanes, under mixed load."))  # fmt: skip
    # Charts from the later measurements; each chart's title states its result.
    sections += [
        figure("prefix_cache", "Prefix caching: p95 time to first token with a shared system prompt and without."),
        figure("correctness", "Correctness: top-1 disagreement and KL against transformers, with the frozen limits."),
        figure("kernels", "Forge's CUDA kernels against the card's peak bandwidth or compute, CUTLASS and cuBLAS."),
        figure(
            "speculative",
            "Speculative decoding by load, at the same KV cache size, and the first run that did not fit in memory.",
        ),  # fmt: skip
        figure("energy", "GPU board energy per output token by load, every engine."),
        figure("tensor_parallel", "Tensor parallelism on two L4 GPUs: speedup of TP=2 over TP=1 per step type."),
    ]
    body = "\n".join(s for s in sections if s)
    return TEMPLATE.format(setup=html.escape(SETUP), verdict=html.escape(verdict(points)), tiles=tiles, figures=body,
                           table=chat_table(points))  # fmt: skip


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Forge: results</title>
  <link rel="icon" href="logo.svg" type="image/svg+xml">
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header class="top">
    <img src="logo.svg" width="28" height="28" alt="">
    <h1>Forge</h1>
    <span class="sub">results</span>
    <nav>
      <a href="index.html">Replay</a>
      <a href="results.html" aria-current="page">Results</a>
      <a href="how.html">How it works</a>
    </nav>
  </header>
  <main>
    <p class="blurb">{setup} {verdict}</p>
    <div class="tiles">{tiles}</div>
    <div class="grid">
{figures}
    </div>
    <details class="table" open>
      <summary>Chat workload, every engine and load level</summary>
      {table}
    </details>
  </main>
  <footer>Generated by bench/site_results.py from the result files in results/. Method: load levels are multiples
  of C, vLLM's chat capacity on this card; SLO: p95 TTFT at most 2 s and time per output token at most 100 ms.
  </footer>
</body>
</html>
"""


def main() -> None:
    points = json.loads((REPO / "results" / "m4_points.json").read_text())
    host_file, abl_file = REPO / "results" / "host_overhead.json", REPO / "results" / "m9_ablation_points.json"
    host = json.loads(host_file.read_text()) if host_file.exists() else None
    ablation = json.loads(abl_file.read_text()) if abl_file.exists() else None
    (SITE / "results.html").write_text(page(points, host, ablation), encoding="utf-8")
    print("wrote", SITE / "results.html")


if __name__ == "__main__":
    main()
