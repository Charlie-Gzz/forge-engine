"""Write results/l3_engine_report.json: L3 numbers for the paged reference engine.

python -m tests.model.report_engine_l3
"""

from __future__ import annotations

import datetime as dt
import json

import torch

from tests.model import engine_l3, l3, refs

RUNS = [
    ("qwen3-0.6b", "fp32"),
    ("qwen3-1.7b", "fp32"),
    ("qwen3-0.6b", "bf16"),
    ("qwen3-1.7b", "bf16"),
    ("qwen3-8b-fp8", "fp8"),
]


def main() -> None:
    rows = []
    for (model_key, mode), path in [(run, path) for path in engine_l3.PATHS for run in RUNS]:
        r = engine_l3.evaluate(model_key, mode, path=path)
        if mode == "fp32":
            g = r["engine_greedy"]
            r["pass"] = g["identical"] == g["prompts"] and r["vs_reference"]["top1_disagree_pct"] == 0.0
        else:
            r["pass"] = l3.passes(r["vs_reference"], mode) and l3.passes(r["batch_invariance"], mode)
        rows.append(r)
        print(json.dumps(r))
    out = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "torch": torch.__version__,
        "engine": "paged KV, block size 16, chunked prefill; paths: " + ", ".join(engine_l3.PATHS),
        "thresholds": {m: l3.thresholds(m) for m in ("bf16", "fp8")},
        "runs": rows,
    }
    (refs.REPO / "results" / "l3_engine_report.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
