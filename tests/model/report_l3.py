"""Write results/l3_report.json: every L3 number for every model and mode, with pass/fail per check.

python -m tests.model.report_l3
"""

from __future__ import annotations

import datetime as dt
import json

import torch

from tests.model import l3, refs

RUNS = [
    ("qwen3-0.6b", "fp32", "scaled_mm"),
    ("qwen3-1.7b", "fp32", "scaled_mm"),
    ("qwen3-0.6b", "bf16", "scaled_mm"),
    ("qwen3-1.7b", "bf16", "scaled_mm"),
    ("qwen3-8b-fp8", "fp8", "scaled_mm"),
    ("qwen3-8b-fp8", "fp8", "reference"),
]


def main() -> None:
    rows = []
    for model_key, mode, fp8_mode in RUNS:
        r = l3.evaluate(model_key, mode, fp8_mode)
        if mode == "fp32":
            r["pass"] = r["greedy"]["identical"] == r["greedy"]["prompts"]
        else:
            r["pass"] = l3.passes(r["vs_reference"], mode) and l3.passes(r["batch_invariance"], mode)
        rows.append(r)
        print(json.dumps(r))
    out = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "torch": torch.__version__,
        "thresholds": {m: l3.thresholds(m) for m in ("bf16", "fp8")},
        "runs": rows,
    }
    (refs.REPO / "results" / "l3_report.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
