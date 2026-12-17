"""Write results/l4_report.json: the L4 stress runs (CPU tiny model and GPU Qwen3-0.6B BF16).

python -m tests.stress.report_l4
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import torch

from tests.model import l3
from tests.stress import l4, test_l4_cpu, test_l4_gpu
from tests.tiny import tiny_model

REPO = Path(__file__).resolve().parents[2]


def cpu_run() -> dict:
    model = tiny_model(seed=0)
    w = test_l4_cpu.workload(seed=1, requests=test_l4_cpu.REQUESTS)
    r = l4.run(model, w)
    l4.check_clean(w, r)
    mismatched = 0
    for rid, spec in r.specs.items():
        expected, _ = l4.solo(model, w, spec)
        got = r.outputs[rid]
        mismatched += got != expected[: len(got)] or (r.status[rid].name == "FINISHED" and got != expected)
    return {"model": "tiny random Qwen3 (fp32, CPU)", "requests": len(r.specs), "rejected": len(r.rejected),
            "stats": r.stats, "outputs_differing_from_solo": mismatched}  # fmt: skip


def gpu_run() -> dict:
    torch.backends.cuda.matmul.allow_tf32 = False
    model = l3.load_forge("qwen3-0.6b", "bf16")
    w = test_l4_gpu.workload(seed=3, requests=test_l4_gpu.REQUESTS)
    compare = test_l4_gpu.SoloComparison(model)
    r = l4.run(model, w, on_done=compare)
    l4.check_clean(w, r)
    m = compare.metrics()
    return {"model": "qwen3-0.6b (bf16, GPU)", "requests": len(r.specs), "rejected": len(r.rejected),
            "stats": r.stats, "vs_solo": m, "pass": l3.passes(m, "bf16")}  # fmt: skip


def main() -> None:
    out = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "torch": torch.__version__,
        "cpu": cpu_run(),
        "gpu": gpu_run() if torch.cuda.is_available() else None,
        "bf16_thresholds": l3.thresholds("bf16"),
    }
    print(json.dumps(out, indent=2))
    (REPO / "results" / "l4_report.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
