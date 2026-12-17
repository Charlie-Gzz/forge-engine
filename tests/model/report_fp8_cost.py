"""How much FP8 changes the model: Forge FP8 (Qwen3-8B-FP8-dynamic) vs transformers BF16 Qwen3-8B.

This is a reported number, not a pass/fail test (docs/METHOD.md, section 1). The BF16 reference runs with
part of its weights offloaded to CPU, since 15.3 GiB does not fit next to the desktop on 16 GB.

    python -m tests.model.report_fp8_cost
"""

from __future__ import annotations

import datetime as dt
import json

import torch

from tests.model import golden, l3, refs


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = refs.reference("qwen3-8b", "bf16")
    rows = {}
    for fp8_mode in ("scaled_mm", "reference"):
        model = l3.load_forge("qwen3-8b-fp8", "fp8", fp8_mode)
        ours = golden.scored_logits(l3.forge_logits_fn(model), ref, batch=1, device="cuda")
        rows[fp8_mode] = {"vs_bf16": golden.compare(ref.logits, ours), "greedy": l3.greedy_streams(model, ref)}
        print(fp8_mode, json.dumps(rows[fp8_mode]))
        del model
        refs.free_gpu()
    out = {
        "recorded_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference": "transformers Qwen/Qwen3-8B BF16 (CPU offload), greedy continuations, teacher forcing",
        "candidate": "Forge Qwen3-8B-FP8-dynamic",
        "runs": rows,
    }
    (refs.REPO / "results" / "l3_fp8_vs_bf16.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
