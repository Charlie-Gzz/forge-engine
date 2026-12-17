"""Tensor parallelism on the CPU: two gloo processes vs one process, on the tiny model.

fp32: the two halves add up to the same logits up to summation order, and greedy tokens are identical.
FP8: each rank quantizes its own slice of the row-parallel inputs, so logits move a little; the result must
stay within the frozen L3 FP8 thresholds (config/l3_thresholds.yaml), like any other FP8 path.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from forge.model.qwen3 import Qwen3
from forge.model.tiny import tiny_config, tiny_tensors
from forge.model.tp import local_config, shard_tensors
from tests.model import golden
from tests.model.tp_check import GREEDY_TOKENS, PROMPT, model_inputs

REPO = Path(__file__).resolve().parents[2]
CHECK = Path(__file__).with_name("tp_check.py")


def run_tp(mode: str, tmp_path: Path, world: int = 2) -> dict:
    out = tmp_path / f"tp_{mode}.pt"
    env = {**os.environ, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={world}",
           str(CHECK), str(out), mode]  # fmt: skip
    r = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return torch.load(out)


def one_process(mode: str) -> tuple[torch.Tensor, list[int]]:
    cfg, tensors, ids, positions = model_inputs(mode)
    model = Qwen3(cfg, tensors, torch.float32, fp8_mode="reference")
    return model.forward(ids, positions), model.generate_greedy(PROMPT, GREEDY_TOKENS)


def test_shards_put_back_together_give_the_full_weights():
    cfg = tiny_config()
    full = tiny_tensors(cfg)
    parts = [shard_tensors(full, rank, 2) for rank in range(2)]
    p = "model.layers.0"
    for name, dim in [(f"{p}.self_attn.q_proj.weight", 0), (f"{p}.self_attn.k_proj.weight", 0),
                      (f"{p}.mlp.up_proj.weight", 0), (f"{p}.self_attn.o_proj.weight", 1),
                      (f"{p}.mlp.down_proj.weight", 1)]:  # fmt: skip
        assert parts[0][name].shape[dim] == full[name].shape[dim] // 2
        assert torch.equal(torch.cat([parts[0][name], parts[1][name]], dim), full[name])
    for name in ["model.embed_tokens.weight", "lm_head.weight", f"{p}.input_layernorm.weight"]:
        assert parts[1][name] is full[name]


def test_fp8_scales_follow_the_output_rows():
    _, tensors, _, _ = model_inputs("fp8")
    p = "model.layers.1"
    part = shard_tensors(tensors, 1, 2)
    up, down = f"{p}.mlp.up_proj.weight_scale", f"{p}.mlp.down_proj.weight_scale"
    assert torch.equal(part[up], tensors[up].chunk(2)[1])  # column-parallel: this rank's rows only
    assert torch.equal(part[down], tensors[down])  # row-parallel: every output row, so the full vector


def test_uneven_split_is_refused():
    with pytest.raises(ValueError, match="num_heads"):
        local_config(tiny_config(), 3)


def test_two_processes_match_one_in_fp32(tmp_path):
    got = run_tp("fp32", tmp_path)
    want_logits, want_tokens = one_process("fp32")
    assert got["world"] == 2
    torch.testing.assert_close(got["logits"], want_logits, rtol=1e-4, atol=1e-5)
    assert got["tokens"] == want_tokens


def test_two_processes_fp8_within_l3_thresholds(tmp_path):
    got = run_tp("fp8", tmp_path)
    want_logits, _ = one_process("fp8")
    limits = yaml.safe_load((REPO / "config" / "l3_thresholds.yaml").read_text())["fp8"]
    m = golden.compare(want_logits, got["logits"])
    assert m["positions"] == 256
    assert m["top1_disagree_pct"] <= limits["top1_disagree_pct_max"], m
    assert m["mean_kl"] <= limits["mean_kl_max"], m
