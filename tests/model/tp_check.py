"""Tiny-model tensor parallelism run, started by tests/model/test_tp.py under torchrun (CPU, gloo backend).

    python -m torch.distributed.run --standalone --nproc-per-node 2 tests/model/tp_check.py OUT {fp32,fp8}

Every rank runs the same batch through its half of the model; rank 0 saves the logits and 12 greedy tokens
to OUT. The test computes the same things in one process and compares.
"""

from __future__ import annotations

import sys
from dataclasses import replace

import torch

from forge.model.layers import FP8_MAX
from forge.model.tiny import tiny_config, tiny_tensors
from forge.model.tp import COLUMN, ROW

PROMPT = [5, 17, 42, 8, 63, 21, 9]
GREEDY_TOKENS = 12


def model_inputs(mode: str):
    """(config, full tensors, batch ids, positions) for the tiny model; fp8 quantizes the projections."""
    cfg = tiny_config(layers=2)
    tensors = tiny_tensors(cfg, seed=3)
    if mode == "fp8":
        cfg = replace(cfg, fp8=True)
        for name in [n for n in tensors if any(f".{p}.weight" in n for p in COLUMN + ROW)]:
            w = tensors[name]
            scale = w.abs().amax(dim=1, keepdim=True) / FP8_MAX  # one scale per output channel
            tensors[name] = (w / scale).to(torch.float8_e4m3fn)
            tensors[name.replace(".weight", ".weight_scale")] = scale
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(0, cfg.vocab_size, (4, 64), generator=g)
    positions = torch.arange(64).expand(4, 64)
    return cfg, tensors, ids, positions


def main(out: str, mode: str) -> None:
    import torch.distributed as dist

    from forge.model.tp import tp_model

    dist.init_process_group("gloo")
    try:
        cfg, tensors, ids, positions = model_inputs(mode)
        model = tp_model(cfg, tensors, torch.float32, fp8_mode="reference")
        logits = model.forward(ids, positions)
        tokens = model.generate_greedy(PROMPT, GREEDY_TOKENS)
        if dist.get_rank() == 0:
            torch.save({"logits": logits, "tokens": tokens, "world": dist.get_world_size()}, out)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
