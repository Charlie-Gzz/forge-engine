"""Tensor parallelism for the Qwen3 model: each rank holds 1/world of every projection (Megatron-style split).

Per layer, q, k, v, gate and up are split by output rows (column-parallel: each rank computes its own
attention heads and its own slice of the MLP), and o and down by input columns (row-parallel: each rank
computes a partial sum of the full output, and one all-reduce adds them). That is two all-reduces per layer
and no other communication. Embeddings, norms and the LM head are replicated. FP8 per-channel weight scales
follow their output rows, so a row-parallel layer keeps the full scale vector.

One numerical difference from one GPU: an FP8 row-parallel layer quantizes each rank's slice of the
activation with its own per-token scale, where one GPU uses one scale for the whole row (vLLM does the same).

Usage, one process per rank with torch.distributed initialized (NCCL on GPUs, gloo on CPU):
    model = load_tp_model(path, device=f"cuda:{rank}", dtype=torch.bfloat16)
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from forge.model.qwen3 import Qwen3
from forge.model.weights import Qwen3Config, load_tensors

COLUMN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")
ROW = ("self_attn.o_proj", "mlp.down_proj")


def local_config(cfg: Qwen3Config, world: int) -> Qwen3Config:
    """The shapes one rank sees: its share of the heads and of the MLP width."""
    for name in ("num_heads", "num_kv_heads", "intermediate_size"):
        if getattr(cfg, name) % world:
            raise ValueError(f"{name}={getattr(cfg, name)} does not split evenly over {world} ranks")
    return replace(
        cfg,
        num_heads=cfg.num_heads // world,
        num_kv_heads=cfg.num_kv_heads // world,
        intermediate_size=cfg.intermediate_size // world,
    )


def shard_tensors(tensors: dict[str, torch.Tensor], rank: int, world: int) -> dict[str, torch.Tensor]:
    """This rank's slice of each projection weight (and FP8 scale); every other tensor is shared as is."""
    out: dict[str, torch.Tensor] = {}
    for name, t in tensors.items():
        if any(f".{p}." in name for p in COLUMN):  # weight (out, in) and its scale (out, ...): split the rows
            out[name] = t.chunk(world, dim=0)[rank].contiguous()
        elif any(name.endswith(f".{p}.weight") for p in ROW):  # split the columns; the scale stays whole
            out[name] = t.chunk(world, dim=1)[rank].contiguous()
        else:
            out[name] = t
    return out


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(x)
    return x


def tp_model(
    cfg: Qwen3Config, tensors: dict[str, torch.Tensor], dtype: torch.dtype, fp8_mode: str, sharded: bool = False
) -> Qwen3:
    """This rank's model from the full tensors (or from this rank's slices with sharded=True); torch.distributed
    must be initialized. With one rank it is the plain model (no reduce call), so TP=1 timings carry no collective."""
    rank, world = dist.get_rank(), dist.get_world_size()
    reduce = all_reduce if world > 1 else None
    local = tensors if sharded else shard_tensors(tensors, rank, world)
    return Qwen3(local_config(cfg, world), local, dtype, fp8_mode, reduce=reduce)


def load_tp_model(path: Path, device: str, dtype: torch.dtype = torch.bfloat16, fp8_mode: str = "scaled_mm") -> Qwen3:
    """Load the checkpoint on the CPU, keep this rank's slices, move them to `device`."""
    cfg = Qwen3Config.from_dir(path)
    rank, world = dist.get_rank(), dist.get_world_size()
    local = shard_tensors(load_tensors(path, "cpu", dtype), rank, world)
    return tp_model(cfg, {k: v.to(device) for k, v in local.items()}, dtype, fp8_mode, sharded=True)
