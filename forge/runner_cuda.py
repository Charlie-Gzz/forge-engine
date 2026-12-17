"""Paged model runner on Forge's CUDA kernels. Same interface as forge.reference.runner.ReferenceRunner.

Per layer: fused residual add + RMSNorm, the projections, q/k RMSNorm + RoPE in place, the step's keys
and values written into the paged cache, attention, SwiGLU. Decode tokens (one new token per sequence)
use the paged decode attention kernel in one launch for the whole batch; prefill chunks (n > 1 tokens)
use the paged prefill attention kernel, also one launch for all of them.

Projections: FP8 layers with at most FP8_GEMM_MAX_ROWS tokens go through Forge's per-token quantization
and FP8 GEMM; larger steps use the same quantization and the CUTLASS sm_120a FP8 GEMM when it was built
(`cutlass_gemm=True`), else torch._scaled_mm (cuBLASLt). Dense (BF16/fp32) layers stay PyTorch.

CUDA graphs: a step where every sequence decodes one token is replayed from a graph captured for
the smallest batch-size bucket that holds it. The graph reads its inputs from fixed buffers; the unused
rows of a bucket point at a scratch KV block that no sequence owns, so their writes are harmless. The
decode kernel is captured with max_seq_len = max_model_len (partitions past a sequence's length exit
at once), so one graph per bucket serves every context length.

`fp8_gemm=False`, `prefill_kernel=False` and `cuda_graphs=False` switch back to the earlier paths (ablation
points). Every kernel has an fp32 build, so in fp32 mode this runner can be compared token for token
with the reference runner (L3 golden tests, part a).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from forge import ops as forge_ops
from forge.model.layers import FP8Linear, attention
from forge.model.qwen3 import Qwen3
from forge.reference.runner import PagedKVStore, SeqBatchItem

FP8_GEMM_MAX_ROWS = 64  # the decode GEMM's limit (four m16 tiles)
GRAPH_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64)


@dataclass
class _Step:
    ids: torch.Tensor  # (T,) int64
    positions: torch.Tensor  # (T,) int64
    slots: torch.Tensor  # (T,) int64
    decode_rows: torch.Tensor | None  # rows that decode; None when every row does
    tables: torch.Tensor | None  # (decode seqs, width) int32
    lens: torch.Tensor | None  # (decode seqs,) int32
    max_len: int
    prefill: list[tuple[int, int, SeqBatchItem]]  # (first row, n, item)
    prefill_args: tuple | None  # (rows, tables, cu_q, q_start, max_q) for the prefill kernel


def _table_tensor(tables: list[list[int]], width: int, fill: int = 0) -> torch.Tensor:
    t = torch.full((len(tables), width), fill, dtype=torch.int32)
    for i, row in enumerate(tables):
        t[i, : len(row)] = torch.tensor(row, dtype=torch.int32)
    return t


class KernelRunner:
    def __init__(
        self,
        model: Qwen3,
        num_blocks: int,
        block_size: int,
        fp8_gemm: bool = True,
        prefill_kernel: bool = True,
        cuda_graphs: bool = False,
        max_model_len: int = 8192,
        cutlass_gemm: bool = True,
    ):
        self.model = model
        self.store = PagedKVStore(model, num_blocks + 1, block_size)  # the last block is the graphs' scratch
        self.scratch_block = num_blocks
        self.block_size = block_size
        self.ops = forge_ops.load()
        self.fp8_gemm = fp8_gemm
        self.cutlass_gemm = fp8_gemm and cutlass_gemm and bool(self.ops.cutlass_available())
        self.prefill_kernel = prefill_kernel
        self.cuda_graphs = cuda_graphs
        self.graph_width = math.ceil(max_model_len / block_size)  # block-table width inside graphs
        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._graph_pool = None
        self._static: dict[str, torch.Tensor] | None = None
        self.graph_replays = 0

    # ---- one step -------------------------------------------------------------------------------------
    @torch.inference_mode()
    def execute(self, batch: list[SeqBatchItem], all_logits: bool = False) -> torch.Tensor:
        """Run one step. Returns fp32 logits (len(items with want_logits), vocab), in batch order."""
        if self._graphable(batch, all_logits):
            return self._replay(batch)
        step, logit_rows = self._prepare(batch, all_logits)
        x = self._forward(step)
        rows = torch.tensor(logit_rows, device=x.device, dtype=torch.long)
        return torch.nn.functional.linear(x[rows], self.model.lm_head).float()

    def _prepare(self, batch: list[SeqBatchItem], all_logits: bool) -> tuple[_Step, list[int]]:
        bs, dev = self.block_size, self.model.embed.device
        ids, pos, slots, logit_rows = [], [], [], []
        decode_rows, decode_items, prefill = [], [], []
        offset = 0
        for item in batch:
            n = len(item.tokens)
            ids += item.tokens
            pos += range(item.start, item.start + n)
            slots += [item.table[p // bs] * bs + p % bs for p in range(item.start, item.start + n)]
            if n == 1:
                decode_rows.append(offset)
                decode_items.append(item)
            else:
                prefill.append((offset, n, item))
            offset += n
            if all_logits:
                logit_rows.extend(range(offset - n, offset))
            elif item.want_logits:
                logit_rows.append(offset - 1)
        tables = lens = None
        max_len = 0
        if decode_items:
            width = max(len(it.table) for it in decode_items)
            tables = _table_tensor([it.table for it in decode_items], width).to(dev)
            lens = torch.tensor([it.start + 1 for it in decode_items], dtype=torch.int32, device=dev)
            max_len = max(it.start + 1 for it in decode_items)
        prefill_args = None
        if prefill and self.prefill_kernel:
            cu = [0]
            for _, n, _ in prefill:
                cu.append(cu[-1] + n)
            prefill_args = (
                torch.tensor([r for row, n, _ in prefill for r in range(row, row + n)], device=dev),
                _table_tensor([it.table for _, _, it in prefill], max(len(it.table) for _, _, it in prefill)).to(dev),
                torch.tensor(cu, dtype=torch.int32, device=dev),
                torch.tensor([it.start for _, _, it in prefill], dtype=torch.int32, device=dev),
                max(n for _, n, _ in prefill),
            )
        step = _Step(
            ids=torch.tensor(ids, device=dev),
            positions=torch.tensor(pos, device=dev),
            slots=torch.tensor(slots, device=dev),
            decode_rows=None if len(decode_items) == len(ids) else torch.tensor(decode_rows, device=dev),
            tables=tables,
            lens=lens,
            max_len=max_len,
            prefill=prefill,
            prefill_args=prefill_args,
        )
        return step, logit_rows

    def _linear(self, layer, x: torch.Tensor) -> torch.Tensor:
        if (
            self.fp8_gemm
            and isinstance(layer, FP8Linear)
            and layer.out_dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and x.shape[1] % 64 == 0
        ):
            if x.shape[0] <= FP8_GEMM_MAX_ROWS:
                xq, sx = self.ops.quantize_fp8_per_token(x)
                return self.ops.fp8_gemm(xq, sx.view(-1), layer.weight, layer.scale.view(-1))
            if self.cutlass_gemm and layer.weight.shape[0] % 8 == 0:
                xq, sx = self.ops.quantize_fp8_per_token(x)
                return self.ops.fp8_gemm_cutlass(xq, sx.view(-1), layer.weight, layer.scale.view(-1))
        return layer(x)

    def _forward(self, s: _Step) -> torch.Tensor:
        """The decoder stack for one step; returns the final-normed hidden states (T, hidden)."""
        m, c, ops, lin = self.model, self.model.cfg, self.ops, self._linear
        T = s.ids.shape[0]
        scale = 1.0 / math.sqrt(c.head_dim)
        eps = c.rms_norm_eps
        residual = m.embed[s.ids]  # (T, hidden)
        x = ops.rms_norm(residual, m.layers[0].input_norm, eps)
        for i, layer in enumerate(m.layers):
            q = lin(layer.q_proj, x).view(T, c.num_heads, c.head_dim)
            k = lin(layer.k_proj, x).view(T, c.num_kv_heads, c.head_dim)
            v = lin(layer.v_proj, x).view(T, c.num_kv_heads, c.head_dim).contiguous()
            ops.qk_norm_rope(q, k, layer.q_norm, layer.k_norm, s.positions, c.rope_theta, eps)
            kc, vc = self.store.k[i], self.store.v[i]
            ops.write_kv(k, v, kc, vc, s.slots)
            if s.tables is not None and s.decode_rows is None:  # every row decodes
                o = ops.paged_decode_attention(q, kc, vc, s.tables, s.lens, s.max_len, scale)
            else:
                o = torch.empty_like(q)
                if s.tables is not None:
                    o[s.decode_rows] = ops.paged_decode_attention(
                        q[s.decode_rows].contiguous(), kc, vc, s.tables, s.lens, s.max_len, scale
                    )
                if s.prefill_args is not None:
                    rows, tables, cu_q, q_start, max_q = s.prefill_args
                    o[rows] = ops.prefill_attention(q[rows], kc, vc, tables, cu_q, q_start, max_q, scale)
                else:
                    for row, n, item in s.prefill:
                        o[row : row + n] = self._prefill_attention(q[row : row + n], kc, vc, item)
            attn_out = lin(layer.o_proj, o.view(T, c.num_heads * c.head_dim))
            if m.reduce is not None:  # tensor parallelism: add the ranks' partial sums
                attn_out = m.reduce(attn_out)
            x = ops.fused_add_rms_norm(attn_out, residual, layer.post_attn_norm, eps)  # residual += attn_out
            mlp = lin(layer.down_proj, ops.silu_mul(lin(layer.gate_proj, x), lin(layer.up_proj, x)))
            if m.reduce is not None:
                mlp = m.reduce(mlp)
            norm = m.layers[i + 1].input_norm if i + 1 < len(m.layers) else m.norm
            x = ops.fused_add_rms_norm(mlp, residual, norm, eps)  # residual += mlp; the next norm (or the final one)
        return x

    def _prefill_attention(self, q: torch.Tensor, kc: torch.Tensor, vc: torch.Tensor, item: SeqBatchItem):
        """Path without the prefill kernel for a chunk of n > 1 new tokens: gather the sequence's keys, causal SDPA."""
        bs, n = self.block_size, q.shape[0]
        length = item.start + n
        seq_slots = torch.tensor([item.table[p // bs] * bs + p % bs for p in range(length)], device=q.device)
        ks = kc.view(-1, *kc.shape[2:])[seq_slots].transpose(0, 1)[None]
        vs = vc.view(-1, *vc.shape[2:])[seq_slots].transpose(0, 1)[None]
        qs = q.transpose(0, 1)[None]  # (1, Hq, n, D)
        if n == length:
            o = attention(qs, ks, vs, None, causal=True)
        else:
            mask = torch.ones(n, length, dtype=torch.bool, device=q.device).tril(diagonal=item.start)
            o = attention(qs, ks, vs, mask[None, None], causal=False)
        return o[0].transpose(0, 1)

    # ---- CUDA graphs ----------------------------------------------------------------------------------
    def _graphable(self, batch: list[SeqBatchItem], all_logits: bool) -> bool:
        return (
            self.cuda_graphs
            and not all_logits
            and 0 < len(batch) <= GRAPH_BUCKETS[-1]
            and all(len(it.tokens) == 1 and len(it.table) <= self.graph_width for it in batch)
        )

    def _reset_static(self) -> None:
        """Point every row of the input buffers at the scratch block (what padded rows use)."""
        st = self._static
        st["ids"].zero_()
        st["positions"].zero_()
        st["slots"].fill_(self.scratch_block * self.block_size)
        st["tables"].fill_(self.scratch_block)
        st["lens"].fill_(1)

    def _capture(self, bucket: int) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        dev = self.model.embed.device
        if self._static is None:
            n = GRAPH_BUCKETS[-1]
            self._static = {
                "ids": torch.zeros(n, dtype=torch.long, device=dev),
                "positions": torch.zeros(n, dtype=torch.long, device=dev),
                "slots": torch.zeros(n, dtype=torch.long, device=dev),
                "tables": torch.zeros(n, self.graph_width, dtype=torch.int32, device=dev),
                "lens": torch.ones(n, dtype=torch.int32, device=dev),
            }
        self._reset_static()
        st = self._static
        step = _Step(
            ids=st["ids"][:bucket],
            positions=st["positions"][:bucket],
            slots=st["slots"][:bucket],
            decode_rows=None,
            tables=st["tables"][:bucket],
            lens=st["lens"][:bucket],
            max_len=self.graph_width * self.block_size,
            prefill=[],
            prefill_args=None,
        )
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm-up outside the graph (allocator, lazy init)
            torch.nn.functional.linear(self._forward(step), self.model.lm_head).float()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool):
            out = torch.nn.functional.linear(self._forward(step), self.model.lm_head).float()
        self._graph_pool = graph.pool()
        return graph, out

    @torch.inference_mode()
    def capture_all_graphs(self) -> int:
        """Capture every bucket now (server start-up), so no capture lands inside a user's request."""
        if not self.cuda_graphs:
            return 0
        for bucket in GRAPH_BUCKETS:
            if bucket not in self._graphs:
                self._graphs[bucket] = self._capture(bucket)
        return len(self._graphs)

    def _replay(self, batch: list[SeqBatchItem]) -> torch.Tensor:
        b = len(batch)
        bucket = next(x for x in GRAPH_BUCKETS if x >= b)
        if bucket not in self._graphs:
            self._graphs[bucket] = self._capture(bucket)
        graph, out = self._graphs[bucket]
        bs, st = self.block_size, self._static
        self._reset_static()
        positions = [it.start for it in batch]
        st["ids"][:b].copy_(torch.tensor([it.tokens[0] for it in batch]))
        st["positions"][:b].copy_(torch.tensor(positions))
        st["slots"][:b].copy_(
            torch.tensor([it.table[p // bs] * bs + p % bs for it, p in zip(batch, positions, strict=True)])
        )
        st["tables"][:b].copy_(_table_tensor([it.table for it in batch], self.graph_width, self.scratch_block))
        st["lens"][:b].copy_(torch.tensor([p + 1 for p in positions], dtype=torch.int32))
        graph.replay()
        self.graph_replays += 1
        keep = [i for i, it in enumerate(batch) if it.want_logits]
        return out[:b].clone() if len(keep) == b else out[torch.tensor(keep, device=out.device)]
