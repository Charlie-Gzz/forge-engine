"""Paged model runner, Python reference: KV tensors in fixed-size blocks, attention per sequence.

The KV store holds one (num_blocks, block_size, kv_heads, head_dim) tensor per layer for keys and one
for values. Token at position p of a sequence lives in block table[p // block_size], slot p % block_size.
Attention gathers each sequence's keys and values through its block table and runs PyTorch SDPA with a
causal mask offset by the tokens already in the cache. Readable over fast: this is the oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from forge.model.layers import attention
from forge.model.qwen3 import Qwen3


@dataclass(frozen=True)
class SeqBatchItem:
    tokens: list[int]  # the tokens computed in this step
    start: int  # position of tokens[0]
    table: list[int]  # the sequence's block table (covers start + len(tokens))
    want_logits: bool


class PagedKVStore:
    def __init__(self, model: Qwen3, num_blocks: int, block_size: int):
        c = model.cfg
        shape = (num_blocks, block_size, c.num_kv_heads, c.head_dim)
        dev = model.embed.device
        self.block_size = block_size
        self.k = [torch.zeros(shape, dtype=model.dtype, device=dev) for _ in range(c.num_layers)]
        self.v = [torch.zeros(shape, dtype=model.dtype, device=dev) for _ in range(c.num_layers)]

    @staticmethod
    def bytes_per_block(model: Qwen3, block_size: int) -> int:
        c = model.cfg
        return 2 * c.num_layers * block_size * c.num_kv_heads * c.head_dim * torch.finfo(model.dtype).bits // 8

    def copy_block(self, src: int, dst: int) -> None:
        for layer in range(len(self.k)):
            self.k[layer][dst] = self.k[layer][src]
            self.v[layer][dst] = self.v[layer][src]


class ReferenceRunner:
    def __init__(self, model: Qwen3, num_blocks: int, block_size: int):
        self.model = model
        self.store = PagedKVStore(model, num_blocks, block_size)
        self.block_size = block_size

    @torch.inference_mode()
    def execute(self, batch: list[SeqBatchItem], all_logits: bool = False) -> torch.Tensor:
        """Run one step. Returns fp32 logits (len(items with want_logits), vocab), in batch order.

        With all_logits=True, returns logits for every token of every item instead (tests use it to
        score whole sequences through the paged path)."""
        dev = self.model.embed.device
        bs = self.block_size
        ids, pos, slots, bounds, logit_rows = [], [], [], [], []
        offset = 0
        for item in batch:
            n = len(item.tokens)
            ids += item.tokens
            positions = range(item.start, item.start + n)
            pos += positions
            slots += [item.table[p // bs] * bs + p % bs for p in positions]
            bounds.append((offset, n, item))
            offset += n
            if all_logits:
                logit_rows.extend(range(offset - n, offset))
            elif item.want_logits:
                logit_rows.append(offset - 1)
        slot_t = torch.tensor(slots, device=dev)
        store = self.store

        def paged_attention(layer: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            # q: (1, Hq, N, D); k, v: (1, Hkv, N, D) for all N new tokens of the step.
            kc = store.k[layer].view(-1, *store.k[layer].shape[2:])  # (num_blocks * bs, Hkv, D)
            vc = store.v[layer].view(-1, *store.v[layer].shape[2:])
            kc[slot_t] = k[0].transpose(0, 1)
            vc[slot_t] = v[0].transpose(0, 1)
            outs = []
            for start_row, n, item in bounds:
                length = item.start + n
                seq_slots = torch.tensor([item.table[p // bs] * bs + p % bs for p in range(length)], device=q.device)
                ks = kc[seq_slots].transpose(0, 1)[None]  # (1, Hkv, length, D)
                vs = vc[seq_slots].transpose(0, 1)[None]
                qs = q[:, :, start_row : start_row + n]
                if n == length or n == 1:
                    # Whole sequence: plain causal. One new token: it sees every key, so no mask
                    # (same calls as the contiguous model, so fp32 results stay bit-identical).
                    o = attention(qs, ks, vs, None, causal=n == length and n > 1)
                else:
                    mask = torch.ones(n, length, dtype=torch.bool, device=q.device).tril(diagonal=item.start)
                    o = attention(qs, ks, vs, mask[None, None], causal=False)
                outs.append(o)
            return torch.cat(outs, dim=2)

        logits = self.model.forward(
            torch.tensor([ids], device=dev),
            torch.tensor([pos], device=dev),
            attn_backend=paged_attention,
            logits_index=torch.tensor(logit_rows, device=dev, dtype=torch.long),
        )
        return logits[0].float()
