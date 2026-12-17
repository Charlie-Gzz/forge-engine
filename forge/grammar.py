"""Constrained decoding: per-request grammars on xgrammar's C++ core (forge._core.GrammarEngine).

Each step, `Constraints.apply(logits, rids)` fills one bitmask row per constrained request on the CPU,
copies the rows to the logits' device and masks the disallowed tokens (Forge's CUDA kernel on the GPU,
the same operation in PyTorch on the CPU). After sampling, `accept(rid, token)` advances the request's
matcher. The tokenizer's vocabulary is passed to xgrammar byte-level encoded, with special tokens as ""
(never allowed) except the stop tokens, which end a finished JSON value.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

KINDS = ("json_schema", "json_object")


def grammar_vocab(tokenizer_dir: Path) -> tuple[list[str], list[int]]:
    """(tokens in id order, stop ids) from a Hugging Face tokenizer.json, for xgrammar's TokenizerInfo."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
    vocab = tok.get_vocab(with_added_tokens=True)
    out = [""] * (max(vocab.values()) + 1)
    for text, i in vocab.items():
        out[i] = text
    stop = [i for name in ("<|endoftext|>", "<|im_end|>") if (i := tok.token_to_id(name)) is not None]
    for i, added in tok.get_added_tokens_decoder().items():
        if added.special and i not in stop:
            out[i] = ""
    return out, stop


class Constraints:
    def __init__(self, vocab: list[str], vocab_size: int, stop_ids: list[int], threads: int = 4):
        from forge import core

        _core = core.load()
        if not getattr(_core, "HAS_GRAMMAR", False):
            raise RuntimeError("forge._core was built without the grammar engine (FORGE_GRAMMAR=OFF)")
        self.engine = _core.GrammarEngine(vocab, vocab_size, stop_ids, threads)
        self.vocab_size = vocab_size
        self.words = self.engine.bitmask_words
        self._buf = torch.zeros(0, self.words, dtype=torch.int32)
        self.fill_s = 0.0  # host time spent filling masks (overhead measurement)
        self.ops = None

    @staticmethod
    def spec(kind: str, schema: dict | None) -> tuple[str, str]:
        if kind not in KINDS:
            raise ValueError(f"grammar kind must be one of {KINDS}")
        return kind, json.dumps(schema) if kind == "json_schema" else ""

    def add(self, rid: int, kind: str, spec: str) -> None:
        self.engine.add(rid, kind, spec)  # ValueError for a schema xgrammar rejects

    def remove(self, rid: int) -> None:
        self.engine.remove(rid)

    def __contains__(self, rid: int) -> bool:
        return rid in self.engine

    def active(self, rids) -> list[int]:
        return [r for r in rids if r in self.engine] if len(self.engine) else []

    @torch.inference_mode()  # the logits are inference tensors; masking them in place needs this mode
    def apply(self, logits: torch.Tensor, rids: list[int]) -> None:
        """Mask logits (len(rids), V) fp32 in place for the constrained requests among rids. The pinned mask
        buffer is reused next step; the engine reads the sampled tokens back first, which waits for this
        step's copy."""
        rows = [i for i, r in enumerate(rids) if r in self.engine] if len(self.engine) else []
        if not rows:
            return
        t = time.perf_counter()
        if self._buf.shape[0] < len(rows):
            pin = logits.is_cuda
            self._buf = torch.zeros(max(len(rows), 2 * self._buf.shape[0]), self.words, dtype=torch.int32,
                                    pin_memory=pin)  # fmt: skip
        mask = self._buf[: len(rows)]
        self.engine.fill([rids[i] for i in rows], mask)
        self.fill_s += time.perf_counter() - t
        if logits.is_cuda:
            if self.ops is None:
                from forge import ops as forge_ops

                self.ops = forge_ops.load()
            dev = logits.device
            self.ops.apply_token_bitmask(
                logits, mask.to(dev, non_blocking=True), torch.tensor(rows, dtype=torch.int64, device=dev)
            )
        else:
            apply_bitmask_torch(logits, mask, rows)

    def accept(self, rid: int, token: int) -> bool:
        return self.engine.accept(rid, token)


def unpack(mask: torch.Tensor, vocab: int) -> torch.Tensor:
    """(masks, words) int32 -> (masks, vocab) bool, bit i of a row = token i allowed."""
    shifts = torch.arange(32, dtype=torch.int32, device=mask.device)
    bits = (mask.unsqueeze(-1) >> shifts) & 1
    flat = bits.reshape(mask.shape[0], -1).bool()
    if flat.shape[1] < vocab:
        flat = torch.cat([flat, flat.new_zeros(mask.shape[0], vocab - flat.shape[1])], dim=1)
    return flat[:, :vocab]


def apply_bitmask_torch(logits: torch.Tensor, mask: torch.Tensor, rows: list[int]) -> None:
    allowed = unpack(mask.to(logits.device), logits.shape[1])
    idx = torch.tensor(rows, device=logits.device)
    logits[idx] = logits[idx].masked_fill(~allowed, float("-inf"))
