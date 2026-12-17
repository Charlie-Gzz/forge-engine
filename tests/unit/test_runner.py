"""The reference paged runner against the contiguous model (CPU, tiny model, fp32).

Edge cases: length 1, block boundaries, chunk splits at and around them, scattered
(non-contiguous) block tables, and mixed batches of prefill chunks and single-token decodes.
"""

import random

import pytest
import torch

from forge.reference.runner import ReferenceRunner, SeqBatchItem
from tests.tiny import VOCAB, tiny_model

BS = 4


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=0)


def full_logits(model, seq: list[int]) -> torch.Tensor:
    return model.forward(torch.tensor([seq]), torch.arange(len(seq))[None])[0]


def scattered_tables(lengths: list[int], seed: int) -> tuple[list[list[int]], int]:
    sizes = [-(-n // BS) for n in lengths]
    ids = list(range(sum(sizes)))
    random.Random(seed).shuffle(ids)
    tables, k = [], 0
    for s in sizes:
        tables.append(ids[k : k + s])
        k += s
    return tables, len(ids)


@pytest.mark.parametrize("length", [1, BS - 1, BS, BS + 1, 2 * BS, 2 * BS + 1, 23])
@pytest.mark.parametrize("split", ["none", "at_block", "mid_block", "decode"])
def test_chunked_paged_matches_contiguous(model, length, split):
    seq = [random.Random(length).randrange(VOCAB) for _ in range(length)]
    (table,), num_blocks = scattered_tables([length], seed=length)
    runner = ReferenceRunner(model, num_blocks, BS)
    if split == "none" or length == 1:
        cuts = [0, length]
    elif split == "at_block":
        cuts = sorted({0, min(BS, length - 1), length})
    elif split == "mid_block":
        cuts = sorted({0, max(1, length // 2 - 1), length})
    else:  # prefill one token, then decode the rest one at a time
        cuts = list(range(length + 1))
    parts = [
        runner.execute([SeqBatchItem(seq[a:b], a, table, True)], all_logits=True)
        for a, b in zip(cuts, cuts[1:], strict=False)
    ]
    torch.testing.assert_close(torch.cat(parts), full_logits(model, seq), rtol=1e-5, atol=1e-5)


def test_mixed_batch_of_prefills_and_decodes(model):
    rng = random.Random(5)
    lengths = [1, 3, BS, 9, 17]
    seqs = [[rng.randrange(VOCAB) for _ in range(n)] for n in lengths]
    tables, num_blocks = scattered_tables(lengths, seed=5)
    runner = ReferenceRunner(model, num_blocks, BS)
    # Step 1: everything but the last token of each sequence (skip the length-1 one).
    first = [SeqBatchItem(s[:-1], 0, t, True) for s, t in zip(seqs, tables, strict=True) if len(s) > 1]
    runner.execute(first)
    # Step 2: the last token of every sequence in one batch (decodes), plus the length-1 prefill.
    second = [SeqBatchItem(s[-1:], len(s) - 1, t, True) for s, t in zip(seqs, tables, strict=True)]
    logits = runner.execute(second)
    expected = torch.stack([full_logits(model, s)[-1] for s in seqs])
    torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-5)


def test_want_logits_selects_rows(model):
    seqs = [[1, 2, 3, 4, 5], [6, 7]]
    tables, num_blocks = scattered_tables([5, 2], seed=1)
    runner = ReferenceRunner(model, num_blocks, BS)
    out = runner.execute([SeqBatchItem(seqs[0], 0, tables[0], False), SeqBatchItem(seqs[1], 0, tables[1], True)])
    assert out.shape == (1, VOCAB)
    torch.testing.assert_close(out[0], full_logits(model, seqs[1])[-1], rtol=1e-5, atol=1e-5)
