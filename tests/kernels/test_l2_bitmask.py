"""L2 for the token bitmask kernel: same result as the PyTorch version on random masks.
Run: python -m pytest -m gpu tests/kernels/test_l2_bitmask.py
"""

from __future__ import annotations

import importlib

import pytest
import torch

from forge.grammar import apply_bitmask_torch

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

forge_ops = importlib.import_module("forge.ops")  # after the GPU check: loading the ops needs CUDA

try:
    OPS = forge_ops.load()
except ImportError as e:  # pragma: no cover - a GPU machine without a build
    pytest.skip(str(e), allow_module_level=True)


@pytest.mark.parametrize(("rows", "vocab", "masked_rows"), [(1, 64, [0]), (5, 1000, [4, 0, 2]), (8, 151936, [7, 3])])
def test_matches_torch(rows, vocab, masked_rows):
    g = torch.Generator().manual_seed(vocab)
    logits = torch.randn(rows, vocab, generator=g)
    words = (vocab + 31) // 32
    mask = torch.randint(-(2**31), 2**31 - 1, (len(masked_rows), words), generator=g, dtype=torch.int32)
    want = logits.clone()
    apply_bitmask_torch(want, mask, masked_rows)
    got = logits.cuda()
    OPS.apply_token_bitmask(got, mask.cuda(), torch.tensor(masked_rows, device="cuda"))
    assert torch.equal(got.cpu(), want)
    untouched = [r for r in range(rows) if r not in masked_rows]
    assert torch.equal(got.cpu()[untouched], logits[untouched])


def test_short_mask_disallows_the_tail():
    logits = torch.zeros(1, 100, device="cuda")
    mask = torch.full((1, 2), -1, dtype=torch.int32, device="cuda")  # 64 tokens allowed, 36 not covered
    OPS.apply_token_bitmask(logits, mask, torch.tensor([0], device="cuda"))
    assert torch.isfinite(logits[0, :64]).all() and torch.isinf(logits[0, 64:]).all()
