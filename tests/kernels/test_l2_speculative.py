"""L2 for speculative decoding's GPU ops: filtered_probs, sample_probs and spec_verify.

The property that matters: whatever the draft proposes, the tokens spec_verify emits follow the target's
filtered distribution (rejection sampling). Tested by frequencies over many independent rows, with the
same 5-standard-error rule as the sampler's test; greedy rows are tested exactly.
Run: python -m pytest -m gpu tests/kernels/test_l2_speculative.py
"""

from __future__ import annotations

import importlib

import pytest
import torch

from forge.reference.sampling import filter_logits

pytestmark = pytest.mark.gpu

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

forge_ops = importlib.import_module("forge.ops")  # after the GPU check: loading the ops needs CUDA

try:
    OPS = forge_ops.load()
except ImportError as e:  # pragma: no cover - a GPU machine without a build
    pytest.skip(str(e), allow_module_level=True)

DEV = "cuda"


def rand(*shape, scale=1.0, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.randn(*shape, generator=g, device=DEV) * scale


def params(rows, temperature, top_k, top_p):
    return (
        torch.full((rows,), temperature, device=DEV),
        torch.full((rows,), top_k, dtype=torch.int32, device=DEV),
        torch.full((rows,), top_p, device=DEV),
    )


def reference_probs(logits, temperature, top_k, top_p):
    if temperature == 0.0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.stack([torch.softmax(filter_logits(r / temperature, top_k, top_p), -1) for r in logits])


def at_top_p_cutoff(logits, temperature, top_k, top_p, tol=1e-5):
    """(R, V) bool: tokens whose reference mass ranked above them is within tol of top_p.

    The kernel and the reference add up that mass in different orders, so float rounding alone decides
    whether such a token is in the nucleus (on the L4 one row differed at one token, 1.6e-5 of probability).
    """
    out = torch.zeros_like(logits, dtype=torch.bool)
    if temperature == 0.0 or top_p >= 1.0:
        return out
    for row, r in enumerate(logits):
        probs, order = torch.softmax(filter_logits(r / temperature, top_k, 1.0), -1).sort(descending=True)
        before = torch.cumsum(probs, -1) - probs
        out[row, order[(before - top_p).abs() <= tol]] = True
    return out


def assert_frequencies(tokens, want, n):
    freq = torch.bincount(tokens, minlength=want.numel()).float() / n
    assert (freq[want == 0] == 0).all(), "emitted a token the target filters out"
    se = (want * (1 - want) / n).sqrt()
    assert ((freq - want).abs() <= 5 * se + 1e-4).all(), (freq - want).abs().max().item()


@pytest.mark.parametrize("t,k,p", [(0.0, 0, 1.0), (1.0, 0, 1.0), (0.7, 20, 1.0), (1.0, 0, 0.9), (1.2, 50, 0.95)])
def test_filtered_probs_match_reference(t, k, p):
    logits = rand(6, 151_936, scale=3.0, seed=1)
    got = OPS.filtered_probs(logits, *params(6, t, k, p))
    want = reference_probs(logits, t, k, p)
    tie = at_top_p_cutoff(logits, t, k, p)
    assert tie.sum(-1).max() <= 2, "the cutoff window should hold one or two tokens per row, not more"
    torch.testing.assert_close(got[~tie], want[~tie], rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(got.sum(-1), torch.ones(6, device=DEV), rtol=1e-5, atol=1e-5)


def test_sample_probs_follows_q():
    n, vocab = 20_000, 30
    q = torch.softmax(rand(1, vocab, scale=1.5, seed=2), -1)
    got = OPS.sample_probs(q.expand(n, vocab).contiguous(), torch.zeros(n, dtype=torch.long, device=DEV),
                           torch.arange(n, device=DEV))  # fmt: skip
    assert_frequencies(got, q[0], n)


def verify(target, q, drafts, t=1.0, k=0, p=1.0, seeds=None):
    """target (R, n + 1, V) logits, q (R, n, V) probs, drafts (R, n) -> tokens (R, n + 1), accepted (R,)."""
    r, n1, vocab = target.shape
    n = n1 - 1
    cu = torch.arange(0, (r + 1) * n1, n1, dtype=torch.int32, device=DEV)
    s = seeds if seeds is not None else torch.arange(r, device=DEV)
    return OPS.spec_verify(target.reshape(r * n1, vocab).contiguous(), q.reshape(r * n, vocab).contiguous(),
                           drafts.contiguous(), cu, *params(r, t, k, p), s, torch.zeros(r, dtype=torch.long,
                           device=DEV))  # fmt: skip


def test_greedy_accepts_the_matching_prefix_then_corrects():
    vocab, n = 1000, 4
    target = rand(3, n + 1, vocab, seed=3)
    argmax = target.argmax(-1)  # (3, 5)
    drafts = argmax[:, :n].clone()
    drafts[0, 2] = (drafts[0, 2] + 1) % vocab  # request 0: mismatch at position 2
    drafts[1, 0] = (drafts[1, 0] + 7) % vocab  # request 1: mismatch at once
    q = torch.nn.functional.one_hot(drafts, vocab).float()  # a greedy draft's q is one-hot
    tokens, acc = verify(target, q, drafts, t=0.0)
    assert acc.tolist() == [2, 0, 4]
    assert tokens[0, :3].tolist() == argmax[0, :3].tolist()
    assert tokens[1, :1].tolist() == argmax[1, :1].tolist()
    assert tokens[2].tolist() == argmax[2].tolist()  # all accepted plus the bonus argmax


def test_variable_draft_lengths_per_request():
    vocab = 500
    target = rand(1 + 3 + 2, vocab, seed=4)  # requests drafted 0, 2 and 1 tokens: 1 + 3 + 2 target rows
    argmax = target.argmax(-1)
    drafts = torch.zeros(3, 2, dtype=torch.long, device=DEV)
    drafts[1] = argmax[1:3]
    drafts[2, 0] = argmax[4]
    q = torch.cat([torch.nn.functional.one_hot(drafts[1], vocab), torch.nn.functional.one_hot(drafts[2, :1], vocab)])
    cu = torch.tensor([0, 1, 4, 6], dtype=torch.int32, device=DEV)
    tokens, acc = OPS.spec_verify(target, q.float(), drafts, cu, *params(3, 0.0, 0, 1.0),
                                  torch.zeros(3, dtype=torch.long, device=DEV),
                                  torch.zeros(3, dtype=torch.long, device=DEV))  # fmt: skip
    assert acc.tolist() == [0, 2, 1]
    assert tokens[0, 0].item() == argmax[0].item()
    assert tokens[1].tolist() == argmax[1:4].tolist()
    assert tokens[2, :2].tolist() == argmax[4:6].tolist()


@pytest.mark.parametrize("t,k,p", [(1.0, 0, 1.0), (0.8, 10, 1.0), (1.0, 0, 0.85)])
@pytest.mark.parametrize("n_draft", [1, 3])
def test_first_emitted_token_follows_the_target(t, k, p, n_draft):
    """The draft is a different distribution (q != p); the first emitted token must still follow p_1."""
    rows, vocab = 20_000, 24
    target_row = rand(n_draft + 1, vocab, scale=1.5, seed=5)
    draft_row = torch.softmax(rand(n_draft, vocab, scale=1.5, seed=6), -1)
    target = target_row.expand(rows, n_draft + 1, vocab)
    q = draft_row.expand(rows, n_draft, vocab)
    g = torch.Generator(device=DEV).manual_seed(7)
    drafts = torch.stack([torch.multinomial(draft_row[i], rows, replacement=True, generator=g)
                          for i in range(n_draft)], dim=1)  # fmt: skip
    tokens, acc = verify(target, q, drafts, t, k, p)
    want = reference_probs(target_row[:1], t, k, p)[0]
    assert_frequencies(tokens[:, 0], want, rows)
    assert 0 < acc.float().mean().item() < n_draft  # some accepted, some rejected


def test_draft_equal_to_target_accepts_everything():
    rows, vocab, n = 2000, 64, 3
    target = rand(n + 1, vocab, seed=8).expand(rows, n + 1, vocab)
    q = torch.softmax(target[0, :n], -1).expand(rows, n, vocab)
    g = torch.Generator(device=DEV).manual_seed(9)
    drafts = torch.stack([torch.multinomial(q[0, i], rows, replacement=True, generator=g) for i in range(n)], dim=1)
    _, acc = verify(target, q, drafts)
    assert (acc == n).float().mean().item() > 0.999  # p / q == 1 up to rounding
