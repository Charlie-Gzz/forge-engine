"""L1 for structured output on the CPU: bitmask math, the grammar engine on the tiny tokenizer, and
the engine producing schema-valid JSON with a random tiny model (the grammar alone must guarantee it)."""

from __future__ import annotations

import json

import pytest
import torch

from forge import core
from forge.grammar import apply_bitmask_torch, unpack

STOP = frozenset({256, 258})


def test_unpack_and_apply():
    mask = torch.tensor([[0b101, 0], [-1, 1]], dtype=torch.int32)
    bits = unpack(mask, 40)
    assert bits[0].nonzero().flatten().tolist() == [0, 2]
    assert bits[1, :33].all() and not bits[1, 33:].any()
    logits = torch.zeros(3, 40)
    apply_bitmask_torch(logits, mask, [2, 0])
    assert torch.isinf(logits[2, 1]) and torch.isfinite(logits[2, 0]) and torch.isfinite(logits[1]).all()


needs_grammar = pytest.mark.skipif(
    not core.available() or not getattr(core.load(), "HAS_GRAMMAR", False), reason="forge._core without grammar"
)


@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory):
    from forge.model.tiny import write_tiny_tokenizer

    return write_tiny_tokenizer(tmp_path_factory.mktemp("forge-tiny"))


@pytest.fixture(scope="module")
def tok(tok_dir):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(tok_dir / "tokenizer.json"))


@pytest.fixture  # one per test: a test that fails mid-request must not leave a grammar behind
def constraints(tok_dir):
    from forge.grammar import Constraints, grammar_vocab
    from forge.model.tiny import TOKENIZER_VOCAB

    vocab, stop = grammar_vocab(tok_dir)
    assert stop == [256, 258]
    return Constraints(vocab, TOKENIZER_VOCAB, stop)


@needs_grammar
def test_first_token_of_an_enum(constraints, tok):
    constraints.add(1, "json_schema", json.dumps({"enum": ["yes", "no"]}))
    logits = torch.zeros(1, constraints.vocab_size)
    constraints.apply(logits, [1])
    allowed = torch.isfinite(logits[0]).nonzero().flatten().tolist()
    quote, x = tok.token_to_id('"'), tok.token_to_id("x")
    assert allowed == [quote]
    assert constraints.accept(1, quote) and not constraints.accept(1, x)
    constraints.remove(1)


@needs_grammar
@pytest.mark.parametrize(
    "schema",
    [{"enum": ["yes", "no"]}, {"type": "boolean"},
     {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}],
)  # fmt: skip
def test_engine_output_is_valid_with_a_random_model(constraints, tok, schema):
    from forge.model.tiny import TOKENIZER_VOCAB, tiny_model
    from forge.reference.engine import Engine
    from tests.model.json_check import check_text

    engine = Engine(tiny_model(seed=0, vocab=TOKENIZER_VOCAB), 64, 8, clock=lambda: 0, constraints=constraints)
    prompt = tok.encode("answer:").ids
    rid = engine.add_request(prompt, 64, stop_ids=STOP, grammar=("json_schema", json.dumps(schema)))
    engine.run_until_done()
    req = engine.request(rid)
    assert req.finish_reason == "stop" and engine.grammar_rejects == 0
    text = tok.decode(req.output[:-1])
    assert check_text(text, schema) == [], text
    assert rid not in constraints  # removed when it finished


@needs_grammar
def test_rejections(constraints):
    from forge.model.tiny import TOKENIZER_VOCAB, tiny_model
    from forge.reference.engine import Engine, RequestRejected

    engine = Engine(tiny_model(seed=0, vocab=TOKENIZER_VOCAB), 64, 8, clock=lambda: 0, constraints=constraints)
    with pytest.raises(RequestRejected, match="ignore_eos"):
        engine.add_request([1, 2], 8, ignore_eos=True, grammar=("json_object", ""))
    with pytest.raises(RequestRejected, match="invalid response_format"):
        engine.add_request([1, 2], 8, grammar=("json_schema", "{not json"))
    plain = Engine(tiny_model(seed=0, vocab=TOKENIZER_VOCAB), 64, 8, clock=lambda: 0)
    with pytest.raises(RequestRejected, match="not available"):
        plain.add_request([1, 2], 8, grammar=("json_object", ""))
