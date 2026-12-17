"""The structured-output suite's JSON checker checks what it claims (it must be right before it judges xgrammar)."""

import pytest

from tests.model.json_check import check, check_text
from tests.model.schema_suite import CASES, PERSON


def test_valid_and_invalid_person():
    assert check({"name": "Ana", "age": 30, "email": "ana.b@example.com"}, PERSON) == []
    bad = check({"name": "Ana", "age": -1, "email": "Ana@mail", "x": 1}, PERSON)
    assert any("minimum" in p for p in bad) and any("pattern" in p or "match" in p for p in bad)
    assert any("unexpected 'x'" in p for p in bad)
    assert check({"name": "Ana", "age": 30}, PERSON) == ["$: missing 'email'"]


def test_types_bool_is_not_an_integer_and_lists_of_types():
    assert check(True, {"type": "integer"}) and check(1, {"type": "integer"}) == []
    assert check(None, {"type": ["string", "null"]}) == [] and check(2.5, {"type": "number"}) == []
    assert check([1, 2], {"type": "array", "minItems": 3})


def test_text_level_and_object_mode():
    assert check_text('{"a": 1}', None) == [] and check_text("[1]", None)
    assert check_text("{", None)[0].startswith("not JSON")


def test_every_suite_schema_uses_only_supported_features():
    for _, schema, _ in CASES:
        _walk(schema)


def _walk(schema):
    from tests.model.json_check import KNOWN

    assert set(schema) <= KNOWN, schema
    for sub in schema.get("properties", {}).values():
        _walk(sub)
    if "items" in schema:
        _walk(schema["items"])


def test_unknown_keyword_raises():
    with pytest.raises(ValueError):
        check(1, {"const": 1})
