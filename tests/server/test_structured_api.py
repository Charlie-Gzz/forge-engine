"""Structured output through the HTTP API, tiny model on the CPU: response_format json_schema and
json_object give parseable, schema-valid content; bad formats are 400s."""

import json

import httpx
import pytest

from forge import core
from tests.model.json_check import check_text
from tests.server.util import server

pytestmark = pytest.mark.skipif(
    not core.available() or not getattr(core.load(), "HAS_GRAMMAR", False), reason="forge._core without grammar"
)

OK = {"ok": {"type": "boolean"}}
SCHEMA = {"type": "object", "properties": OK, "required": ["ok"], "additionalProperties": False}


@pytest.fixture(scope="module")
def url():
    with server() as u:
        yield u


def chat(url: str, response_format: dict, **extra) -> httpx.Response:
    body = {"model": "tiny", "messages": [{"role": "user", "content": "Is it ok?"}], "max_tokens": 64,
            "response_format": response_format} | extra  # fmt: skip
    return httpx.post(f"{url}/v1/chat/completions", json=body, timeout=60)


def test_json_schema(url):
    r = chat(url, {"type": "json_schema", "json_schema": {"name": "ok", "schema": SCHEMA}})
    r.raise_for_status()
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert check_text(choice["message"]["content"], SCHEMA) == []


def test_json_schema_sampled_and_streamed(url):
    body = {"type": "json_schema", "json_schema": {"name": "ok", "schema": SCHEMA}}
    text = ""
    with httpx.stream("POST", f"{url}/v1/chat/completions", timeout=60, json={
        "model": "tiny", "messages": [{"role": "user", "content": "go"}], "max_tokens": 64, "stream": True,
        "temperature": 1.0, "seed": 5, "response_format": body}) as r:  # fmt: skip
        for line in r.iter_lines():
            if line.startswith("data: {"):
                delta = json.loads(line[6:])["choices"][0].get("delta", {})
                text += delta.get("content") or ""
    assert check_text(text, SCHEMA) == []


def test_json_object(url):
    r = chat(url, {"type": "json_object"}, max_tokens=200)
    r.raise_for_status()
    choice = r.json()["choices"][0]
    if choice["finish_reason"] == "stop":  # a random model may write until max_tokens inside a string
        assert check_text(choice["message"]["content"], None) == []


@pytest.mark.parametrize(
    ("fmt", "extra"),
    [({"type": "json_schema"}, {}), ({"type": "json_schema", "json_schema": {"schema": "x"}}, {}),
     ({"type": "json_object"}, {"ignore_eos": True})],
)  # fmt: skip
def test_bad_requests(url, fmt, extra):
    assert chat(url, fmt, **extra).status_code == 400
