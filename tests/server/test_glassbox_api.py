"""Glass box through the HTTP API, tiny model on the CPU: the `forge` field, GET /forge/requests/{id},
GET /forge/trace and the `forge explain` command."""

import json

import httpx
import pytest

from forge.cli import main as forge_main
from tests.server.util import server, wait_idle


@pytest.fixture(scope="module")
def url():
    with server() as u:
        yield u


def complete(url: str, **body) -> dict:
    payload = {"model": "tiny", "prompt": "Hello there", "max_tokens": 6, "ignore_eos": True} | body
    r = httpx.post(f"{url}/v1/completions", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def test_forge_field_on_request(url):
    out = complete(url, forge=True)
    field = out["forge"]
    assert isinstance(field["explanation"], str) and field["explanation"]
    t = field["timeline"]
    assert t["output_tokens"] == 6 and t["prompt_tokens"] > 0 and t["finish_reason"] == "length"
    assert t["ttft_ms"] >= t["queue_wait_ms"] >= 0
    assert "forge" not in complete(url)  # only when asked


def test_forge_field_in_the_last_stream_chunk(url):
    body = {"model": "tiny", "prompt": "Stream me", "max_tokens": 4, "ignore_eos": True, "stream": True, "forge": True}
    chunks = []
    with httpx.stream("POST", f"{url}/v1/completions", json=body, timeout=60) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
    assert "forge" in chunks[-1] and all("forge" not in c for c in chunks[:-1])
    assert chunks[-1]["forge"]["timeline"]["output_tokens"] == 4


def test_explain_endpoint_and_cli(url, capsys):
    rid = complete(url)["id"]
    body = httpx.get(f"{url}/forge/requests/{rid}").json()
    assert body["id"] == rid and body["explanation"]
    assert forge_main(["explain", rid, "--url", url]) == 0
    printed = capsys.readouterr().out
    assert printed.splitlines()[0] == body["explanation"] and "first token:" in printed
    missing = httpx.get(f"{url}/forge/requests/cmpl-nope")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "not_found"
    assert forge_main(["explain", "cmpl-nope", "--url", url]) == 1


def test_stop_string_is_explained_as_a_stop(url):
    kw = {"prompt": "abcdef", "max_tokens": 30, "temperature": 0}
    text = complete(url, **kw)["choices"][0]["text"]
    out = complete(url, **kw, stop=[text[10:13]], forge=True)  # a stop string from the greedy text
    assert out["choices"][0]["finish_reason"] == "stop"
    wait_idle(url)
    body = httpx.get(f"{url}/forge/requests/{out['id']}").json()
    assert body["timeline"]["finish_reason"] == "stop"
    assert body["explanation"] != "Cancelled by the client."


def test_trace_export(url, tmp_path):
    complete(url)
    trace = httpx.get(f"{url}/forge/trace", timeout=30).json()
    names = {e.get("name") for e in trace["traceEvents"]}
    assert {"queued", "prompt", "writing"} <= names
    out = tmp_path / "trace.json"
    assert forge_main(["explain", "--trace", str(out), "--url", url]) == 0
    assert json.loads(out.read_text())["traceEvents"]


def test_glass_box_can_be_turned_off():
    with server(["--no-glass-box"]) as u:
        out = complete(u, forge=True)
        assert out["forge"]["explanation"] is None and out["forge"]["pending"]
        assert httpx.get(f"{u}/forge/stats").json()["info"]["glass_box"] is False
