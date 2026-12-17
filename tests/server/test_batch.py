"""`forge batch`: OpenAI Batch-format JSONL in, results out in the same order (tiny model, CPU)."""

import json

import pytest

from forge.cli import main
from tests.server.util import TINY_ARGS, server


def write_input(path, n: int = 12) -> list[dict]:
    items = []
    for i in range(n):
        if i % 2:
            body = {"model": "tiny", "messages": [{"role": "user", "content": f"question {i}"}], "max_tokens": 8}
            url = "/v1/chat/completions"
        else:
            body = {"model": "tiny", "prompt": f"text {i}", "max_tokens": 6, "temperature": 0}
            url = "/v1/completions"
        items.append({"custom_id": f"req-{i}", "method": "POST", "url": url, "body": body})
    items.append({"custom_id": "too-long", "method": "POST", "url": "/v1/completions",
                  "body": {"model": "tiny", "prompt": "x", "max_tokens": 100_000}})  # fmt: skip
    path.write_text("".join(json.dumps(it) + "\n" for it in items))
    return items


def check_output(path, items: list[dict]) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["custom_id"] for r in rows] == [it["custom_id"] for it in items]
    for r in rows[:-1]:
        assert r["error"] is None and r["response"]["status_code"] == 200
        assert r["response"]["body"]["usage"]["completion_tokens"] >= 1
    assert rows[-1]["response"]["status_code"] == 400 and rows[-1]["error"]["message"]


def test_batch_with_its_own_server(tmp_path):
    items = write_input(tmp_path / "in.jsonl")
    code = main(["batch", str(tmp_path / "in.jsonl"), str(tmp_path / "out.jsonl"), *TINY_ARGS])
    assert code == 1  # one request failed (too long), and the exit code says so
    check_output(tmp_path / "out.jsonl", items)


def test_batch_against_a_running_server(tmp_path):
    items = write_input(tmp_path / "in.jsonl")
    with server() as url:
        code = main(["batch", str(tmp_path / "in.jsonl"), str(tmp_path / "out.jsonl"), "--url", url])
    assert code == 1
    check_output(tmp_path / "out.jsonl", items)


def test_batch_rejects_bad_lines(tmp_path):
    (tmp_path / "in.jsonl").write_text(json.dumps({"custom_id": "a", "url": "/v1/embeddings", "body": {}}) + "\n")
    with pytest.raises(ValueError, match="line 1"):
        main(["batch", str(tmp_path / "in.jsonl"), str(tmp_path / "out.jsonl"), "--url", "http://127.0.0.1:9"])
