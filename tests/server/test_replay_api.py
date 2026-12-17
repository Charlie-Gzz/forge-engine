"""Replay site through the HTTP API, tiny model on the CPU: GET /forge/trace?format=raw, the live
stream GET /forge/live, the site at /forge/viz/, and the server's --kv-log and --steps-log files."""

import json

import httpx
import pytest

from bench.replay_build import build
from forge.obs.kv_record import replay
from tests.server.util import server, wait_idle


@pytest.fixture(scope="module")
def logged(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    with server(["--kv-log", str(d / "kv.jsonl"), "--steps-log", str(d / "steps.jsonl")]) as u:
        yield u, d


def complete(url: str, prompt: str, max_tokens: int = 6) -> None:
    body = {"model": "tiny", "prompt": prompt, "max_tokens": max_tokens, "ignore_eos": True}
    httpx.post(f"{url}/v1/completions", json=body, timeout=60).raise_for_status()


def test_raw_trace_has_timelines_spans_and_tables(logged):
    url, _ = logged
    complete(url, "Raw record please")
    wait_idle(url)
    rec = httpx.get(f"{url}/forge/trace", params={"format": "raw"}, timeout=30).json()
    assert rec["spans"] and rec["requests"]
    r = rec["requests"][-1]
    assert r["finish"][1] == 6 and r["finish"][2] == "length"
    assert [s[0] for s in r["segments"]] == ["prefill", "decode"]
    assert rec["tables"] == {} and rec["free"] == rec["num_blocks"]  # idle: nothing holds a block
    chrome = httpx.get(f"{url}/forge/trace", timeout=30).json()
    assert "traceEvents" in chrome
    assert httpx.get(f"{url}/forge/trace", params={"format": "nope"}).status_code == 400


def test_kv_log_rebuilds_to_empty_and_builder_reads_the_files(logged, tmp_path):
    url, d = logged
    complete(url, "A longer prompt so the request needs more than one block of the cache " * 3, 20)
    wait_idle(url)
    rows = [json.loads(line) for line in (d / "kv.jsonl").read_text().splitlines()]
    assert rows and any(r["grow"] for r in rows)
    *_, (last, tables) = replay(rows)
    assert tables == {} and last["drop"]
    # the replay builder over the server's own files (no power, so no energy)
    rec = httpx.get(f"{url}/forge/trace", params={"format": "raw"}, timeout=30).json()
    (tmp_path / "record.json").write_text(json.dumps(rec))
    for f in ("kv.jsonl", "steps.jsonl"):
        (tmp_path / f).write_text((d / f).read_text())
    run = {"name": "t", "title": "T", "blurb": "", "recorded_utc": "2026-12-11T00:00:00Z", "engine": {},
           "workload": "tiny", "first_rid": 0}  # fmt: skip
    (tmp_path / "run.json").write_text(json.dumps(run))
    data = build(tmp_path)
    assert data["steps_without_split"] == 0 and data["energy"] is None
    assert all(r["end"] is not None and r["end"] >= r["arrive"] for r in data["requests"])


def test_live_stream_sends_windowed_records(logged):
    url, _ = logged
    with httpx.stream("GET", f"{url}/forge/live", params={"window_s": 5, "interval_s": 0.25}, timeout=30) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        events = []
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
            if len(events) == 2:
                break
    assert all({"now_us", "spans", "requests", "tables", "free"} <= set(e) for e in events)
    assert events[1]["now_us"] > events[0]["now_us"]


def test_site_is_served_from_the_same_origin(logged):
    url, _ = logged
    page = httpx.get(f"{url}/forge/viz/", timeout=10)
    assert page.status_code == 200 and "viz.js" in page.text
    assert httpx.get(f"{url}/forge/viz/viz.js", timeout=10).status_code == 200
