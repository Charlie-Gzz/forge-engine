"""The benchmark load generator against a real (tiny, CPU) Forge server: open loop, closed loop, lanes."""

import asyncio

import pytest

from bench.loadgen import metrics, runner
from tests.server.util import server, wait_idle


@pytest.fixture(scope="module")
def url():
    with server() as u:
        yield u


def reqs(n, lane="interactive", gap=0.05, max_tokens=12):
    msgs = [{"role": "user", "content": "count to ten"}]
    return [{"id": i, "t": i * gap, "messages": msgs, "max_tokens": max_tokens, "lane": lane} for i in range(n)]


def test_open_loop_exact_lengths_and_metrics(url):
    target = runner.Target(url, "tiny", {"lane": "interactive"})
    part = runner.level_slice(reqs(40), 0, 1.0, 1.5)  # arrivals over 1.5 s
    res = asyncio.run(runner.open_loop(target, part, 0.5, 1.0, 30))
    assert all(r.status == "ok" for r in res)
    assert all(r.output_tokens == 12 and r.prompt_tokens > 0 for r in res)  # ignore_eos forces the length
    assert all(r.sent >= r.scheduled - 0.01 for r in res)  # nothing sent early
    s = metrics.summarize(res, "interactive", 1.0, {"ttft_s": 2.0, "tpot_s": 0.1})
    assert s["requests"] == sum(r.phase == "measure" for r in res) > 0
    assert s["finished"] == s["requests"] and s["length_mismatch"] == 0
    wait_idle(url)


def test_closed_loop_and_mixed_lanes(url):
    target = runner.Target(url, "tiny", {"lane": "interactive"})
    res = asyncio.run(runner.closed_loop(target, reqs(12, "batch"), 4, 60))
    assert [r.status for r in res] == ["ok"] * 12 and {r.lane for r in res} == {"batch"}
    inter = runner.level_slice(reqs(30), 0, 1.0, 1.0)
    mixed = asyncio.run(runner.mixed(target, inter, reqs(8, "batch", max_tokens=40), 2, 0.2, 0.8, 30))
    assert {r.lane for r in mixed} == {"interactive", "batch"}
    assert all(r.status == "ok" for r in mixed)
    wait_idle(url)


def test_timeouts_mark_requests_incomplete(url):
    target = runner.Target(url, "tiny", {"lane": "interactive"})
    long = reqs(3, max_tokens=400)
    res = asyncio.run(runner.closed_loop(target, long, 1, 0.3))
    assert any(r.status == "incomplete" for r in res)
    wait_idle(url)
