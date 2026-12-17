"""L4 through the HTTP API (CPU tiny model, runs in CI).

The L4 workload is sent as concurrent streaming /v1/completions requests with real-time arrivals,
timed cancellations and mid-stream disconnects. Checks: every request ends (finished, cancelled, or
rejected with a 400 when it can never fit), completed outputs equal their solo run exactly (fp32 CPU),
streamed text equals the decoded token ids, and afterwards the engine is idle with every KV block free.
"""

import asyncio
import json
import os
import tempfile
from pathlib import Path

import httpx
import pytest

from forge.model.tiny import TOKENIZER_VOCAB, tiny_model, write_tiny_tokenizer
from forge.model.tokenizer import ChatTokenizer
from forge.reference.engine import Engine
from tests.server.util import server, wait_idle
from tests.stress import l4

REQUESTS = int(os.environ.get("FORGE_L4_HTTP_REQUESTS", "300"))
STOP_IDS = frozenset({256, 258})
ARRIVAL_S = 0.002  # one workload step of arrival spacing, in seconds
SERVER = ["--num-blocks", "48", "--max-batched-tokens", "32", "--max-seqs", "32", "--max-model-len", "512"]


def workload() -> l4.Workload:
    return l4.Workload(
        seed=11, requests=REQUESTS, vocab=256, num_blocks=48, block_size=8, max_prompt=60, max_new=24, stop_id=258,
        max_batched_tokens=32, max_seqs=32, aging_ms=500, arrivals_per_step=0.7, batch_lane_frac=0.5,
    )  # fmt: skip


def body(s: l4.Spec) -> dict:
    b = {
        "model": "tiny", "prompt": s.prompt, "max_tokens": s.max_tokens, "lane": s.lane.name.lower(),
        "ignore_eos": s.ignore_eos, "return_token_ids": True, "stream": True, "temperature": s.sampling.temperature,
    }  # fmt: skip
    if s.sampling.temperature > 0:
        b |= {"top_p": s.sampling.top_p, "top_k": s.sampling.top_k, "seed": s.sampling.seed}
    return b


async def one(http: httpx.AsyncClient, url: str, s: l4.Spec) -> dict:
    await asyncio.sleep(s.arrive_step * ARRIVAL_S)
    text, pieces = "", 0
    async with http.stream("POST", f"{url}/v1/completions", json=body(s)) as r:
        if r.status_code != 200:
            return {"status": r.status_code}
        async for line in r.aiter_lines():
            if not line.startswith("data: {"):
                continue
            choice = json.loads(line[6:])["choices"][0]
            text += choice["text"]
            if choice["finish_reason"]:
                return {"status": 200, "text": text, "ids": choice["token_ids"], "reason": choice["finish_reason"]}
            pieces += 1
            if s.disconnect_after is not None and pieces >= s.disconnect_after:
                return {"status": 200, "cancelled": True}  # leaving the block drops the connection
    raise AssertionError("stream ended without a finish reason")


async def run_all(url: str, specs: list[l4.Spec]) -> list[dict]:
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(120, connect=10), limits=httpx.Limits(max_connections=None)
    ) as http:

        async def guarded(s: l4.Spec) -> dict:
            task = asyncio.create_task(one(http, url, s))
            if s.cancel_after is None:
                return await task
            try:  # a client that gives up after a while
                return await asyncio.wait_for(task, s.arrive_step * ARRIVAL_S + s.cancel_after * ARRIVAL_S)
            except TimeoutError:
                return {"status": 200, "cancelled": True}

        return await asyncio.gather(*(guarded(s) for s in specs))


def solo(model, s: l4.Spec) -> list[int]:
    engine = Engine(model, -(-(len(s.prompt) + s.max_tokens) // 8), 8, prefix_cache=False, clock=lambda: 0)
    rid = engine.add_request(s.prompt, s.max_tokens, s.sampling, s.lane, STOP_IDS, s.ignore_eos)
    engine.run_until_done()
    return engine.request(rid).output


@pytest.fixture(scope="module")
def run():
    specs = l4.make_specs(workload())
    with server(SERVER) as url:
        results = asyncio.run(run_all(url, specs))
        stats = wait_idle(url, timeout_s=60)
    return specs, results, stats


def test_every_request_ends_and_nothing_leaks(run):
    specs, results, stats = run
    w = workload()
    rejected = [r for r in results if r["status"] == 400]
    assert len(rejected) == w.oversize
    assert all(r["status"] in (200, 400) for r in results)
    assert stats["kv_live_sequences"] == 0 and stats["kv_blocks_free"] == stats["kv_blocks_total"]
    # Some timed cancels fire before the request reaches the server, so "added" is a range.
    completed = sum(r["status"] == 200 and not r.get("cancelled") for r in results)
    assert completed <= stats["requests_added"] <= len(results) - len(rejected)
    cancelled = sum(r.get("cancelled", False) for r in results)
    # How many timed cancels land before their request finishes depends on machine speed (CI saw 14 of 300),
    # so this only checks that cancellation paths ran at all; the exact paths are counted in test_l4_cpu.
    assert cancelled >= REQUESTS // 40, cancelled
    assert stats["requests_aborted"] <= cancelled


def test_completed_outputs_match_solo_runs(run):
    specs, results, _ = run
    tok = ChatTokenizer(write_tiny_tokenizer(Path(tempfile.mkdtemp()) / "tok"))
    model = tiny_model(seed=0, vocab=TOKENIZER_VOCAB)
    checked = 0
    for s, r in zip(specs, results, strict=True):
        if r["status"] != 200 or r.get("cancelled"):
            continue
        assert r["ids"] == solo(model, s), f"prompt {s.prompt[:8]}..."
        assert r["text"] == tok.decode(r["ids"])
        checked += 1
    assert checked >= REQUESTS * 3 // 4, checked
