"""Open-loop and closed-loop traffic for one benchmark point.

Open loop: request i is sent at t_i / rate seconds, whatever the server is doing (BurstGPT-shaped
arrivals). Requests scheduled in [0, warmup_s) are warm-up; [warmup_s, warmup_s + measure_s) are
measured. After the last arrival the run waits up to drain_s for in-flight requests, then cancels the
rest (status "incomplete"; they count as SLO misses).
Closed loop: `concurrency` clients each send their next request as soon as the previous one ends.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

import httpx

from bench.loadgen.client import Result, send


@dataclass(frozen=True)
class Target:
    """How to talk to one engine."""

    base_url: str  # e.g. http://127.0.0.1:8000
    model: str
    extra: dict  # engine-specific body fields (thinking off, lanes)


def body(target: Target, req: dict) -> dict:
    b = {
        "model": target.model,
        "messages": req["messages"],
        "max_tokens": req["max_tokens"],
        "temperature": 0,
        "ignore_eos": True,  # every engine generates exactly max_tokens (docs/METHOD.md, section 3)
        "stream": True,
        "stream_options": {"include_usage": True},
        **target.extra,
    }
    if "lane" in target.extra:  # engines with lanes get the request's own lane
        b["lane"] = req["lane"]
    return b


def level_slice(requests: list[dict], start: int, rate: float, span_s: float) -> list[dict]:
    """The next round(rate * span_s) requests from `start`, their trace times rescaled to fill span_s.

    The average rate over the span is exactly `rate`; the burst pattern inside the span is the trace's.
    (Dividing trace times by the rate alone kept each stretch's local density: a level meant to offer
    8.5 req/s offered 1.4. Fixed after the first run; docs/METHOD.md, section 3, change 1.)
    """
    n = max(1, round(rate * span_s))
    if start + n >= len(requests):
        raise ValueError(f"workload too short for rate {rate}: needs {n} requests from {start}")
    seg = requests[start : start + n + 1]  # the request after the slice marks where the span ends
    t0, t_end = seg[0]["t"], seg[-1]["t"]
    scale = span_s / (t_end - t0) if t_end > t0 else 0.0
    return [{**r, "at": (r["t"] - t0) * scale if scale else i * span_s / n} for i, r in enumerate(seg[:n])]


def level_requests(requests: list[dict], start: int, rate: float, warmup_s: float, measure_s: float) -> list[dict]:
    """One load level: warm-up and measured windows sliced separately, so each offers exactly `rate`
    on average (a burst in the trace can't move load from the measured window into the warm-up)."""
    warm = level_slice(requests, start, rate, warmup_s)
    measured = level_slice(requests, start + len(warm), rate, measure_s)
    return warm + [{**r, "at": r["at"] + warmup_s} for r in measured]


def client(limit: int = 4096) -> httpx.AsyncClient:
    limits = httpx.Limits(max_connections=limit, max_keepalive_connections=limit)
    return httpx.AsyncClient(timeout=httpx.Timeout(None, connect=30), limits=limits)


async def open_loop(target: Target, reqs: list[dict], warmup_s: float, measure_s: float, drain_s: float,
                    t0: float | None = None) -> list[Result]:  # fmt: skip
    """t0: perf_counter() value that run time 0 maps to (default: now)."""
    url = target.base_url + "/v1/chat/completions"
    results = []
    for r in reqs:
        phase = "warmup" if r["at"] < warmup_s else "measure"
        results.append(Result(r["id"], r["lane"], phase, r["at"], expected_output=r["max_tokens"]))
    async with client() as http:
        t0 = time.perf_counter() if t0 is None else t0

        async def one(r: dict, res: Result):
            delay = r["at"] - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            await send(http, url, body(target, r), res, t0)

        tasks = [asyncio.create_task(one(r, res)) for r, res in zip(reqs, results, strict=True)]
        deadline = warmup_s + measure_s + drain_s
        _, pending = await asyncio.wait(tasks, timeout=max(0.0, deadline - (time.perf_counter() - t0)))
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    for res in results:
        if res.status == "pending":
            res.status = "incomplete"
    return results


async def closed_loop(target: Target, reqs: list[dict], concurrency: int, timeout_s: float,
                      t0: float | None = None) -> list[Result]:  # fmt: skip
    url = target.base_url + "/v1/chat/completions"
    results = [Result(r["id"], r["lane"], "measure", 0.0, expected_output=r["max_tokens"]) for r in reqs]
    queue: asyncio.Queue = asyncio.Queue()
    for item in zip(reqs, results, strict=True):
        queue.put_nowait(item)
    async with client() as http:
        t0 = time.perf_counter() if t0 is None else t0

        async def worker():
            while not queue.empty():
                r, res = queue.get_nowait()
                res.scheduled = time.perf_counter() - t0
                await send(http, url, body(target, r), res, t0)

        workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
        _, pending = await asyncio.wait(workers, timeout=max(0.0, timeout_s - (time.perf_counter() - t0)))
        for w in pending:
            w.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    for res in results:
        if res.status == "pending":
            res.status = "incomplete"
    return results


async def mixed(target: Target, inter: list[dict], batch: list[dict], concurrency: int, warmup_s: float,
                measure_s: float, drain_s: float, t0: float | None = None) -> list[Result]:  # fmt: skip
    """Interactive open-loop traffic with a closed-loop batch job running underneath (one clock)."""
    t0 = time.perf_counter() if t0 is None else t0
    total = warmup_s + measure_s + drain_s
    batch_task = asyncio.create_task(closed_loop(target, batch, concurrency, total, t0))
    await asyncio.sleep(0)
    inter_results = await open_loop(target, inter, warmup_s, measure_s, drain_s, t0)
    batch_results = await batch_task  # stops at the same deadline; unfinished ones are "incomplete"
    return inter_results + batch_results
