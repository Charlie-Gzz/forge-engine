"""One streaming chat request against any OpenAI-compatible server, timed on the client.

Timestamps are `time.perf_counter()` seconds relative to the run start. A chunk "with content" is any
SSE chunk carrying non-empty text; its arrival time is what the user sees.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field

import httpx


@dataclass
class Result:
    id: int
    lane: str
    phase: str  # warmup | measure
    scheduled: float  # planned send time
    sent: float = -1.0
    first: float = -1.0  # first content chunk
    done: float = -1.0
    chunk_times: list[float] = field(default_factory=list)
    prompt_tokens: int = -1  # as counted by the server (usage)
    output_tokens: int = -1
    expected_output: int = -1
    finish_reason: str | None = None
    status: str = "pending"  # ok | error | incomplete | pending
    error: str | None = None

    @property
    def ttft(self) -> float | None:
        return self.first - self.sent if self.first >= 0 else None

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first (seconds)."""
        if self.status != "ok" or self.output_tokens < 2:
            return None
        return (self.chunk_times[-1] - self.first) / (self.output_tokens - 1)

    def itls(self) -> list[float]:
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:], strict=False)]

    def to_json(self) -> dict:
        d = asdict(self)
        d["chunk_times"] = [round(x, 5) for x in self.chunk_times]
        return d


async def send(http: httpx.AsyncClient, url: str, body: dict, res: Result, t0: float) -> None:
    """POST a streaming chat completion and fill `res`. Never raises (errors go into `res`)."""
    res.sent = time.perf_counter() - t0
    try:
        async with http.stream("POST", url, json=body) as r:
            if r.status_code != 200:
                res.status = "error"
                res.error = f"HTTP {r.status_code}: {(await r.aread())[:300].decode(errors='replace')}"
                return
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    res.status, res.error = "error", str(chunk["error"])[:300]
                    return
                now = time.perf_counter() - t0
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        if res.first < 0:
                            res.first = now
                        res.chunk_times.append(now)
                    if choice.get("finish_reason"):
                        res.finish_reason = choice["finish_reason"]
                usage = chunk.get("usage")
                if usage:
                    res.prompt_tokens = usage.get("prompt_tokens", -1)
                    res.output_tokens = usage.get("completion_tokens", -1)
        res.done = time.perf_counter() - t0
        res.status = "ok" if res.first >= 0 else "error"
        if res.status == "error":
            res.error = "no content received"
    except asyncio.CancelledError:
        res.status = "incomplete"
        raise
    except (httpx.HTTPError, json.JSONDecodeError) as e:
        res.status, res.error = "error", f"{type(e).__name__}: {e}"[:300]
