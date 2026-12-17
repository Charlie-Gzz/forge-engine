"""OpenAI-compatible HTTP API (FastAPI). Runs in the API process; the model runs in the engine process.

Endpoints: POST /v1/chat/completions, POST /v1/completions (both with SSE streaming), GET /v1/models,
GET /health, GET /metrics (Prometheus), GET /forge/stats (engine counters, used by tests).
A client that disconnects mid-request has its request aborted in the engine, freeing its KV blocks.

Glass box: GET /forge/requests/{id} explains a recent request (the id from its response; `forge
explain` uses it), GET /forge/trace returns a Chrome / Perfetto trace, and a request with `"forge": true`
gets the explanation in a `forge` field of its response.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST

from forge.model.tokenizer import ChatTokenizer
from forge.obs.metrics import Metrics
from forge.server import protocol as P
from forge.server.engine_client import EngineClient, Fatal, Rejected
from forge.server.streaming import Detokenizer, sse


class APIError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        type_: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
    ):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.param = status, message, type_, code, param


@dataclass
class Generation:
    """One request in flight: feeds engine outputs through the detokenizer and records metrics."""

    client: EngineClient
    metrics: Metrics
    tokenizer: ChatTokenizer
    req: P._Common
    prompt: list[int]
    max_tokens: int
    rid: int = -1
    out_ids: list[int] = field(default_factory=list)
    text: str = ""
    finish_reason: str | None = None
    done: bool = False
    _queue: asyncio.Queue | None = None

    def start(self) -> None:
        stop_ids = frozenset(self.tokenizer.stop_ids)
        temperature = self.req.temperature
        self.rid, self._queue = self.client.submit(
            dict(
                prompt=self.prompt, max_tokens=self.max_tokens, temperature=temperature, top_p=self.req.top_p,
                top_k=self.req.top_k, seed=self.req.seed, lane=self.req.lane, stop_ids=stop_ids,
                ignore_eos=self.req.ignore_eos, grammar=self.req.grammar(),
            )
        )  # fmt: skip
        self.t_arrive = time.monotonic()
        self.t_last = None

    async def pieces(self) -> AsyncIterator[str]:
        """Yield text pieces as they become safe to send; sets finish_reason at the end."""
        detok = Detokenizer(lambda ids: self.tokenizer.decode(ids), self.req.stop_strings())
        while True:
            item = await self._queue.get()
            if isinstance(item, Rejected):
                self.done = True
                self.client.release(self.rid)
                self.metrics.rejected.inc()
                raise APIError(400, item.message)
            if isinstance(item, Fatal):
                self.done = True
                self.client.release(self.rid)
                raise APIError(503, "engine failed", "server_error")
            token, finished, reason = item
            self._timing()
            self.out_ids.append(token)
            piece = detok.add(token)
            if detok.stopped:  # a stop string: end here and free the engine's slot
                self.finish_reason = "stop"
                self.client.abort(self.rid, stop_string=True)
                self.done = True
            elif finished:
                self.finish_reason = reason
                self.client.release(self.rid)
                self.done = True
                piece += detok.finish()
            if piece:
                self.text += piece
                yield piece
            if self.done:
                self._finish_metrics()
                return

    def close(self) -> None:
        """Abort in the engine if still running (client gone, error, cancellation). Idempotent."""
        if not self.done and self.rid >= 0:
            self.client.abort(self.rid)
            self.done = True
            self.metrics.requests.labels(self.req.lane, "cancelled").inc()

    def usage(self) -> dict:
        return P.usage(len(self.prompt), len(self.out_ids))

    def _timing(self) -> None:
        now = time.monotonic()
        if self.t_last is None:
            self.metrics.ttft.labels(self.req.lane).observe(now - self.t_arrive)
        else:
            self.metrics.itl.labels(self.req.lane).observe(now - self.t_last)
        self.t_last = now
        self.metrics.generation_tokens.inc()

    def _finish_metrics(self) -> None:
        self.metrics.requests.labels(self.req.lane, self.finish_reason or "unknown").inc()
        self.metrics.e2e.labels(self.req.lane).observe(time.monotonic() - self.t_arrive)


def create_app(
    client: EngineClient, tokenizer: ChatTokenizer, served_name: str, aliases: set[str], announce: str | None = None
) -> FastAPI:
    metrics = Metrics()
    created = P.now()
    names = {served_name, *aliases}
    engine_ids: OrderedDict[str, int] = OrderedDict()  # response id -> engine request id (recent ones)

    def remember(api_id: str, gen: Generation) -> None:
        engine_ids[api_id] = gen.rid
        while len(engine_ids) > client.keep_explanations:
            engine_ids.popitem(last=False)

    def forge_field(api_id: str, gen: Generation) -> dict:
        payload = client.explanation(gen.rid)
        if payload is None:  # ended on a stop string: the engine's answer is still on its way
            return {"explanation": None, "pending": True, "url": f"/forge/requests/{api_id}"}
        return public_explanation(payload)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        if not client.alive():
            await asyncio.to_thread(client.start)
        if announce:
            i = client.info
            print(
                f"forge: ready on {announce} ({served_name}, {i['dtype']}, {i['kv_tokens']} KV tokens, "
                f"warm-up {i.get('warmup_s', 0)} s). Stop with Ctrl+C.",
                flush=True,
            )

        async def poll_stats():
            while True:
                metrics.update_engine(client.stats)
                await asyncio.sleep(0.5)

        poller = asyncio.create_task(poll_stats())
        try:
            yield
        finally:
            poller.cancel()
            await asyncio.to_thread(client.stop)

    app = FastAPI(title="Forge", lifespan=lifespan)

    @app.exception_handler(APIError)
    async def _api_error(_: Request, e: APIError):
        return JSONResponse(P.error_body(e.message, e.type, e.code, e.param), status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        where = ".".join(str(x) for x in first.get("loc", ()) if x != "body")
        return JSONResponse(P.error_body(f"{where}: {first.get('msg', 'invalid request')}", param=where), 400)

    # ---- helpers ---------------------------------------------------------------------------
    def check_ready() -> None:
        if not client.alive():
            raise APIError(503, "engine not running", "server_error")

    def check_model(name: str) -> None:
        if name not in names:
            raise APIError(404, f"model {name!r} not found; this server serves {served_name!r}", code="model_not_found")

    def plan_tokens(req: P._Common, prompt: list[int]) -> int:
        info = client.info
        context = min(info["max_model_len"], info["kv_tokens"])
        room = context - len(prompt)
        if room < 1:
            raise APIError(400, f"prompt has {len(prompt)} tokens; the context limit is {context}")
        limit = req.limit()
        if limit is None:
            return room  # default: whatever fits (blocks are allocated as tokens are generated)
        if limit > room:
            raise APIError(400, f"prompt ({len(prompt)}) + max_tokens ({limit}) exceeds the context limit ({context})")
        return limit

    def new_generation(req: P._Common, prompt: list[int]) -> Generation:
        check_ready()
        check_model(req.model)
        gen = Generation(client, metrics, tokenizer, req, prompt, plan_tokens(req, prompt))
        metrics.prompt_tokens.inc(len(prompt))
        gen.start()
        return gen

    async def collect(gen: Generation, request: Request) -> None:
        """Non-streaming: gather all text, aborting if the client goes away meanwhile."""

        async def drain():
            async for _ in gen.pieces():
                pass

        task = asyncio.create_task(drain())
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.5)
                if not task.done() and await request.is_disconnected():
                    task.cancel()
            await task
        finally:
            gen.close()

    def stream(gen: Generation, chunk, final, include_usage: bool) -> StreamingResponse:
        async def body():
            try:
                first = chunk(None)
                if first is not None:
                    yield sse(first)
                async for piece in gen.pieces():
                    yield sse(chunk(piece))
                yield sse(final())
                if include_usage:
                    yield sse(usage_chunk())
                yield sse("[DONE]")
            except APIError as e:
                yield sse(P.error_body(e.message, e.type, e.code))
            finally:
                gen.close()

        def usage_chunk():
            out = final()
            out["choices"] = []
            out["usage"] = gen.usage()
            return out

        return StreamingResponse(body(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ---- endpoints -------------------------------------------------------------------------
    @app.get("/health")
    async def health():
        if client.alive():
            return {"status": "ok"}
        return JSONResponse({"status": "unavailable", "detail": client.fatal}, status_code=503)

    @app.get("/v1/models")
    async def models():
        return {
            "object": "list",
            "data": [{"id": served_name, "object": "model", "created": created, "owned_by": "forge"}],
        }

    @app.get("/metrics")
    async def prometheus():
        metrics.update_engine(client.stats)
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/forge/stats")
    async def stats():
        return {"engine": client.stats, "info": client.info}

    @app.get("/forge/requests/{api_id}")
    async def forge_request(api_id: str):
        rid = engine_ids.get(api_id)
        payload = None if rid is None else client.explanation(rid)
        if payload is None:
            raise APIError(404, f"no explanation for {api_id!r} (unknown, too old, or still running)", code="not_found")
        return {"id": api_id} | public_explanation(payload)

    @app.get("/forge/clock")
    async def forge_clock():
        return {"time": time.time()}  # the host's energy meter aligns its power samples with this clock

    @app.get("/forge/trace")
    async def forge_trace(format: str = "chrome"):
        if format not in ("chrome", "raw"):
            raise APIError(400, "format must be chrome or raw", param="format")
        try:
            events = await client.trace(raw=format == "raw")
        except TimeoutError as e:
            raise APIError(503, "the engine did not answer in time", "server_error") from e
        if format == "raw":
            return events  # the replay record (forge.obs.replay): step spans and request timelines
        return {"traceEvents": events, "displayTimeUnit": "ms"}

    @app.get("/forge/live")
    async def forge_live(request: Request, window_s: float = 30.0, interval_s: float = 0.5):
        """Server-sent events for the live view (/forge/viz/?live=1): every interval_s, the glass box's
        record of the last window_s seconds plus the current block tables (forge.server.engine_client)."""
        window_s = min(max(window_s, 1.0), 120.0)
        interval_s = min(max(interval_s, 0.25), 5.0)

        async def stream():
            while not await request.is_disconnected():
                with contextlib.suppress(TimeoutError):
                    yield sse(await client.trace(raw=True, window_s=window_s))
                await asyncio.sleep(interval_s)

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/v1/chat/completions")
    async def chat(req: P.ChatCompletionRequest, request: Request):
        try:
            messages = [
                {"role": "system" if m.role == "developer" else m.role, "content": m.text()} for m in req.messages
            ]
        except ValueError as e:
            raise APIError(400, str(e), param="messages") from e
        prompt = tokenizer.encode_chat(messages, enable_thinking=req.enable_thinking)
        gen = new_generation(req, prompt)
        rid, created_at = P.new_id("chatcmpl"), P.now()
        remember(rid, gen)

        def base() -> dict:
            return {"id": rid, "object": "chat.completion.chunk", "created": created_at, "model": served_name}

        if req.stream:

            def chunk(piece):
                delta = {"role": "assistant", "content": ""} if piece is None else {"content": piece}
                return base() | {"choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": None}]}

            def final():
                choice = {"index": 0, "delta": {}, "logprobs": None, "finish_reason": gen.finish_reason}
                if req.return_token_ids:
                    choice["token_ids"] = gen.out_ids
                out = base() | {"choices": [choice]}
                if req.forge:
                    out["forge"] = forge_field(rid, gen)
                return out

            include = bool(req.stream_options and req.stream_options.include_usage)
            return stream(gen, chunk, final, include)

        await collect(gen, request)
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": gen.text},
            "logprobs": None,
            "finish_reason": gen.finish_reason,
        }
        out = {"id": rid, "object": "chat.completion", "created": created_at, "model": served_name}
        out |= {"choices": [choice], "usage": gen.usage()}
        if req.return_token_ids:
            choice["token_ids"] = gen.out_ids
            out["prompt_token_ids"] = prompt
        if req.forge:
            out["forge"] = forge_field(rid, gen)
        return out

    @app.post("/v1/completions")
    async def completions(req: P.CompletionRequest, request: Request):
        if isinstance(req.prompt, str):
            prompt = tokenizer.encode(req.prompt)
        else:
            vocab = client.info.get("vocab_size", 0)
            if any(t < 0 or t >= vocab for t in req.prompt):
                raise APIError(400, f"prompt token ids must be in [0, {vocab})", param="prompt")
            prompt = list(req.prompt)
        if not prompt:
            raise APIError(400, "prompt encodes to zero tokens", param="prompt")
        gen = new_generation(req, prompt)
        rid, created_at = P.new_id("cmpl"), P.now()
        remember(rid, gen)

        def base() -> dict:
            return {"id": rid, "object": "text_completion", "created": created_at, "model": served_name}

        if req.stream:

            def chunk(piece):
                if piece is None:
                    return None
                return base() | {"choices": [{"index": 0, "text": piece, "logprobs": None, "finish_reason": None}]}

            def final():
                choice = {"index": 0, "text": "", "logprobs": None, "finish_reason": gen.finish_reason}
                if req.return_token_ids:
                    choice["token_ids"] = gen.out_ids
                out = base() | {"choices": [choice]}
                if req.forge:
                    out["forge"] = forge_field(rid, gen)
                return out

            include = bool(req.stream_options and req.stream_options.include_usage)
            return stream(gen, chunk, final, include)

        await collect(gen, request)
        choice = {"index": 0, "text": gen.text, "logprobs": None, "finish_reason": gen.finish_reason}
        out = base() | {"choices": [choice], "usage": gen.usage()}
        if req.return_token_ids:
            choice["token_ids"] = gen.out_ids
            out["prompt_token_ids"] = prompt
        if req.forge:
            out["forge"] = forge_field(rid, gen)
        return out

    site = Path(__file__).resolve().parents[2] / "site"
    if site.is_dir():  # the replay site; its live view reads /forge/live from the same origin
        app.mount("/forge/viz", StaticFiles(directory=site, html=True), name="viz")
    return app


PUBLIC_FIELDS = (
    "lane", "prompt_tokens", "cached_tokens", "queue_wait_ms", "ttft_ms", "prefill_ms", "output_tokens",
    "decode_tok_s", "mean_batch", "wait_reason", "running_while_waiting", "finish_reason",
)  # fmt: skip


def public_explanation(payload: dict) -> dict:
    """The explanation and the numbers behind it (engine-internal ids and clock values left out)."""
    s = payload["summary"]
    timeline = {k: s[k] for k in PUBLIC_FIELDS}
    timeline["pauses"] = [{"reason": r, "ms": None if d is None else d / 1e3} for r, d in s["pauses"]]
    return {
        "explanation": payload["explanation"],
        "timeline": timeline,
        "typical_decode_tok_s": payload["typical_decode_tok_s"],
    }
