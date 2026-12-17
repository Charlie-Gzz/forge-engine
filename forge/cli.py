"""The `forge` command (inside the dev container): serve, batch.

forge serve [--model qwen3-8b-fp8] [--port 8000]       OpenAI-compatible server
forge batch requests.jsonl results.jsonl [--url URL]    OpenAI Batch-format file, batch lane
forge explain <response-id> [--url URL] [--json]       why a recent request was fast or slow
forge explain --trace trace.json [--url URL]           Chrome / Perfetto trace of recent steps
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

TELEMETRY_OFF = {"HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1", "USE_HUB_KERNELS": "0"}


# ---- serve -------------------------------------------------------------------------------------
def add_engine_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("engine")
    g.add_argument("--model", default="qwen3-8b-fp8", help="key in config/models.yaml, or 'tiny' (random, CPU)")
    g.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp32"])
    g.add_argument("--device", default=None, help="cuda (default) or cpu (default for tiny)")
    g.add_argument("--num-blocks", type=int, default=None, help="KV blocks (default: fill free GPU memory)")
    g.add_argument("--block-size", type=int, default=16)
    g.add_argument("--kv-reserve-gib", type=float, default=2.0, help="GPU memory kept free for activations")
    g.add_argument("--max-model-len", type=int, default=8192)
    g.add_argument("--max-batched-tokens", type=int, default=2048)
    g.add_argument("--max-seqs", type=int, default=64)
    g.add_argument("--aging-ms", type=int, default=5000)
    g.add_argument("--no-prefix-cache", action="store_true")
    # Defaults: the C++/CUDA path on a GPU, the Python reference path on the CPU (see resolve_backends).
    g.add_argument("--kv-backend", choices=["python", "cpp"], help="KV cache manager (default: cpp on a GPU)")
    g.add_argument(
        "--scheduler-backend",
        choices=["python", "cpp"],
        help="scheduler (default: cpp on a GPU when the KV backend is cpp; cpp needs --kv-backend cpp)",
    )
    g.add_argument("--kernels", choices=["reference", "cuda"], help="model runner and sampler (default: cuda on a GPU)")
    g.add_argument("--no-cuda-graphs", action="store_true", help="with --kernels cuda: run decode steps eagerly")
    g.add_argument("--no-fp8-gemm", action="store_true", help="with --kernels cuda: cuBLASLt for every FP8 layer")
    g.add_argument("--no-prefill-kernel", action="store_true", help="with --kernels cuda: gather + SDPA for prefill")
    g.add_argument(
        "--no-cutlass-gemm", action="store_true", help="with --kernels cuda: cuBLASLt for FP8 steps above 64 tokens"
    )
    g.add_argument("--no-glass-box", action="store_true", help="do not record scheduler events or explain requests")
    g.add_argument("--speculative", action="store_true", help="with --kernels cuda: draft with qwen3-0.6b")
    g.add_argument("--spec-k", type=int, default=4, help="tokens drafted per speculative step")
    g.add_argument("--steps-log", metavar="FILE", help="append one JSON line per engine step (energy meter)")
    g.add_argument("--kv-log", metavar="FILE", help="append the KV block map as change rows (replay site)")


def resolve_backends(device: str, kv: str | None, scheduler: str | None, kernels: str | None) -> tuple[str, str, str]:
    """Fill unset backends: the fast C++/CUDA path on a GPU, the Python reference path on the CPU."""
    gpu = device == "cuda"
    kv = kv or ("cpp" if gpu else "python")
    scheduler = scheduler or ("cpp" if gpu and kv == "cpp" else "python")
    kernels = kernels or ("cuda" if gpu else "reference")
    return kv, scheduler, kernels


def engine_config(args):
    from forge.server.engine_client import EngineConfig

    device = args.device or ("cpu" if args.model == "tiny" else "cuda")
    kv, scheduler, kernels = resolve_backends(device, args.kv_backend, args.scheduler_backend, args.kernels)
    return EngineConfig(
        model=args.model, dtype=args.dtype, device=device, num_blocks=args.num_blocks, block_size=args.block_size,
        kv_reserve_gib=args.kv_reserve_gib, max_model_len=args.max_model_len,
        max_batched_tokens=args.max_batched_tokens, max_seqs=args.max_seqs, aging_ms=args.aging_ms,
        prefix_cache=not args.no_prefix_cache, kv_backend=kv,
        scheduler_backend=scheduler, kernels=kernels, cuda_graphs=not args.no_cuda_graphs,
        fp8_gemm=not args.no_fp8_gemm, prefill_kernel=not args.no_prefill_kernel,
        cutlass_gemm=not args.no_cutlass_gemm, glass_box=not args.no_glass_box,
        speculative=args.speculative, spec_k=args.spec_k, steps_log=args.steps_log, kv_log=args.kv_log,
    )  # fmt: skip


def build_app(args, announce: str | None = None):
    """The FastAPI app plus its engine client (the engine process starts with the app)."""
    from forge.model.tokenizer import ChatTokenizer
    from forge.server.api import create_app
    from forge.server.engine_client import EngineClient

    if args.model == "tiny":
        from forge.model.tiny import write_tiny_tokenizer

        tok_dir = write_tiny_tokenizer(Path(tempfile.mkdtemp(prefix="forge-tiny-")))
        aliases: set[str] = set()
    else:
        from forge.dev import load_models, local_path

        tok_dir = local_path(args.model)
        aliases = {load_models()[args.model]["id"]}
    client = EngineClient(engine_config(args))
    return create_app(client, ChatTokenizer(tok_dir), args.model, aliases, announce)


def serve(args) -> int:
    import uvicorn

    url = os.environ.get("FORGE_PUBLIC_URL", f"http://{args.host}:{args.port}")  # set by the host launcher
    app = build_app(args, announce=url)
    print(f"forge: loading {args.model}; will serve on {url}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, access_log=False)
    return 0


# ---- batch -------------------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalServer:
    """A private server on a free localhost port, for `forge batch` without --url."""

    def __init__(self, args):
        import uvicorn

        self.port = free_port()
        config = uvicorn.Config(build_app(args), host="127.0.0.1", port=self.port, log_level="warning")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> str:
        self.thread.start()
        while not self.server.started:
            if not self.thread.is_alive():
                raise RuntimeError("local server failed to start")
            time.sleep(0.1)
        return f"http://127.0.0.1:{self.port}"

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(60)


def read_batch(path: Path) -> list[dict]:
    lines = []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        if item.get("url") not in ("/v1/chat/completions", "/v1/completions") or "body" not in item:
            raise ValueError(f"line {n}: needs 'url' (/v1/chat/completions or /v1/completions) and 'body'")
        item.setdefault("custom_id", f"line-{n}")
        lines.append(item)
    return lines


async def run_batch(url: str, items: list[dict], concurrency: int, model: str | None) -> list[dict]:
    import httpx

    sem = asyncio.Semaphore(concurrency)
    done = 0

    async def one(http: httpx.AsyncClient, item: dict) -> dict:
        nonlocal done
        body = {"lane": "batch", **item["body"], "stream": False}
        if model and "model" not in body:
            body["model"] = model
        async with sem:
            try:
                r = await http.post(url + item["url"], json=body)
                result = {"status_code": r.status_code, "body": r.json()}
                error = None if r.status_code == 200 else r.json().get("error")
            except httpx.HTTPError as e:
                result, error = None, {"message": f"{type(e).__name__}: {e}", "type": "connection_error"}
        done += 1
        if done % 50 == 0 or done == len(items):
            print(f"forge batch: {done}/{len(items)}", file=sys.stderr, flush=True)
        return {"id": f"batch_req_{done}", "custom_id": item["custom_id"], "response": result, "error": error}

    async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10)) as http:
        return await asyncio.gather(*(one(http, it) for it in items))


def batch(args) -> int:
    items = read_batch(Path(args.input))
    if args.url:
        results = asyncio.run(run_batch(args.url.rstrip("/"), items, args.concurrency, None))
    else:
        with LocalServer(args) as url:
            results = asyncio.run(run_batch(url, items, args.concurrency, args.model))
    out = Path(args.output)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    failed = sum(r["error"] is not None for r in results)
    print(f"forge batch: wrote {len(results)} results to {out} ({failed} failed)", file=sys.stderr)
    return 1 if failed else 0


# ---- explain -----------------------------------------------------------------------------------
def explain(args) -> int:
    import httpx

    url = args.url.rstrip("/")
    if args.trace:
        r = httpx.get(f"{url}/forge/trace", timeout=60)
        r.raise_for_status()
        body = r.json()
        Path(args.trace).write_text(json.dumps(body), encoding="utf-8")
        n = len(body["traceEvents"])
        print(f"forge explain: wrote {n} trace events to {args.trace} (open it in ui.perfetto.dev)", file=sys.stderr)
        if not args.request_id:
            return 0
    if not args.request_id:
        print("forge explain: give a response id (or --trace FILE)", file=sys.stderr)
        return 2
    r = httpx.get(f"{url}/forge/requests/{args.request_id}", timeout=10)
    if r.status_code == 404:
        print(f"forge explain: {r.json()['error']['message']}", file=sys.stderr)
        return 1
    r.raise_for_status()
    body = r.json()
    if args.json:
        print(json.dumps(body, indent=2))
        return 0
    print(body["explanation"])
    t = body["timeline"]
    for key, label, unit in (
        ("queue_wait_ms", "queued", "ms"), ("ttft_ms", "first token", "ms"), ("prefill_ms", "prompt read", "ms"),
        ("decode_tok_s", "writing speed", "tokens/s"), ("mean_batch", "batch size while writing", ""),
    ):  # fmt: skip
        if t.get(key) is not None:
            print(f"  {label}: {t[key]:.1f} {unit}".rstrip())
    print(f"  prompt: {t['prompt_tokens']} tokens ({t['cached_tokens']} cached); output: {t['output_tokens']} tokens")
    for pause in t["pauses"]:
        ms = "still paused" if pause["ms"] is None else f"{pause['ms']:.0f} ms"
        print(f"  paused ({pause['reason']}): {ms}")
    return 0


# ---- main --------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="forge", description="Forge LLM inference engine")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    add_engine_args(s)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=serve)

    b = sub.add_parser("batch", help="run an OpenAI Batch-format JSONL file in the batch lane")
    b.add_argument("input")
    b.add_argument("output")
    b.add_argument("--url", help="send to a running server instead of starting one")
    b.add_argument("--concurrency", type=int, default=32)
    add_engine_args(b)
    b.set_defaults(func=batch)

    e = sub.add_parser("explain", help="why a recent request was fast or slow; or export a trace")
    e.add_argument("request_id", nargs="?", help="the id from the response (chatcmpl-... or cmpl-...)")
    e.add_argument("--url", default="http://127.0.0.1:8000")
    e.add_argument("--json", action="store_true", help="print the full answer as JSON")
    e.add_argument("--trace", metavar="FILE", help="write the Chrome / Perfetto trace of recent steps to FILE")
    e.set_defaults(func=explain)

    d = sub.add_parser("dev", help="developer tasks: download-models, check-models, memory-budget")
    d.add_argument("rest", nargs=argparse.REMAINDER)
    d.set_defaults(func=dev)
    return p


def dev(args) -> int:
    from forge.dev import main as dev_main

    return dev_main(args.rest)


def main(argv: list[str] | None = None) -> int:
    for k, v in TELEMETRY_OFF.items():
        os.environ.setdefault(k, v)
    args = parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
