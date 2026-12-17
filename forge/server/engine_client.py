"""Engine process and the API-side client (the web server never stalls the GPU loop).

The engine process owns the model and runs `Engine.step()` in a loop. The API process talks to it
over two `multiprocessing` queues: requests and aborts go in, per-step token batches, rejections and
periodic stats come out. A reader thread in the API process routes outputs to per-request asyncio
queues.

Glass box: when a request ends, the engine process sends its explanation just before the tokens
that end it, so the API side has it when it builds the final response.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import queue
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field

# ---- messages (picklable) ----------------------------------------------------------------------


@dataclass(frozen=True)
class EngineConfig:
    model: str  # key in config/models.yaml, or "tiny" (random weights, CPU)
    dtype: str = "auto"  # auto | bf16 | fp32
    device: str = "cuda"
    num_blocks: int | None = None  # None: fill free GPU memory (minus kv_reserve_gib)
    block_size: int = 16
    kv_reserve_gib: float = 2.0  # measured need up to 1.41 GiB under load on the RTX 5080 (docs/METHOD.md, section 5)
    max_model_len: int = 8192
    max_batched_tokens: int = 2048
    max_seqs: int = 64
    aging_ms: int = 5000
    prefix_cache: bool = True
    kv_backend: str = "python"  # python | cpp (forge.reference.engine.BACKENDS)
    scheduler_backend: str = "python"  # python | cpp (needs kv_backend="cpp")
    kernels: str = "reference"  # reference | cuda (forge.reference.engine.KERNELS)
    cuda_graphs: bool = True  # decode steps replay CUDA graphs (kernels="cuda" only)
    fp8_gemm: bool = True  # Forge FP8 GEMM for steps of <= 64 tokens (kernels="cuda" only)
    prefill_kernel: bool = True  # Forge prefill attention (kernels="cuda" only)
    cutlass_gemm: bool = True  # CUTLASS FP8 GEMM above 64 tokens, if built (kernels="cuda", fp8_gemm only)
    stats_interval_s: float = 0.25
    glass_box: bool = True  # record scheduler events and explain every request
    speculative: bool = False  # draft with qwen3-0.6b BF16 on small decode steps (kernels="cuda" only)
    spec_k: int = 4
    steps_log: str | None = None  # write one JSON line per engine step here (energy meter)
    grammar: bool = True  # structured output, if forge._core has the grammar engine
    kv_log: str | None = None  # write the KV block map as change rows here (replay site)


@dataclass(frozen=True)
class Submit:
    rid: int
    prompt: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int | None
    lane: str
    stop_ids: frozenset[int]
    ignore_eos: bool
    grammar: tuple[str, str] | None = None  # structured output: (kind, spec)


@dataclass(frozen=True)
class Abort:
    rid: int
    stop_string: bool = False  # the API ended it on a stop string: a normal finish, not a cancel


@dataclass(frozen=True)
class Shutdown:
    pass


@dataclass(frozen=True)
class Ready:
    info: dict


@dataclass(frozen=True)
class Tokens:
    items: list[tuple[int, int, bool, str | None]]  # (rid, token, finished, finish_reason)


@dataclass(frozen=True)
class Rejected:
    rid: int
    message: str


@dataclass(frozen=True)
class Stats:
    values: dict


@dataclass(frozen=True)
class Explained:
    items: list[tuple[int, dict]]  # (rid, Engine.explain payload)


@dataclass(frozen=True)
class TraceRequest:
    raw: bool = False  # the replay record (forge.obs.replay) instead of Chrome trace events
    window_s: float | None = None  # raw only: just the last window_s seconds (the live view)

    @property
    def key(self) -> tuple:
        return (self.raw, self.window_s)


@dataclass(frozen=True)
class Trace:
    events: list[dict] | dict  # Chrome trace events (forge.obs.trace_export), or the replay record
    key: tuple = (False, None)  # the TraceRequest's key, so each waiter gets the answer it asked for


@dataclass(frozen=True)
class Fatal:
    message: str


# ---- engine process ----------------------------------------------------------------------------


def trace_answer(engine, msg: TraceRequest) -> list[dict] | dict:
    """Chrome trace events, or the glass box's raw record plus the current block tables."""
    from forge.obs.replay import box_record
    from forge.obs.trace_export import trace_events

    box = engine.box
    if not msg.raw:
        return trace_events(box) if box is not None else []
    now = engine.clock_us()
    since = None if msg.window_s is None else now - int(msg.window_s * 1e6)
    rec = box_record(box, since) if box is not None else {"spans": [], "requests": [], "dropped_events": 0}
    rec["now_us"] = now
    rec["tables"] = {r.id: list(engine.kv.table(r.id)) for r in engine.scheduler.running}
    rec["free"] = engine.kv.num_free()
    rec["num_blocks"] = engine.kv.num_blocks
    rec["block_size"] = engine.kv.block_size
    return rec


SPEC_RESERVE_GIB = 2.0  # draft KV (8,192 tokens of Qwen3-0.6B, 0.9 GiB), graphs, verify steps: about 1.5 GiB measured


def check_num_blocks(requested: int, fits: int, reserve_gib: float, speculative: bool) -> int:
    """Refuse a KV cache that does not fit next to the reserve. Past the card's memory, the Windows driver
    pages GPU memory to system RAM instead of failing, and steps stall for seconds (seen with speculative decoding)."""
    if requested > fits:
        draft = " (including the draft model's cache)" if speculative else ""
        raise ValueError(
            f"--num-blocks {requested} does not fit: keeping {reserve_gib} GiB free{draft}, at most {fits} blocks "
            "fit on this GPU. Lower --num-blocks or leave it unset."
        )
    return requested


def build_engine(cfg: EngineConfig):
    """Load the model and build the reference engine. Returns (engine, info dict)."""
    import torch

    from forge.model.qwen3 import Qwen3
    from forge.reference.engine import Engine, auto_num_blocks
    from forge.reference.scheduler import SchedulerConfig

    if cfg.model == "tiny":
        from forge.model.tiny import TOKENIZER_VOCAB, tiny_model

        model = tiny_model(seed=0, vocab=TOKENIZER_VOCAB, device=cfg.device)
    else:
        from forge.dev import local_path
        from forge.model.weights import Qwen3Config

        path = local_path(cfg.model)
        fp8 = Qwen3Config.from_dir(path).fp8
        dtype = {"auto": torch.bfloat16, "bf16": torch.bfloat16, "fp32": torch.float32}[cfg.dtype]
        if fp8 and dtype == torch.float32:
            raise ValueError("fp32 mode needs a dense (non-FP8) model")
        model = Qwen3.load(path, device=cfg.device, dtype=dtype)
    draft = None
    if cfg.speculative:  # loaded before sizing the target's KV cache; its own cache and graphs come later
        from forge.dev import local_path

        draft = Qwen3.load(local_path("qwen3-0.6b"), device=cfg.device, dtype=torch.bfloat16)
    reserve = cfg.kv_reserve_gib + (SPEC_RESERVE_GIB if cfg.speculative else 0.0)
    num_blocks = cfg.num_blocks
    if cfg.device == "cuda":
        fits = auto_num_blocks(model, cfg.block_size, reserve)
        num_blocks = fits if num_blocks is None else check_num_blocks(num_blocks, fits, reserve, cfg.speculative)
    elif num_blocks is None:
        num_blocks = 512
    constraints = build_constraints(cfg, model) if cfg.grammar else None
    sched = SchedulerConfig(max_batched_tokens=cfg.max_batched_tokens, max_seqs=cfg.max_seqs, aging_ms=cfg.aging_ms)
    engine = Engine(
        model, num_blocks, cfg.block_size, scheduler=sched, prefix_cache=cfg.prefix_cache,
        max_model_len=cfg.max_model_len, kv_backend=cfg.kv_backend,
        scheduler_backend=cfg.scheduler_backend, kernels=cfg.kernels, cuda_graphs=cfg.cuda_graphs,
        fp8_gemm=cfg.fp8_gemm, prefill_kernel=cfg.prefill_kernel, cutlass_gemm=cfg.cutlass_gemm,
        glass_box=cfg.glass_box, draft=draft, spec_k=cfg.spec_k, steps_log=cfg.steps_log, constraints=constraints,
        kv_log=cfg.kv_log,
    )  # fmt: skip
    info = {
        "model": cfg.model,
        "dtype": str(model.dtype).removeprefix("torch."),
        "fp8_weights": bool(model.cfg.fp8),
        "num_blocks": num_blocks,
        "block_size": cfg.block_size,
        "kv_tokens": num_blocks * cfg.block_size,
        "max_model_len": cfg.max_model_len,
        "kv_backend": cfg.kv_backend,
        "scheduler_backend": cfg.scheduler_backend,
        "kernels": cfg.kernels,
        "cuda_graphs": cfg.kernels == "cuda" and cfg.cuda_graphs,
        "fp8_gemm": cfg.kernels == "cuda" and cfg.fp8_gemm,
        "prefill_kernel": cfg.kernels == "cuda" and cfg.prefill_kernel,
        "cutlass_gemm": bool(getattr(engine.runner, "cutlass_gemm", False)),  # False when not built
        "vocab_size": model.cfg.vocab_size,
        "glass_box": cfg.glass_box,
        "structured_output": constraints is not None,
        "speculative": cfg.speculative,
        "spec_k": cfg.spec_k if cfg.speculative else None,
    }
    return engine, info


def build_constraints(cfg: EngineConfig, model):
    """The grammar engine over the model's tokenizer, or None if forge._core was built without it."""
    from forge import core

    if not core.available() or not getattr(core.load(), "HAS_GRAMMAR", False):
        return None
    from forge.grammar import Constraints, grammar_vocab

    if cfg.model == "tiny":
        import tempfile
        from pathlib import Path

        from forge.model.tiny import write_tiny_tokenizer

        tok_dir = write_tiny_tokenizer(Path(tempfile.mkdtemp(prefix="forge-tiny-")))
    else:
        from forge.dev import local_path

        tok_dir = local_path(cfg.model)
    vocab, stop_ids = grammar_vocab(tok_dir)
    return Constraints(vocab, model.cfg.vocab_size, stop_ids)


def engine_stats(engine, totals: dict) -> dict:
    kv = engine.kv
    sched = engine.scheduler
    return {
        "running": len(sched.running),
        "waiting": len(sched.waiting),
        "kv_blocks_total": kv.num_blocks,
        "kv_blocks_free": kv.num_free(),
        "kv_live_sequences": kv.num_seqs(),
        "steps": sched.step_index,
        "time": time.time(),  # when this snapshot was taken (lets readers skip stale ones)
        **totals,
        **(engine.spec.stats() if engine.spec is not None else {}),
        **(
            {"grammar_rejects": engine.grammar_rejects, "grammar_fill_s": round(engine.constraints.fill_s, 3)}
            if engine.constraints is not None
            else {}
        ),
        **allocator_stats(),
    }


def allocator_stats() -> dict:
    """PyTorch's CUDA allocator: memory in live tensors vs memory it holds in its pools (tells a
    leak, where allocated grows, from pools that grow as new batch shapes appear). Empty without CUDA."""
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return {}
    return {
        "torch_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "torch_reserved_mib": round(torch.cuda.memory_reserved() / 2**20, 1),
    }


def engine_main(cfg: EngineConfig, inbox: mp.Queue, outbox: mp.Queue) -> None:
    """Entry point of the engine process."""
    try:
        from forge.reference.engine import RequestRejected
        from forge.reference.sampling import SamplingParams
        from forge.reference.scheduler import Lane, Status

        engine, info = build_engine(cfg)
        info["warmup_s"] = warm_up(engine)
        outbox.put(Ready(info))
        totals = {"requests_added": 0, "requests_rejected": 0, "requests_aborted": 0, "preemptions": 0}
        last_stats = 0.0
        while True:
            # Block briefly when idle, never when there is work to do.
            try:
                msgs = [inbox.get(timeout=0.05 if not engine.has_work() else 0)]
            except queue.Empty:
                msgs = []
            while True:
                try:
                    msgs.append(inbox.get_nowait())
                except queue.Empty:
                    break
            explained = []
            for msg in msgs:
                if isinstance(msg, Shutdown):
                    return
                if isinstance(msg, TraceRequest):
                    outbox.put(Trace(trace_answer(engine, msg), msg.key))
                elif isinstance(msg, Abort):
                    req = engine.scheduler.requests.get(msg.rid)
                    live = req is not None and req.status not in (Status.FINISHED, Status.CANCELLED)
                    if live and not msg.stop_string:
                        totals["requests_aborted"] += 1
                    engine.abort(msg.rid)
                    if live and engine.box is not None:
                        explained.append((msg.rid, engine.explain(msg.rid, ended_by_stop_string=msg.stop_string)))
                elif isinstance(msg, Submit):
                    params = SamplingParams(msg.temperature, msg.top_k, msg.top_p, msg.seed)
                    lane = Lane.BATCH if msg.lane == "batch" else Lane.INTERACTIVE
                    try:
                        engine.add_request(
                            msg.prompt,
                            msg.max_tokens,
                            params,
                            lane,
                            msg.stop_ids,
                            msg.ignore_eos,
                            msg.rid,
                            grammar=msg.grammar,
                        )
                        totals["requests_added"] += 1
                    except RequestRejected as e:
                        totals["requests_rejected"] += 1
                        outbox.put(Rejected(msg.rid, str(e)))
            if engine.has_work():
                outs = engine.step()
                totals["preemptions"] = engine.scheduler.num_preemptions
                if engine.box is not None:
                    explained += [(o.request_id, engine.explain(o.request_id)) for o in outs if o.finished]
                if explained:
                    outbox.put(Explained(explained))  # before the tokens that end these requests
                    explained = []
                if outs:
                    outbox.put(Tokens([(o.request_id, o.token, o.finished, o.finish_reason) for o in outs]))
                forget_finished(engine)
            if explained:  # aborts while idle
                outbox.put(Explained(explained))
            now = time.monotonic()
            if now - last_stats >= cfg.stats_interval_s:
                outbox.put(Stats(engine_stats(engine, totals)))
                last_stats = now
    except Exception:
        outbox.put(Fatal(traceback.format_exc()))
        raise


WARMUP_ID = 2**62  # far above the API's request ids


def warm_up(engine) -> float:
    """Run one short request before reporting ready: the first CUDA calls load kernels and set up
    libraries (measured 15.7 s on Qwen3-0.6B), which must not land on the first user."""
    start = time.monotonic()
    vocab = engine.runner.model.cfg.vocab_size
    prompt = [i % vocab for i in range(1, 40)]
    engine.add_request(prompt, 4, ignore_eos=True, request_id=WARMUP_ID)
    engine.run_until_done()
    forget_finished(engine)
    engine.next_id = 0
    capture = getattr(engine.runner, "capture_all_graphs", None)  # CUDA runner: decode graphs up front
    if capture is not None:
        capture()
    return round(time.monotonic() - start, 2)


def forget_finished(engine) -> None:
    """Drop finished and cancelled requests so a long-running server does not grow without bound."""
    from forge.reference.scheduler import Status

    reqs = engine.scheduler.requests
    done = [rid for rid, r in reqs.items() if r.status in (Status.FINISHED, Status.CANCELLED)]
    for rid in done:
        del reqs[rid]


# ---- API-side client ---------------------------------------------------------------------------


@dataclass
class _Pending:
    queue: asyncio.Queue
    loop: asyncio.AbstractEventLoop


@dataclass
class EngineClient:
    cfg: EngineConfig
    info: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    fatal: str | None = None

    def __post_init__(self):
        ctx = mp.get_context("spawn")  # CUDA must not be initialized in a forked child
        self.inbox: mp.Queue = ctx.Queue()
        self.outbox: mp.Queue = ctx.Queue()
        self.proc = ctx.Process(target=engine_main, args=(self.cfg, self.inbox, self.outbox), daemon=True)
        self._pending: dict[int, _Pending] = {}
        self._lock = threading.Lock()
        self._next_id = 0
        self._ready = threading.Event()
        self._reader: threading.Thread | None = None
        self.explanations: OrderedDict[int, dict] = OrderedDict()  # rid -> Engine.explain payload
        self.keep_explanations = 4096
        self._trace_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future, tuple]] = []  # (.., key)

    # lifecycle
    def start(self, timeout_s: float = 900.0) -> dict:
        self.proc.start()
        self._reader = threading.Thread(target=self._read_loop, name="forge-engine-reader", daemon=True)
        self._reader.start()
        deadline = time.monotonic() + timeout_s
        while not self._ready.wait(0.2):
            if self.fatal or not self.proc.is_alive():
                raise RuntimeError(f"engine process failed to start:\n{self.fatal or 'exited'}")
            if time.monotonic() > deadline:
                raise TimeoutError("engine process did not become ready")
        return self.info

    def stop(self, timeout_s: float = 10.0) -> None:
        if self.proc.is_alive():
            self.inbox.put(Shutdown())
            self.proc.join(timeout_s)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout_s)

    def alive(self) -> bool:
        return self._ready.is_set() and self.proc.is_alive() and self.fatal is None

    # requests
    def submit(self, msg_fields: dict) -> tuple[int, asyncio.Queue]:
        """Queue a request; returns its id and an asyncio queue of outputs for the caller's loop.

        Outputs are (token, finished, finish_reason) tuples, or a Rejected / Fatal message.
        """
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            self._pending[rid] = _Pending(q, loop)
        self.inbox.put(Submit(rid=rid, **msg_fields))
        return rid, q

    def abort(self, rid: int, stop_string: bool = False) -> None:
        with self._lock:
            known = self._pending.pop(rid, None) is not None
        if known:
            self.inbox.put(Abort(rid, stop_string))

    def release(self, rid: int) -> None:
        """The request finished normally; stop routing its outputs."""
        with self._lock:
            self._pending.pop(rid, None)

    # glass box
    def explanation(self, rid: int) -> dict | None:
        with self._lock:
            return self.explanations.get(rid)

    async def trace(self, timeout_s: float = 10.0, raw: bool = False, window_s: float | None = None) -> list | dict:
        """The engine's current Chrome trace (step spans and request tracks), or with `raw` the glass
        box's record for the replay site (only the last `window_s` seconds if given)."""
        req = TraceRequest(raw, window_s if raw else None)
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        with self._lock:
            self._trace_waiters.append((loop, fut, req.key))
        self.inbox.put(req)
        return await asyncio.wait_for(fut, timeout_s)

    # reader thread
    def _read_loop(self) -> None:
        while True:
            try:
                msg = self.outbox.get(timeout=0.5)
            except queue.Empty:
                if not self.proc.is_alive():
                    self._fail("engine process exited")
                    return
                continue
            except (EOFError, OSError):
                self._fail("engine queue closed")
                return
            if isinstance(msg, Ready):
                self.info = msg.info
                self._ready.set()
            elif isinstance(msg, Stats):
                self.stats = msg.values
            elif isinstance(msg, Tokens):
                for rid, token, finished, reason in msg.items:
                    self._route(rid, (token, finished, reason))
            elif isinstance(msg, Rejected):
                self._route(msg.rid, msg)
            elif isinstance(msg, Explained):
                with self._lock:
                    self.explanations.update(msg.items)
                    while len(self.explanations) > self.keep_explanations:
                        self.explanations.popitem(last=False)
            elif isinstance(msg, Trace):
                with self._lock:
                    waiters = [w for w in self._trace_waiters if w[2] == msg.key]
                    self._trace_waiters = [w for w in self._trace_waiters if w[2] != msg.key]
                for loop, fut, _ in waiters:
                    loop.call_soon_threadsafe(lambda f=fut, ev=msg.events: f.done() or f.set_result(ev))
            elif isinstance(msg, Fatal):
                self._fail(msg.message)
                return

    def _route(self, rid: int, item) -> None:
        with self._lock:
            p = self._pending.get(rid)
        if p is not None:
            p.loop.call_soon_threadsafe(p.queue.put_nowait, item)

    def _fail(self, message: str) -> None:
        self.fatal = message
        with self._lock:
            pending = list(self._pending.values())
            self._pending.clear()
        for p in pending:
            p.loop.call_soon_threadsafe(p.queue.put_nowait, Fatal(message))
