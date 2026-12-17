"""L4 stress driver, shared by the CPU (tiny model) and GPU (Qwen3-0.6B) suites.

A seeded workload of many requests runs through one engine under memory pressure: random prompt and
output lengths, shared prefixes (prefix-cache hits), staggered arrivals, cancellations (client
disconnects), both lanes with aging, greedy and seeded sampling, stop tokens, and a few requests too
large for the cache (must be rejected). After every step the KV bookkeeping is checked. At the end:
every request finished or was cancelled cleanly, no KV block leaked, the token stream each request
received equals its final output, and outputs match the request's solo run (checked by the caller).
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from forge.model.qwen3 import Qwen3
from forge.reference.decisions import DecisionLog
from forge.reference.engine import Engine, RequestRejected
from forge.reference.sampling import SamplingParams
from forge.reference.scheduler import Lane, SchedulerConfig, Status

STEP_MS = 5


@dataclass(frozen=True)
class Workload:
    seed: int
    requests: int
    vocab: int
    num_blocks: int
    block_size: int
    max_prompt: int
    max_new: int
    stop_id: int
    max_batched_tokens: int = 128
    max_seqs: int = 16
    aging_ms: int = 300
    arrivals_per_step: float = 2.0
    cancel_frac: float = 0.1
    batch_lane_frac: float = 0.3
    sampled_frac: float = 0.2
    shared_prefix_frac: float = 0.4
    oversize: int = 3


@dataclass
class Spec:
    prompt: list[int]
    max_tokens: int
    lane: Lane
    sampling: SamplingParams
    ignore_eos: bool
    arrive_step: int
    cancel_after: int | None  # cancel this many steps after arrival (None: never)
    disconnect_after: int | None  # client disconnects after receiving this many tokens (None: never)


@dataclass
class RunResult:
    specs: dict[int, Spec]
    outputs: dict[int, list[int]]  # final output per request id
    streamed: dict[int, list[int]]  # tokens as the engine returned them, per request id
    status: dict[int, Status]
    logits: dict[int, list[torch.Tensor]]
    rejected: list[Spec]
    stats: dict = field(default_factory=dict)
    log: str = ""


def make_specs(w: Workload) -> list[Spec]:
    rng = random.Random(w.seed)
    capacity = w.num_blocks * w.block_size
    prefixes = [[rng.randrange(w.vocab) for _ in range(rng.randint(w.block_size, 3 * w.block_size))] for _ in range(4)]
    specs, step, arrivals = [], 0, 0.0
    for i in range(w.requests):
        n = rng.randint(1, w.max_prompt)
        prompt = [rng.randrange(w.vocab) for _ in range(n)]
        if rng.random() < w.shared_prefix_frac:
            prompt = rng.choice(prefixes) + prompt[: max(1, n // 2)]
        max_tokens = rng.randint(1, w.max_new)
        sampled = rng.random() < w.sampled_frac
        cancel = rng.random() < w.cancel_frac
        timed = cancel and rng.random() < 0.5  # half cancel on a timer, half disconnect mid-stream
        sampling = SamplingParams(temperature=0.8, top_k=20, top_p=0.9, seed=i) if sampled else SamplingParams()
        arrivals += rng.expovariate(w.arrivals_per_step)
        step = int(arrivals)
        specs.append(
            Spec(
                prompt=prompt[: capacity - max_tokens],
                max_tokens=max_tokens,
                lane=Lane.BATCH if rng.random() < w.batch_lane_frac else Lane.INTERACTIVE,
                sampling=sampling,
                ignore_eos=rng.random() < 0.5,
                arrive_step=step,
                cancel_after=rng.randint(0, 3 * w.max_new) if timed else None,
                disconnect_after=rng.randint(1, max_tokens) if cancel and not timed else None,
            )
        )
    for _ in range(w.oversize):  # can never fit in the whole cache: must be rejected, not livelock
        at = rng.randrange(len(specs))
        arrive = specs[at].arrive_step
        bad = Spec([1] * (capacity // 2), capacity, Lane.INTERACTIVE, SamplingParams(), True, arrive, None, None)
        specs.insert(at, bad)
    return specs


OnDone = Callable[[int, "Spec", list[int], list[torch.Tensor]], None]


def run(
    model: Qwen3,
    w: Workload,
    on_done: OnDone | None = None,
    max_steps: int = 200_000,
    backends: tuple[str, str] = ("python", "python"),
) -> RunResult:
    """Run the workload. With on_done, each request's logits rows are handed over (and dropped) as soon
    as it finishes or is cancelled, so big-vocabulary runs do not keep every row in memory. `backends` is
    (kv, scheduler), each "python" or "cpp"; a C++ KV manager logs through the C++ DecisionLog."""
    clock = {"ms": 0}
    cfg = SchedulerConfig(max_batched_tokens=w.max_batched_tokens, max_seqs=w.max_seqs, aging_ms=w.aging_ms)
    if backends[0] == "python":
        log = DecisionLog()
    else:
        from forge import core

        log = core.load().DecisionLog()
    engine = Engine(
        model, w.num_blocks, w.block_size, scheduler=cfg, clock=lambda: clock["ms"], log=log,
        kv_backend=backends[0], scheduler_backend=backends[1],
    )  # fmt: skip
    logits: dict[int, list[torch.Tensor]] = defaultdict(list)
    engine.logits_observer = lambda rid, row: logits[rid].append(row.float().cpu())
    specs = make_specs(w)
    by_id: dict[int, Spec] = {}
    rejected: list[Spec] = []
    streamed: dict[int, list[int]] = defaultdict(list)
    cancel_at: dict[int, int] = {}
    live: set[int] = set()
    pending = list(specs)
    step = 0
    while pending or engine.has_work():
        assert step < max_steps, "stress run did not drain"
        while pending and pending[0].arrive_step <= step:
            s = pending.pop(0)
            try:
                rid = engine.add_request(
                    s.prompt, s.max_tokens, s.sampling, s.lane, frozenset({w.stop_id}), s.ignore_eos
                )
            except RequestRejected:
                rejected.append(s)
                continue
            by_id[rid] = s
            live.add(rid)
            if s.cancel_after is not None:
                cancel_at[rid] = step + s.cancel_after
        for rid, at in list(cancel_at.items()):
            if at <= step:
                engine.abort(rid)
                del cancel_at[rid]
        for out in engine.step():
            streamed[out.request_id].append(out.token)
            limit = by_id[out.request_id].disconnect_after
            if limit is not None and len(streamed[out.request_id]) >= limit and not out.finished:
                engine.abort(out.request_id)
        engine.kv.check_invariants()
        for rid in sorted(live):
            req = engine.request(rid)
            if req.status in (Status.FINISHED, Status.CANCELLED):
                live.discard(rid)
                if on_done is not None:
                    on_done(rid, by_id[rid], list(req.output), logits.pop(rid, []))
        clock["ms"] += STEP_MS
        step += 1
    reqs = {rid: engine.request(rid) for rid in by_id}
    stats = {
        "steps": step,
        "preemptions": sum(r.preemptions for r in reqs.values()),
        "preempt_memory": count(log, "preempt", "reason=memory"),
        "preempt_lane": count(log, "preempt", "reason=lane"),
        "prefill_chunks": count(log, "run", "sample=0"),
        "admits_with_prefix_hit": sum(ln.startswith("admit ") and " cached=0 " not in ln for ln in log.lines),
        "allocs_with_eviction": sum(ln.startswith("alloc ") and not ln.endswith("evicted=-") for ln in log.lines),
        "cancelled": sum(r.status == Status.CANCELLED for r in reqs.values()),
        "cancelled_mid_stream": sum(r.status == Status.CANCELLED and len(r.output) > 0 for r in reqs.values()),
        "batch_lane": sum(r.lane == Lane.BATCH for r in reqs.values()),
        "aged_admits": aged_admits(log, reqs, w.aging_ms),
        "free_blocks_at_end": engine.kv.num_free(),
        "live_sequences_at_end": engine.kv.num_seqs(),
        "num_blocks": engine.kv.num_blocks,
    }
    return RunResult(
        specs=by_id,
        outputs={rid: list(r.output) for rid, r in reqs.items()},
        streamed=dict(streamed),
        status={rid: r.status for rid, r in reqs.items()},
        logits=dict(logits),
        rejected=rejected,
        stats=stats,
        log=log.text(),
    )


def count(log: DecisionLog, kind: str, needle: str) -> int:
    return sum(ln.startswith(kind + " ") and needle in ln for ln in log.lines)


def aged_admits(log: DecisionLog, reqs: dict, aging_ms: int) -> int:
    """Batch-lane admissions that happened after the request had aged into the interactive rank."""
    now, n = 0, 0
    for ln in log.lines:
        fields = dict(f.split("=", 1) for f in ln.split()[1:])
        if ln.startswith("step "):
            now = int(fields["now"])
        elif ln.startswith("admit "):
            r = reqs[int(fields["req"])]
            n += r.lane == Lane.BATCH and now - r.arrival_ms >= aging_ms
    return n


def check_clean(w: Workload, r: RunResult) -> None:
    """Invariants that do not need solo runs."""
    assert len(r.rejected) == w.oversize, f"expected {w.oversize} rejections, got {len(r.rejected)}"
    assert r.stats["live_sequences_at_end"] == 0, "sequences still hold KV blocks"
    assert r.stats["free_blocks_at_end"] == r.stats["num_blocks"], "KV blocks leaked"
    for rid, status in r.status.items():
        assert status in (Status.FINISHED, Status.CANCELLED), f"request {rid} ended as {status}"
        out = r.outputs[rid]
        assert r.streamed.get(rid, []) == out, f"request {rid}: streamed tokens differ from its output"
        assert len(out) <= r.specs[rid].max_tokens
        if status == Status.FINISHED:
            s = r.specs[rid]
            hit_stop = (not s.ignore_eos) and out[-1] == w.stop_id
            assert hit_stop or len(out) == s.max_tokens, f"request {rid} finished early"
            if not s.ignore_eos:
                assert w.stop_id not in out[:-1], f"request {rid} ran past a stop token"


def solo(model: Qwen3, w: Workload, s: Spec) -> tuple[list[int], list[torch.Tensor]]:
    """The request alone in a fresh engine with no prefix cache and no memory pressure."""
    need = -(-(len(s.prompt) + s.max_tokens) // w.block_size)
    engine = Engine(model, need, w.block_size, prefix_cache=False, clock=lambda: 0)
    rows: list[torch.Tensor] = []
    engine.logits_observer = lambda rid, row: rows.append(row.float().cpu())
    rid = engine.add_request(s.prompt, s.max_tokens, s.sampling, s.lane, frozenset({w.stop_id}), s.ignore_eos)
    engine.run_until_done()
    return engine.request(rid).output, rows
