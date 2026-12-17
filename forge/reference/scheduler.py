"""Scheduler, Python reference: continuous batching, chunked prefill, preemption by recompute, priority lanes.

One call to `schedule(now_ms)` builds the plan for one GPU step; `update(plan, sampled)` applies the
model's output. Time is an integer number of milliseconds, so the C++ version can reproduce every
decision exactly (level L1D).

Rules, in order, for each step:
0. Lane preemption. If the first waiting request has rank 0 (interactive, or a batch request older than
   `aging_ms`) and its first chunk does not fit in free blocks, running rank-1 requests are preempted,
   lowest priority first, until it fits or none are left.
1. Running requests, highest priority first. Each gets the tokens it still has to compute (1 for a
   decode, a chunk for a prompt), capped by the step's token budget. If its blocks cannot be allocated,
   the lowest-priority running request is preempted (freed and sent back to waiting, to be recomputed),
   repeatedly, until the allocation succeeds or the request itself was the one preempted.
2. Waiting requests, highest priority first, if nothing was preempted in rule 1, while there is budget
   and room for another sequence. A request is admitted with a prefix-cache lookup and its first chunk;
   the first one that does not fit stops admission for this step (no skipping ahead).
Priority key: (rank, arrival_ms, request id). Rank 0 = interactive or aged batch, rank 1 = batch.

Glass-box events: the scheduler also records what happened to each request, in the same order and
with the same fields as the C++ forge::EventRing (core/include/forge/event_ring.hpp, forge/obs/events.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from forge.obs.events import Kind
from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager

EVENT_CAPACITY = 1 << 16  # same as the C++ ring


class Lane(IntEnum):
    INTERACTIVE = 0
    BATCH = 1


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"


@dataclass
class Request:
    id: int
    prompt: list[int]
    max_tokens: int
    lane: Lane = Lane.INTERACTIVE
    arrival_ms: int = 0
    stop_ids: frozenset[int] = frozenset()
    ignore_eos: bool = False
    status: Status = Status.WAITING
    output: list[int] = field(default_factory=list)
    num_computed: int = 0  # tokens whose KV is in the cache
    cached_tokens: int = 0  # prefix-cache hit at the last admission
    preemptions: int = 0
    finish_reason: str | None = None

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.output)

    def all_tokens(self) -> list[int]:
        return self.prompt + self.output


@dataclass(frozen=True)
class StepItem:
    request_id: int
    start: int  # first position computed this step
    num_tokens: int
    sample: bool  # True if this step ends at the request's last known token, so a new token is sampled


@dataclass
class StepPlan:
    items: list[StepItem]
    preempted: list[int]
    admitted: list[int]

    @property
    def num_tokens(self) -> int:
        return sum(i.num_tokens for i in self.items)


@dataclass(frozen=True)
class SchedulerConfig:
    max_batched_tokens: int = 2048
    max_seqs: int = 64
    aging_ms: int = 5000


class Scheduler:
    def __init__(self, kv: KVCacheManager, config: SchedulerConfig = SchedulerConfig(), log: DecisionLog | None = None):
        self.kv = kv
        self.cfg = config
        self.log = log or kv.log
        self.requests: dict[int, Request] = {}
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.step_index = 0
        self.num_preemptions = 0  # total since start (requests may be forgotten after they finish)
        self.events: list[tuple[int, int, int, int, int, int]] = []  # drained by the engine
        self.events_dropped = 0
        self.now_ms = 0

    # ---- intake ------------------------------------------------------------------------------
    def add(self, req: Request) -> None:
        """Queue a request. Raises ValueError if it could never fit in the whole KV cache (it would
        otherwise be preempted and retried forever)."""
        assert req.id not in self.requests, f"duplicate request id {req.id}"
        need = len(req.prompt) + req.max_tokens
        capacity = self.kv.num_blocks * self.kv.block_size
        if need > capacity:
            self.log.emit("reject", req=req.id, need=need, capacity=capacity)
            raise ValueError(f"request {req.id} needs {need} tokens of KV cache; capacity is {capacity}")
        self.requests[req.id] = req
        self.waiting.append(req)
        self.now_ms = max(self.now_ms, req.arrival_ms)
        self._record(Kind.QUEUED, req.id, len(req.prompt), int(req.lane))
        self.log.emit("arrive", req=req.id, lane=int(req.lane), prompt=len(req.prompt), max_tokens=req.max_tokens)

    def cancel(self, request_id: int) -> None:
        req = self.requests.get(request_id)
        if req is None or req.status in (Status.FINISHED, Status.CANCELLED):
            return
        if req in self.running:
            self.running.remove(req)
            self.kv.free(req.id)
        else:
            self.waiting.remove(req)
        req.status = Status.CANCELLED
        req.finish_reason = "cancelled"
        self._record(Kind.CANCELLED, req.id)
        self.log.emit("cancel", req=req.id)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    # ---- priority ----------------------------------------------------------------------------
    def rank(self, req: Request, now_ms: int) -> int:
        if req.lane == Lane.INTERACTIVE or now_ms - req.arrival_ms >= self.cfg.aging_ms:
            return 0
        return 1

    def key(self, req: Request, now_ms: int) -> tuple[int, int, int]:
        return (self.rank(req, now_ms), req.arrival_ms, req.id)

    # ---- one step ----------------------------------------------------------------------------
    def schedule(self, now_ms: int) -> StepPlan:
        self.step_index += 1
        self.now_ms = now_ms
        self.log.emit("step", n=self.step_index, now=now_ms, running=len(self.running), waiting=len(self.waiting))
        self.running.sort(key=lambda r: self.key(r, now_ms))
        self.waiting.sort(key=lambda r: self.key(r, now_ms))
        items: list[StepItem] = []
        preempted: list[int] = []
        admitted: list[int] = []
        budget = self.cfg.max_batched_tokens

        # Rule 0: lane preemption for the first waiting request.
        if self.waiting and self.rank(self.waiting[0], now_ms) == 0:
            head = self.waiting[0]
            need = -(-min(head.num_tokens - head.num_computed, budget) // self.kv.block_size)
            while need > self.kv.num_free() and self.running and self.rank(self.running[-1], now_ms) == 1:
                victim = self.running.pop()
                self._preempt(victim, "lane")
                preempted.append(victim.id)

        # Rule 1: running requests.
        memory_preempted = False
        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(req.num_tokens - req.num_computed, budget)
            while not self.kv.allocate(req.id, req.num_computed + n):
                victim = self.running.pop()
                self._preempt(victim, "memory")
                preempted.append(victim.id)
                memory_preempted = True
                if victim is req:
                    break
            if req.status != Status.RUNNING:
                break  # the request preempted itself; everything after it is gone too
            items.append(self._item(req, n))
            budget -= n
            i += 1

        # Rule 2: admit waiting requests. wait_reason says why the head of the queue stayed there.
        wait_reason = 3  # memory preemption this step: no admission at all
        if not memory_preempted:
            while self.waiting:
                if budget <= 0:
                    wait_reason = 0
                    break
                if len(self.running) >= self.cfg.max_seqs:
                    wait_reason = 1
                    break
                req = self.waiting[0]
                req.cached_tokens = self.kv.lookup(req.id, req.all_tokens())
                req.num_computed = req.cached_tokens
                n = min(req.num_tokens - req.num_computed, budget)
                if not self.kv.allocate(req.id, req.num_computed + n):
                    self.kv.free(req.id)
                    req.num_computed = 0
                    req.cached_tokens = 0
                    wait_reason = 2
                    break
                self.waiting.pop(0)
                req.status = Status.RUNNING
                self.running.append(req)
                admitted.append(req.id)
                self._record(Kind.ADMITTED, req.id, req.cached_tokens, req.preemptions)
                self.log.emit("admit", req=req.id, cached=req.cached_tokens, resumed=req.preemptions > 0)
                items.append(self._item(req, n))
                budget -= n

        if self.waiting:
            self._record(Kind.WAIT, self.waiting[0].id, wait_reason, len(self.running))
        for item in items:
            self._record(Kind.CHUNK, item.request_id, item.start, item.num_tokens)
            self.log.emit("run", req=item.request_id, start=item.start, n=item.num_tokens, sample=item.sample)
        self._record(Kind.STEP, -1, sum(it.num_tokens for it in items), len(items))
        return StepPlan(items, preempted, admitted)

    def update(self, plan: StepPlan, sampled: dict[int, int]) -> list[Request]:
        """Apply one step's results. `sampled` maps request id -> new token for items with sample=True.

        Returns the requests that finished in this step.
        """
        finished = []
        for item in plan.items:
            req = self.requests[item.request_id]
            if req.status != Status.RUNNING:
                continue  # cancelled while the step ran
            req.num_computed += item.num_tokens
            self.kv.commit(req.id, req.all_tokens()[: req.num_computed])
            if not item.sample:
                continue
            token = sampled[req.id]
            req.output.append(token)
            reason = None
            if token in req.stop_ids and not req.ignore_eos:
                reason = "stop"
            elif len(req.output) >= req.max_tokens:
                reason = "length"
            if reason:
                self.running.remove(req)
                self.kv.free(req.id)
                req.status = Status.FINISHED
                req.finish_reason = reason
                self._record(Kind.FINISHED, req.id, len(req.output), 0 if reason == "stop" else 1)
                self.log.emit("finish", req=req.id, reason=reason, tokens=len(req.output))
                finished.append(req)
        return finished

    # ---- internals ---------------------------------------------------------------------------
    def _item(self, req: Request, n: int) -> StepItem:
        return StepItem(req.id, req.num_computed, n, req.num_computed + n == req.num_tokens)

    def drain_events(self) -> list[tuple[int, int, int, int, int, int]]:
        out, self.events = self.events, []
        return out

    def _record(self, kind: Kind, request_id: int, a: int = 0, b: int = 0) -> None:
        if len(self.events) >= EVENT_CAPACITY:  # same policy as the C++ ring: drop new events, count them
            self.events_dropped += 1
            return
        self.events.append((self.now_ms * 1000, int(kind), request_id, a, b, self.step_index))

    def _preempt(self, req: Request, reason: str) -> None:
        self._record(Kind.PREEMPTED, req.id, req.num_computed, 0 if reason == "lane" else 1)
        self.kv.free(req.id)
        req.num_computed = 0
        req.cached_tokens = 0
        req.status = Status.WAITING
        req.preemptions += 1
        self.num_preemptions += 1
        self.waiting.append(req)
        self.log.emit("preempt", req=req.id, reason=reason)
