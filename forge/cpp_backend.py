"""C++ backends behind the Python reference interfaces.

`CppScheduler` drives `forge._core.Scheduler` (core/src/scheduler.cpp) and keeps a Python `Request`
object per request, synced from the C++ state after every call that can change it, so the engine, the
server and the tests use either backend through the same attributes (`requests`, `running`, `waiting`,
`status`, `output`, ...). The C++ side makes every decision; this file only copies state back.
"""

from __future__ import annotations

from forge import core
from forge.reference.scheduler import Request, SchedulerConfig, Status, StepItem, StepPlan

_STATUS = list(Status)  # same order as forge::Status
DEFAULT_CONFIG = SchedulerConfig()


class _Requests(dict):
    """The requests dict; deleting an entry also drops it from the C++ scheduler (the server forgets
    finished requests to bound memory)."""

    def __init__(self, sched):
        super().__init__()
        self._sched = sched

    def __delitem__(self, rid: int) -> None:
        super().__delitem__(rid)
        self._sched.forget(rid)


class CppScheduler:
    def __init__(self, kv, config: SchedulerConfig = DEFAULT_CONFIG, log=None):
        _core = core.load()
        self.kv = kv  # a forge._core.KVCacheManager
        self.cfg = config
        self.log = log if log is not None else kv.log  # a forge._core.DecisionLog (or None)
        self._s = _core.Scheduler(kv, config.max_batched_tokens, config.max_seqs, config.aging_ms, self.log)
        self.requests: dict[int, Request] = _Requests(self._s)

    # ---- intake ------------------------------------------------------------------------------
    def add(self, req: Request) -> None:
        assert req.id not in self.requests, f"duplicate request id {req.id}"
        assert not req.output and req.status == Status.WAITING, "add() takes a new request"
        self._s.add(
            req.id, req.prompt, req.max_tokens, int(req.lane), req.arrival_ms, sorted(req.stop_ids), req.ignore_eos
        )  # raises ValueError if it can never fit, like the reference
        self.requests[req.id] = req

    def cancel(self, request_id: int) -> None:
        if request_id not in self.requests:
            return
        self._s.cancel(request_id)
        self._sync(request_id)

    def has_work(self) -> bool:
        return self._s.has_work()

    @property
    def running(self) -> list[Request]:
        return [self.requests[i] for i in self._s.running()]

    @property
    def waiting(self) -> list[Request]:
        return [self.requests[i] for i in self._s.waiting()]

    @property
    def step_index(self) -> int:
        return self._s.step_index

    @property
    def num_preemptions(self) -> int:
        return self._s.num_preemptions

    # ---- glass-box events ---------------------------------------------------------------
    def drain_events(self) -> list[tuple[int, int, int, int, int, int]]:
        return self._s.drain_events()

    @property
    def events_dropped(self) -> int:
        return self._s.events_dropped

    # ---- one step ----------------------------------------------------------------------------
    def schedule(self, now_ms: int) -> StepPlan:
        items, preempted, admitted = self._s.schedule(now_ms)
        for rid in {*preempted, *admitted}:
            self._sync(rid)
        return StepPlan([StepItem(*t) for t in items], preempted, admitted)

    def update(self, plan: StepPlan, sampled: dict[int, int]) -> list[Request]:
        items = [(i.request_id, i.start, i.num_tokens, i.sample) for i in plan.items]
        finished = self._s.update(items, sampled)
        for item in plan.items:
            req = self.requests[item.request_id]
            num_output = self._sync(item.request_id)
            if num_output > len(req.output):  # the C++ side appended this step's sampled token
                req.output.append(sampled[req.id])
        return [self.requests[rid] for rid in finished]

    # ---- internals ---------------------------------------------------------------------------
    def _sync(self, rid: int) -> int:
        """Copy the C++ request state into the Python Request. Returns the C++ output length."""
        status, num_computed, cached, preemptions, num_output, reason = self._s.state(rid)
        req = self.requests[rid]
        req.status = _STATUS[status]
        req.num_computed = num_computed
        req.cached_tokens = cached
        req.preemptions = preemptions
        req.finish_reason = reason or None
        return num_output
