"""Seeded event sequences for the scheduler and the KV cache manager, and a replay harness (level L1D).

`generate(seed)` builds a list of events (arrivals with shared prefixes, steps, cancellations, clock
ticks). `replay(events, backend)` drives a scheduler backend through them with a fake model and returns
the decision log. The C++ core is driven by this same harness through a Python adapter, so its
log must be byte-identical to the Python reference's for every seed.

`generate_kv_ops(seed)` / `replay_kv(ops, manager)` do the same for the KV cache manager alone,
including fork and copy-on-write, which the scheduler never uses.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager
from forge.reference.scheduler import Lane, Request, Scheduler, SchedulerConfig

STOP_ID = 1
STEP_MS = 5


@dataclass(frozen=True)
class Arrive:
    id: int
    prompt: tuple[int, ...]
    max_tokens: int
    lane: int
    ignore_eos: bool


@dataclass(frozen=True)
class Step:
    pass


@dataclass(frozen=True)
class Cancel:
    id: int


@dataclass(frozen=True)
class Tick:
    ms: int


Event = Arrive | Step | Cancel | Tick


def fake_token(request_id: int, index: int) -> int:
    """The fake model's output: a fixed function of (request, position), with STOP_ID about 1 time in 29."""
    v = (request_id * 7919 + index * 104729 + 13) % 997
    return STOP_ID if v % 29 == 0 else 2 + v % 38


def generate(seed: int, n_events: int = 300) -> list[Event]:
    rng = random.Random(seed)
    prefixes = [[rng.randrange(2, 40) for _ in range(rng.choice([0, 8, 16, 24, 40, 64]))] for _ in range(4)]
    events: list[Event] = []
    next_id = 0
    for _ in range(n_events):
        r = rng.random()
        if r < 0.30:
            suffix = [rng.randrange(2, 40) for _ in range(rng.randint(1, 60))]
            events.append(
                Arrive(
                    id=next_id,
                    prompt=tuple(rng.choice(prefixes) + suffix),
                    max_tokens=rng.randint(1, 40),
                    lane=int(Lane.INTERACTIVE if rng.random() < 0.7 else Lane.BATCH),
                    ignore_eos=rng.random() < 0.2,
                )
            )
            next_id += 1
        elif r < 0.35 and next_id:
            events.append(Cancel(rng.randrange(next_id)))
        elif r < 0.45:
            events.append(Tick(rng.randint(1, 2000)))
        else:
            events.append(Step())
    return events


# A backend is anything with the Scheduler interface: add, cancel, schedule, update, has_work.
BackendFactory = Callable[[DecisionLog], Scheduler]


def python_backend(num_blocks: int = 48, block_size: int = 4, config: SchedulerConfig | None = None) -> BackendFactory:
    cfg = config or SchedulerConfig(max_batched_tokens=64, max_seqs=8, aging_ms=3000)

    def make(log: DecisionLog) -> Scheduler:
        return Scheduler(KVCacheManager(num_blocks, block_size, True, log), cfg, log)

    return make


def replay(
    events: list[Event],
    make_backend: BackendFactory,
    check: Callable[[Scheduler, object], None] | None = None,
    max_drain_steps: int = 5_000,
    log: DecisionLog | None = None,
) -> str:
    """Run the events, then step until no work is left. `check(sched, plan)` runs after every step.
    `log` may be any object with `emit(kind, **fields)` and `text()` (the C++ core's DecisionLog too)."""
    log = DecisionLog() if log is None else log
    sched = make_backend(log)
    produced: dict[int, int] = {}
    now = 0

    def step() -> None:
        nonlocal now
        plan = sched.schedule(now)
        sampled = {}
        for item in plan.items:
            if item.sample:
                rid = item.request_id
                sampled[rid] = fake_token(rid, produced.get(rid, 0))
                produced[rid] = produced.get(rid, 0) + 1
        sched.update(plan, sampled)
        now += STEP_MS
        if check:
            check(sched, plan)

    for e in events:
        if isinstance(e, Arrive):
            try:
                sched.add(
                    Request(e.id, list(e.prompt), e.max_tokens, Lane(e.lane), now, frozenset({STOP_ID}), e.ignore_eos)
                )
            except ValueError:
                pass  # rejected (too big for the whole cache); the decision is in the log
        elif isinstance(e, Cancel):
            sched.cancel(e.id)
        elif isinstance(e, Tick):
            now += e.ms
        else:
            step()
    for _ in range(max_drain_steps):
        if not sched.has_work():
            break
        step()
    else:
        raise RuntimeError("scheduler did not drain: possible starvation or livelock")
    return log.text()


# ---- KV cache manager alone ------------------------------------------------------------------------
@dataclass(frozen=True)
class KVOp:
    kind: str  # "start", "grow", "commit", "free", "fork", "write"
    seq: int
    arg: int = 0  # grow: tokens to add; fork: child id; write: position offset from the end


def generate_kv_ops(seed: int, n_ops: int = 400) -> list[KVOp]:
    rng = random.Random(seed)
    live: list[int] = []
    next_seq = 0
    ops: list[KVOp] = []
    for _ in range(n_ops):
        r = rng.random()
        if r < 0.25 or not live:
            ops.append(KVOp("start", next_seq))
            live.append(next_seq)
            next_seq += 1
        elif r < 0.50:
            ops.append(KVOp("grow", rng.choice(live), rng.randint(1, 12)))
        elif r < 0.60:
            ops.append(KVOp("commit", rng.choice(live)))
        elif r < 0.75:
            seq = live.pop(rng.randrange(len(live)))
            ops.append(KVOp("free", seq))
        elif r < 0.85:
            ops.append(KVOp("fork", rng.choice(live), next_seq))
            live.append(next_seq)
            next_seq += 1
        else:
            ops.append(KVOp("write", rng.choice(live), rng.randint(0, 3)))
    for seq in live:
        ops.append(KVOp("free", seq))
    return ops


def replay_kv(ops: list[KVOp], manager: KVCacheManager, seed: int = 0, check: bool = True) -> str:
    """Drive a manager through the ops. Token contents come from a seeded generator shared by all seqs,
    drawn from a small alphabet so different sequences often share prefixes."""
    rng = random.Random(seed)
    base = [rng.randrange(2, 6) for _ in range(64)]
    tokens: dict[int, list[int]] = {}
    for op in ops:
        if op.kind == "start":
            tokens[op.seq] = base[: rng.randint(1, 40)]
            manager.lookup(op.seq, tokens[op.seq])
        elif op.kind == "grow":
            seq = tokens[op.seq]
            seq += [rng.randrange(2, 6) for _ in range(op.arg)]
            if not manager.allocate(op.seq, len(seq)):
                del seq[-op.arg :]
        elif op.kind == "commit":
            manager.commit(op.seq, tokens[op.seq])
        elif op.kind == "free":
            manager.free(op.seq)
            del tokens[op.seq]
        elif op.kind == "fork":
            manager.fork(op.seq, op.arg)
            tokens[op.arg] = list(tokens[op.seq])
        elif op.kind == "write":
            table = manager.table(op.seq)
            if table:
                pos = max(0, min(len(tokens[op.seq]), len(table) * manager.block_size) - 1 - op.arg)
                manager.copy_on_write(op.seq, pos)
        if check:
            manager.check_invariants()
    return manager.log.text()
