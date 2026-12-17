"""Glass-box events: what the scheduler did to each request, turned into per-request timelines.

Both schedulers record the same events (C++: forge::EventRing, drained through the binding; Python:
forge.reference.scheduler.Scheduler.events). Each is (t_us, kind, request_id, a, b, step); the meaning of
a and b depends on the kind (core/include/forge/event_ring.hpp). The engine adds one span per GPU step
(wall-clock start and end), so "the step in which the first token was sampled" becomes a time.
"""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import NamedTuple


class Kind(IntEnum):
    QUEUED = 0
    ADMITTED = 1
    CHUNK = 2
    PREEMPTED = 3
    CACHE_HIT = 4  # reserved
    FINISHED = 5
    CANCELLED = 6
    STEP = 7
    WAIT = 8


WAIT_REASONS = {0: "budget", 1: "seats", 2: "blocks", 3: "memory"}
PREEMPT_REASONS = {0: "lane", 1: "memory"}
FINISH_REASONS = {0: "stop", 1: "length"}


class Event(NamedTuple):
    t_us: int
    kind: int
    request_id: int
    a: int
    b: int
    step: int


@dataclass
class Span:
    step: int
    start_us: int
    end_us: int
    tokens: int
    items: int


@dataclass
class Timeline:
    request_id: int
    prompt_tokens: int
    lane: str
    arrival_us: int
    admissions: list[tuple[int, int, int]] = field(default_factory=list)  # (step, t_us, cached tokens)
    chunks: list[tuple[int, int, int]] = field(default_factory=list)  # (step, start, tokens)
    preemptions: list[tuple[int, int, str]] = field(default_factory=list)  # (step, t_us, reason)
    wait_reasons: Counter = field(default_factory=Counter)  # steps spent waiting, by reason
    running_while_waiting: list[int] = field(default_factory=list)
    finish: tuple[int, int, str] | None = None  # (step, output tokens, reason)
    cancelled_us: int | None = None

    @property
    def done(self) -> bool:
        return self.finish is not None or self.cancelled_us is not None


class GlassBox:
    """Collects events and step spans; keeps the timelines of the most recent `keep` requests."""

    def __init__(self, keep: int = 4096, span_keep: int = 65536):
        self.timelines: OrderedDict[int, Timeline] = OrderedDict()
        self.spans: OrderedDict[int, Span] = OrderedDict()
        self.keep, self.span_keep = keep, span_keep
        self.waiting: set[int] = set()
        self.dropped = 0  # events the producer dropped (ring full), as reported by it
        self.decode_speeds: deque[tuple[int, float]] = deque(maxlen=4096)  # (finish_us, tokens/s)

    def add_span(self, step: int, start_us: int, end_us: int, tokens: int, items: int) -> None:
        self.spans[step] = Span(step, start_us, end_us, tokens, items)
        while len(self.spans) > self.span_keep:
            self.spans.popitem(last=False)

    def add_events(self, events) -> None:
        for raw in events:
            e = Event(*raw)
            kind, rid = Kind(e.kind), e.request_id
            if kind == Kind.QUEUED:
                self.timelines[rid] = Timeline(rid, e.a, "batch" if e.b == 1 else "interactive", e.t_us)
                self.waiting.add(rid)
                while len(self.timelines) > self.keep:
                    old, _ = self.timelines.popitem(last=False)
                    self.waiting.discard(old)
                continue
            if kind == Kind.STEP:
                continue
            if kind == Kind.WAIT:
                for w in self.waiting:
                    tl = self.timelines.get(w)
                    if tl is not None:
                        tl.wait_reasons[WAIT_REASONS[e.a]] += 1
                        tl.running_while_waiting.append(e.b)
                continue
            tl = self.timelines.get(rid)
            if tl is None:
                continue  # its QUEUED event was dropped or forgotten
            if kind == Kind.ADMITTED:
                tl.admissions.append((e.step, e.t_us, e.a))
                self.waiting.discard(rid)
            elif kind == Kind.CHUNK:
                tl.chunks.append((e.step, e.a, e.b))
            elif kind == Kind.PREEMPTED:
                tl.preemptions.append((e.step, e.t_us, PREEMPT_REASONS[e.b]))
                self.waiting.add(rid)
            elif kind == Kind.FINISHED:
                tl.finish = (e.step, e.a, FINISH_REASONS[e.b])
                self.waiting.discard(rid)
            elif kind == Kind.CANCELLED:
                tl.cancelled_us = e.t_us
                self.waiting.discard(rid)

    # ---- derived times (microseconds; None when not known yet) --------------------------------------
    def step_end(self, step: int) -> int | None:
        span = self.spans.get(step)
        return None if span is None else span.end_us

    def first_token_us(self, tl: Timeline) -> int | None:
        """End of the step whose chunk reached the end of the prompt (the first sampled token)."""
        for step, start, n in tl.chunks:
            if start + n >= tl.prompt_tokens:
                return self.step_end(step)
        return None

    def finish_us(self, tl: Timeline) -> int | None:
        return None if tl.finish is None else self.step_end(tl.finish[0])

    def summary(self, tl: Timeline) -> dict:
        """The numbers the explanation rules use."""
        first_admit = tl.admissions[0][1] if tl.admissions else None
        first_token = self.first_token_us(tl)
        finish = self.finish_us(tl)
        out_tokens = tl.finish[1] if tl.finish else None
        pauses = []
        for step, t, reason in tl.preemptions:
            resumed = next((a_t for a_step, a_t, _ in tl.admissions if a_step > step), None)
            pauses.append((reason, None if resumed is None else resumed - t))
        decode_s = None
        if first_token is not None and finish is not None and out_tokens and out_tokens > 1:
            # Time paused after the first token is reported as a pause, not as slow writing.
            paused = zip(tl.preemptions, pauses, strict=True)
            paused_us = sum(d for (_, t, _), (_, d) in paused if d is not None and t >= first_token)
            decode_s = (finish - first_token - paused_us) / 1e6
        steps_decoding = [s for s, start, n in tl.chunks if start >= tl.prompt_tokens and n == 1]
        batch_sizes = [self.spans[s].items for s in steps_decoding if s in self.spans]
        return {
            "request_id": tl.request_id,
            "lane": tl.lane,
            "prompt_tokens": tl.prompt_tokens,
            "cached_tokens": tl.admissions[0][2] if tl.admissions else 0,
            "queue_wait_ms": None if first_admit is None else (first_admit - tl.arrival_us) / 1e3,
            "ttft_ms": None if first_token is None else (first_token - tl.arrival_us) / 1e3,
            "prefill_ms": None if first_token is None or first_admit is None else (first_token - first_admit) / 1e3,
            "output_tokens": out_tokens,
            "decode_tok_s": None if not decode_s else (out_tokens - 1) / decode_s,
            "mean_batch": sum(batch_sizes) / len(batch_sizes) if batch_sizes else None,
            "pauses": pauses,
            "wait_reason": tl.wait_reasons.most_common(1)[0][0] if tl.wait_reasons else None,
            "running_while_waiting": max(tl.running_while_waiting) if tl.running_while_waiting else None,
            "finish_reason": tl.finish[2] if tl.finish else ("cancelled" if tl.cancelled_us is not None else None),
            "finish_us": finish,
        }

    def note_finished(self, s: dict, min_tokens: int) -> None:
        """Feed a finished request's decode speed to the running median (requests with enough tokens)."""
        if s["decode_tok_s"] is not None and (s["output_tokens"] or 0) >= min_tokens and s["finish_us"] is not None:
            self.decode_speeds.append((s["finish_us"], s["decode_tok_s"]))

    def median_decode(self, now_us: int, window_s: float) -> float | None:
        recent = sorted(v for t, v in self.decode_speeds if now_us - t <= window_s * 1e6)
        if not recent:
            return None
        mid = len(recent) // 2
        return recent[mid] if len(recent) % 2 else (recent[mid - 1] + recent[mid]) / 2
