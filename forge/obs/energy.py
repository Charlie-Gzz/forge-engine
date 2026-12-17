"""Energy meter: split measured GPU board energy between the requests that shared each step.

The rule is frozen in config/energy.yaml and docs/METHOD.md (section 9):
- power samples (host wall-clock seconds, watts) are interpolated linearly;
- a step's energy is the integral of power over its span; its dynamic part (minus idle power x duration)
  goes to the step's requests in proportion to w_prefill x prefill tokens + w_decode x decode tokens;
- idle energy = idle power x window length, reported separately, never charged to requests;
- conservation: (requests + idle - measured total) / measured total. Dynamic energy that falls outside
  every step span (clock misalignment, sensor lag) shows up here, so the check can fail.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Calibration:
    idle_w: float  # board power with the engine loaded and no requests
    w_prefill: float  # dynamic joules per prefill token
    w_decode: float  # dynamic joules per decode token


@dataclass(frozen=True)
class Step:
    t0: float  # host wall-clock seconds
    t1: float
    items: tuple[tuple[int, int, int], ...]  # (request id, prefill tokens, decode tokens)


@dataclass
class Split:
    requests: dict[int, float] = field(default_factory=dict)  # request id -> joules
    parts: dict[int, list[float]] = field(default_factory=dict)  # request id -> [prefill joules, decode joules]
    idle_j: float = 0.0
    total_j: float = 0.0
    window_s: float = 0.0

    @property
    def conservation_error(self) -> float:
        return (sum(self.requests.values()) + self.idle_j - self.total_j) / self.total_j if self.total_j else 0.0


class PowerTrace:
    """Power samples, sorted by time, as a piecewise-linear signal (held flat beyond the first and last)."""

    def __init__(self, samples: list[tuple[float, float]]):
        pts = sorted(samples)
        if len(pts) < 2:
            raise ValueError("need at least two power samples")
        self.t = [t for t, _ in pts]
        self.p = [p for _, p in pts]
        # cumulative energy at each sample time, so any interval costs two lookups
        self.cum = [0.0]
        for i in range(1, len(pts)):
            self.cum.append(self.cum[-1] + (self.t[i] - self.t[i - 1]) * (self.p[i] + self.p[i - 1]) / 2)

    def power(self, t: float) -> float:
        if t <= self.t[0]:
            return self.p[0]
        if t >= self.t[-1]:
            return self.p[-1]
        i = bisect.bisect_right(self.t, t)
        t0, t1, p0, p1 = self.t[i - 1], self.t[i], self.p[i - 1], self.p[i]
        return p0 + (p1 - p0) * (t - t0) / (t1 - t0)

    def energy_to(self, t: float) -> float:
        """Joules from the first sample to t (negative before it, extrapolated flat)."""
        if t <= self.t[0]:
            return (t - self.t[0]) * self.p[0]
        if t >= self.t[-1]:
            return self.cum[-1] + (t - self.t[-1]) * self.p[-1]
        i = bisect.bisect_right(self.t, t)
        return self.cum[i - 1] + (t - self.t[i - 1]) * (self.p[i - 1] + self.power(t)) / 2

    def energy(self, a: float, b: float) -> float:
        return self.energy_to(b) - self.energy_to(a)


def split(steps: list[Step], power: PowerTrace, cal: Calibration, window: tuple[float, float]) -> Split:
    """Charge each step's dynamic energy to its requests; steps are clipped to the window."""
    a, b = window
    out = Split(idle_j=cal.idle_w * (b - a), total_j=power.energy(a, b), window_s=b - a)
    for s in steps:
        t0, t1 = max(s.t0, a), min(s.t1, b)
        if t1 <= t0 or not s.items:
            continue
        dynamic = power.energy(t0, t1) - cal.idle_w * (t1 - t0)
        total_w = sum(cal.w_prefill * p + cal.w_decode * d for _, p, d in s.items)
        if total_w <= 0:
            continue
        for rid, p, d in s.items:
            share_p = dynamic * cal.w_prefill * p / total_w
            share_d = dynamic * cal.w_decode * d / total_w
            out.requests[rid] = out.requests.get(rid, 0.0) + share_p + share_d
            part = out.parts.setdefault(rid, [0.0, 0.0])
            part[0] += share_p
            part[1] += share_d
    return out


def cost_usd(joules: float, usd_per_kwh: float) -> float:
    return joules / 3.6e6 * usd_per_kwh


def step_items(plan_items, prompt_len: dict[int, int]) -> tuple[tuple[int, int, int], ...]:
    """(request id, prefill tokens, decode tokens) for one step's plan items. An item of more than one
    token, or one inside the prompt, is prefill (a recompute after preemption is prefill too)."""
    out = []
    for it in plan_items:
        decode = it.num_tokens == 1 and it.start >= prompt_len[it.request_id]
        out.append((it.request_id, 0 if decode else it.num_tokens, 1 if decode else 0))
    return tuple(out)


def clock_offset(samples: list[tuple[float, float, float]]) -> tuple[float, float]:
    """From (host send time, remote time, host receive time) round trips: the offset remote - host of the
    shortest one, and its round-trip time (an upper bound on the offset's error x 2)."""
    t_send, remote, t_recv = min(samples, key=lambda s: s[2] - s[0])
    return remote - (t_send + t_recv) / 2, t_recv - t_send
