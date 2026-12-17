"""Benchmark metrics for one point (definitions frozen in docs/METHOD.md, section 3).

- Measured requests: phase "measure" in the lane under test (open loop: arrivals in the measured
  window; closed loop: all).
- TTFT percentiles over all measured requests; a request that errored or did not finish counts as
  +inf, so overload shows up as "inf" instead of vanishing from the statistics.
- ITL percentiles over every gap between content chunks of finished measured requests.
- TPOT: (last chunk - first chunk) / (output tokens - 1), per finished request.
- A request meets the SLO if TTFT <= ttft_s and TPOT <= tpot_s. Goodput = such requests per second
  of the measured window (open loop) or of the makespan (closed loop).
- Output tokens/s = output tokens of finished measured requests / (last finish - first send).
"""

from __future__ import annotations

import math

from bench.loadgen.client import Result

INF = math.inf


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (NumPy's default). q in [0, 100]."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    if xs[hi] == INF:  # interpolating toward an unfinished request
        return INF
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def summarize(results: list[Result], lane: str, window_s: float | None, slo: dict) -> dict:
    """window_s: length of the measured arrival window (open loop) or None (closed loop: makespan)."""
    measured = [r for r in results if r.phase == "measure" and r.lane == lane]
    ok = [r for r in measured if r.status == "ok"]
    ttfts = [INF if r.status != "ok" or r.ttft is None else r.ttft for r in measured]
    itls = [g for r in ok for g in r.itls()]
    tpots = [t for r in ok if (t := r.tpot) is not None]
    sent = [r.sent for r in measured if r.sent >= 0]
    span = (max(r.done for r in ok) - min(sent)) if ok and sent else None
    window = window_s if window_s is not None else span
    good = [
        r for r in ok
        if r.ttft is not None and r.ttft <= slo["ttft_s"] and (r.tpot is None or r.tpot <= slo["tpot_s"])
    ]  # fmt: skip
    out_tokens = sum(max(r.output_tokens, 0) for r in ok)

    def pcts(xs, scale=1.0):
        # "inf" (a string, valid JSON) when the percentile falls on an unfinished request
        return {f"p{q}": (None if (v := percentile(xs, q)) is None else ("inf" if v == INF else round(v * scale, 2)))
                for q in (50, 95, 99)}  # fmt: skip

    return {
        "requests": len(measured),
        "finished": len(ok),
        "errors": sum(r.status == "error" for r in measured),
        "incomplete": sum(r.status == "incomplete" for r in measured),
        "length_mismatch": sum(r.output_tokens != r.expected_output for r in ok),
        "offered_rps": round(len(measured) / window_s, 3) if window_s else None,
        "ttft_ms": pcts(ttfts, 1000),
        "itl_ms": pcts(itls, 1000),
        "tpot_ms_mean": round(1000 * sum(tpots) / len(tpots), 2) if tpots else None,
        "output_tok_s": round(out_tokens / span, 1) if span else None,
        "request_rps": round(len(ok) / span, 3) if span else None,
        "goodput_rps": round(len(good) / window, 3) if window else None,
        "slo_met_frac": round(len(good) / len(measured), 4) if measured else None,
        "span_s": round(span, 2) if span else None,
        "output_tokens": out_tokens,
    }
