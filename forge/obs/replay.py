"""The glass box's raw record for the replay site: step spans and per-request timelines.

Per-token chunk events are folded into segments: runs of consecutive steps in one phase. A chunk is
prompt work ("prefill") if it carries more than one token or starts inside the prompt (the same rule as
the energy meter, so recomputed tokens after a pause count as prompt work); otherwise it is "decode".
Times stay on the engine's clock in microseconds; bench/replay_build.py converts them.
"""

from __future__ import annotations

from forge.obs.events import GlassBox, Timeline


def segments(tl: Timeline) -> list[list]:
    """[[phase, first step, last step, tokens], ...] in step order."""
    out: list[list] = []
    for step, start, n in tl.chunks:
        phase = "prefill" if n > 1 or start < tl.prompt_tokens else "decode"
        last = out[-1] if out else None
        if last is not None and last[0] == phase and step == last[2] + 1:
            last[2] = step
            last[3] += n
        else:
            out.append([phase, step, step, n])
    return out


def _recent(box: GlassBox, tl: Timeline, since_us: int) -> bool:
    if not tl.done:
        return True
    end = tl.cancelled_us if tl.cancelled_us is not None else box.finish_us(tl)
    return end is None or end >= since_us


def box_record(box: GlassBox, since_us: int | None = None) -> dict:
    """Everything the box holds, or with `since_us` only step spans that start after it and requests
    still running or ended after it (the live view's window)."""
    spans = box.spans.values()
    timelines = box.timelines.values()
    if since_us is not None:
        spans = [s for s in spans if s.start_us >= since_us]
        timelines = [tl for tl in timelines if _recent(box, tl, since_us)]
    return {
        "spans": [[s.step, s.start_us, s.end_us, s.tokens, s.items] for s in spans],
        "requests": [
            {
                "id": tl.request_id,
                "lane": tl.lane,
                "prompt_tokens": tl.prompt_tokens,
                "arrival_us": tl.arrival_us,
                "admissions": [list(a) for a in tl.admissions],
                "segments": segments(tl),
                "preemptions": [list(p) for p in tl.preemptions],
                "finish": list(tl.finish) if tl.finish is not None else None,
                "cancelled_us": tl.cancelled_us,
            }
            for tl in timelines
        ],
        "dropped_events": box.dropped,
    }
