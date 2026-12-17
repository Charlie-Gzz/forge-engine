"""Export glass-box timelines to the Chrome trace format, which Perfetto (ui.perfetto.dev) opens.

One track per request (queued, prompt, writing, paused) and one track for the GPU steps. Times are the
engine's monotonic clock in microseconds. The file is capped at `max_events` so a long run stays small.
"""

from __future__ import annotations

import json
from pathlib import Path

from forge.obs.events import GlassBox


def _span(name: str, tid: int, start: int, end: int, pid: int = 1, args: dict | None = None) -> dict:
    return {
        "name": name,
        "ph": "X",
        "pid": pid,
        "tid": tid,
        "ts": start,
        "dur": max(0, end - start),
        "args": args or {},
    }


def trace_events(box: GlassBox, max_events: int = 200_000) -> list[dict]:
    out: list[dict] = [
        {"name": "process_name", "ph": "M", "pid": 0, "args": {"name": "GPU steps"}},
        {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "requests"}},
    ]
    for span in box.spans.values():
        out.append(_span(f"step {span.step}", 0, span.start_us, span.end_us, pid=0,
                         args={"tokens": span.tokens, "requests": span.items}))  # fmt: skip
    for tl in box.timelines.values():
        out.append({"name": "thread_name", "ph": "M", "pid": 1, "tid": tl.request_id,
                    "args": {"name": f"request {tl.request_id} ({tl.lane})"}})  # fmt: skip
        if tl.admissions:
            out.append(_span("queued", tl.request_id, tl.arrival_us, tl.admissions[0][1]))
        for step, start, n in tl.chunks:
            span = box.spans.get(step)
            if span is None:
                continue
            name = "prompt" if start < tl.prompt_tokens else "writing"
            out.append(_span(name, tl.request_id, span.start_us, span.end_us, args={"start": start, "tokens": n}))
        for step, t, reason in tl.preemptions:
            resumed = next((a_t for a_step, a_t, _ in tl.admissions if a_step > step), None)
            if resumed is not None:
                out.append(_span(f"paused ({reason})", tl.request_id, t, resumed))
        if len(out) >= max_events:
            break
    return out[:max_events]


def write_trace(box: GlassBox, path: Path, max_events: int = 200_000) -> int:
    events = trace_events(box, max_events)
    path.write_text(json.dumps({"traceEvents": events, "displayTimeUnit": "ms"}))
    return len(events)
