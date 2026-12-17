"""L1 for the glass box: timelines from scripted event streams, and the explanation rules.

Thresholds are the frozen ones (config/glassbox.yaml). Engine-level scenarios, with real schedulers,
are in tests/unit/test_glassbox_engine.py.
"""

from forge.obs.events import GlassBox, Kind
from forge.obs.explain import NOTHING, explain, load_thresholds
from forge.obs.trace_export import trace_events

TH = load_thresholds()
MS = 1000  # microseconds


def ev(t_ms, kind, rid, a=0, b=0, step=0):
    return (int(t_ms * MS), int(kind), rid, a, b, step)


def run_steps(box, steps):
    """steps: list of (step, start_ms, end_ms, items)."""
    for step, start, end, items in steps:
        box.add_span(step, start * MS, end * MS, 0, items)


def simple_request(box, rid=1, arrive=0, admit=10, prompt=100, out=20, cached=0, first_step=1, step_ms=20,
                   lane=0, batch=1):  # fmt: skip
    """Queued at `arrive`, admitted at `admit`, prompt in one step, then out - 1 decode steps."""
    box.add_events([ev(arrive, Kind.QUEUED, rid, prompt, lane)])
    box.add_events([ev(admit, Kind.ADMITTED, rid, cached, 0, first_step),
                    ev(admit, Kind.CHUNK, rid, cached, prompt - cached, first_step)])  # fmt: skip
    run_steps(box, [(first_step, admit, admit + step_ms, batch)])
    for i in range(1, out):
        s = first_step + i
        t = admit + i * step_ms
        box.add_events([ev(t, Kind.CHUNK, rid, prompt + i - 1, 1, s)])
        run_steps(box, [(s, t, t + step_ms, batch)])
    last = first_step + out - 1
    box.add_events([ev(admit + (out - 1) * step_ms, Kind.FINISHED, rid, out, 1, last)])
    return box.timelines[rid]


def summary_and_text(box, tl, median=None):
    s = box.summary(tl)
    return s, explain(s, median, TH)


def test_nothing_unusual():
    box = GlassBox()
    tl = simple_request(box)
    s, text = summary_and_text(box, tl, median=50.0)
    assert s["queue_wait_ms"] == 10 and s["ttft_ms"] == 30
    assert text == NOTHING


def test_fast_with_cache_hit():
    box = GlassBox()
    tl = simple_request(box, prompt=1000, cached=920)
    _, text = summary_and_text(box, tl, median=50.0)
    assert text == "Fast: started in 30 ms. 92% of the prompt was already cached from earlier requests."


def test_slow_start_because_memory_was_full():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 7, 200, 0)])
    for step in range(1, 71):  # 70 steps of 20 ms waiting: blocks full, 37 running
        box.add_events([ev(step * 20, Kind.WAIT, 7, 2, 37, step)])
    tl = simple_request(GlassBox(), rid=99)  # unrelated
    box.add_events([ev(1400, Kind.ADMITTED, 7, 0, 0, 71), ev(1400, Kind.CHUNK, 7, 0, 200, 71)])
    run_steps(box, [(71, 1400, 1420, 38)])
    for i in range(1, 10):
        box.add_events([ev(1400 + 20 * i, Kind.CHUNK, 7, 199 + i, 1, 71 + i)])
        run_steps(box, [(71 + i, 1400 + 20 * i, 1420 + 20 * i, 38)])
    box.add_events([ev(1580, Kind.FINISHED, 7, 10, 1, 80)])
    tl = box.timelines[7]
    _, text = summary_and_text(box, tl, median=50.0)
    assert (
        text == "Slow start: waited 1.4 s because GPU memory was full with 37 other conversations. Then normal speed."
    )


def test_seats_full_and_budget_causes():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 3, 50, 0)])
    box.add_events([ev(100 * i, Kind.WAIT, 3, 1, 64, i) for i in range(1, 8)])
    box.add_events([ev(800, Kind.ADMITTED, 3, 0, 0, 8), ev(800, Kind.CHUNK, 3, 0, 50, 8)])
    run_steps(box, [(8, 800, 820, 64)])
    _, text = summary_and_text(box, box.timelines[3])
    assert text.startswith("Slow start: waited 800 ms because the batch was full (64 other conversations")


def test_paused_for_the_interactive_lane():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 5, 100, 1), ev(0, Kind.ADMITTED, 5, 0, 0, 1), ev(0, Kind.CHUNK, 5, 0, 100, 1)])
    run_steps(box, [(1, 0, 20, 1)])
    box.add_events([ev(20, Kind.PREEMPTED, 5, 100, 0, 2)])
    box.add_events([ev(620, Kind.ADMITTED, 5, 0, 1, 30), ev(620, Kind.CHUNK, 5, 0, 101, 30)])
    run_steps(box, [(30, 620, 640, 5)])
    box.add_events([ev(640, Kind.FINISHED, 5, 2, 1, 30)])
    _, text = summary_and_text(box, box.timelines[5])
    assert text.startswith("Paused once for 600 ms to make room for chat requests (this one was in the batch lane).")


def test_paused_twice_for_memory():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 6, 100, 0), ev(0, Kind.ADMITTED, 6, 0, 0, 1), ev(0, Kind.CHUNK, 6, 0, 100, 1)])
    run_steps(box, [(1, 0, 20, 1)])
    box.add_events([ev(100, Kind.PREEMPTED, 6, 101, 1, 5), ev(400, Kind.ADMITTED, 6, 0, 1, 9)])
    box.add_events([ev(500, Kind.PREEMPTED, 6, 101, 1, 12), ev(1100, Kind.ADMITTED, 6, 0, 2, 20)])
    _, text = summary_and_text(box, box.timelines[6])
    assert text.startswith("Paused twice for 900 ms because GPU memory ran out")


def test_long_prompt_and_slow_writing_largest_first():
    box = GlassBox()
    tl = simple_request(box, prompt=6000, step_ms=1200, out=2, batch=8)  # prefill 1.2 s; decode 1 token
    s, text = summary_and_text(box, tl, median=50.0)
    assert text.startswith("Its 6,000-token prompt took 1.2 s to read.")
    box2 = GlassBox()
    tl2 = simple_request(box2, out=40, step_ms=60, batch=30)  # 16.7 tok/s against 50 typical
    _, text2 = summary_and_text(box2, tl2, median=50.0)
    assert text2.startswith("Slower than usual while writing: 17 tokens/s against 50 typical, with 30 conversations")


def test_cancelled():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 2, 10, 0), ev(50, Kind.CANCELLED, 2)])
    assert summary_and_text(box, box.timelines[2])[1] == "Cancelled by the client."


def test_median_window_and_minimum_tokens():
    box = GlassBox()
    for rid, speed_steps in ((1, 20), (2, 40), (3, 10)):
        tl = simple_request(box, rid=rid, out=20, step_ms=speed_steps, first_step=rid * 100)
        box.note_finished(box.summary(tl), TH["median_min_output_tokens"])
    short = simple_request(box, rid=4, out=3, first_step=500)
    box.note_finished(box.summary(short), TH["median_min_output_tokens"])  # too few tokens: ignored
    assert len(box.decode_speeds) == 3
    assert box.median_decode(now_us=10**9, window_s=10**6) == 50.0  # speeds 50, 25, 100


def test_trace_export_has_steps_and_request_tracks():
    box = GlassBox()
    simple_request(box, out=3)
    events = trace_events(box)
    names = [e["name"] for e in events]
    assert "queued" in names and "prompt" in names and names.count("writing") == 2
    assert sum(e.get("pid") == 0 and e["ph"] == "X" for e in events) == 3  # three GPU steps


def test_paused_time_is_not_counted_as_slow_writing():
    box = GlassBox()
    tl = simple_request(box, out=21, step_ms=20)  # 20 decode tokens at 50 tok/s ...
    box.add_events([ev(100, Kind.PREEMPTED, 1, 104, 1, 5), ev(1100, Kind.ADMITTED, 1, 0, 1, 6)])  # ... 1 s paused
    span = box.spans[tl.finish[0]]
    box.add_span(span.step, span.start_us + 1_000_000, span.end_us + 1_000_000, span.tokens, span.items)
    s, text = summary_and_text(box, tl, median=50.0)
    assert round(s["decode_tok_s"]) == 50
    assert (
        text == "Paused once for 1.0 s because GPU memory ran out; its work so far was recomputed. Then normal speed."
    )


def test_cancel_at_time_zero_is_still_a_cancel():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 4, 10, 0), ev(0, Kind.CANCELLED, 4)])
    assert box.summary(box.timelines[4])["finish_reason"] == "cancelled"
