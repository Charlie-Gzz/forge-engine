"""The glass box's raw record for the replay site: chunk events fold into phase segments."""

import json

from forge.obs.events import GlassBox, Kind
from forge.obs.replay import box_record, segments
from tests.unit.test_glassbox import ev, simple_request


def test_plain_request_is_one_prefill_and_one_decode_segment():
    box = GlassBox()
    tl = simple_request(box, prompt=100, out=20, first_step=1)
    assert segments(tl) == [["prefill", 1, 1, 100], ["decode", 2, 20, 19]]


def test_chunked_prompt_then_pause_and_recompute():
    box = GlassBox()
    box.add_events([ev(0, Kind.QUEUED, 4, 300, 1)])
    box.add_events([ev(1, Kind.ADMITTED, 4, 0, 0, 1), ev(1, Kind.CHUNK, 4, 0, 200, 1)])
    box.add_events([ev(2, Kind.CHUNK, 4, 200, 100, 2)])
    box.add_events([ev(3, Kind.CHUNK, 4, 300, 1, 3), ev(4, Kind.CHUNK, 4, 301, 1, 4)])
    box.add_events([ev(5, Kind.PREEMPTED, 4, 0, 0, 5)])
    box.add_events([ev(9, Kind.ADMITTED, 4, 0, 0, 9), ev(9, Kind.CHUNK, 4, 0, 302, 9)])  # recompute
    box.add_events([ev(10, Kind.CHUNK, 4, 302, 1, 10)])
    tl = box.timelines[4]
    assert segments(tl) == [["prefill", 1, 2, 300], ["decode", 3, 4, 2], ["prefill", 9, 9, 302], ["decode", 10, 10, 1]]
    rec = box_record(box)
    req = rec["requests"][0]
    assert req["lane"] == "batch" and req["prompt_tokens"] == 300
    assert [a[0] for a in req["admissions"]] == [1, 9]
    assert req["preemptions"][0][0] == 5 and req["finish"] is None
    json.dumps(rec)  # plain JSON


def test_spans_are_exported():
    box = GlassBox()
    simple_request(box, out=3, first_step=1, step_ms=20)
    rec = box_record(box)
    assert [s[0] for s in rec["spans"]] == [1, 2, 3]
    assert rec["spans"][0][1:3] == [10_000, 30_000]
    assert rec["requests"][0]["finish"] == [3, 3, "length"]


def test_since_keeps_recent_spans_and_unfinished_requests():
    box = GlassBox()
    simple_request(box, rid=1, arrive=0, admit=10, out=3, first_step=1, step_ms=20)  # ends at 70 ms
    simple_request(box, rid=2, arrive=100, admit=110, out=3, first_step=4, step_ms=20)  # ends at 170 ms
    box.add_events([ev(150, Kind.QUEUED, 3, 50, 0)])  # still waiting
    rec = box_record(box, since_us=80_000)
    assert [s[0] for s in rec["spans"]] == [4, 5, 6]
    assert [r["id"] for r in rec["requests"]] == [2, 3]
    assert [r["id"] for r in box_record(box, since_us=60_000)["requests"]] == [1, 2, 3]  # 1 ended at 70 ms
