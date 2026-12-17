"""L1 for the glass box: the Python reference scheduler records the same events as the C++ one.

The expected rows are those of tests/cpp/test_scheduler.cpp (RecordsGlassBoxEventsInOrder); the
seeded comparison against the C++ scheduler is in tests/differential/test_l1d.py.
"""

from forge.obs.events import GlassBox, Kind
from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager
from forge.reference.scheduler import Lane, Request, Scheduler, SchedulerConfig


def make(num_blocks=64, block_size=4, **cfg):
    log = DecisionLog()
    return Scheduler(KVCacheManager(num_blocks, block_size, True, log), SchedulerConfig(**cfg), log)


def req(rid, n_prompt, max_tokens=4, lane=Lane.INTERACTIVE, arrival=0):
    return Request(rid, list(range(10, 10 + n_prompt)), max_tokens, lane, arrival)


def run_step(s, now, token=5):
    plan = s.schedule(now)
    s.update(plan, {i.request_id: token for i in plan.items if i.sample})
    return plan


def test_events_in_order_match_the_cpp_test():
    s = make(max_seqs=1)
    s.add(req(0, 4, 2))
    s.add(req(1, 4, 2))
    for now in (10, 20, 30):
        run_step(s, now)
    K = Kind
    assert s.drain_events() == [
        (0, K.QUEUED, 0, 4, 0, 0), (0, K.QUEUED, 1, 4, 0, 0),
        (10000, K.ADMITTED, 0, 0, 0, 1), (10000, K.WAIT, 1, 1, 1, 1),
        (10000, K.CHUNK, 0, 0, 4, 1), (10000, K.STEP, -1, 4, 1, 1),
        (20000, K.WAIT, 1, 1, 1, 2), (20000, K.CHUNK, 0, 4, 1, 2),
        (20000, K.STEP, -1, 1, 1, 2), (20000, K.FINISHED, 0, 2, 1, 2),
        (30000, K.ADMITTED, 1, 0, 0, 3), (30000, K.CHUNK, 1, 0, 4, 3),
        (30000, K.STEP, -1, 4, 1, 3),
    ]  # fmt: skip
    assert s.drain_events() == [] and s.events_dropped == 0


def test_memory_wait_and_cancel():
    s = make(num_blocks=3)
    s.add(req(0, 9, 1))  # its prompt takes all three blocks
    s.add(req(1, 4, 1))  # fits the cache, but no block is free this step
    run_step(s, 5)
    s.cancel(1)
    events = s.drain_events()
    assert (5000, Kind.WAIT, 1, 2, 1, 1) in events
    assert (5000, Kind.CANCELLED, 1, 0, 0, 1) in events


def test_lane_preemption_is_recorded_before_the_reset():
    s = make(num_blocks=4)
    s.add(req(0, 12, 4, Lane.BATCH))  # three blocks
    run_step(s, 0)
    s.add(req(1, 8, 2, Lane.INTERACTIVE, arrival=10))  # needs two: the batch request makes room
    run_step(s, 10)
    pre = [e for e in s.drain_events() if e[1] == Kind.PREEMPTED]
    assert pre == [(10000, Kind.PREEMPTED, 0, 12, 0, 2)]  # 12 tokens computed were lost; lane reason


def test_timeline_from_real_scheduler_events():
    s = make(max_seqs=1)
    s.add(req(0, 4, 3))
    s.add(req(1, 4, 3))
    box = GlassBox()
    for step, now in enumerate(range(10, 80, 10), start=1):
        run_step(s, now)
        box.add_events(s.drain_events())
        box.add_span(step, now * 1000, (now + 8) * 1000, 0, 1)
    summary = box.summary(box.timelines[1])
    assert summary["wait_reason"] == "seats" and summary["queue_wait_ms"] == 40
