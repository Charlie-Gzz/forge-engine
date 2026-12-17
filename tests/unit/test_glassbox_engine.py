"""Glass box scripted scenarios: a tiny model on the CPU, a fake clock, and the frozen thresholds.

Each scenario builds the situation the explanation names (queue wait, memory preemption, cache hit,
lane priority) and checks the text; the "nothing unusual" control checks that no problem is invented.
The fake clock moves 10 ms per reading; one engine step reads it three times, so steps are 30 ms apart.
"""

import pytest

from forge.model.tiny import tiny_model
from forge.obs.explain import NOTHING
from forge.reference.engine import Engine
from forge.reference.scheduler import Lane, SchedulerConfig


class Clock:
    def __init__(self, ms_per_reading: int = 10):
        self.t, self.d = 0, ms_per_reading

    def __call__(self) -> int:
        self.t += self.d
        return self.t


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=0)


def engine(model, num_blocks=64, block_size=8, **sched):
    cfg = SchedulerConfig(**({"max_batched_tokens": 256, "max_seqs": 64, "aging_ms": 60_000} | sched))
    return Engine(model, num_blocks, block_size, scheduler=cfg, clock=Clock())


def prompt(n: int, salt: int) -> list[int]:
    return [3 + (salt * 31 + i * 7) % 90 for i in range(n)]


def text(e: Engine, rid: int) -> str:
    return e.explain(rid)["explanation"]


def test_nothing_unusual_control(model):
    e = engine(model)
    rids = [e.add_request(prompt(20, s), 12, ignore_eos=True) for s in range(6)]
    e.run_until_done()
    assert [text(e, r) for r in rids] == [NOTHING] * 6


def test_queue_wait_for_a_seat(model):
    e = engine(model, max_seqs=2)
    rids = [e.add_request(prompt(16, s), 40, ignore_eos=True) for s in range(3)]
    e.run_until_done()
    assert text(e, rids[0]) == NOTHING
    t = text(e, rids[2])
    assert t.startswith("Slow start: waited 1.2 s because the batch was full (2 other conversations"), t
    assert t.endswith("Then normal speed.")


def test_memory_preemption(model):
    e = engine(model, num_blocks=12, block_size=4)  # 48 tokens: two requests of 8 + 30 do not both fit
    first = e.add_request(prompt(8, 1), 30, ignore_eos=True)
    second = e.add_request(prompt(8, 2), 30, ignore_eos=True)
    e.run_until_done()
    assert e.request(second).preemptions >= 1 and e.request(first).preemptions == 0
    t = text(e, second)
    assert t.startswith("Paused once for") and "because GPU memory ran out" in t, t


def test_prefix_cache_hit_is_fast(model):
    e = engine(model)
    shared = prompt(64, 9)
    first = e.add_request(shared, 4, ignore_eos=True)
    e.run_until_done()
    again = e.add_request(shared, 4, ignore_eos=True)
    e.run_until_done()
    assert text(e, first) == NOTHING
    t = text(e, again)
    assert t.startswith("Fast: started in") and "of the prompt was already cached" in t, t
    assert e.explain(again)["summary"]["cached_tokens"] >= 56


def test_batch_lane_paused_for_chat(model):
    e = engine(model, num_blocks=10, block_size=4)  # 40 tokens
    job = e.add_request(prompt(20, 3), 16, lane=Lane.BATCH, ignore_eos=True)
    for _ in range(3):
        e.step()
    chat = e.add_request(prompt(24, 4), 4, ignore_eos=True)  # needs 6 blocks; only 4 are free
    e.run_until_done()
    assert e.request(job).preemptions == 1
    t = text(e, job)
    assert t.startswith("Paused once for") and "to make room for chat requests" in t, t
    assert text(e, chat) == NOTHING


def test_cancel_and_disabled_glass_box(model):
    e = engine(model)
    rid = e.add_request(prompt(10, 5), 50, ignore_eos=True)
    e.step()
    e.abort(rid)
    assert text(e, rid) == "Cancelled by the client."
    off = Engine(model, 64, 8, clock=Clock(), glass_box=False)
    rid = off.add_request(prompt(10, 5), 3, ignore_eos=True)
    off.run_until_done()
    assert off.explain(rid) is None and off.box is None
