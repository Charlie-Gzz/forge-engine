"""L1: scheduler (Python reference). Unit rules plus seeded random event sequences with invariants."""

from hypothesis import given, settings
from hypothesis import strategies as st

from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager
from forge.reference.scheduler import Lane, Request, Scheduler, SchedulerConfig, Status
from tests.differential.events import generate, python_backend, replay


def make(num_blocks=64, block_size=4, **cfg):
    log = DecisionLog()
    return Scheduler(KVCacheManager(num_blocks, block_size, True, log), SchedulerConfig(**cfg), log)


def req(rid, n_prompt, max_tokens=4, lane=Lane.INTERACTIVE, arrival=0, first=10):
    return Request(rid, list(range(first, first + n_prompt)), max_tokens, lane, arrival)


def run_step(s, now=0, token=5):
    plan = s.schedule(now)
    s.update(plan, {i.request_id: token for i in plan.items if i.sample})
    return plan


def test_long_prompt_is_chunked_by_the_token_budget():
    s = make(max_batched_tokens=16)
    s.add(req(0, 40))
    chunks = [[(i.start, i.num_tokens, i.sample) for i in run_step(s).items] for _ in range(3)]
    assert chunks == [[(0, 16, False)], [(16, 16, False)], [(32, 8, True)]]


def test_decodes_are_scheduled_before_new_prefills():
    s = make(max_batched_tokens=8)
    s.add(req(0, 4))
    run_step(s)  # request 0 prefilled, now decoding
    s.add(req(1, 30, arrival=1))
    plan = run_step(s, now=1)
    assert [(i.request_id, i.num_tokens) for i in plan.items] == [(0, 1), (1, 7)]


def test_interactive_is_admitted_before_an_earlier_batch_request():
    s = make(max_seqs=1)
    s.add(req(0, 4, lane=Lane.BATCH, arrival=0))
    s.add(req(1, 4, lane=Lane.INTERACTIVE, arrival=10))
    assert run_step(s, now=10).admitted == [1]


def test_aging_promotes_a_waiting_batch_request():
    s = make(max_seqs=1, aging_ms=100)
    s.add(req(0, 4, lane=Lane.BATCH, arrival=0))
    s.add(req(1, 4, lane=Lane.INTERACTIVE, arrival=150))
    assert run_step(s, now=150).admitted == [0]  # aged: rank 0 and it arrived first


def test_lane_preemption_makes_room_for_interactive():
    s = make(num_blocks=6, block_size=4, aging_ms=10_000)
    s.add(req(0, 12, max_tokens=4, lane=Lane.BATCH))
    run_step(s)  # batch request holds 3 of 6 blocks
    s.add(req(1, 16, lane=Lane.INTERACTIVE, arrival=1, first=50))  # needs 4 blocks: only fits after preemption
    plan = run_step(s, now=1)
    assert plan.preempted == [0] and plan.admitted == [1]
    assert s.requests[0].status == Status.WAITING and s.requests[0].preemptions == 1


def test_memory_preemption_takes_the_lowest_priority_running_request():
    s = make(num_blocks=4, block_size=4, aging_ms=10_000)
    s.add(req(0, 7, max_tokens=8, arrival=0))
    s.add(req(1, 7, max_tokens=8, arrival=1))
    run_step(s, now=1)  # both admitted: 2 blocks each, cache full
    plan = run_step(s, now=2)  # both reach 8 tokens; request 0 needs a third block at position 8
    while not plan.preempted:
        plan = run_step(s, now=3)
    assert plan.preempted == [1]  # arrived later, so lower priority
    assert s.requests[0].status == Status.RUNNING


def test_cancel_frees_blocks():
    s = make()
    s.add(req(0, 10))
    run_step(s)
    s.cancel(0)
    assert s.requests[0].status == Status.CANCELLED
    assert s.kv.num_free() == s.kv.num_blocks


def test_max_seqs_is_respected():
    s = make(max_seqs=2)
    for i in range(5):
        s.add(req(i, 3, arrival=i))
    assert len(run_step(s, now=5).admitted) == 2


def test_finishes_on_stop_token_unless_ignore_eos():
    s = make()
    r = req(0, 3, max_tokens=10)
    r.stop_ids = frozenset({7})
    s.add(r)
    run_step(s, token=7)
    assert s.requests[0].finish_reason == "stop"
    r2 = req(1, 3, max_tokens=2)
    r2.stop_ids, r2.ignore_eos = frozenset({7}), True
    s.add(r2)
    run_step(s, token=7)
    run_step(s, token=7)
    assert s.requests[1].finish_reason == "length" and s.requests[1].output == [7, 7]


def invariant_check(sched: Scheduler, plan) -> None:
    sched.kv.check_invariants()
    assert plan.num_tokens <= sched.cfg.max_batched_tokens
    assert len(sched.running) <= sched.cfg.max_seqs
    for item in plan.items:
        r = sched.requests[item.request_id]
        if r.status == Status.RUNNING:
            assert len(sched.kv.table(r.id)) * sched.kv.block_size >= r.num_computed


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 2**31 - 1), blocks=st.integers(16, 64))
def test_random_events_keep_invariants_and_every_request_ends(seed, blocks):
    holder = {}

    def make_backend(log):
        holder["s"] = python_backend(num_blocks=blocks)(log)
        return holder["s"]

    replay(generate(seed), make_backend, check=invariant_check)
    s = holder["s"]
    assert all(r.status in (Status.FINISHED, Status.CANCELLED) for r in s.requests.values())
    assert s.kv.num_free() == s.kv.num_blocks and not s.kv.seqs


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**31 - 1))
def test_decision_log_is_deterministic_for_a_seed(seed):
    events = generate(seed)
    assert replay(events, python_backend()) == replay(events, python_backend())
