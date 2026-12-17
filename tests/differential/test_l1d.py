"""L1D: the C++ core must produce byte-identical decision logs to the Python reference.

First the single C++ pieces (block hash, decision log) are swapped into the Python scheduler and KV
manager, and the seeded event sequences are replayed through both. Then the C++ KV manager and
scheduler run as full backends of the same harness.
"""

import os

import pytest

from forge import core
from forge.reference.decisions import DecisionLog
from forge.reference.kv import KVCacheManager
from forge.reference.scheduler import Scheduler, SchedulerConfig
from tests.differential.events import generate, generate_kv_ops, python_backend, replay, replay_kv

if not core.available():
    if os.environ.get("CI"):  # CI builds the core first; a skip there would hide a broken build
        pytest.fail("forge._core is not built", pytrace=False)
    pytest.skip("forge._core is not built (python -m forge.dev build --host-only)", allow_module_level=True)

_core = core.load()
SEEDS = range(20)


def scaffold_backend(num_blocks: int = 48, block_size: int = 4):
    cfg = SchedulerConfig(max_batched_tokens=64, max_seqs=8, aging_ms=3000)

    def make(log):
        return Scheduler(KVCacheManager(num_blocks, block_size, True, log, hasher=_core.block_hash), cfg, log)

    return make


@pytest.mark.parametrize("seed", SEEDS)
def test_scheduler_log_identical_with_cpp_hash_and_log(seed):
    events = generate(seed)
    reference = replay(events, python_backend())
    ours = replay(events, scaffold_backend(), log=_core.DecisionLog())
    assert ours == reference


@pytest.mark.parametrize("seed", SEEDS)
def test_kv_log_identical_with_cpp_hash_and_log(seed):
    ops = generate_kv_ops(seed)
    reference = replay_kv(ops, KVCacheManager(16, 4, True, DecisionLog()), seed=seed)
    ours = replay_kv(ops, KVCacheManager(16, 4, True, _core.DecisionLog(), hasher=_core.block_hash), seed=seed)
    assert ours == reference


def test_logs_are_not_trivially_empty():
    text = replay(generate(0), scaffold_backend(), log=_core.DecisionLog())
    kinds = {line.split()[0] for line in text.splitlines()}
    assert {"arrive", "admit", "alloc", "commit", "hit", "run", "finish"} <= kinds


def test_hash_matches_reference_on_real_token_ids():
    from forge.reference.kv import ROOT_HASH, block_hash

    tokens = (151643, 151644, 0, 7, 2**31 - 1, 99_999)
    assert _core.block_hash(ROOT_HASH, list(tokens)) == block_hash(ROOT_HASH, tokens)
    assert _core.ROOT_HASH == ROOT_HASH


# ---- the C++ KV cache manager as a full backend ---------------------------------------------------
def cpp_kv_backend(num_blocks: int = 48, block_size: int = 4):
    cfg = SchedulerConfig(max_batched_tokens=64, max_seqs=8, aging_ms=3000)

    def make(log):
        return Scheduler(_core.KVCacheManager(num_blocks, block_size, True, log), cfg, log)

    return make


@pytest.mark.parametrize("seed", range(50))
def test_scheduler_log_identical_with_cpp_kv(seed):
    events = generate(seed)
    assert replay(events, cpp_kv_backend(), log=_core.DecisionLog()) == replay(events, python_backend())


@pytest.mark.parametrize("blocks", [6, 12, 200])  # heavy eviction and preemption, and none
def test_scheduler_log_identical_with_cpp_kv_any_cache_size(blocks):
    events = generate(1000 + blocks, n_events=600)
    ours = replay(events, cpp_kv_backend(num_blocks=blocks), log=_core.DecisionLog())
    assert ours == replay(events, python_backend(num_blocks=blocks))


@pytest.mark.parametrize("seed", range(50))
def test_kv_ops_log_identical_with_cpp_kv(seed):
    """Fork and copy-on-write too (the scheduler never uses them)."""
    ops = generate_kv_ops(seed)
    reference = replay_kv(ops, KVCacheManager(16, 4, True, DecisionLog()), seed=seed)
    assert replay_kv(ops, _core.KVCacheManager(16, 4, True, _core.DecisionLog()), seed=seed) == reference


def test_cpp_kv_returns_match_reference():
    ref, ours = KVCacheManager(8, 4, True, DecisionLog()), _core.KVCacheManager(8, 4, True, _core.DecisionLog())
    for kv in (ref, ours):
        assert kv.lookup(1, list(range(10, 20))) == 0 and kv.allocate(1, 10)
        kv.fork(1, 2)
    assert ours.copy_on_write(2, 9) == ref.copy_on_write(2, 9) == (2, 3)
    assert ours.copy_on_write(2, 9) is ref.copy_on_write(2, 9) is None
    assert list(ours.table(2)) == list(ref.table(2)) and ours.num_free() == ref.num_free()
    assert ours.num_seqs() == len(ref.seqs) == 2


# ---- the C++ scheduler (on the C++ KV cache manager) ----------------------------------------------
def cpp_backend(num_blocks: int = 48, block_size: int = 4, config: SchedulerConfig | None = None):
    from forge.cpp_backend import CppScheduler

    cfg = config or SchedulerConfig(max_batched_tokens=64, max_seqs=8, aging_ms=3000)

    def make(log):
        return CppScheduler(_core.KVCacheManager(num_blocks, block_size, True, log), cfg, log)

    return make


def check_python_view(sched, plan):
    """The Python Request objects the adapter keeps must agree with the C++ queues after every step."""
    assert [r.id for r in sched.running] == sched._s.running()
    assert all(r.status.name == "RUNNING" for r in sched.running)
    assert all(r.status.name == "WAITING" and r.num_computed == 0 for r in sched.waiting)


@pytest.mark.parametrize("seed", range(50))
def test_scheduler_log_identical_with_cpp_scheduler(seed):
    events = generate(seed)
    ours = replay(events, cpp_backend(), check=check_python_view, log=_core.DecisionLog())
    assert ours == replay(events, python_backend())


@pytest.mark.parametrize("blocks", [6, 12, 200])
def test_scheduler_log_identical_with_cpp_scheduler_any_cache_size(blocks):
    events = generate(2000 + blocks, n_events=600)
    ours = replay(events, cpp_backend(num_blocks=blocks), log=_core.DecisionLog())
    assert ours == replay(events, python_backend(num_blocks=blocks))


@pytest.mark.parametrize("budget,max_seqs", [(16, 2), (512, 64)])  # tight and loose step limits
def test_scheduler_log_identical_with_cpp_scheduler_any_limits(budget, max_seqs):
    cfg = SchedulerConfig(max_batched_tokens=budget, max_seqs=max_seqs, aging_ms=500)
    events = generate(3000 + budget, n_events=600)
    ours = replay(events, cpp_backend(config=cfg), log=_core.DecisionLog())
    assert ours == replay(events, python_backend(config=cfg))


def test_cpp_scheduler_python_view_matches_reference():
    """Outputs, finish reasons and counters seen through the adapter equal the reference's."""
    events = generate(7)
    states = []
    for make, log in ((python_backend(), None), (cpp_backend(), _core.DecisionLog())):
        holder = {}

        def keep(sched, plan, holder=holder):
            holder["s"] = sched

        replay(events, make, check=keep, log=log)
        s = holder["s"]
        states.append(
            (
                {
                    rid: (r.status.name, tuple(r.output), r.finish_reason, r.preemptions)
                    for rid, r in s.requests.items()
                },
                s.step_index,
                s.num_preemptions,
            )
        )
    assert states[0] == states[1]


# ---- glass-box events ------------------------------------------------------------------------
def replay_events(events, make, log=None):
    drained = []

    def drain(sched, plan):
        drained.extend(tuple(e) for e in sched.drain_events())

    replay(events, make, check=drain, log=log)
    return drained


@pytest.mark.parametrize("seed", range(30))
def test_glass_box_events_identical_with_cpp_scheduler(seed):
    events = generate(seed)
    ours = replay_events(events, cpp_backend(), log=_core.DecisionLog())
    reference = replay_events(events, python_backend())
    assert ours == reference
    assert {e[1] for e in reference} >= {0, 1, 2, 5, 7}  # queued, admitted, chunk, finished, step


# (blocks, seed) chosen by measuring the Python reference: these workloads preempt and hit every wait
# reason (budget, seats, blocks, memory). With 6 or 12 blocks most generated prompts don't fit at all.
@pytest.mark.parametrize(("blocks", "seed"), [(16, 4016), (24, 4001)])
def test_glass_box_events_identical_under_pressure(blocks, seed):
    events = generate(seed, n_events=600)
    cfg = SchedulerConfig(max_batched_tokens=32, max_seqs=4, aging_ms=500)
    ours = replay_events(events, cpp_backend(num_blocks=blocks, config=cfg), log=_core.DecisionLog())
    reference = replay_events(events, python_backend(num_blocks=blocks, config=cfg))
    assert ours == reference
    assert 3 in {e[1] for e in reference}  # at least one preemption
    assert {e[3] for e in reference if e[1] == 8} == {0, 1, 2, 3}  # every wait reason
