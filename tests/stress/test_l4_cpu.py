"""L4 stress on the CPU tiny model (runs in CI). fp32 on CPU: outputs must equal the solo run exactly."""

import os

import pytest

from tests.stress import l4
from tests.tiny import VOCAB, tiny_model

REQUESTS = int(os.environ.get("FORGE_L4_REQUESTS", "2000"))


@pytest.fixture(scope="module")
def model():
    return tiny_model(seed=0)


def workload(seed: int, requests: int) -> l4.Workload:
    # Tuned (before checking outputs) so every path fires: a 32-token budget chunks most prefills, 48 blocks
    # of 8 force memory preemption, half the requests in the batch lane with 500 ms aging give lane
    # preemptions and aged admissions. Counts are asserted in test_workload_exercises_every_path.
    return l4.Workload(
        seed=seed, requests=requests, vocab=VOCAB, num_blocks=48, block_size=8, max_prompt=60, max_new=24, stop_id=1,
        max_batched_tokens=32, max_seqs=32, aging_ms=500, arrivals_per_step=0.7, batch_lane_frac=0.5,
    )  # fmt: skip


@pytest.fixture(scope="module")
def big_run(model):
    w = workload(seed=1, requests=REQUESTS)
    return w, l4.run(model, w)


def test_runs_clean(big_run):
    w, r = big_run
    l4.check_clean(w, r)


def test_workload_exercises_every_path(big_run):
    # A stress run that never preempts or chunks checks nothing: require each path, scaled by size.
    _, r = big_run
    s, n = r.stats, REQUESTS
    assert s["preempt_memory"] >= n // 20, s
    assert s["preempt_lane"] >= n // 50, s
    assert s["aged_admits"] >= n // 50, s
    assert s["prefill_chunks"] >= n // 2, s
    assert s["admits_with_prefix_hit"] >= n // 10, s
    assert s["allocs_with_eviction"] >= n // 20, s
    assert s["cancelled"] >= n // 20, s
    assert s["cancelled_mid_stream"] >= n // 50, s
    assert s["batch_lane"] >= n // 3, s


def test_outputs_match_solo_runs(model, big_run):
    w, r = big_run
    mismatched = []
    for rid, spec in r.specs.items():
        expected, _ = l4.solo(model, w, spec)
        got = r.outputs[rid]
        finished = r.status[rid].name == "FINISHED"
        if got != expected[: len(got)] or (finished and got != expected):
            mismatched.append((rid, got, expected))
    assert not mismatched, f"{len(mismatched)} requests differ from their solo run; first: {mismatched[0]}"


def test_deterministic_for_a_seed(model):
    w = workload(seed=7, requests=150)
    a, b = l4.run(model, w), l4.run(model, w)
    assert a.log == b.log and a.outputs == b.outputs


@pytest.mark.parametrize("backends", [("cpp", "python"), ("cpp", "cpp")], ids=["cpp-kv", "cpp-kv-and-scheduler"])
def test_cpp_backends_match_python(model, big_run, backends):
    """The whole L4 run on the C++ host core: same decisions (log), outputs, statuses and stats."""
    from forge import core

    if not core.available():
        if os.environ.get("CI"):
            pytest.fail("forge._core is not built", pytrace=False)
        pytest.skip("forge._core is not built")
    w, ref = big_run
    r = l4.run(model, w, backends=backends)
    l4.check_clean(w, r)
    assert r.log == ref.log
    assert r.outputs == ref.outputs and r.status == ref.status and r.stats == ref.stats
