"""Benchmark harness pieces: metrics, arrival slices, engine commands, startup-log parsing, energy."""

import math

import pytest

from bench.baselines import engines as E
from bench.loadgen import metrics, runner
from bench.loadgen.client import Result
from bench.loadgen.gpu import GpuSampler

SLO = {"ttft_s": 2.0, "tpot_s": 0.1}


def done(i, sent, first, step, n, lane="interactive", phase="measure"):
    """A finished request: first token at `first`, then one token every `step` seconds."""
    chunks = [first + k * step for k in range(n)]
    return Result(i, lane, phase, sent, sent=sent, first=first, done=chunks[-1] + 0.001, chunk_times=chunks,
                  prompt_tokens=10, output_tokens=n, expected_output=n, status="ok")  # fmt: skip


def test_percentile_matches_numpy_linear():
    xs = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert metrics.percentile(xs, 50) == 3.0
    assert metrics.percentile(xs, 95) == pytest.approx(4.8)
    assert metrics.percentile([], 50) is None


def test_percentile_on_unfinished_requests_is_inf():
    xs = [0.1] * 94 + [math.inf] * 6
    assert metrics.percentile(xs, 50) == pytest.approx(0.1)
    assert metrics.percentile(xs, 95) == math.inf


def test_summarize_counts_slo_and_unfinished():
    rs = [
        done(0, 0.0, 0.5, 0.05, 11),  # meets the SLO
        done(1, 1.0, 4.0, 0.05, 11),  # TTFT 3 s: misses
        done(2, 2.0, 2.1, 0.2, 11),  # TPOT 200 ms: misses
        Result(3, "interactive", "measure", 3.0, sent=3.0, expected_output=8, status="incomplete"),
        done(4, 0.0, 0.1, 0.01, 5, phase="warmup"),  # not measured
        done(5, 0.0, 0.1, 0.01, 5, lane="batch"),  # other lane
    ]
    s = metrics.summarize(rs, "interactive", 10.0, SLO)
    assert (s["requests"], s["finished"], s["incomplete"], s["errors"]) == (4, 3, 1, 0)
    assert s["goodput_rps"] == 0.1 and s["slo_met_frac"] == 0.25
    assert s["ttft_ms"]["p50"] == pytest.approx(1750.0)  # sorted 0.1, 0.5, 3.0, inf
    assert s["ttft_ms"]["p99"] == "inf"
    assert s["tpot_ms_mean"] == pytest.approx(1000 * (0.05 + 0.05 + 0.2) / 3, abs=0.01)
    assert s["length_mismatch"] == 0 and s["output_tokens"] == 33
    assert s["itl_ms"]["p50"] == pytest.approx(50.0)


def test_tpot_uses_last_content_chunk_not_stream_end():
    r = done(0, 0.0, 1.0, 0.1, 11)
    r.done = 9.0  # usage chunk arrived much later
    assert r.tpot == pytest.approx(0.1)


def test_level_slice_rescales_and_refuses_to_run_out():
    reqs = [{"id": i, "t": float(i)} for i in range(100)]
    part = runner.level_slice(reqs, 10, 2.0, 5.0)  # 2 req/s for 5 s -> the next 10 requests
    assert [r["id"] for r in part] == list(range(10, 20))
    assert part[0]["at"] == 0.0 and part[-1]["at"] == pytest.approx(4.5)
    with pytest.raises(ValueError):
        runner.level_slice(reqs, 95, 1.0, 50.0)


def test_level_slice_offers_the_target_rate_on_a_bursty_trace():
    # 50 requests in a burst, then a long quiet stretch, then more: dividing trace times by the rate
    # alone would offer far fewer requests than asked for in the span.
    ts = [i * 0.1 for i in range(50)] + [100.0 + i for i in range(200)]
    reqs = [{"id": i, "t": t} for i, t in enumerate(ts)]
    part = runner.level_slice(reqs, 40, 3.0, 20.0)
    assert len(part) == 60  # exactly rate x span
    assert part[0]["at"] == 0.0 and max(r["at"] for r in part) < 20.0
    ats = [r["at"] for r in part]
    assert ats == sorted(ats)
    gaps = [b - a for a, b in zip(ats, ats[1:], strict=False)]
    assert max(gaps) > 10 * min(gaps)  # the burst shape survives the rescaling


def test_request_body_thinking_off_and_lanes():
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "lane": "batch"}
    vllm = runner.body(runner.Target("u", "m", E.NO_THINKING), req)
    assert vllm["ignore_eos"] is True and vllm["temperature"] == 0 and "lane" not in vllm
    assert vllm["chat_template_kwargs"] == {"enable_thinking": False}
    forge = runner.body(runner.Target("u", "m", {"lane": "interactive"}), req)
    assert forge["lane"] == "batch"


def test_engine_commands_bind_localhost_and_are_labeled():
    for spec in E.ENGINES.values():
        cmd = E.docker_run_command(spec)
        assert cmd[cmd.index("-p") + 1] == f"127.0.0.1:{E.PORT}:{E.PORT}"
        assert "project=forge-engine" in cmd
    vllm = E.docker_run_command(E.ENGINES["vllm_default"])
    assert "VLLM_NO_USAGE_STATS=1" in vllm and "--max-num-seqs" not in vllm
    matched = E.docker_run_command(E.ENGINES["vllm_matched"])
    assert matched[matched.index("--max-num-seqs") + 1] == "64"
    forge = E.docker_run_command(E.ENGINES["forge_py"])
    assert forge[forge.index("--num-blocks") + 1] == str(E.KV_TOKENS // 16)


def test_parse_facts_from_startup_logs():
    vllm_log = (
        "INFO Initializing a V1 LLM engine (v0.34.0) with config: model='m'\n"
        "INFO [kv_cache_utils.py] GPU KV cache size: 20,992 tokens\n"
        "INFO Maximum concurrency for 8,192 tokens per request: 2.56x\n"
        "INFO Model loading took 8.79 GiB and 12.1 seconds\n"
    )
    f = E.parse_facts("vllm", vllm_log)
    assert f["version"] == "0.34.0" and f["kv_cache_tokens"] == "20,992" and f["weights_gib"] == "8.79"
    llama_log = "I srv    load_model: initializing, n_slots = 64, n_ctx_slot = 20992, kv_unified = 'true'\n"
    g = E.parse_facts("llamacpp", llama_log)
    assert g == {"n_slots": "64", "n_ctx_slot": "20992", "kv_unified": "true"}
    assert "-kvu" in E.docker_run_command(E.ENGINES["llamacpp"])  # else each slot gets only n_ctx / 64


def test_energy_integrates_power():
    g = GpuSampler()
    g.samples = [(0.0, 1000, 100.0), (1.0, 1200, 200.0), (2.0, 1100, 200.0), (3.0, 900, 50.0)]
    assert g.energy_j(0.0, 2.0) == pytest.approx(150 + 200)
    assert g.peak_mib(0.5, 2.5) == 1200 and g.peak_mib() == 1200
    assert g.mean_power_w(0.0, 1.0) == 150.0
    assert g.energy_j(5.0, 6.0) is None


def test_level_requests_exact_in_both_windows():
    ts = [i * 0.1 for i in range(50)] + [100.0 + i for i in range(200)]  # burst, then sparse
    reqs = [{"id": i, "t": t} for i, t in enumerate(ts)]
    part = runner.level_requests(reqs, 0, 3.0, 20.0, 60.0)
    warm = [r for r in part if r["at"] < 20.0]
    measured = [r for r in part if 20.0 <= r["at"] < 80.0]
    assert (len(warm), len(measured), len(part)) == (60, 180, 240)


def test_soak_schedule_exact_rate_unique_ids_and_wraps():
    from bench import soak

    reqs = [{"id": i, "t": float(i) * 0.7, "lane": "interactive"} for i in range(250)]
    sched = soak.schedule(reqs, 1.5, 600)  # 900 requests from a 250-request trace: wraps 3 times
    assert len(sched) == 900
    assert len({r["id"] for r in sched}) == 900
    ats = [r["at"] for r in sched]
    assert ats == sorted(ats) and 0 <= ats[0] and ats[-1] < 600
    for k in range(10):  # every 60 s slice offers exactly 90 requests
        assert sum(60 * k <= a < 60 * (k + 1) for a in ats) == 90


def test_soak_window_stats_and_memory_parsing():
    from bench import soak

    gpu = GpuSampler()
    gpu.samples = [(100.0 + t, 1000 + t, 50.0) for t in range(0, 60)]
    results = [done(i, float(i), float(i) + 0.05, 0.01, 10) for i in range(20)]
    for r in results:
        r.scheduled = r.sent
    w = soak.window_stats(results, 0, 10, 100.0, gpu)
    assert w["requests"] == 10 and w["p95_ttft_ms"] == pytest.approx(50.0)
    assert w["tok_s"] == pytest.approx(10.0, rel=0.05) and w["gpu_peak_mib"] == 1010
    assert soak.parse_mem_usage("1.5GiB / 31.2GiB") == 1536
    assert soak.parse_mem_usage("812.4MiB / 31.2GiB") == pytest.approx(812.4)
    assert soak.parse_mem_usage("--") is None


def test_soak_rate_reads_the_capacity_file_shape(tmp_path, monkeypatch):
    """Found on the first soak launch: capacity.json holds {"chat": {"capacity_rps": ...}}, not a number."""
    import json

    from bench import soak

    def point(level, mult, ttft_p95, itl_p95):
        d = tmp_path / "runs" / "s" / f"e__chat__L{level}__r1"
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({"multiple_of_c": mult}))
        q = {"ttft_ms": {"p95": ttft_p95}, "itl_ms": {"p95": itl_p95}}
        (d / "summary.json").write_text(json.dumps({"status": "ok", "interactive": q}))

    point(0, 0.1, 50.0, 20.0)
    point(1, 0.25, 900.0, 30.0)
    point(2, 0.5, 9000.0, 30.0)  # misses the TTFT SLO
    monkeypatch.setattr(soak.R, "RESULTS", tmp_path)
    cap = {"chat": {"capacity_rps": 20.0, "first_over_rps": 21.0}}
    assert soak.soak_rate("e", "s", cap) == (0.25, 2.5)
    assert soak.soak_rate("nobody", "s", cap) == (0.1, 1.0)  # no level met: 0.1 C


def test_counter_delta_gives_acceptance_over_the_point():
    from bench.run import counter_delta

    before = {"steps": 100, "spec_steps": 10, "proposed": 40, "accepted": 20, "preemptions": 1}
    after = {"steps": 300, "spec_steps": 60, "proposed": 240, "accepted": 140, "preemptions": 1}
    d = counter_delta(before, after)
    assert d == {"steps": 200, "spec_steps": 50, "proposed": 200, "accepted": 120, "preemptions": 0,
                 "acceptance_rate": 0.6}  # fmt: skip
    assert counter_delta(None, after) is None
