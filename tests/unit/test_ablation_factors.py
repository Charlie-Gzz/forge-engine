"""The ablation chart's arithmetic (bench.report.ablation_factors): orientation, ranges, unfinished points."""

from bench import report as R


def cell(median, lo=None, hi=None):
    lo, hi = median if lo is None else lo, median if hi is None else hi
    return {"median": median, "min": lo, "max": hi, "n": 3, "spread": None, "flag_spread": False}


def point(engine, workload, mult, **metrics):
    lane = "batch" if workload == "batch" else "interactive"
    p = {"engine": engine, "workload": workload, "multiple_of_c": mult, "lane": lane, "natural_stop": False}
    return p | {m: None for m in R.METRICS} | metrics


def test_latency_up_and_throughput_down_both_mean_the_feature_helps():
    pts = [
        point("forge_cpp", "chat", 0.25, itl_p50_ms=cell(10.0)),
        point("forge_cpp__ref_kernels", "chat", 0.25, itl_p50_ms=cell(30.0, 25.0, 40.0)),
        point("forge_cpp", "batch", 0.0, output_tok_s=cell(2000.0)),
        point("forge_cpp__no_graphs", "batch", 0.0, output_tok_s=cell(1000.0, 800.0, 1250.0)),
    ]
    f = R.ablation_factors(pts)
    assert f[("forge_cpp__ref_kernels", 0)] == (3.0, 2.5, 4.0)
    assert f[("forge_cpp__no_graphs", 4)] == (2.0, 1.6, 2.5)  # 2000/1250 and 2000/800


def test_a_feature_that_costs_gives_a_factor_below_one():
    pts = [point("forge_cpp", "long_prompt", 0.25, ttft_p95_ms=cell(100.0)),
           point("forge_cpp__no_glass_box", "long_prompt", 0.25, ttft_p95_ms=cell(95.0))]  # fmt: skip
    fac, _, _ = R.ablation_factors(pts)[("forge_cpp__no_glass_box", 3)]
    assert fac == 0.95


def test_unfinished_and_missing_points():
    unfinished = cell("inf", 40.0, "inf")
    pts = [point("forge_cpp", "chat", 0.75, output_tok_s=cell(2000.0)),
           point("forge_cpp__py_scheduler", "chat", 0.75, output_tok_s=cell(0.0)),
           point("forge_cpp", "shared_prefix", 0.25, ttft_p95_ms=cell(50.0)),
           point("forge_cpp__no_prefix_cache", "shared_prefix", 0.25, ttft_p95_ms=unfinished),
           point("forge_cpp__ref_kernels", "chat", 0.75, ttft_p95_ms=cell("inf"))]  # no request finished  # fmt: skip
    f = R.ablation_factors(pts)
    assert f[("forge_cpp__ref_kernels", 1)] == "dnf"  # ran, output_tok_s empty: not "not run"
    assert f[("forge_cpp__py_scheduler", 1)] == "dnf"
    assert f[("forge_cpp__no_prefix_cache", 2)] == "dnf"
    assert ("forge_cpp__no_graphs", 1) not in f  # not run: absent, not zero
