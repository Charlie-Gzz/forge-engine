"""The Modal guard must refuse any run that could cross a cap."""

import pytest

from modal_runs.guard import GuardError, check, parse_ledger, worst_case_cost

PRICES = {
    "gpu_usd_per_second": {"L4": 0.000206, "RTX-PRO-6000": 0.000942},
    "cpu_usd_per_core_second": 0.0000131,
    "cpu_memory_allowance": 0.15,
}
BUDGET = {
    "total_usd": 25.0,
    "buckets": {"dev": 10.0, "reserve": 15.0},
    "function_timeout_s": 1800,
    "max_failed_in_a_row": 3,
    "allowed_gpus": ["none", "L4", "L4:2", "RTX-PRO-6000"],
    "cpu_only_cores": 2,
}
HEADER = (
    "| # | Date (UTC) | Purpose | Bucket | GPU | Billed seconds "
    "| Estimated cost ($) | Billed cost ($) | Result | Running total ($) |\n"
    "|---|---|---|---|---|---|---|---|---|---|\n"
)


def ledger(*rows: tuple[str, str, str, str, str]) -> str:
    """rows: (purpose, bucket, estimate, billed, result)."""
    lines = [
        f"| {i} | 2026-12-10 | {p} | {b} | L4 | 60 | {e} | {bi} | {r} | 0 |"
        for i, (p, b, e, bi, r) in enumerate(rows, 1)
    ]
    return HEADER + "\n".join(lines) + "\n"


def run(gpu="L4", timeout=600, bucket="dev", purpose="x", text=HEADER):
    return check(purpose, bucket, gpu, timeout, ledger_text=text, prices=PRICES, budget=BUDGET)


def test_empty_ledger_allows_small_run():
    assert run() == pytest.approx(0.000206 * 600 * 1.15, rel=1e-3)


def test_billed_cost_replaces_estimate():
    rows = parse_ledger(ledger(("a", "dev", "1.00", "0.40", "ok")))
    assert rows[0].cost == 0.40


def test_a_row_billed_with_another_counts_once():
    rows = parse_ledger(ledger(("a", "dev", "1.00", "see row 2", "ok"), ("b", "dev", "1.00", "1.50", "ok")))
    assert [r.cost for r in rows] == [0.0, 1.50]


def test_an_unreconciled_row_keeps_its_estimate():
    rows = parse_ledger(ledger(("a", "dev", "1.00", "to reconcile", "ok")))
    assert rows[0].cost == 1.00


def test_refuses_when_dev_bucket_would_overflow():
    text = ledger(("a", "dev", "9.90", "", "ok"))
    with pytest.raises(GuardError, match="dev bucket"):
        run(timeout=1800, text=text)  # worst case about $0.43


def test_reserve_spend_does_not_count_against_dev():
    text = ledger(("a", "reserve", "14.00", "", "ok"))
    assert run(text=text) > 0


def test_refuses_when_total_would_overflow():
    text = ledger(("a", "dev", "9.95", "", "ok"), ("b", "reserve", "14.95", "", "ok"))
    with pytest.raises(GuardError):
        run(bucket="reserve", timeout=1800, text=text)


def test_refuses_disallowed_gpu_and_long_timeout():
    with pytest.raises(GuardError, match="allowed"):
        run(gpu="B200")
    with pytest.raises(GuardError, match="timeout"):
        run(timeout=1801)


def test_three_failures_in_a_row_block_that_purpose_only():
    text = ledger(*[("tp", "dev", "0.10", "", "fail")] * 3)
    with pytest.raises(GuardError, match="failed runs"):
        run(purpose="tp", text=text)
    assert run(purpose="other", text=text) > 0


def test_a_success_resets_the_failure_streak():
    text = ledger(("tp", "dev", "0.1", "", "fail"), ("tp", "dev", "0.1", "", "fail"), ("tp", "dev", "0.1", "", "ok"))
    assert run(purpose="tp", text=text) > 0


def test_multi_gpu_cost_scales_with_count():
    one = worst_case_cost("L4", 100, PRICES, BUDGET)
    two = worst_case_cost("L4:2", 100, PRICES, BUDGET)
    assert two == pytest.approx(2 * one)


def test_safety_factor_scales_the_worst_case_and_can_refuse():
    budget = {**BUDGET, "guard_safety_factor": 1.5}
    base = run(timeout=1800)
    assert check("x", "dev", "L4", 1800, ledger_text=HEADER, prices=PRICES, budget=budget) == pytest.approx(1.5 * base)
    spent = ledger(("y", "dev", "9.50", "", "ok"))  # 9.50 + 0.43 fits under 10; 9.50 + 1.5 x 0.43 does not
    run(timeout=1800, text=spent)
    with pytest.raises(GuardError, match="dev bucket"):
        check("x", "dev", "L4", 1800, ledger_text=spent, prices=PRICES, budget=budget)


def test_malformed_row_is_an_error():
    text = HEADER + "| 1 | 2026-12-10 | a | dev | L4 | 0.10 |\n"
    with pytest.raises(GuardError, match="cells"):
        parse_ledger(text)


def test_unset_ledger_setting_refuses(monkeypatch):
    monkeypatch.delenv("FORGE_MODAL_LEDGER", raising=False)
    with pytest.raises(GuardError, match="FORGE_MODAL_LEDGER"):
        check("x", "dev", "L4", 600, prices=PRICES, budget=BUDGET)


def test_ledger_setting_to_a_missing_file_refuses(monkeypatch, tmp_path):
    monkeypatch.setenv("FORGE_MODAL_LEDGER", str(tmp_path / "nope.md"))
    with pytest.raises(GuardError, match="not a file"):
        check("x", "dev", "L4", 600, prices=PRICES, budget=BUDGET)


def test_ledger_is_read_from_the_setting(monkeypatch, tmp_path):
    path = tmp_path / "ledger.md"
    path.write_text(ledger(("a", "dev", "9.90", "", "ok")))
    monkeypatch.setenv("FORGE_MODAL_LEDGER", str(path))
    with pytest.raises(GuardError, match="dev"):  # 9.90 already spent: a 30-minute L4 run crosses the $10 cap
        check("x", "dev", "L4", 1800, prices=PRICES, budget=BUDGET)


def test_row_without_cost_is_an_error():
    with pytest.raises(GuardError, match="no cost"):
        parse_ledger(ledger(("a", "dev", "", "", "ok")))
