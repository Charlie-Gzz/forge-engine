"""Hard stop for Modal spending.

Every Modal launch goes through `check(...)` first. It reads the spend ledger named by FORGE_MODAL_LEDGER
(a Markdown table, format in modal_runs/README.md; no default, so a missing setting refuses the run), adds the
worst-case cost of the planned run (GPU price x GPU count x function timeout, plus the CPU and
memory allowance), and refuses the run if any cap would be crossed. Worst case, not expected
case: a run that hangs until its timeout must still fit.

CLI:  python -m modal_runs.guard --purpose "smoke" --bucket dev --gpu none --timeout 600
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
LEDGER_ENV = "FORGE_MODAL_LEDGER"
PRICES = REPO / "config" / "modal_prices.yaml"
BUDGET = REPO / "config" / "modal_budget.yaml"


class GuardError(RuntimeError):
    """Raised when a planned run is not allowed."""


def ledger_path() -> Path:
    """The spend ledger, from FORGE_MODAL_LEDGER (relative paths are from the repo root)."""
    value = os.environ.get(LEDGER_ENV)
    if not value:
        raise GuardError(f"set {LEDGER_ENV} to your spend ledger (modal_runs/README.md); refusing to guess")
    path = Path(value) if Path(value).is_absolute() else REPO / value
    if not path.is_file():
        raise GuardError(f"{LEDGER_ENV} points to {value!r}, which is not a file")
    return path


@dataclass
class LedgerRow:
    purpose: str
    bucket: str
    cost: float  # billed cost if reconciled, else the estimate
    result: str


def parse_ledger(text: str) -> list[LedgerRow]:
    """Read the markdown table. Columns are found by header name, so their order can change."""
    rows: list[LedgerRow] = []
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        if len(cells) != len(header):
            raise GuardError(f"ledger row has {len(cells)} cells, header has {len(header)}: {line}")
        row = dict(zip(header, cells, strict=True))
        billed_cell = row.get("billed cost ($)", "")
        billed = _money(billed_cell)
        if re.fullmatch(r"see row \d+", billed_cell.lower()):
            billed = 0.0  # billed together with row N, whose billed cell holds the sum (counted in N's bucket)
        estimate = _money(row.get("estimated cost ($)", ""))
        cost = billed if billed is not None else estimate
        if cost is None:
            raise GuardError(f"ledger row has no cost: {line}")
        rows.append(
            LedgerRow(row.get("purpose", ""), row.get("bucket", "").lower(), cost, row.get("result", "").lower())
        )
    return rows


def _money(cell: str) -> float | None:
    cell = cell.replace("$", "").strip()
    return float(cell) if re.fullmatch(r"\d+(\.\d+)?", cell) else None


def worst_case_cost(gpu: str, timeout_s: int, prices: dict, budget: dict) -> float:
    """Cost if the function runs until its timeout."""
    if gpu == "none":
        cores = budget["cpu_only_cores"]
        return round(cores * prices["cpu_usd_per_core_second"] * timeout_s * (1 + prices["cpu_memory_allowance"]), 4)
    name, _, count = gpu.partition(":")
    per_s = prices["gpu_usd_per_second"][name] * int(count or 1)
    return round(per_s * timeout_s * (1 + prices["cpu_memory_allowance"]), 4)


def check(
    purpose: str,
    bucket: str,
    gpu: str,
    timeout_s: int,
    ledger_text: str | None = None,
    prices: dict | None = None,
    budget: dict | None = None,
) -> float:
    """Return the worst-case cost if the run is allowed; raise GuardError otherwise."""
    prices = prices or yaml.safe_load(PRICES.read_text())
    budget = budget or yaml.safe_load(BUDGET.read_text())
    ledger_text = ledger_text if ledger_text is not None else ledger_path().read_text()

    if gpu not in budget["allowed_gpus"]:
        raise GuardError(f"GPU {gpu!r} is not in the allowed list")
    if bucket not in budget["buckets"]:
        raise GuardError(f"unknown bucket {bucket!r}")
    if timeout_s > budget["function_timeout_s"]:
        raise GuardError(f"timeout {timeout_s}s is over the {budget['function_timeout_s']}s cap")

    rows = parse_ledger(ledger_text)
    same = [r for r in rows if r.purpose == purpose]
    tail = same[-budget["max_failed_in_a_row"] :]
    if len(tail) == budget["max_failed_in_a_row"] and all(r.result == "fail" for r in tail):
        raise GuardError(f"{len(tail)} failed runs in a row for {purpose!r}: debug locally first")

    # The ledger's estimate keeps a 15% CPU/memory allowance; the guard multiplies its worst case by a
    # safety factor because real runs have billed more than that (see guard_safety_factor in the budget file).
    cost = round(worst_case_cost(gpu, timeout_s, prices, budget) * budget.get("guard_safety_factor", 1.0), 4)
    spent_bucket = sum(r.cost for r in rows if r.bucket == bucket)
    spent_total = sum(r.cost for r in rows)
    if spent_bucket + cost > budget["buckets"][bucket]:
        raise GuardError(
            f"{bucket} bucket: ${spent_bucket:.2f} spent + ${cost:.2f} worst case > ${budget['buckets'][bucket]:.2f}"
        )
    if spent_total + cost > budget["total_usd"]:
        raise GuardError(f"total: ${spent_total:.2f} spent + ${cost:.2f} worst case > ${budget['total_usd']:.2f}")
    return cost


def require(purpose: str, bucket: str, gpu: str, timeout_s: int) -> None:
    """Call at the top of every Modal script, locally, before the app is defined. Exits on refusal."""
    try:
        cost = check(purpose, bucket, gpu, timeout_s)
    except GuardError as e:
        raise SystemExit(f"Modal guard REFUSED {purpose!r}: {e}") from None
    print(f"Modal guard: {purpose!r} allowed, worst case ${cost:.4f} ({gpu}, {timeout_s}s)")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m modal_runs.guard")
    p.add_argument("--purpose", required=True)
    p.add_argument("--bucket", required=True, choices=["dev", "reserve"])
    p.add_argument("--gpu", required=True)
    p.add_argument("--timeout", type=int, required=True, help="function timeout in seconds")
    a = p.parse_args(argv)
    try:
        cost = check(a.purpose, a.bucket, a.gpu, a.timeout)
    except GuardError as e:
        print(f"REFUSED: {e}")
        return 1
    print(f"allowed: worst case ${cost:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
