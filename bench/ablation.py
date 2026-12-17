"""Feature ablation points (design fixed before any measurement: docs/METHOD.md, section 4).

    python -m bench.ablation [--engines forge_cpp,forge_cpp__no_graphs,...] [--runs 1,2,3]

The full C++/CUDA engine and each `forge_cpp__<feature>` engine (one feature off) on five frozen points:
chat at 0.25 C and 0.75 C, shared_prefix and long_prompt at 0.25 C, and the closed-loop batch job. Same
workloads, prompts, arrival times, window, SLOs and metrics as the frozen benchmark suite (bench.run does the work);
results under results/runs/m9_ablation/. Resumable: finished points are skipped.
"""

from __future__ import annotations

import argparse

from bench import run as R
from bench.baselines import engines as E

SUITE = "m9_ablation"
POINTS = [("chat", 0.25), ("chat", 0.75), ("shared_prefix", 0.25), ("long_prompt", 0.25), ("batch", 0.0)]


def default_engines() -> list[str]:
    return ["forge_cpp"] + sorted(n for n in E.ENGINES if n.startswith("forge_cpp__"))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.ablation")
    p.add_argument("--engines", default=",".join(default_engines()))
    p.add_argument("--runs", default="1,2,3")
    a = p.parse_args(argv)
    cap = R.capacity()
    for r in (int(x) for x in a.runs.split(",")):
        for eng in a.engines.split(","):
            for workload, multiple in POINTS:
                R.run_engine_workload(SUITE, E.ENGINES[eng], workload, r, cap, cap.get("_extra_levels", {}),
                                      only_level=multiple)  # fmt: skip


if __name__ == "__main__":
    main()
