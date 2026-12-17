"""Speculative decoding by load (chart 7; points fixed before any measurement: docs/METHOD.md, section 5).

    python -m bench.spec_by_load [--runs 1,2,3] [--fit]

`forge_cpp_spec` (the full C++/CUDA engine with a Qwen3-0.6B draft, k = 4) on the chat workload at the light
and middle load levels of the frozen suite. Same workload, arrivals, window, SLOs and metrics as the main suite, so the
points compare directly with `forge_cpp` at the same levels in results/runs/m4/. Each point also records
the engine's counters over the point (speculative steps, proposed and accepted tokens).
Results under results/runs/m10_spec/. Resumable: finished points are skipped.

--fit: the post-fix pair (docs/METHOD.md, section 5). The 1312-block KV cache of the frozen points does not
fit next to the draft, so `forge_cpp_spec_fit` and `forge_cpp_kv836` both run at 836 blocks, alternating per
run, under results/runs/m10_spec_fit/.
"""

from __future__ import annotations

import argparse

from bench import run as R
from bench.baselines import engines as E

SUITE = "m10_spec"
ENGINE = "forge_cpp_spec"
FIT_SUITE = "m10_spec_fit"
FIT_ENGINES = ["forge_cpp_spec_fit", "forge_cpp_kv836"]
LEVELS = [0.1, 0.25, 0.5, 0.75]  # multiples of C on chat


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m bench.spec_by_load")
    p.add_argument("--runs", default="1,2,3")
    p.add_argument("--fit", action="store_true", help="the post-fix pair at 836 KV blocks")
    a = p.parse_args(argv)
    suite, engines = (FIT_SUITE, FIT_ENGINES) if a.fit else (SUITE, [ENGINE])
    cap = R.capacity()
    for r in (int(x) for x in a.runs.split(",")):
        for name in engines:
            for multiple in LEVELS:
                R.run_engine_workload(suite, E.ENGINES[name], "chat", r, cap, cap.get("_extra_levels", {}),
                                      only_level=multiple)  # fmt: skip


if __name__ == "__main__":
    main()
