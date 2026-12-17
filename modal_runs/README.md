# Modal runs

Paid GPU work that one RTX 5080 cannot do (tensor parallelism on 2 GPUs, the 14B model, compute-sanitizer).
Every script calls `modal_runs.guard.require(...)` locally before its app is defined. The guard reads your
spend ledger (the file named by `FORGE_MODAL_LEDGER`), prices from `config/modal_prices.yaml` and caps from
`config/modal_budget.yaml`, and refuses any run whose worst case (the full timeout) would cross a cap. With
`FORGE_MODAL_LEDGER` unset, every run is refused.

The ledger is a Markdown table with one row per run; columns are found by header name:

```
| # | Date (UTC) | Purpose | Bucket | GPU | Billed seconds | Estimated cost ($) | Billed cost ($) | Result | Running total ($) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-01-01 | smoke | dev | none | 40 | 0.02 | 0.01 | ok | 0.01 |
```

Add a row with the estimate before each run and fill in the billed cost from Modal's usage page after it. A
billed cost of `see row N` counts as 0 (row N holds the sum of several runs). Several failed runs in a row
for the same purpose are refused until you debug locally.

Run from the repo root on the host:

```
$env:PYTHONUTF8 = "1"
$env:FORGE_MODAL_LEDGER = "my_modal_ledger.md"
uv run --python 3.12 --no-project --with modal==1.6.4 --with pyyaml modal run modal_runs/smoke.py
```

`PYTHONUTF8=1` matters on Windows: without it the Modal client crashes printing a check mark to a
redirected console.

Rules: only `modal run` (no deploy, serve, detach, `.map()` or `.spawn()`), `max_containers=1`,
30-minute function timeout, check `modal app list` and `modal container list` after every run.
