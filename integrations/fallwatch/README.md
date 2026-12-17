# Fallwatch: rules for Forge

`fallwatch serve` checks a running inference server from its startup log and its Prometheus metrics. It knew
vLLM's names only. This patch adds `fallwatch/rules/forge.yaml` with Forge's names, mapped onto the same
logical names the detectors already use, so the KV-pressure, preemption and batch-starvation checks work on a
Forge server unchanged.

Pinned commit: `a0c42e586a151f5733ea3f3f7ab27ff72875fb11`.

## What changes
- `fallwatch/rules/forge.yaml` (new): `forge_metrics` (`forge_engine_running`, `forge_engine_waiting`,
  `forge_engine_kv_usage`, `forge_engine_preemptions`, `forge_prompt_tokens`, `forge_generation_tokens`,
  the TTFT and inter-token histograms) and `forge_log_patterns` (the `forge: ready on ...` line: dtype and KV
  cache size in tokens).
- `fallwatch/rules/build.py`: reads `forge.yaml` too; `compiled.json` is rebuilt.
- `fallwatch/serve/metrics.py`: a logical name's aliases come from vLLM's list first, then Forge's.
- `fallwatch/serve/logs.py`: startup patterns from both files.
- `tests/test_serve_forge.py` (new): a Forge scrape and startup line produce the detectors' snapshot and config.

What it does not do: Forge prints no CUDA-graph or attention-backend line, so those vLLM-specific checks stay
silent on Forge (no finding, not a false alarm).

## Apply
```
git clone <fallwatch repo> && cd fallwatch
git checkout a0c42e586a151f5733ea3f3f7ab27ff72875fb11
git apply ../forge-engine/integrations/fallwatch/forge-rules.patch
uv run python -m fallwatch.rules.build --check
uv run pytest tests/test_serve_forge.py tests/test_serve.py
```

## Run against Forge
```
fallwatch serve --url http://127.0.0.1:8000 --log-file forge.log
```

With Forge in a container, `--docker-container <name>` reads its startup log instead, and `--load` adds
Fallwatch's short load test.

## Result on a live Forge server (2026-12-16)
`forge serve` with its defaults (C++ core and CUDA kernels, Qwen3-8B FP8, RTX 5080), checked with
`fallwatch serve --docker-container ... --load --out ...` (report: `results/integrations/fallwatch_live.json`):
256 requests, 0 errors, 1,220 output tokens/s, 9.5 requests/s, p95 time to first token 494 ms, GPU busy 95%
of the time, KV cache peak 45%. Fallwatch read the dtype and the KV size (27,232 tokens) from Forge's ready
line and the queue and KV gauges from its metrics, and found no problem. Its header still says "vLLM unknown
version", because that line only knows vLLM; the checks themselves used Forge's names.
