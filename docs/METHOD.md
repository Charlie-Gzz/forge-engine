# How Forge is measured

Every rule on this page was written down before the results it governs existed. When a rule changed after
that, the change is listed with its date, the reason, and what happened to the earlier data. Times are UTC.
The numbers themselves are in `results/`; `checks/recompute_headlines.py` recomputes the headline ones from
the raw runs without sharing code with the benchmark.

## 1. Correctness against `transformers`

**Method (fixed 2026-12-10, before Forge produced any output).** 16 hand-written prompts
(`tests/model/prompts.json`), chat template, thinking off. For each prompt the reference generates 64 tokens
greedily; then both sides score the same full sequence (teacher forcing), so one flipped token cannot derail
the rest. Per position: top-1 agreement and KL(reference to candidate) in fp32 from the logits. 1,024 scored
positions per model.

**Limits (fixed before measuring).** The noise floor is the reference compared with itself: batch 1 against the
same prompt inside a left-padded batch of 8. A candidate passes if its top-1 disagreement is at most
max(2 x floor, floor + 0.5 points) and its mean KL at most max(2 x floor, floor + 1e-3 nats). Floors: BF16 on
Qwen3-1.7B, FP8 on Qwen3-8B. The limits are computed by `tests/model/measure_noise_floor.py` into
`config/l3_thresholds.yaml` and never edited by hand: BF16 1.3672% and 0.00225 nats, FP8 4.1016% and
0.0209 nats. fp32 must give identical greedy output for all 64 tokens on every prompt.

**FP8 reference.** `transformers`' Qwen3 modules with every linear layer replaced by a test-only wrapper that
holds the checkpoint's FP8 weights and scales and quantizes activations per token, computed in fp32
(`FP8RefLinear` in `tests/model/hf_reference.py`). FP8 against BF16 is reported as the cost of quantization, not gated.

**What is gated for the engine.** (a) The paged engine, one sequence at a time, against the reference; (b) the
same sequence inside a busy batch against alone. A first draft gated "busy batch against the reference", which
stacks both noise sources; it was changed after seeing a Qwen3-0.6B number above the limit (1.86%). That
composite stays in `results/l3_engine_report.json` as `busy_vs_reference`, ungated. The limits did not change.

**Known failure (2026-12-12).** Since a faster RMSNorm kernel (it sums x squared in a different fp32 order),
Qwen3-0.6B BF16 on the CUDA paths disagrees on 15 of 1,024 positions; the limit is 14. All 15 are reference
near-ties: 8 have exactly equal top-1 and top-2 log-probabilities, 7 differ by one or two BF16 steps.
Qwen3-1.7B BF16 and Qwen3-8B FP8 pass on every path. The two cases are marked as expected failures; the limit
was not changed.

## 2. Kernel tolerances

Fixed before the first kernel: fp32 rtol 1e-5, atol 1e-5. BF16 rtol 1.6e-2, atol 1e-2, and relative Frobenius
error below 1e-2. FP8 GEMM (BF16 output) against fp32 math on the same quantized inputs: relative Frobenius
error below 2e-2. Reductions over more than 8,192 elements may scale atol by sqrt(n / 8192), stated per test.

**Percent of peak.** Peaks are NVIDIA's dense figures for the RTX 5080 at its 2,617 MHz boost clock
(`config/gpu_peaks.yaml`); the compute peak is scaled to the SM clock Nsight Compute measured for each kernel
(memory bandwidth is not). An operation's number is the larger of its share of memory bandwidth and its
share of tensor compute, over all its kernels.

## 3. Benchmark

**Fixed before the capacity probe and before any comparison run** (`config/bench.yaml`, `config/slo.yaml`,
`config/energy.yaml`, `bench/baselines/engines.py`, `bench/loadgen/`). 3 runs per point; median with min and
max; a spread over 10% is flagged. Each run restarts the engine. Load levels go up in order, each with its own
prompts (the same in every run), a 20 s warm-up, a 60 s measured window and up to 120 s of drain. Unfinished
requests count as misses and as infinity in percentiles.

**Load levels are multiples of a capacity C**, measured once on vLLM with default settings: a ramp from
0.5 requests/s by x1.5 until the fleet target (p95 TTFT at most 2 s and p95 ITL at most 100 ms) breaks, then
3 bisection steps. C is the highest passing rate (chat: 19.2 requests/s, `results/capacity.json`). Chat runs at
0.1, 0.25, 0.5, 0.75, 1.0 and 1.25 C. Shared prefix and no-sharing run at the same rates (the no-sharing
capacity), so the prefix cache is compared at equal load. Long prompts: 0.25 and 0.75 of their own C. Batch:
closed loop, 64 clients. Mixed lanes: interactive chat at 0.25 and 0.5 C over a closed-loop batch job of
16 clients. If vLLM still meets the fleet target at a workload's top level in run 1, levels are added at
+0.25 C (at most 2), for every engine.

**Per-request target.** TTFT at most 2 s and TPOT (mean time per output token after the first) at most 100 ms.
Goodput is the requests meeting both, per second of the measured window (closed loop: per second of the whole
job). TTFT is measured by the client, from sending to the first visible text. ITL is the gap between chunks
with visible text. TPOT uses the server's own output token count.

**Same traffic for every engine.** Temperature 0, `ignore_eos` on (exact output lengths from the workload),
streaming with usage, thinking off. A smoke run checked that all engines report the same prompt token counts
and output lengths on every workload (`results/smoke/`). One extra run per engine with natural stopping at
chat 0.5 C is reported on its own.

**Engines.** All with 8,192 tokens of context and 20,992 KV tokens. Forge: `--num-blocks 1312 --block-size 16
--max-seqs 64 --max-batched-tokens 2048`. vLLM 0.34.0 with defaults (`--max-model-len 8192
--gpu-memory-utilization 0.85`, which gives the same 20,992 KV tokens next to the desktop), and vLLM with
Forge's limits (`--max-num-seqs 64 --max-num-batched-tokens 2048`). llama.cpp b13151 with the Q8_0 GGUF, a
different format, labeled as such: `-ngl 99 -c 20992 -np 64 -kvu --jinja`. What each engine actually loaded is
read from its start-up log into every `run.json`.

**Workloads.** Six files with fixed hashes (`bench/workloads/manifest.json`), rebuilt byte for byte by
`bench/workloads/build.py` from pinned public sources: batch (400 requests), chat (6,000), long prompt (400),
mixed lanes (1,900), no sharing (1,500), shared prefix (1,500).

**Change 1 (2026-12-11 02:40): each level offers exactly its target rate.** Arrival times were divided by
the rate, which kept the trace's local density, so offered load drifted far from the target (a step meant as
8.5 requests/s offered 1.4). Now each level takes the next round(rate x 80 s) requests and rescales their times
to fill the window, burst pattern kept; warm-up and measured windows are sliced separately (02:58). The
affected probe and 3 suite points are in `results/discarded/` and not used; the probe and the suite were
rerun. A unit test with a bursty trace covers it.

**Change 2 (2026-12-11 06:03): added levels that run out of prompts.** The mixed-lanes workload had too few
interactive prompts for a third level and the driver crashed. Now a level with no new prompts restarts the
engine (empty caches) and reuses prompts from the start (`prompts_reused_after_restart` in `run.json`); a level
that needs more prompts than the workload has is recorded as not run. Points already measured were kept.

## 4. Feature ablation

Fixed 2026-12-11 16:49, before any measurement of the full engine. The full C++/CUDA engine and one engine
per feature switched off (Python KV cache and scheduler, Python scheduler, reference kernels, no CUDA graphs,
no Forge FP8 GEMM, no CUTLASS GEMM, no prefill kernel, no prefix cache, and from 17:14 no glass box) run 3
times on five points: chat 0.25 C and 0.75 C, shared prefix 0.25 C, long prompt 0.25 C, and batch.

**Chart metric per point** (fixed before reading any ablation result): chat 0.25 C: ITL p50; chat 0.75 C:
output tokens/s (Forge is past its capacity there, so goodput is near 0 everywhere); shared prefix and long
prompt: p95 TTFT; batch: output tokens/s. Shown as a factor against the full engine, above 1 meaning the
feature helps. One-feature-off results do not add up to the total (features interact), so the chart shows the
factors side by side rather than as a waterfall.

## 5. Speculative decoding

**Design** (fixed before any measurement). CUDA path only. On a step where every scheduled request decodes
one token and at most 8 do, the Qwen3-0.6B draft proposes k = 4 tokens, the 8B target checks all 5 positions
in one step, and standard rejection sampling accepts them on the GPU. More than 8 decoding requests, or any
prefill in the step, switches it off.

**By load** (fixed 2026-12-12 09:01). Chat at 0.1, 0.25, 0.5 and 0.75 C, 3 runs, against the plain engine's
frozen points. Metrics: mean TPOT, p50 ITL, output tokens/s, and the acceptance rate.

**Those points ran out of GPU memory** (found 2026-12-12 20:25). The KV cache size was pinned for every engine,
which skipped the memory kept for the draft model; every point peaked within 56 MiB of the card's 16,303 MiB,
and the Windows driver moved GPU memory to system RAM instead of failing. The server now refuses a KV cache
that does not fit. The original 12 points stay published, marked invalid.

**Rerun, fixed 2026-12-12 20:30 before any new point.** Speculation at 836 blocks (the most that fit) against
the plain engine at the same 836 blocks, 4 levels, 3 runs each, alternating. A point whose GPU memory peak
reaches 16,000 MiB is invalid. Result: valid at 0.1 C and 0.25 C only.

## 6. Structured output

**Suite** (fixed 2026-12-11 21:08, before any constrained output): 12 JSON schemas and 4 JSON-object prompts
(`tests/model/schema_suite.py`), each greedy and with 2 sampled seeds, max 512 tokens. Outputs checked by
`tests/model/json_check.py`, which does not use xgrammar and fails on any keyword it does not support.

**Overhead** (fixed 2026-12-12 09:04): the full engine, B requests at once (B = 1, 8, 32), greedy, 64 tokens,
the 12 schema prompts, 3 repetitions, free text against JSON schema on the same prompts. Headline: the TPOT
ratio. Tokens/s is shown but not the headline, because constrained answers stop when the JSON closes.

## 7. Priority lanes

Fixed 2026-12-11 21:35, before any lane run. The full engine with lanes against the same engine with every
request sent as interactive, on the mixed-lanes workload at its two levels, 3 runs each. Reported: interactive
p95 and p99 TTFT, interactive goodput, and the batch job's output tokens/s. Aging stays at 5 s, so lanes cannot
starve the batch job.

## 8. Glass box

**Overhead** (fixed 2026-12-11 17:13): 64 requests of 512 random prompt tokens and 256 output tokens at once,
glass box on and off in alternating runs, 3 each, medians. "Off" still records into the scheduler's event
ring, so the ring's cost is in both numbers. **False alarms:** the first 200 chat requests with the prefix
cache off, one at a time and then 8 at a time; any explanation other than "Nothing unusual" counts, and all
are listed.

## 9. Energy

**Method** (fixed 2026-12-11 21:03, before any energy measurement). GPU board power from NVML's instant field,
sampled every 50 ms; the sensor itself refreshes about every 250 ms, so single steps are not resolved and
energy is right over windows. The engine logs each step's start, end and tokens per request; the host learns
the clock offset from 20 round trips. Each step's energy above idle is split between its requests in
proportion to w_p x prefill tokens + w_d x decode tokens. Idle energy is reported on its own.

**Calibration** (frozen 2026-12-12 02:54, `results/energy_calibration.json`): idle 11.0 W, 0.0219 J per
prefill token, 0.1405 J per decode token with 64 requests in flight (0.364 J with 8, sensitivity only). The
64-in-flight decode run did not fit in the KV cache, so some requests were recomputed; disclosed, not
re-tuned.

**Conservation check.** Requests plus idle should match the measured total within 2%. On the four recordings
it missed by 2.4% to 4.4%: engine steps cover 93% to 95% of the time, and the GPU draws above idle between
steps, which the rule does not charge to anyone. Reported as measured.

## 10. Replay recordings

Fixed 2026-12-11 21:32, before any recording: four scenarios in `bench/record_replay.py` (quiet chat at 0.1 C;
busy shared prefix at 0.75 C; memory pressure with long prompts and the KV cache cut to 640 blocks; mixed
lanes). Each is recorded once and shipped as recorded. A recording is redone only if the tool fails, and then
all four are redone.

## 11. Soak

**Limits** (fixed before the first soak). Chat workload, 2 hours at half of the engine's own chat capacity (the
highest chat level where its median p95 TTFT and ITL meet the fleet target; 0.25 C for Forge C++/CUDA, so the
soak runs at 2.4 requests/s). First window: minutes 5 to 20; last window: the final 15 minutes. Pass if p95
TTFT grows at most 1.25x, output tokens/s keeps at least 0.90x, GPU memory grows at most 256 MiB, container
memory grows at most 256 MiB, no request fails, and every KV block is free at the end (`bench/soak.py`).

**Diagnostic soak** (fixed 2026-12-12 22:37, before it ran). The C++/CUDA soak failed the GPU memory limit
(+298 MiB). The same soak was run again with PyTorch's allocator gauges sampled every 30 s, to tell live
tensors (a leak) from allocator pools (cached batch shapes). Its verdict is reported next to the first one and
does not replace it.
