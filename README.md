<p align="center"><img src="site/logo.svg" width="72" alt="Forge logo"></p>

# Forge

An LLM inference server for one consumer GPU, with a C++ scheduler and KV cache manager and its own CUDA
kernels. It serves Qwen3-8B in FP8 through an OpenAI-compatible API on an RTX 5080 (16 GB), and explains
each request it served: why it waited and how much energy it used.

![CI](https://github.com/Charlie-Gzz/forge-engine/actions/workflows/ci.yml/badge.svg) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

![Replay of the scheduler: requests, batches and KV cache blocks over time](assets/replay.gif)

**Headline numbers** (RTX 5080 16 GB, Qwen3-8B FP8, median of 3 runs):

- **Against vLLM:** Forge reaches 60% of vLLM's batch throughput (2,119 vs 3,509 output tokens/s) and 33%
  of its goodput on chat (4.8 vs 14.4 requests/s within the latency target). It beats llama.cpp (1,103
  tokens/s; llama.cpp runs the Q8_0 GGUF of the same model, since it has no FP8 path). vLLM is faster; this
  README says where and why.
- **Against its own Python version:** the C++/CUDA path is 9.6x faster on batch work (2,119 vs 220 tokens/s),
  and its p95 time to first token on light chat load is 47 ms against 35.0 s.
- **Correctness:** on the full C++/CUDA path, Qwen3-8B FP8 picks a different top token than `transformers`
  at 2.8% of 1,024 scored positions (mean KL 0.009), inside limits set from `transformers`' own batch
  noise before any engine ran (4.1%, 0.021).
- **Energy:** 0.092 J of GPU board energy per output token at full chat load, 32% more than vLLM (0.070 J).
  Forge splits that energy between the requests that shared each GPU step and reports it per request.

## Try it

Windows with Docker Desktop (WSL 2, NVIDIA GPU) and [uv](https://docs.astral.sh/uv/). In Command Prompt,
from the repo folder:

```bat
uv tool install -e ./launcher
forge build
forge dev download-models qwen3-8b-fp8
forge serve
```

These install the `forge` command, build the dev container, compile the C++ core and CUDA kernels in it (the
first build takes a while), download the model (about 9 GB) and start the server, which listens on
`127.0.0.1:8000` only and keeps running. Then, in a second Command Prompt window:

```bat
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\": \"qwen3-8b-fp8\", \"messages\": [{\"role\": \"user\", \"content\": \"Hello\"}]}"
```

In PowerShell, the four `forge` setup lines work the same way, but this `curl` line does not (PowerShell
quotes it differently); use the Python snippet below instead. To ask why a request was slow:
`forge explain <request id>`.

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
for chunk in client.chat.completions.create(
    model="qwen3-8b-fp8", messages=[{"role": "user", "content": "Hello"}], stream=True
):
    print(chunk.choices[0].delta.content or "", end="")
```

## Results

Every number comes from a file in `results/`. `checks/recompute_headlines.py` recomputes the benchmark
points from the raw request logs, and `checks/readme_numbers.py` checks every number in this README against
the raw files; neither shares code with the benchmark. Benchmark settings were fixed before the first
run. Load is a multiple of C, vLLM's measured capacity on that workload: 19.2 requests/s on chat (also used
for mixed lanes), 4.5 on shared prefix and no sharing, 0.84 on long prompt. The full results page is
[on the site](https://charlie-gzz.github.io/forge-engine/results.html) (`site/results.html` in a clone).

| What | Forge | Compared with | Verdict |
|---|---|---|---|
| Batch throughput (offline) | 2,119 tokens/s | vLLM 3,509, llama.cpp 1,103 | loses to vLLM |
| Chat goodput (TTFT 2 s, TPOT 100 ms) | 4.8 requests/s | vLLM 14.4 | loses |
| p95 time to first token, chat at 0.1 C and 0.25 C | 47 to 54 ms | vLLM 37 to 42 ms | loses, close |
| p95 time to first token, chat at 0.5 C | 12.9 s | vLLM 82 ms | loses badly: Forge saturates first |
| p95 time to first token, shared prefix at 1.0 C and 1.25 C | 68 and 97 ms | vLLM 73 and 119 ms | wins |
| Energy per output token, chat at 1.25 C | 0.092 J | vLLM 0.070 J | loses |
| Energy per output token, chat at 0.1 C | 0.40 J | vLLM 0.47 J | wins (GPU board power only, for every engine) |
| Batch throughput against Forge's Python version | 2,119 tokens/s | 220 tokens/s | 9.6x faster |
| p95 time to first token, chat at 0.1 C, against Forge's Python version | 47 ms | 35.0 s | the Python version meets the latency target at no load |
| Host CPU time per scheduler step | 17 µs (C++) | 538 µs (Forge's Python version) | 32x less |
| Prefix cache, shared 1,000-token prompt, at 1.25 C (5.6 requests/s) | p95 TTFT 97 ms | 32.7 s without sharing (Forge is overloaded there) | large win |
| Structured output (JSON schema) | 0.98 to 0.99x of free-text speed | free text | no measurable cost; 48 of 48 valid |
| Speculative decoding (0.6B draft) | 6% less time per token at light load | same engine, same cache | small gain, costs most of the KV cache |
| Priority lanes, mixed load | interactive p95 TTFT 6.6 s at 0.5 C, 36.4 s at 0.75 C | 7.2 s and 36.4 s without lanes | small effect; Forge is past its capacity there |
| Tensor parallelism, 2x L4 | 1.5x to 1.7x of one L4 | one L4 | works, not 2x |
| Qwen3-14B FP8 on one RTX PRO 6000 (cloud) | 2.3% top-1 disagreement, mean KL 0.008; 18.0 ms per token at batch 1 | the 8B's limits; the 8B on the same card, 10.9 ms | passes, same sm_120 kernels |
| Own kernels vs cuBLAS, 64 tokens | 1.3x to 2.0x slower | cuBLAS FP8 GEMM | loses |

| | |
|---|---|
| ![Chat latency and throughput against vLLM and llama.cpp](assets/charts/m4_chat_latency_throughput.png) | ![Goodput under the latency target](assets/charts/m4_chat_goodput.png) |
| ![What each feature adds](assets/charts/ablation.png) | ![Correctness against transformers](assets/charts/correctness.png) |
| ![Host time per step, Python vs C++](assets/charts/host_overhead.png) | ![Kernels against the card's peaks, CUTLASS and cuBLAS](assets/charts/kernels.png) |
| ![Prefix caching](assets/charts/prefix_cache.png) | ![Energy per output token](assets/charts/energy.png) |
| ![Speculative decoding by load](assets/charts/speculative.png) | ![Priority lanes](assets/charts/lanes_ttft_batch.png) |
| ![Tensor parallelism on two L4 GPUs](assets/charts/tensor_parallel.png) | ![Workloads: p95 time to first token](assets/charts/m4_workloads_ttft.png) |

## How it works

![Architecture: HTTP server, C++ scheduler and KV cache, CUDA model runner](assets/architecture.png)

Each engine step, the C++ scheduler picks the requests that run and how many tokens each computes, the C++
KV cache manager finds them memory in blocks of 16 tokens (with a prefix cache over those blocks), the model
runner computes one forward pass for the whole batch with Forge's CUDA kernels, and the sampler picks the
next tokens on the GPU. Decode steps replay CUDA graphs.

| Part | Language | Why there |
|---|---|---|
| HTTP API, tokenizer, model loading | Python | not on the hot path; the ecosystem is there |
| Scheduler (lanes, aging, chunked prefill, preemption) | C++ | runs every step; 32x less CPU time than Python |
| KV cache manager and prefix cache | C++ | runs every step, many small lookups |
| Attention, RMSNorm, RoPE, SiLU, FP8 GEMM, sampling | CUDA | the GPU time |
| Large FP8 GEMM (prefill) | CUTLASS | faster than a hand-written kernel at large sizes |
| Grammar masks for JSON output | C++ (xgrammar) | a bitmask per token, filled while the GPU runs |

Engines such as vLLM, SGLang, llama.cpp, Ollama and LM Studio report per-request timings, metrics or traces,
and tools such as Zeus measure GPU energy over time windows. We did not find one that explains each request
in plain language or splits the energy of a shared GPU step between its requests; Forge does both, inside the
scheduler.

The guide explains each part, with diagrams and pointers into the code: [How Forge works](docs/guide/README.md).

To watch the scheduler at work, open the [replay site](https://charlie-gzz.github.io/forge-engine/) (or
`site/index.html` from a clone): it replays recorded runs (requests, batches, KV cache blocks, prefix sharing
and energy per request) with no server needed.

Forge also works behind three earlier projects of the author's: a request router (Switchyard), a security
gateway (Bulwark) and a GPU server checker (Fallwatch). The patches and a recorded full chain (client,
Bulwark, Switchyard, Forge) are in [integrations/](integrations/README.md).

## Repo map

| Folder | What is there |
|---|---|
| `core/` | C++ scheduler, KV cache manager, prefix-cache hashing, decision log, grammar glue |
| `core_py/` | nanobind bindings for the C++ core |
| `ops/` | CUDA kernels (attention, GEMM, norm, RoPE, activation, sampling) as PyTorch ops |
| `tests/cpp/` | GoogleTest suites for the C++ core, run plain, under ASan/UBSan and under TSan |
| `tests/kernels/` | kernel tests against PyTorch references, and the kernel profiler |
| `forge/` | Python: server, model, CUDA model runner, speculative decoding, metrics |
| `forge/reference/` | the Python versions of the scheduler and KV cache, used as the correctness oracle |
| `bench/` | load generator, baselines (vLLM, llama.cpp), soak test, charts |
| `checks/` | independent recomputation of the headline numbers |
| `results/` | every measured number, as JSON |
| `site/` | the replay site: scheduler view, results page, how-it-works page |
| `docs/` | the guide ([How Forge works](docs/guide/README.md)) and the benchmark method ([METHOD.md](docs/METHOD.md)) |
| `assets/` | charts, architecture diagram, replay GIF and walkthrough video |
| `config/` | models, benchmark settings, latency targets, accuracy limits, energy and price inputs |
| `docker/`, `cmake/` | the dev container and the pinned C++ dependencies |
| `integrations/` | patches for Switchyard, Bulwark and Fallwatch |
| `modal_runs/` | cloud runs (sanitizers on other GPUs, two-GPU tensor parallelism, a 14B model) |
| `launcher/` | the `forge` command for Windows |

## How it is tested

- **L1:** unit tests and GoogleTests for the C++ core, plain and under sanitizers.
- **L1D:** the C++ scheduler and KV cache replay recorded traces and must match the Python versions decision
  for decision.
- **L2:** each CUDA kernel against a PyTorch reference, with tolerances fixed in advance; compute-sanitizer
  memcheck, initcheck and racecheck (racecheck covered the main kernel suite only).
- **L3:** model outputs against `transformers` on 1,024 scored positions, with limits from `transformers`'
  own noise.
- **L4:** stress over HTTP (cancellations, long prompts, memory pressure); **L5:** a 2-hour soak.

## Things that went wrong

- **Speculative decoding first looked far slower:** p95 time to first token was about 20 s at light load,
  against 47 ms without it.
  The benchmark pinned the KV cache size, which skipped the memory reserve for the draft model; the GPU
  reached 16,251 of 16,303 MiB and the Windows driver moved GPU memory to system RAM instead of failing.
  Forge now refuses a KV cache that does not fit. Measured fairly, the gain is 6% at light load.
- **The 2-hour soak failed its memory limit:** the GPU memory grew 298 MiB against a limit of 256 MiB, all of
  it in the first hour. Latency, throughput, errors and host memory passed. The limit stays failed. A second
  soak with PyTorch's allocator gauges found live tensor memory flat at 12,619 MiB for 2 hours, while the
  allocator's pools grew 448 MiB in the first 30 minutes and then stopped: memory cached for new batch shapes,
  not a leak. That run passed every limit (+108 MiB).
- **Qwen3-0.6B in BF16 misses its accuracy limit by one position** (15 vs 14 of 1,024) since a faster RMSNorm
  kernel. All 15 are near-ties. The limit was not moved; the test is marked as an expected failure.
- **Energy per request does not add up exactly:** requests plus idle missed the measured total by 2.4% to
  4.4% (target: within 2%), because the GPU draws above idle between engine steps and that energy is not
  charged to any request.

## Limitations

- One GPU per server for the main path (tensor parallelism was tested on two L4 GPUs in the cloud), one model,
  `n=1`, no tool calls, no logprobs.
- Built and measured on one card (RTX 5080, sm_120) under Windows and WSL 2. Cloud GPUs were used only for
  sanitizers, tensor parallelism and the 14B model.
- vLLM is faster at almost every point in the suite: Forge's p95 time to first token is lower only on shared
  prefix at the two highest loads. Forge's kernels lose to cuBLAS at medium batch sizes, and its decode
  attention reaches 24% to 46% of the card's memory bandwidth.
- `temperature=0` is not bit-for-bit repeatable: a prefix-cache hit or a different batch changes the order of
  floating-point sums, and near-tied tokens can flip. Outputs stay within the measured limits.
- With speculative decoding on, only 154 KV blocks (2,464 tokens) fit on a 16 GB card.

## Cost to reproduce

The local runs need an RTX 5080 or a similar 16 GB card. At full load the GPU uses about $0.005 of
electricity per million output tokens. The cloud runs (sanitizers on an L4 and an RTX PRO 6000, tensor
parallelism on two L4s, the 14B model) cost $4.43 on Modal.

## How it was built

Planned, directed and reviewed by Charlie; code written with Claude Code (Anthropic) working from a detailed
plan, with every result reproduced by scripts in this repo. The measurement
rules were fixed before the results they govern ([docs/METHOD.md](docs/METHOD.md)), and every number in this
README is checked against the raw result files by `checks/readme_numbers.py`.

## Credits and license

Ideas and sources are credited on each guide page: PagedAttention and vLLM, Orca, Sarathi, SGLang's
RadixAttention, FlashAttention-2, speculative sampling, Megatron-LM, xgrammar, NVIDIA CUTLASS, and the Qwen3
models (Apache 2.0). Third-party code and model licenses: [THIRD_PARTY.md](THIRD_PARTY.md). Forge is MIT
licensed.
