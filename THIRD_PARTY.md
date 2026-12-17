# Third-party models, data and code

Forge's own code is MIT (see `LICENSE`). Nothing below is copied into Forge's source; models and data
are downloaded at run time into a Docker volume and never committed. Licenses were checked on the
date shown, from each project's own page or API.

## Models (checked 2026-12-10)

| Use | Model | Revision | License | Size | URL |
|---|---|---|---|---|---|
| Headline results (FP8 per-channel weights, per-token dynamic activations) | RedHatAI/Qwen3-8B-FP8-dynamic | `890802947aff79ff55e36f966e60a332a61e52cb` | Apache-2.0 | 8.81 GiB | https://huggingface.co/RedHatAI/Qwen3-8B-FP8-dynamic |
| Correctness reference (BF16) | Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` | Apache-2.0 | 15.27 GiB | https://huggingface.co/Qwen/Qwen3-8B |
| Fast development | Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache-2.0 | 3.80 GiB | https://huggingface.co/Qwen/Qwen3-1.7B |
| Speculative decoding draft, fp32 golden tests | Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | Apache-2.0 | 1.41 GiB | https://huggingface.co/Qwen/Qwen3-0.6B |
| llama.cpp baseline (Q8_0, a different format) | Qwen/Qwen3-8B-GGUF | `7c41481f57cb95916b40956ab2f0b139b296d974` | Apache-2.0 | 8.11 GiB | https://huggingface.co/Qwen/Qwen3-8B-GGUF |
| Bigger-model run on one Modal RTX PRO 6000 (checked 2026-12-12) | RedHatAI/Qwen3-14B-FP8-dynamic | `7bd515207da87f8cd7708fa8dfa6c741e2cb2f07` | Apache-2.0 | 15.22 GiB | https://huggingface.co/RedHatAI/Qwen3-14B-FP8-dynamic |

## Data (checked 2026-12-10)

| Use | Dataset | Revision | License | URL |
|---|---|---|---|---|
| Chat prompts | OpenAssistant/oasst1 | `fdf72ae0827c1cda404aff25b6603abec9e3399b` | Apache-2.0 | https://huggingface.co/datasets/OpenAssistant/oasst1 |
| Arrival times | BurstGPT `BurstGPT_without_fails_1.csv` | release v2.0, sha256 `a4d068a7113ec0290e74063a1b3447dc6001a30e4298eb313581b71006dda1f4` | CC BY 4.0 (attribution: Wang et al., "BurstGPT: A Real-world Workload Dataset to Optimize LLM Serving Systems") | https://github.com/HPMLL/BurstGPT |
| Long prompts (excerpts) | Project Gutenberg eBooks 84, 98, 1342, 1661, 2600, 2701 (Frankenstein, A Tale of Two Cities, Pride and Prejudice, The Adventures of Sherlock Holmes, War and Peace, Moby Dick) | sha256 per file in `bench/workloads/sources.json` | Public domain in the USA; files under the Project Gutenberg License | https://www.gutenberg.org |
| Quality spot-check | openai/gsm8k | `740312add88f781978c0658806c59bc2815b9866` | MIT | https://huggingface.co/datasets/openai/gsm8k |

## C++ and CUDA dependencies (pinned by tag and commit)

| Library | Version | Commit | License | Use |
|---|---|---|---|---|
| CUTLASS | v4.8.1 | `2c85f497547eb441f0fe80bfb0fb2e6f9add1719` | BSD-3-Clause | large prefill FP8 GEMMs, baseline |
| GoogleTest | v1.18.0 | `063de7e9578f82b369302001269680b4b1553359` | BSD-3-Clause | C++ tests |
| xgrammar | v0.2.9 | `8f9a1279fdbed47739bd75b4099d1d059a1ce3e0` | Apache-2.0 | grammar compiling and token masks |
| nanobind | 3.1.0 (PyPI) | | BSD-3-Clause | Python bindings for the host core |
| CUDA Toolkit | 13.0.3 (container base image) | | NVIDIA EULA | compiler and runtime |

## Python dependencies

Pinned in `docker/requirements-dev.txt`. Main ones: PyTorch 2.14.1+cu130 (BSD-3-Clause), transformers 5.27.0
(Apache-2.0, reference model only), tokenizers 0.23.3 (Apache-2.0), safetensors 0.8.0 (Apache-2.0),
FastAPI 0.167.0 (MIT), Triton 3.8.0 (MIT, fallback only).

## Baseline engines (run as shipped, in their own containers)

| Engine | Image | License |
|---|---|---|
| vLLM | `vllm/vllm-openai:v0.34.0` | Apache-2.0 |
| llama.cpp | `ghcr.io/ggml-org/llama.cpp:server-cuda13-b13151@sha256:a244c8039485013a25560c6d66805920538dd127586ad1d373653ac7f4266505` | MIT |

## Chart fonts and tools (checked 2026-12-11; not shipped in the package)

| Item | Version | License | Use |
|---|---|---|---|
| Inter | 4.1 | SIL Open Font License 1.1 | chart text |
| JetBrains Mono | 2.304 | SIL Open Font License 1.1 | chart numbers |
| Node.js image | `node:22-alpine@sha256:2dcba0c1231f6aeb65339ab6c76a46f4c1e5f697de5a48243abdcbf50edbc498` | MIT (Node.js) | checks the chart palette for color-vision contrast |
