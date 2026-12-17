# How Forge works

Forge is an LLM inference server with a C++ and CUDA core. It serves Qwen3 models through the OpenAI chat
API on one consumer GPU. This guide explains each part for someone who knows what a transformer is but has
not built a serving engine. Every page says where the code is.

```mermaid
flowchart LR
  C["client<br/>(OpenAI API)"] --> API["HTTP server<br/>(Python)"]
  API --> Q["scheduler + KV cache manager<br/>(C++)"]
  Q -- "step plan" --> R["model runner<br/>(CUDA kernels)"]
  R -- "logits" --> S["sampler, grammar mask,<br/>speculative verify (CUDA)"]
  S -- "tokens" --> Q
  Q -. "events" .-> G["glass box + energy meter"]
  S --> API
```

One step: the scheduler picks which requests run and how many tokens each computes, the KV cache manager
finds them memory, the model runner computes one forward pass for all of them, the sampler picks the next
tokens, and the scheduler updates its state. Then again, as long as there is work.

## Pages
1. [The model](01-model.md): Qwen3, FP8 weights, and how "correct" is measured.
2. [The KV cache manager](02-kv-cache.md): paged memory in blocks of 16 tokens.
3. [The scheduler and priority lanes](03-scheduler-and-lanes.md): continuous batching, chunked prefill, pausing.
4. [The prefix cache](04-prefix-cache.md): sharing the KV of common prompt starts.
5. [The CUDA kernels](05-kernels.md): what each one fuses and how they are checked.
6. [CUDA graphs and FP8](06-cuda-graphs-and-fp8.md): fewer launches, fewer bytes.
7. [Speculative decoding](07-speculative-decoding.md): a small model guesses, the big one checks.
8. [The glass box](08-glass-box.md): why a request was slow, in two sentences.
9. [The energy meter](09-energy-meter.md): joules per request from one power sensor.
10. [Structured output](10-structured-output.md): JSON that always parses.
11. [The C++/Python split and the build](11-cpp-python-split-and-build.md).
12. [Tensor parallelism](12-tensor-parallelism.md): one model split across two GPUs.
13. [A bigger model](13-bigger-model.md): Qwen3-14B on a 96 GB card, same kernels, same checks.

## Ideas Forge builds on
Forge is written from scratch, and many of its ideas come from published work. Each page credits its sources;
together: PagedAttention and vLLM (Kwon et al., 2023), Orca's continuous batching (Yu et al., 2022), Sarathi's
chunked prefill (Agrawal et al., 2023), SGLang's RadixAttention (Zheng et al., 2024), FlashAttention-2
(Dao, 2023), speculative sampling (Leviathan et al., 2023; Chen et al., 2023), Megatron-LM's tensor parallelism (Shoeybi et al., 2019), xgrammar for grammar matching,
NVIDIA CUTLASS for the large FP8 GEMM, and the Qwen3 model family.
