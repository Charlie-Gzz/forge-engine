# CUDA graphs and FP8

[Guide index](README.md)

## CUDA graphs: one launch instead of hundreds
A decode step of Qwen3-8B launches several hundred small kernels (36 layers, more than ten kernels each). Each
launch costs the CPU a few microseconds, and at small batch sizes the GPU finishes a kernel faster than the
CPU can launch the next one: the GPU waits on Python.

A CUDA graph records a sequence of launches once and replays it with one call. Forge captures one graph per
batch-size bucket (1, 2, 4, 8, 16, 24, ... 64 sequences) when the server starts. A step where every request
decodes one token picks the smallest bucket that holds it and replays that graph.

```mermaid
flowchart LR
  S["decode step, 11 requests"] --> B["bucket 16"]
  B --> IN["copy token ids, positions, block tables<br/>into the graph's fixed input buffers"]
  IN --> R["replay the captured graph"]
  R --> OUT["logits for rows 0..10<br/>(rows 11..15 are padding)"]
```

Two details make one graph per bucket enough:
- A graph reads its inputs from fixed buffers, so each step copies its token ids, positions and block tables
  into them. The padding rows point at a scratch KV block that no request owns, so their writes are harmless.
- The decode attention kernel is captured for the longest context the server allows. Parts of the context
  past a sequence's real length exit at once, so the same graph serves every length.

Steps with prefill chunks run without a graph: their shapes vary too much to capture.

## FP8: half the bytes
Decode reads every weight once per step, so the weight format sets the speed limit. FP8 (`e4m3`) stores each
weight in one byte instead of two (BF16): half the memory and half the bytes read per step. Forge uses
per-output-channel weight scales and per-token activation scales, computed on the fly (see
[the model](01-model.md)).

Two GEMM paths, chosen per step by the number of tokens:
- **Up to 64 tokens** (decode and small mixed steps): Forge's own kernel, built for skinny matrices where
  one dimension is tiny. It splits the long dimension across thread blocks so the whole GPU is busy.
- **More than 64 tokens** (prefill): a CUTLASS-based kernel using the sm_120 tensor-core pipeline.

Where neither applies, the server falls back to PyTorch's `torch._scaled_mm` (cuBLASLt), which is also the
baseline both are measured against. Each path can be switched off (`--no-fp8-gemm`, `--no-cutlass-gemm`) for
the ablation measurements.

## Not done: FP8 KV cache
Storing the KV cache in FP8 would double the tokens that fit. It is not built; see the README's Limitations.

## Where the code is
- `forge/runner_cuda.py`: graph capture and replay, and the GEMM choice per step.
- `ops/gemm/fp8_gemm.cu`, `ops/gemm/fp8_gemm_cutlass.cu`: the two GEMMs.
