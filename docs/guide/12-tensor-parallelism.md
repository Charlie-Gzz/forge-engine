# Tensor parallelism

[Guide index](README.md)

## The idea
A model that does not fit one GPU, or that should answer faster, can be split across several. Tensor
parallelism splits every layer: each GPU holds a slice of every weight matrix, computes its share of each
layer, and the GPUs exchange partial results twice per layer. Forge implements the common split (the one from
the Megatron-LM paper) for Qwen3 and checks it on two GPUs.

## The split
```mermaid
flowchart LR
  X["hidden state (full, on every GPU)"] --> QKV["q, k, v: split by output rows<br/>each GPU computes its own attention heads"]
  QKV --> O["o: split by input columns<br/>each GPU computes a partial sum"]
  O --> AR1(["all-reduce: add the partial sums"])
  AR1 --> GU["gate, up: split by output rows<br/>each GPU computes its slice of the MLP"]
  GU --> D["down: split by input columns<br/>partial sums"]
  D --> AR2(["all-reduce"])
  AR2 --> Y["hidden state (full, on every GPU)"]
```
- **Column-parallel** (q, k, v, gate, up): each GPU keeps a block of output rows, so it computes some of the
  attention heads and some of the MLP's intermediate features, with no communication.
- **Row-parallel** (o, down): each GPU keeps the matching block of input columns and produces a partial sum
  of the full output. One all-reduce adds the partial sums.
- That is **two all-reduces per layer** and nothing else. Embeddings, norms and the output head are copied to
  every GPU.
- **Memory:** each GPU stores half of every projection and half of the KV heads, so its share of both the
  weights and the KV cache halves. Qwen3-8B has 32 query heads, 8 KV heads and an MLP width of 12,288, which
  all split evenly over 2 GPUs (`forge/model/tp.py` refuses an uneven split).

## FP8 detail
FP8 weights carry one scale per output row. Column-parallel layers take the scales of their rows;
row-parallel layers keep the whole scale vector. One small numerical difference from a single GPU: each GPU
quantizes its slice of the activations with its own per-token scale, where one GPU uses one scale for the
whole row. vLLM does the same. The check below therefore compares FP8 results with the same limits used for
FP8 everywhere else in Forge, not with exact equality.

## How it is checked
- **On the CPU** (`tests/model/test_tp.py`, run by the normal test suite): two processes talk over gloo.
  The shards rebuild the full weights exactly; in fp32, logits from two processes match one process within
  1e-4 and the greedy tokens are identical; with FP8 weights the difference stays within Forge's FP8
  accuracy limits.
- **On two GPUs** (`bench/tp_bench.py`, launched by `modal_runs/tp.py` on a cloud machine with two L4
  cards): the same job first runs Qwen3-8B FP8 on one GPU (greedy answers to the 16 accuracy prompts, their
  logits, and timings), then on both GPUs over NCCL, and compares: top-1 agreement and KL divergence over
  every position, plus prefill time for 2,048 tokens and decode step time at batch 1, 8 and 32.

## Results
Two NVIDIA L4 cards on Modal (`results/tp_L4x2.json`, 2026-12-12), Qwen3-8B FP8, no CUDA graphs:

| | 1 GPU (ms) | 2 GPUs (ms) | Speedup |
|---|---|---|---|
| Prefill, 2,048 tokens | 1,281.0 | 839.1 | 1.53x |
| Decode step, batch 1 | 49.3 | 30.4 | 1.62x |
| Decode step, batch 8 | 55.7 | 33.1 | 1.68x |
| Decode step, batch 32 | 81.3 | 50.2 | 1.62x |

Two GPUs give 1.5x to 1.7x, not 2x: each GPU reads half the weights, but every layer adds two
all-reduces over PCIe, and the replicated parts (embeddings, norms, the output head) do not shrink.

Agreement with one GPU over 1,024 positions: top-1 disagreement 2.93% (limit 4.10%),
mean KL 0.0111 (limit 0.0209). Both within Forge's FP8 limits; the differences come from the
per-GPU activation scales described above and the changed order of the final additions.

## Limits
- The server does not use tensor parallelism: it runs in the benchmark job only. Wiring it into
  `forge serve` needs one engine process per GPU and the scheduler's plan sent to all of them.
- No CUDA graphs and no custom all-reduce kernel in the TP runs (NCCL's all-reduce, PyTorch's launch path).
- Two GPUs only were tested.
