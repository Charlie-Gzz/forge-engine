# Speculative decoding

[Guide index](README.md)

## The idea
At small batch sizes a decode step is limited by reading the weights, not by arithmetic: checking 5 tokens
costs about as much as computing 1. So a small draft model (Qwen3-0.6B) guesses the next k tokens, and the
target (Qwen3-8B) checks all of them in one step. Every guess it accepts is a token that did not need a step
of its own.

```mermaid
sequenceDiagram
  participant D as draft (0.6B)
  participant T as target (8B)
  D->>D: k - 1 one-token steps, keep q (draft probabilities) per position
  D->>T: k draft tokens
  T->>T: one step over k + 1 positions: target probabilities p
  T->>T: accept draft token i with probability min(1, p_i / q_i), left to right
  T-->>D: first rejected position: sample from max(0, p - q), normalized; all accepted: one bonus token
```

## Why the output does not change
With that acceptance rule, the emitted token at each position follows exactly the target's distribution p
(rejection sampling; Leviathan et al. 2023, Chen et al. 2023): P(emit x) = q(x) min(1, p(x)/q(x)) plus the
rejection mass times the residual, which adds up to p(x). Temperature, top-k and top-p are applied to both
models first, so the guarantee is for the filtered distribution the request asked for.

Forge tests this, not just the math: greedy requests must produce the same tokens with and without
speculation, and sampled requests are checked by frequency over many draws against the target distribution
(`tests/kernels/test_l2_speculative.py`).

## When it is on
Only on steps where every request is decoding one token and there are at most 8 of them (`max_batch`). At
larger batches the step is no longer bandwidth-bound, and checking k + 1 positions per request costs nearly
k + 1 times as much, so speculation would slow the server down. Steps with a constrained request (JSON schema)
skip it too: each draft position would need its own token mask.

The draft has its own paged KV cache with a fixed budget of 8,192 tokens; when it is full, the draft states of
requests not in the current step are dropped, least recently used first.

## Where the code is
- `forge/speculative.py`: the drafter and the verify loop around the engine.
- `ops/sampling/speculative.cu`: draft probabilities, draws and the acceptance test on the GPU.
- `forge serve --speculative --spec-k 4` turns it on.

## What it measured
![Speculative decoding by load](../../assets/charts/speculative.png)

On the chat workload, at the same KV cache size (836 blocks), median of 3 runs. Load is a multiple of C, the
chat capacity measured once on vLLM with default settings (19.2 requests per second), so 0.1x is about 1.9
requests per second:

| Load | Time per output token, without / with | p95 time to first token, without / with | Draft tokens accepted |
|---|---|---|---|
| 0.1x C | 16.8 / 15.8 ms | 47 / 69 ms | 43% |
| 0.25x C | 18.6 / 18.6 ms | 54 / 63 ms | 44% |

So speculation saves 6% per token at light load and nothing at 0.25x, where batches are usually above 8 and it
switches off. The first token comes later, because the draft model first reads the whole prompt. The gain is
small for three reasons: four steps of the 0.6B draft cost about as much as one step of the 8B target (4.2 ms
against 15.75 ms), the verify step runs without CUDA graphs (18.9 ms), and only about 43% of draft tokens are
accepted on sampled chat.

## What went wrong first
The first measurement, frozen before any result, was slower at every load: a p95 time to first token of about
20 s at 0.1x, against 47 ms without speculation. The speculative code was not the cause. The benchmark pins the
KV cache at 1,312 blocks for every engine, so their caches match. An explicit size skipped the server's memory
reserve for the draft model, and with the draft loaded the GPU memory peaked at 16,251 of 16,303 MiB. On Windows
the driver does not fail an allocation past the card's memory; it moves GPU memory to system RAM, and single
engine steps took up to 18.5 s. The per-step log showed it at once.

The fixes:
- The server now refuses a `--num-blocks` that does not fit next to its reserve, and says how many blocks fit.
- The reserves follow measurement: up to 1.41 GiB above weights and cache for the engine under load, and about
  1.5 GiB more with the draft. The defaults are now 2.0 GiB and 2.0 GiB more with `--speculative`.
- The rerun at 836 blocks (the most the first check allowed) still reached the memory ceiling at 0.5x and 0.75x
  load, so those two points are left out by a rule fixed before the rerun.

With the new reserves, 1,702 KV blocks (27,232 tokens) fit on the RTX 5080 without speculation and 154
(2,464 tokens) with it. On a 16 GB card shared with a desktop, speculation with this draft is not worth its
memory. It is off by default. Raw results: `results/runs/m10_spec/` (first run) and `results/runs/m10_spec_fit/`.
