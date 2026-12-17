# A bigger model

[Guide index](README.md)

## Why run one
Everything else in this guide runs Qwen3-8B on a 16 GB RTX 5080. A bigger model checks that nothing in the
engine quietly depends on the 8B's shapes. Qwen3-14B changes most of them:

| | Qwen3-8B | Qwen3-14B |
|---|---|---|
| Layers | 36 | 40 |
| Hidden size | 4,096 | 5,120 |
| MLP width | 12,288 | 17,408 |
| Query heads per KV head | 32 / 8 = 4 | 40 / 8 = 5 |
| FP8 weights | 8.79 GiB | 15.21 GiB |

The checkpoint is `RedHatAI/Qwen3-14B-FP8-dynamic`, the same format as the 8B (FP8 weights with one scale per
output channel, activations quantized per token at run time), so the same loader and kernels run it. A group of
5 query heads per KV head is the interesting change: the decode attention kernel stages the queries of one
group in shared memory and allows up to 8 (`ops/attention/paged_decode.cu`).

15.2 GiB of weights do not fit next to a KV cache on 16 GB, so this run uses one cloud **RTX PRO 6000**
(96 GB). It is a Blackwell card like the 5080 (`sm_120`), so it runs the same compiled kernels, CUTLASS GEMM
included. The script is `bench/big_model.py`; `modal_runs/big_model.py` builds Forge for that card and runs it.

## Correctness
The check is the same as for the 8B (see [The model](01-model.md)), on all 16 frozen prompts: a reference
built with transformers applies the checkpoint's FP8 scheme in fp32, and Forge's full engine path (C++ KV
cache and scheduler, Forge kernels, CUDA graphs) is compared with it on the 1,024 positions that predict the
reference's greedy continuation. The limits are the 8B's FP8 limits, fixed before this run; the 14B's own
noise floor was not measured.

| Qwen3-14B, full engine path | Top-1 disagreement | Mean KL (nats) | Limit |
|---|---|---|---|
| Each prompt alone vs the reference | 2.34% | 0.0076 | 4.10%, 0.0209 |
| Busy batch vs alone | 2.34% | 0.0075 | 4.10%, 0.0209 |

Both pass. For comparison, the 8B on the RTX 5080 gives 2.83% and 0.0094 on the same check. Free-running
greedy output matches the reference for 64 tokens on 4 of 16 prompts (the 8B: 5 of 16): with FP8 weights, two
nearly tied tokens can swap, and the texts then go different ways.

## Speed on the same card
One timing point, the 14B and the 8B on the same RTX PRO 6000 (CUDA events, median of 32 steps after 4
warm-up steps; decode with 1,024 tokens already cached; CUDA graphs on):

| | Qwen3-8B | Qwen3-14B | 14B time / 8B time |
|---|---|---|---|
| Prefill, 2,048 tokens | 61.5 ms (33,283 tok/s) | 107.4 ms (19,069 tok/s) | 1.75x |
| Decode step, batch 1 | 10.9 ms (92 tok/s) | 18.0 ms (55 tok/s) | 1.66x |
| Decode step, batch 32 | 15.9 ms (2,007 tok/s) | 25.9 ms (1,237 tok/s) | 1.62x |

The ratios follow what limits each step. Decode reads every weight once per step (see
[CUDA graphs and FP8](06-cuda-graphs-and-fp8.md)), and the 14B's weights are 1.73x larger: both models read
about 0.9 TB/s of weights per step on this card, so the decode time grows with the bytes (1.62x to 1.66x).
Prefill of 2,048 tokens is limited by arithmetic instead: the 14B's weight matrices need 1.9x the
multiply-adds per token, and larger matrices keep the tensor cores a little busier, so the time grows 1.75x.
This is not a serving benchmark: no load generator, one point, one run.

## Memory checks on sm_120
compute-sanitizer cannot attach on the development PC (WSL 2), so the kernel suites ran under it on a cloud L4
(sm_89) earlier. That build leaves out the CUTLASS GEMM, which only compiles for sm_120. On the RTX PRO 6000,
`modal_runs/sanitizer.py` with `FORGE_SAN_GPU=RTX-PRO-6000` builds the kernels exactly as the 5080 runs them and
runs all three kernel suites (141 tests):

| Tool | Result |
|---|---|
| memcheck (out-of-bounds and misaligned accesses) | 141 passed, 0 errors |
| initcheck (reads of memory never written) | 141 passed, 0 errors |
| racecheck (shared-memory races, Forge kernels only) | 136 of 141 finished, no hazard; 5 slow statistical tests hit the time limit |

racecheck is slow: it watches every shared-memory access. Two runs of 25 minutes each stopped inside tests that
launch the sampler thousands of times to check a distribution. Those 5 tests have no racecheck result on this
card; the kernels they call finished racecheck in other tests.

## Limits of this run
- One model, one card, one run. The accuracy limits come from the 8B's noise floor.
- The timing is single steps, not requests under load; the serving results in this repo are all on the 5080.
