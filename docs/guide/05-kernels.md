# The CUDA kernels

[Guide index](README.md)

## Why write kernels at all
PyTorch runs each operation as its own kernel: RMSNorm reads the hidden state, writes it, the next op reads
it again. During decode every one of those trips goes to GPU memory, and memory bandwidth, not arithmetic, is
the limit. Forge's kernels fuse neighbouring steps, read the paged KV cache directly instead of gathering it
first, and use FP8 tensor cores for the projections.

```mermaid
flowchart LR
  subgraph "one layer, CUDA path"
    R["fused residual add + RMSNorm"] --> P["q, k, v projections<br/>(FP8 GEMM)"] --> QK["q/k RMSNorm + RoPE<br/>(one kernel, in place)"]
    QK --> W["write k, v into the paged cache"] --> AT["attention<br/>decode: paged decode kernel<br/>prefill: paged prefill kernel"]
    AT --> O["o_proj (FP8 GEMM)"] --> R2["fused residual add + RMSNorm"] --> GU["gate, up (FP8 GEMM)"] --> S["SiLU x up"] --> D["down (FP8 GEMM)"]
  end
```

## The kernels
Every kernel lives in one `.cu` file under `ops/`, is registered with PyTorch (`TORCH_LIBRARY`, called as
`torch.ops.forge.*`), and has an fp32 build so it can be compared with the reference model exactly.

| Kernel | File | What it does |
|---|---|---|
| RMSNorm, fused add + RMSNorm | `ops/norm/rms_norm.cu` | the residual add and the next norm in one pass |
| q/k norm + RoPE | `ops/rope/qk_norm_rope.cu` | Qwen3's per-head norm and the rotary embedding, in place |
| SwiGLU | `ops/act/silu_mul.cu` | `silu(gate) * up` in one pass |
| Paged decode attention | `ops/attention/paged_decode.cu` | one query token per sequence, keys read through the block table; long contexts split across thread blocks (split-K) and merged |
| Paged prefill attention | `ops/attention/prefill.cu` | a chunk of prompt tokens per sequence, FlashAttention-2 style: 128 query rows per thread block, K and V tiles double-buffered with `cp.async`, `ldmatrix` loads for the tensor-core MMA |
| FP8 GEMM (decode) | `ops/gemm/fp8_gemm.cu` | per-token quantization plus an FP8 tensor-core GEMM for steps of up to 64 tokens, 16-byte loads, the K dimension split across thread blocks to fill the GPU |
| FP8 GEMM (prefill) | `ops/gemm/fp8_gemm_cutlass.cu` | CUTLASS sm_120 collectives (TMA, warp-specialized) for steps above 64 tokens |
| Sampler | `ops/sampling/sampler.cu`, `filter.cuh` | greedy, temperature, top-k and top-p on the GPU, one thread block per request |
| Speculative verify | `ops/sampling/speculative.cu` | see [speculative decoding](07-speculative-decoding.md) |
| Token bitmask | `ops/sampling/bitmask.cu` | see [structured output](10-structured-output.md) |

## Top-k and top-p without sorting
Sorting 151,936 logits per request per step is expensive. The sampler instead binary-searches the cutoff
value: it maps each float to an unsigned integer with the same order, then asks "how many tokens are above
key K" (top-k) or "how much probability is above K" (top-p), halving the key range each pass. Each question is
one parallel sum over the row. Tokens at or above the cutoff stay.

## How fast they are
![Percent of the limiting peak per kernel](../../assets/charts/kernels.png)

Measured with Nsight Compute on the RTX 5080 at Qwen3-8B shapes, caches flushed before each kernel, against
NVIDIA's published peaks (960 GB/s; 225.1 FP8 and 112.6 BF16 dense tensor TFLOPS at 2,617 MHz) scaled to the
clock the GPU actually ran (`results/ncu_kernels.json`, `config/gpu_peaks.yaml`):
- Decode-sized work is limited by memory. The FP8 GEMM for one token reads its weights at 62% to 64% of peak
  bandwidth; decode attention reaches 24% (one long sequence) to 46% (64 sequences).
- Large GEMMs are limited by compute: the CUTLASS path reaches 78% to 91% of the FP8 peak at 2,048 tokens, close to
  cuBLAS (84% to 93%), which runs a CUTLASS kernel of the same family.
- Prefill attention reaches 57% to 65% of the BF16 tensor peak.
- Where Forge loses: at 64 tokens, cuBLAS's FP8 GEMM alone is 1.3x to 2.0x faster than Forge's path (quantize,
  GEMM, split-K reduce). The small elementwise kernels (norms, RoPE, SwiGLU) use under 40% of bandwidth at 64
  tokens because they are too short to fill the GPU; the sampler uses 7%, because its binary search reads each row
once per step.

Against the PyTorch code they replace (CUDA events, `results/kernels.json`), most kernels are faster: decode
attention 1.1x to 14x, the sampler 16x to 30x at 64 rows, the CUTLASS GEMM path 1.2x to 2.1x at 512 and 2,048
tokens. Slower than PyTorch: SwiGLU at 64 tokens (0.74x), the sampler for a single row (0.48x to 0.89x), the FP8
GEMM at 64 tokens with a 4096x12288 weight (0.91x) and the CUTLASS path at 128 tokens with the same weight (0.85x).

## How they are checked
- **Against the reference**: every kernel has tests in `tests/kernels/` that compare it with the PyTorch
  reference on many shapes, including odd sizes and block-table edge cases.
- **compute-sanitizer**: memcheck (out-of-bounds and misaligned accesses), initcheck (reads of memory nobody
  wrote) and racecheck (shared-memory races) over the kernel tests. They run on cloud GPUs, because the tool
  cannot attach to a GPU under WSL 2 on the development machine: an L4 (sm_89; memcheck and initcheck over every
  kernel test, racecheck over the main kernel suite: 0 errors, 0 hazards) and an RTX PRO 6000 (sm_120, the RTX 5080's target, CUTLASS included; memcheck and initcheck 0 errors
  on 141 tests; racecheck finished 136 of them with no hazard before its time limit, the other 5 are long
  statistical tests).
- **Nsight Compute**: memory bandwidth and compute use per kernel, as a share of the card's peak.
- **End to end**: the model on the CUDA path is held to the same correctness limits as the reference
  ([the model](01-model.md)).

## Credit
The prefill kernel follows the algorithm of FlashAttention-2 (Dao, 2023). Split-K decode attention follows the
"flash decoding" idea. The large FP8 GEMM is built from NVIDIA CUTLASS (BSD-3-Clause) collectives. The code is
Forge's own.
