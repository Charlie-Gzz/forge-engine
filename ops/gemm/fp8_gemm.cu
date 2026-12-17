// FP8 linear layers for decode-shaped inputs (few tokens): per-token activation quantization and an FP8
// tensor-core GEMM with per-token x per-channel scales.
//
// Reference (forge/model/layers.py, FP8Linear): x_q, s_x = quantize_per_token(x) (scale = amax / 448,
// round to nearest, saturate), y = (x_q @ W_q^T) * s_x * s_w, rounded once to BF16. W_q is the
// checkpoint's (out, in) e4m3 weight with one fp32 scale per output channel.
//
// GEMM: y (M x N) = A (M x K, e4m3, row-major) * W^T, with W (N x K, e4m3, row-major), which is exactly
// the "column-major B" operand of mma.sync.m16n8k32.row.col.f32.e4m3.e4m3.f32. Decode is memory-bound on
// W, so each byte of W is read once: a warp owns 16 output columns and streams their rows straight from
// global memory in 16-byte vectors (four lanes read 64 contiguous bytes of a row), while A (a few tokens) is
// re-read from L1/L2. M is covered by up to four m16 tiles (64 tokens); larger M goes to the prefill path.
// Split-K gives enough CTAs for small N; partial sums are reduced in a fixed order by a second kernel,
// and the split count depends only on (N, K), so a token's result does not depend on the batch size.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp8.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdint>

#include "../common.cuh"

namespace forge::ops {
namespace {

constexpr float kFp8Max = 448.0f;
constexpr int kQuantThreads = 256;

// ---- per-token quantization ------------------------------------------------------------------------------
template <typename T>
__global__ void __launch_bounds__(kQuantThreads)
    quantize_kernel(const T* __restrict__ x, __nv_fp8_e4m3* __restrict__ q, float* __restrict__ scales, int k) {
  __shared__ float scratch[32];
  const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * k;
  float amax = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < k; i += kQuantThreads)
    amax = fmaxf(amax, fabsf(to_float(x[base + i])));
  amax = block_max(amax, scratch);
  // PyTorch turns "tensor / python scalar" into a multiply by the fp32 reciprocal; do the same, bit for bit
  const float scale = fmaxf(amax, 1e-12f) * (1.0f / kFp8Max);
  for (int i = static_cast<int>(threadIdx.x); i < k; i += kQuantThreads) {
    const float v = fminf(fmaxf(to_float(x[base + i]) / scale, -kFp8Max), kFp8Max);
    q[base + i] = __nv_fp8_e4m3(v);  // round to nearest even, like PyTorch's .to(float8_e4m3fn)
  }
  if (threadIdx.x == 0) scales[blockIdx.x] = scale;
}

std::tuple<at::Tensor, at::Tensor> quantize_fp8_per_token(const at::Tensor& x) {
  FORGE_CHECK_INPUT(x);
  TORCH_CHECK(x.dim() == 2, "quantize_fp8_per_token: x must be (tokens, k)");
  const auto rows = x.size(0);
  const int k = static_cast<int>(x.size(1));
  at::Tensor q = at::empty({rows, k}, x.options().dtype(at::kFloat8_e4m3fn));
  at::Tensor s = at::empty({rows, 1}, x.options().dtype(at::kFloat));
  if (rows == 0) return {q, s};
  FORGE_DISPATCH_FLOAT_BF16(x.scalar_type(), "quantize_fp8_per_token", [&] {
    quantize_kernel<scalar_t><<<static_cast<unsigned>(rows), kQuantThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ptr<scalar_t>(x), ptr<__nv_fp8_e4m3>(q), s.data_ptr<float>(), k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return {q, s};
}

// ---- GEMM ----------------------------------------------------------------------------------------------
constexpr int kWarps = 4;
constexpr int kColsPerWarp = 16;  // two n8 tiles
constexpr int kColsPerCta = kWarps * kColsPerWarp;
constexpr int kMaxM = 64;  // four m16 tiles

__device__ __forceinline__ uint4 load16(const std::uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }

__device__ __forceinline__ void mma_e4m3(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                         std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One CTA: kColsPerCta output columns x all M rows x one K split. kMTiles = ceil(M / 16).
template <int kMTiles>
__global__ void __launch_bounds__(kWarps * 32)
    fp8_gemm_kernel(const std::uint8_t* __restrict__ a, const float* __restrict__ sa,
                    const std::uint8_t* __restrict__ w, const float* __restrict__ sw, __nv_bfloat16* __restrict__ out,
                    float* __restrict__ partial, int m, int n, int k, int k_split) {
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  const int g = lane >> 2;  // row of A / column of B within a tile
  const int t = lane & 3;
  const int col0 = static_cast<int>(blockIdx.x) * kColsPerCta + warp * kColsPerWarp;
  const int k_begin = static_cast<int>(blockIdx.y) * k_split;
  const int k_end = min(k_begin + k_split, k);

  float acc[kMTiles][2][4] = {};
  const std::uint8_t* wrow[2];
  bool wvalid[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int col = col0 + j * 8 + g;
    wvalid[j] = col < n;
    wrow[j] = w + static_cast<std::int64_t>(wvalid[j] ? col : 0) * k;
  }
  // K is walked in chunks of 64. Lane (g, t) loads 16 contiguous bytes, k0 + 16t .. k0 + 16t + 15, of its
  // A and W rows, and feeds them to two k32 MMAs. That permutes K inside the chunk (MMA position 4t + i
  // takes byte 16t + i, position 16 + 4t + i takes byte 16t + 4 + i, and so on); A and W use the same
  // permutation, so the dot products are unchanged, and every load is one 16-byte vector.
  const uint4 zero = make_uint4(0, 0, 0, 0);
#pragma unroll 4
  for (int k0 = k_begin; k0 < k_end; k0 += 64) {
    uint4 b[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) b[j] = wvalid[j] ? load16(wrow[j] + k0 + t * 16) : zero;
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const int r0 = mt * 16 + g;
      const int r1 = r0 + 8;
      const uint4 a0 = r0 < m ? load16(a + static_cast<std::int64_t>(r0) * k + k0 + t * 16) : zero;
      const uint4 a1 = r1 < m ? load16(a + static_cast<std::int64_t>(r1) * k + k0 + t * 16) : zero;
      const std::uint32_t lo[4] = {a0.x, a1.x, a0.y, a1.y};
      const std::uint32_t hi[4] = {a0.z, a1.z, a0.w, a1.w};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        mma_e4m3(acc[mt][j], lo, b[j].x, b[j].y);
        mma_e4m3(acc[mt][j], hi, b[j].z, b[j].w);
      }
    }
  }
  // C fragment: c0, c1 -> (row g, cols 2t, 2t+1); c2, c3 -> (row g + 8, same cols)
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int row = mt * 16 + g + (e >= 2 ? 8 : 0);
        const int col = col0 + j * 8 + t * 2 + (e & 1);
        if (row >= m || col >= n) continue;
        const std::int64_t idx = static_cast<std::int64_t>(row) * n + col;
        if (partial != nullptr) {
          partial[static_cast<std::int64_t>(blockIdx.y) * m * n + idx] = acc[mt][j][e];
        } else {
          out[idx] = __float2bfloat16_rn(acc[mt][j][e] * sa[row] * sw[col]);
        }
      }
    }
  }
}

__global__ void reduce_splits_kernel(const float* __restrict__ partial, const float* __restrict__ sa,
                                     const float* __restrict__ sw, __nv_bfloat16* __restrict__ out, int m, int n,
                                     int splits) {
  const std::int64_t total = static_cast<std::int64_t>(m) * n;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) acc += partial[s * total + i];  // fixed order: deterministic
    out[i] = __float2bfloat16_rn(acc * sa[i / n] * sw[i % n]);
  }
}

// Splits so that the grid has at least eight CTAs per SM (decode is bound by memory latency: more
// independent loads in flight), each split a multiple of 64 and at least 256 deep. Depends only on
// (n, k) and the GPU, never on m, so a token's result does not depend on the batch size.
int choose_splits(int n, int k) {
  static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int ctas = (n + kColsPerCta - 1) / kColsPerCta;
  int splits = std::max(1, (8 * sms + ctas - 1) / ctas);
  splits = std::min(splits, std::max(1, k / 256));
  return splits;
}

at::Tensor fp8_gemm(const at::Tensor& a, const at::Tensor& sa, const at::Tensor& w, const at::Tensor& sw) {
  FORGE_CHECK_INPUT(a);
  FORGE_CHECK_INPUT(sa);
  FORGE_CHECK_INPUT(w);
  FORGE_CHECK_INPUT(sw);
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && w.scalar_type() == at::kFloat8_e4m3fn,
              "fp8_gemm: a and w must be float8_e4m3fn");
  TORCH_CHECK(sa.scalar_type() == at::kFloat && sw.scalar_type() == at::kFloat, "fp8_gemm: scales must be float32");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && a.size(1) == w.size(1), "fp8_gemm: a (m, k) and w (n, k)");
  const int m = static_cast<int>(a.size(0));
  const int n = static_cast<int>(w.size(0));
  const int k = static_cast<int>(a.size(1));
  TORCH_CHECK(m <= kMaxM, "fp8_gemm: at most ", kMaxM, " rows (use the prefill GEMM for more)");
  TORCH_CHECK(k % 64 == 0, "fp8_gemm: k must be a multiple of 64");
  TORCH_CHECK(reinterpret_cast<std::uintptr_t>(a.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<std::uintptr_t>(w.data_ptr()) % 16 == 0,
              "fp8_gemm: a and w must be 16-byte aligned");
  TORCH_CHECK(sa.numel() == m && sw.numel() == n, "fp8_gemm: sa (m,) and sw (n,)");
  at::Tensor out = at::empty({m, n}, a.options().dtype(at::kBFloat16));
  if (m == 0 || n == 0) return out;
  const int splits = choose_splits(n, k);
  const int k_split = ((k / splits + 63) / 64) * 64;
  const int used_splits = (k + k_split - 1) / k_split;
  at::Tensor partial;
  if (used_splits > 1) partial = at::empty({used_splits, m, n}, a.options().dtype(at::kFloat));
  const dim3 grid(static_cast<unsigned>((n + kColsPerCta - 1) / kColsPerCta), static_cast<unsigned>(used_splits));
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto* ap = ptr<std::uint8_t>(a);
  const auto* wp = ptr<std::uint8_t>(w);
  auto* op = ptr<__nv_bfloat16>(out);
  float* pp = partial.defined() ? partial.data_ptr<float>() : nullptr;
  const int tiles = (m + 15) / 16;
  auto launch = [&](auto kernel) {
    kernel<<<grid, kWarps * 32, 0, stream>>>(ap, sa.data_ptr<float>(), wp, sw.data_ptr<float>(), op, pp, m, n, k,
                                             k_split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  };
  switch (tiles) {
    case 1:
      launch(fp8_gemm_kernel<1>);
      break;
    case 2:
      launch(fp8_gemm_kernel<2>);
      break;
    case 3:
      launch(fp8_gemm_kernel<3>);
      break;
    default:
      launch(fp8_gemm_kernel<4>);
  }
  if (used_splits > 1) {
    const std::int64_t total = static_cast<std::int64_t>(m) * n;
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>((total + 255) / 256, 4096));
    reduce_splits_kernel<<<blocks, 256, 0, stream>>>(pp, sa.data_ptr<float>(), sw.data_ptr<float>(), op, m, n,
                                                     used_splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) {
  m.impl("quantize_fp8_per_token", &forge::ops::quantize_fp8_per_token);
  m.impl("fp8_gemm", &forge::ops::fp8_gemm);
}
