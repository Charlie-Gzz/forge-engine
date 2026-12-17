// RMSNorm, and RMSNorm fused with the residual add that precedes it in every Qwen3 layer.
//
// Reference (forge/model/layers.py): y = w * cast(x * rsqrt(mean(x^2) + eps)), the mean in fp32 and the
// normalized value cast to the model dtype before the weight multiply. The fused version first does
// h = residual + x (rounded to the dtype, like PyTorch's add), writes h back into `residual` in place,
// and returns rms_norm(h): one read of x and residual, one write of each output, instead of three
// separate passes over memory.
//
// One block per row. Rows whose size fits (hidden % (16 B / sizeof(T)) == 0, at most kMaxIter vectors per
// thread, 16-byte aligned) take the vector kernel: every load is issued before any math, so a row costs
// one memory round trip instead of a chain of dependent 2-byte loads (ncu: 13 us flat for 1 to 64 rows).
// Other rows take the scalar kernel, which stages the row in shared memory as fp32.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include "../common.cuh"

namespace forge::ops {
namespace {

constexpr int kThreads = 256;

template <typename T, bool kAddResidual>
__global__ void rms_norm_kernel(const T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ w,
                                T* __restrict__ y, int hidden, float eps) {
  extern __shared__ float row[];
  __shared__ float scratch[32];
  const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * hidden;
  float sq = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    float v = to_float(x[base + i]);
    if constexpr (kAddResidual) {
      v = round_to<T>(v + to_float(residual[base + i]));
      residual[base + i] = from_float<T>(v);
    }
    row[i] = v;
    sq += v * v;
  }
  const float r = rsqrtf(block_sum(sq, scratch) / static_cast<float>(hidden) + eps);
  for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
    y[base + i] = from_float<T>(to_float(w[i]) * round_to<T>(row[i] * r));
  }
}

constexpr int kMaxIter = 4;  // vectors per thread: hidden up to 8,192 (bf16) or 4,096 (fp32)

template <typename T, bool kAddResidual>
__global__ void rms_norm_vec_kernel(const T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ w,
                                    T* __restrict__ y, int hidden, float eps) {
  constexpr int kVec = 16 / sizeof(T);
  __shared__ float scratch[32];
  const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * hidden;
  const int nvec = hidden / kVec;
  const uint4* xv = reinterpret_cast<const uint4*>(x + base);
  uint4* rv = nullptr;
  if constexpr (kAddResidual) rv = reinterpret_cast<uint4*>(residual + base);
  uint4 xr[kMaxIter], rr[kMaxIter];
#pragma unroll
  for (int it = 0; it < kMaxIter; ++it) {
    const int i = threadIdx.x + it * kThreads;
    if (i < nvec) {
      xr[it] = xv[i];
      if constexpr (kAddResidual) rr[it] = rv[i];
    }
  }
  float v[kMaxIter][kVec];
  float sq = 0.0f;
#pragma unroll
  for (int it = 0; it < kMaxIter; ++it) {
    const int i = threadIdx.x + it * kThreads;
    if (i >= nvec) continue;
    const T* xe = reinterpret_cast<const T*>(&xr[it]);
    uint4 h;
    T* he = reinterpret_cast<T*>(&h);
#pragma unroll
    for (int e = 0; e < kVec; ++e) {
      float f = to_float(xe[e]);
      if constexpr (kAddResidual) {
        f = round_to<T>(f + to_float(reinterpret_cast<const T*>(&rr[it])[e]));
        he[e] = from_float<T>(f);
      }
      v[it][e] = f;
      sq += f * f;
    }
    if constexpr (kAddResidual) rv[i] = h;
  }
  const float r = rsqrtf(block_sum(sq, scratch) / static_cast<float>(hidden) + eps);
  const uint4* wv = reinterpret_cast<const uint4*>(w);
  uint4* yv = reinterpret_cast<uint4*>(y + base);
#pragma unroll
  for (int it = 0; it < kMaxIter; ++it) {
    const int i = threadIdx.x + it * kThreads;
    if (i >= nvec) continue;
    const uint4 wr = wv[i];
    const T* we = reinterpret_cast<const T*>(&wr);
    uint4 out;
    T* oe = reinterpret_cast<T*>(&out);
#pragma unroll
    for (int e = 0; e < kVec; ++e) oe[e] = from_float<T>(to_float(we[e]) * round_to<T>(v[it][e] * r));
    yv[i] = out;
  }
}

bool aligned16(const at::Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0; }

void check(const at::Tensor& x, const at::Tensor& w, const char* name) {
  FORGE_CHECK_INPUT(x);
  FORGE_CHECK_INPUT(w);
  TORCH_CHECK(w.dim() == 1 && x.size(-1) == w.size(0), name, ": weight must be (hidden,) matching x's last dim");
  TORCH_CHECK(x.scalar_type() == w.scalar_type(), name, ": x and weight must have the same dtype");
}

template <bool kAdd>
void launch(const at::Tensor& x, const at::Tensor* residual, const at::Tensor& w, at::Tensor& y, double eps) {
  const int hidden = static_cast<int>(x.size(-1));
  const auto rows = static_cast<unsigned>(x.numel() / hidden);
  if (rows == 0) return;
  const size_t smem = static_cast<size_t>(hidden) * sizeof(float);
  TORCH_CHECK(smem <= 48 * 1024, "rms_norm: hidden size too large (", hidden, ")");
  const int vec = 16 / static_cast<int>(x.element_size());
  const bool vector_path = hidden % vec == 0 && hidden / vec <= kThreads * kMaxIter && aligned16(x) && aligned16(w) &&
                           aligned16(y) && (residual == nullptr || aligned16(*residual));
  FORGE_DISPATCH_FLOAT_BF16(x.scalar_type(), "rms_norm", [&] {
    if (vector_path) {
      rms_norm_vec_kernel<scalar_t, kAdd><<<rows, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
          ptr<scalar_t>(x), residual != nullptr ? ptr<scalar_t>(*residual) : nullptr, ptr<scalar_t>(w),
          ptr<scalar_t>(y), hidden, static_cast<float>(eps));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      return;
    }
    rms_norm_kernel<scalar_t, kAdd><<<rows, kThreads, smem, at::cuda::getCurrentCUDAStream()>>>(
        ptr<scalar_t>(x), residual != nullptr ? ptr<scalar_t>(*residual) : nullptr, ptr<scalar_t>(w), ptr<scalar_t>(y),
        hidden, static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

at::Tensor rms_norm(const at::Tensor& x, const at::Tensor& w, double eps) {
  check(x, w, "rms_norm");
  at::Tensor y = at::empty_like(x);
  launch<false>(x, nullptr, w, y, eps);
  return y;
}

at::Tensor fused_add_rms_norm(const at::Tensor& x, at::Tensor& residual, const at::Tensor& w, double eps) {
  check(x, w, "fused_add_rms_norm");
  FORGE_CHECK_INPUT(residual);
  TORCH_CHECK(residual.sizes() == x.sizes() && residual.scalar_type() == x.scalar_type(),
              "fused_add_rms_norm: residual must match x");
  at::Tensor y = at::empty_like(x);
  launch<true>(x, &residual, w, y, eps);
  return y;
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) {
  m.impl("rms_norm", &forge::ops::rms_norm);
  m.impl("fused_add_rms_norm", &forge::ops::fused_add_rms_norm);
}
