// SwiGLU activation: out = silu(gate) * up, fused into one pass.
//
// Reference (forge/model/layers.py): F.silu(gate) * up, where SiLU's result is rounded to the dtype
// before the multiply. Elementwise, memory-bound: one thread per element, no shared memory.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include "../common.cuh"

namespace forge::ops {
namespace {

template <typename T>
__global__ void silu_mul_kernel(const T* __restrict__ gate, const T* __restrict__ up, T* __restrict__ out,
                                std::int64_t n) {
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const float g = to_float(gate[i]);
    const float silu = round_to<T>(g / (1.0f + expf(-g)));
    out[i] = from_float<T>(silu * to_float(up[i]));
  }
}

at::Tensor silu_mul(const at::Tensor& gate, const at::Tensor& up) {
  FORGE_CHECK_INPUT(gate);
  FORGE_CHECK_INPUT(up);
  TORCH_CHECK(gate.sizes() == up.sizes() && gate.scalar_type() == up.scalar_type(),
              "silu_mul: gate and up must have the same shape and dtype");
  at::Tensor out = at::empty_like(gate);
  const std::int64_t n = gate.numel();
  if (n == 0) return out;
  constexpr int kThreads = 256;
  const auto blocks = static_cast<unsigned>(std::min<std::int64_t>((n + kThreads - 1) / kThreads, 65535));
  FORGE_DISPATCH_FLOAT_BF16(gate.scalar_type(), "silu_mul", [&] {
    silu_mul_kernel<scalar_t><<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ptr<scalar_t>(gate), ptr<scalar_t>(up), ptr<scalar_t>(out), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
  return out;
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("silu_mul", &forge::ops::silu_mul); }
