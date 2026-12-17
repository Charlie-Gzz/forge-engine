// Scaffold kernel: y = x + 1 for float32 CUDA tensors. Exists to prove the ops build path end to end.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

namespace {

__global__ void add_one_kernel(const float* __restrict__ x, float* __restrict__ y, std::int64_t n) {
  const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] + 1.0f;
}

at::Tensor add_one_cuda(const at::Tensor& x) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat && x.is_contiguous(),
              "add_one: x must be a contiguous float32 CUDA tensor");
  at::Tensor y = at::empty_like(x);
  const std::int64_t n = x.numel();
  if (n == 0) return y;
  constexpr int kThreads = 256;
  const auto blocks = static_cast<unsigned>((n + kThreads - 1) / kThreads);
  add_one_kernel<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(), y.data_ptr<float>(),
                                                                            n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("add_one", &add_one_cuda); }
