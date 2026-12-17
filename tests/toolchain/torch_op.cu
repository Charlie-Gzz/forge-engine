// PyTorch custom operator proof: forge_proof::scale_add(x, a) = a * x + 1, registered with TORCH_LIBRARY.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

namespace {

__global__ void scale_add_kernel(const float* x, float* y, float a, int64_t n) {
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + 1.0f;
}

at::Tensor scale_add_cuda(const at::Tensor& x, double a) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == at::kFloat, "x must be float32");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  at::Tensor y = at::empty_like(x);
  const int64_t n = x.numel();
  const int threads = 256;
  const int blocks = int((n + threads - 1) / threads);
  scale_add_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), y.data_ptr<float>(), float(a), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

}  // namespace

TORCH_LIBRARY(forge_proof, m) { m.def("scale_add(Tensor x, float a) -> Tensor"); }

TORCH_LIBRARY_IMPL(forge_proof, CUDA, m) { m.impl("scale_add", &scale_add_cuda); }
