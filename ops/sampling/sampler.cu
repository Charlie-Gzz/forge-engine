// Token sampling on the GPU: greedy, temperature, top-k, top-p, one row of logits per request.
//
// The filter (temperature, top-k, top-p) and the argmax live in filter.cuh, shared with speculative
// decoding; one CTA per row. The draw is inverse-CDF in index order with a uniform number from Philox
// (seed, offset) per request, so a request's samples don't depend on what else is in the batch. The RNG
// is not PyTorch's, so tests compare distributions, not individual draws (greedy is compared exactly).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <curand_kernel.h>
#include <torch/library.h>

#include "filter.cuh"

namespace forge::ops {
namespace {

using sampling::kThreads;
using sampling::Shared;

__global__ void __launch_bounds__(kThreads)
    sample_kernel(const float* __restrict__ logits, int vocab, const float* __restrict__ temperature,
                  const std::int32_t* __restrict__ top_k, const float* __restrict__ top_p,
                  const std::int64_t* __restrict__ seeds, const std::int64_t* __restrict__ offsets,
                  float* __restrict__ work, std::int64_t* __restrict__ out) {
  __shared__ Shared sh;
  const std::int64_t row = blockIdx.x;
  const float* x = logits + row * vocab;
  float* e = work + row * vocab;
  const float t = temperature[row];
  if (!(t > 0.0f)) {
    sampling::argmax_row(x, vocab, sh, &sh.chosen);
    __syncthreads();
    if (threadIdx.x == 0) out[row] = sh.chosen;
    return;
  }
  const float z = sampling::filter_row(x, vocab, t, top_k[row], top_p[row], e, sh);
  float u = 0.0f;
  if (threadIdx.x == 0) {  // Philox stream 0 of (seed, offset): the plain sampler's
    curandStatePhilox4_32_10_t rng;
    curand_init(static_cast<unsigned long long>(seeds[row]), 0ULL, static_cast<unsigned long long>(offsets[row]), &rng);
    u = curand_uniform(&rng);  // in (0, 1]
  }
  const long long idx = sampling::draw_row(e, vocab, z, u, sh);
  if (threadIdx.x == 0) out[row] = idx;
}

at::Tensor sample(const at::Tensor& logits, const at::Tensor& temperature, const at::Tensor& top_k,
                  const at::Tensor& top_p, const at::Tensor& seeds, const at::Tensor& offsets) {
  FORGE_CHECK_INPUT(logits);
  TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == at::kFloat, "sample: logits must be float32 (rows, vocab)");
  const std::int64_t rows = logits.size(0);
  auto check = [&](const at::Tensor& t, at::ScalarType dtype, const char* name) {
    FORGE_CHECK_INPUT(t);
    TORCH_CHECK(t.scalar_type() == dtype && t.numel() == rows, "sample: ", name, " must be (rows,) of ", dtype);
  };
  check(temperature, at::kFloat, "temperature");
  check(top_k, at::kInt, "top_k");
  check(top_p, at::kFloat, "top_p");
  check(seeds, at::kLong, "seeds");
  check(offsets, at::kLong, "offsets");
  at::Tensor out = at::empty({rows}, logits.options().dtype(at::kLong));
  if (rows == 0) return out;
  at::Tensor work = at::empty_like(logits);
  sample_kernel<<<static_cast<unsigned>(rows), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), static_cast<int>(logits.size(1)), temperature.data_ptr<float>(),
      top_k.data_ptr<std::int32_t>(), top_p.data_ptr<float>(), seeds.data_ptr<std::int64_t>(),
      offsets.data_ptr<std::int64_t>(), work.data_ptr<float>(), out.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("sample", &forge::ops::sample); }
