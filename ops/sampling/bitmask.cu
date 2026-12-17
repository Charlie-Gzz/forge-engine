// Token bitmask for constrained decoding: logits of disallowed tokens become -inf before sampling.
//
// bitmask (masks, words) int32 from xgrammar, bit i of row r set = token i allowed (32 tokens per word,
// least significant bit first); rows (masks,) int64 says which logits row each mask row applies to (only
// constrained requests have a mask). Token ids at or past words * 32 are disallowed. In place, fp32 logits
// (the sampler's input). Grid: (vocab chunks, masks); each thread handles one word = 32 logits, so a mask
// word is read once.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include <cmath>

#include "../common.cuh"

namespace forge::ops {
namespace {

constexpr int kThreads = 256;

__global__ void __launch_bounds__(kThreads)
    apply_bitmask_kernel(float* __restrict__ logits, std::int64_t vocab, const std::int32_t* __restrict__ mask,
                         int words, const std::int64_t* __restrict__ rows) {
  const std::int64_t m = blockIdx.y;
  const int w = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const std::int64_t first = static_cast<std::int64_t>(w) * 32;
  if (first >= vocab) return;
  float* x = logits + rows[m] * vocab;
  const auto bits = w < words ? static_cast<std::uint32_t>(mask[m * words + w]) : 0U;
  const std::int64_t last = first + 32 < vocab ? first + 32 : vocab;
  for (std::int64_t i = first; i < last; ++i) {
    if (((bits >> (i - first)) & 1U) == 0U) x[i] = -INFINITY;
  }
}

void apply_token_bitmask(at::Tensor& logits, const at::Tensor& bitmask, const at::Tensor& rows) {
  FORGE_CHECK_INPUT(logits);
  FORGE_CHECK_INPUT(bitmask);
  FORGE_CHECK_INPUT(rows);
  TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == at::kFloat,
              "apply_token_bitmask: logits (rows, vocab) fp32");
  TORCH_CHECK(bitmask.dim() == 2 && bitmask.scalar_type() == at::kInt,
              "apply_token_bitmask: bitmask (masks, words) int32");
  TORCH_CHECK(rows.dim() == 1 && rows.scalar_type() == at::kLong && rows.size(0) == bitmask.size(0),
              "apply_token_bitmask: rows (masks,) int64");
  const std::int64_t masks = bitmask.size(0);
  const std::int64_t vocab = logits.size(1);
  if (masks == 0 || vocab == 0) return;
  const std::int64_t words_needed = (vocab + 31) / 32;
  const dim3 grid(static_cast<unsigned>((words_needed + kThreads - 1) / kThreads), static_cast<unsigned>(masks));
  apply_bitmask_kernel<<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), vocab, bitmask.data_ptr<std::int32_t>(), static_cast<int>(bitmask.size(1)),
      rows.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("apply_token_bitmask", &forge::ops::apply_token_bitmask); }
