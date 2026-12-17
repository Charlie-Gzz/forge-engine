// Speculative decoding on the GPU: the draft's distributions and draws, and the target's verification.
//
// Standard rejection sampling (Leviathan et al. 2023; Chen et al. 2023). The draft proposed d_1..d_n from
// its filtered distributions q_1..q_n; the target produced logits for the same n + 1 positions. For
// i = 1..n: accept d_i with probability min(1, p_i(d_i) / q_i(d_i)); at the first rejection emit one draw
// from the residual max(0, p_i - q_i) (normalized) and stop. If all n are accepted, emit a bonus draw from
// p_{n+1}. The emitted tokens follow the target's distribution exactly. p and q are the same temperature /
// top-k / top-p filters as the plain sampler (filter.cuh). Greedy rows (temperature 0) are the case where
// p and q are one-hot: accept while d_i is the target's argmax, then emit the argmax.
//
// Randomness: Philox (seed, stream, offset) with offset = the request's output length at the start of the
// step + the position in the step. Stream 0 is the plain sampler's; 1 = draft draws, 2 = acceptance
// tests, 3 = residual draws, 4 = bonus draws. A uniform is only ever reused for a draft position that was
// discarded, so every emitted token sees fresh randomness.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <curand_kernel.h>
#include <torch/library.h>

#include "filter.cuh"

namespace forge::ops {
namespace {

using sampling::kThreads;
using sampling::Shared;

constexpr unsigned long long kDraftStream = 1, kAcceptStream = 2, kResidualStream = 3, kBonusStream = 4;

__device__ float uniform(std::int64_t seed, unsigned long long stream, std::int64_t offset) {
  curandStatePhilox4_32_10_t rng;
  curand_init(static_cast<unsigned long long>(seed), stream, static_cast<unsigned long long>(offset), &rng);
  return curand_uniform(&rng);  // in (0, 1]
}

// The filtered distribution of one row into out (normalized), one-hot at the argmax when t <= 0.
__device__ void probs_row(const float* x, int vocab, float t, int k, float pp, float* out, Shared& sh) {
  if (!(t > 0.0f)) {
    sampling::argmax_row(x, vocab, sh, &sh.chosen);
    __syncthreads();
    const long long a = sh.chosen;
    for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) out[i] = i == a ? 1.0f : 0.0f;
    __syncthreads();
    return;
  }
  const float z = sampling::filter_row(x, vocab, t, k, pp, out, sh);
  const float inv = 1.0f / z;
  for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) out[i] *= inv;
  __syncthreads();
}

__global__ void __launch_bounds__(kThreads)
    filtered_probs_kernel(const float* __restrict__ logits, int vocab, const float* __restrict__ temperature,
                          const std::int32_t* __restrict__ top_k, const float* __restrict__ top_p,
                          float* __restrict__ out) {
  __shared__ Shared sh;
  const std::int64_t row = blockIdx.x;
  probs_row(logits + row * vocab, vocab, temperature[row], top_k[row], top_p[row], out + row * vocab, sh);
}

__global__ void __launch_bounds__(kThreads)
    sample_probs_kernel(const float* __restrict__ probs, int vocab, const std::int64_t* __restrict__ seeds,
                        const std::int64_t* __restrict__ offsets, std::int64_t* __restrict__ out) {
  __shared__ Shared sh;
  const std::int64_t row = blockIdx.x;
  const float* q = probs + row * vocab;
  float z = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) z += q[i];
  z = block_sum(z, sh.scratch);
  const float u = threadIdx.x == 0 ? uniform(seeds[row], kDraftStream, offsets[row]) : 0.0f;
  const long long idx = sampling::draw_row(q, vocab, z, u, sh);
  if (threadIdx.x == 0) out[row] = idx;
}

// One CTA per request r. Target rows cu_rows[r] .. cu_rows[r + 1] - 1 hold the logits of its n + 1 positions;
// draft rows cu_rows[r] - r .. hold q_1..q_n; draft_tokens is (requests, max_draft).
__global__ void __launch_bounds__(kThreads)
    spec_verify_kernel(const float* __restrict__ target, const float* __restrict__ draft, int vocab,
                       const std::int64_t* __restrict__ draft_tokens, int max_draft,
                       const std::int32_t* __restrict__ cu_rows, const float* __restrict__ temperature,
                       const std::int32_t* __restrict__ top_k, const float* __restrict__ top_p,
                       const std::int64_t* __restrict__ seeds, const std::int64_t* __restrict__ offsets,
                       float* __restrict__ work, std::int64_t* __restrict__ out_tokens,
                       std::int32_t* __restrict__ num_accepted) {
  __shared__ Shared sh;
  const int r = static_cast<int>(blockIdx.x);
  const int first = cu_rows[r];
  const int n = cu_rows[r + 1] - first - 1;  // drafted tokens for this request
  const float t = temperature[r];
  const int k = top_k[r];
  const float pp = top_p[r];
  float* p = work + static_cast<std::int64_t>(r) * vocab;
  std::int64_t* out = out_tokens + static_cast<std::int64_t>(r) * (max_draft + 1);
  for (int i = 0; i < n; ++i) {
    const float* x = target + static_cast<std::int64_t>(first + i) * vocab;
    const float* q = draft + static_cast<std::int64_t>(first - r + i) * vocab;
    const long long d = draft_tokens[static_cast<std::int64_t>(r) * max_draft + i];
    probs_row(x, vocab, t, k, pp, p, sh);
    if (threadIdx.x == 0) {
      const float u = uniform(seeds[r], kAcceptStream, offsets[r] + i);
      sh.value = u * q[d] <= p[d] ? 1.0f : 0.0f;  // u <= p / q, without dividing by a zero q
    }
    __syncthreads();
    const bool accept = sh.value > 0.0f;
    __syncthreads();
    if (accept) {
      if (threadIdx.x == 0) out[i] = d;
      continue;
    }
    // Residual max(0, p - q); if rounding leaves it empty (p == q), draw from p instead.
    float zr = 0.0f;
    for (int j = static_cast<int>(threadIdx.x); j < vocab; j += kThreads) zr += fmaxf(p[j] - q[j], 0.0f);
    zr = block_sum(zr, sh.scratch);
    if (zr > 0.0f) {
      for (int j = static_cast<int>(threadIdx.x); j < vocab; j += kThreads) p[j] = fmaxf(p[j] - q[j], 0.0f);
      __syncthreads();
    } else {
      zr = 1.0f;
    }
    const float u = threadIdx.x == 0 ? uniform(seeds[r], kResidualStream, offsets[r] + i) : 0.0f;
    const long long c = sampling::draw_row(p, vocab, zr, u, sh);
    if (threadIdx.x == 0) {
      out[i] = c;
      num_accepted[r] = i;
    }
    return;
  }
  // Every draft accepted: a bonus token from the last position.
  probs_row(target + static_cast<std::int64_t>(first + n) * vocab, vocab, t, k, pp, p, sh);
  const float u = threadIdx.x == 0 ? uniform(seeds[r], kBonusStream, offsets[r] + n) : 0.0f;
  const long long b = sampling::draw_row(p, vocab, 1.0f, u, sh);
  if (threadIdx.x == 0) {
    out[n] = b;
    num_accepted[r] = n;
  }
}

void check_params(const at::Tensor& t, at::ScalarType dtype, std::int64_t rows, const char* op, const char* name) {
  FORGE_CHECK_INPUT(t);
  TORCH_CHECK(t.scalar_type() == dtype && t.numel() == rows, op, ": ", name, " must be (rows,) of ", dtype);
}

void check_logits(const at::Tensor& x, const char* op, const char* name) {
  FORGE_CHECK_INPUT(x);
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kFloat, op, ": ", name, " must be float32 (rows, vocab)");
}

at::Tensor filtered_probs(const at::Tensor& logits, const at::Tensor& temperature, const at::Tensor& top_k,
                          const at::Tensor& top_p) {
  check_logits(logits, "filtered_probs", "logits");
  const std::int64_t rows = logits.size(0);
  check_params(temperature, at::kFloat, rows, "filtered_probs", "temperature");
  check_params(top_k, at::kInt, rows, "filtered_probs", "top_k");
  check_params(top_p, at::kFloat, rows, "filtered_probs", "top_p");
  at::Tensor out = at::empty_like(logits);
  if (rows == 0) return out;
  filtered_probs_kernel<<<static_cast<unsigned>(rows), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), static_cast<int>(logits.size(1)), temperature.data_ptr<float>(),
      top_k.data_ptr<std::int32_t>(), top_p.data_ptr<float>(), out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

at::Tensor sample_probs(const at::Tensor& probs, const at::Tensor& seeds, const at::Tensor& offsets) {
  check_logits(probs, "sample_probs", "probs");
  const std::int64_t rows = probs.size(0);
  check_params(seeds, at::kLong, rows, "sample_probs", "seeds");
  check_params(offsets, at::kLong, rows, "sample_probs", "offsets");
  at::Tensor out = at::empty({rows}, probs.options().dtype(at::kLong));
  if (rows == 0) return out;
  sample_probs_kernel<<<static_cast<unsigned>(rows), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      probs.data_ptr<float>(), static_cast<int>(probs.size(1)), seeds.data_ptr<std::int64_t>(),
      offsets.data_ptr<std::int64_t>(), out.data_ptr<std::int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

std::tuple<at::Tensor, at::Tensor> spec_verify(const at::Tensor& target_logits, const at::Tensor& draft_probs,
                                               const at::Tensor& draft_tokens, const at::Tensor& cu_rows,
                                               const at::Tensor& temperature, const at::Tensor& top_k,
                                               const at::Tensor& top_p, const at::Tensor& seeds,
                                               const at::Tensor& offsets) {
  check_logits(target_logits, "spec_verify", "target_logits");
  check_logits(draft_probs, "spec_verify", "draft_probs");
  FORGE_CHECK_INPUT(draft_tokens);
  FORGE_CHECK_INPUT(cu_rows);
  TORCH_CHECK(draft_tokens.dim() == 2 && draft_tokens.scalar_type() == at::kLong,
              "spec_verify: draft_tokens must be int64 (requests, max_draft)");
  const std::int64_t reqs = draft_tokens.size(0);
  const std::int64_t max_draft = draft_tokens.size(1);
  TORCH_CHECK(cu_rows.scalar_type() == at::kInt && cu_rows.numel() == reqs + 1, "spec_verify: cu_rows (requests + 1,)");
  TORCH_CHECK(draft_probs.size(1) == target_logits.size(1), "spec_verify: vocab sizes differ");
  TORCH_CHECK(target_logits.size(0) == draft_probs.size(0) + reqs,
              "spec_verify: target rows must be draft rows + one per request");
  check_params(temperature, at::kFloat, reqs, "spec_verify", "temperature");
  check_params(top_k, at::kInt, reqs, "spec_verify", "top_k");
  check_params(top_p, at::kFloat, reqs, "spec_verify", "top_p");
  check_params(seeds, at::kLong, reqs, "spec_verify", "seeds");
  check_params(offsets, at::kLong, reqs, "spec_verify", "offsets");
  const auto opts = target_logits.options();
  at::Tensor tokens = at::full({reqs, max_draft + 1}, -1, opts.dtype(at::kLong));
  at::Tensor accepted = at::zeros({reqs}, opts.dtype(at::kInt));
  if (reqs == 0) return {tokens, accepted};
  at::Tensor work = at::empty({reqs, target_logits.size(1)}, opts);
  spec_verify_kernel<<<static_cast<unsigned>(reqs), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      target_logits.data_ptr<float>(), draft_probs.data_ptr<float>(), static_cast<int>(target_logits.size(1)),
      draft_tokens.data_ptr<std::int64_t>(), static_cast<int>(max_draft), cu_rows.data_ptr<std::int32_t>(),
      temperature.data_ptr<float>(), top_k.data_ptr<std::int32_t>(), top_p.data_ptr<float>(),
      seeds.data_ptr<std::int64_t>(), offsets.data_ptr<std::int64_t>(), work.data_ptr<float>(),
      tokens.data_ptr<std::int64_t>(), accepted.data_ptr<std::int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {tokens, accepted};
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) {
  m.impl("filtered_probs", &forge::ops::filtered_probs);
  m.impl("sample_probs", &forge::ops::sample_probs);
  m.impl("spec_verify", &forge::ops::spec_verify);
}
