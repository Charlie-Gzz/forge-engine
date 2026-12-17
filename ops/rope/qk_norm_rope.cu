// Qwen3's per-head q/k RMSNorm fused with rotary position embeddings, in place on q and k.
//
// Reference (forge/model/qwen3.py, layers.py): q = rope(rms_norm(q_proj(x) per head, q_norm)), same for
// k; RoPE in the "rotate half" layout, out = x * cos + rotate_half(x) * sin, with cos and sin built in
// fp32 from inv_freq = 1 / theta^(2i / head_dim) and cast to the model dtype. Each op of the reference
// rounds to the dtype; the kernel rounds at the same points.
//
// One warp per (token, head): the head's 128 values sit in registers (4 per lane), so the norm's sum,
// the rotation's partner element (i +- head_dim/2, held by lane +- 16) and the write all happen in
// registers with one read and one write of global memory.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include <initializer_list>

#include "../common.cuh"

namespace forge::ops {
namespace {

constexpr int kWarpsPerBlock = 8;

template <typename T, int kHeadDim>
__global__ void qk_norm_rope_kernel(T* __restrict__ q, T* __restrict__ k, const T* __restrict__ q_w,
                                    const T* __restrict__ k_w, const std::int64_t* __restrict__ positions, int tokens,
                                    int q_heads, int kv_heads, float theta, float eps) {
  static_assert(kHeadDim % 64 == 0, "head_dim must be a multiple of 64");
  constexpr int kPer = kHeadDim / 32;  // values per lane
  const int warp = static_cast<int>(blockIdx.x) * kWarpsPerBlock + static_cast<int>(threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int heads = q_heads + kv_heads;
  if (warp >= tokens * heads) return;
  const int token = warp / heads;
  const int head = warp % heads;
  const bool is_q = head < q_heads;
  T* x = is_q ? q + (static_cast<std::int64_t>(token) * q_heads + head) * kHeadDim
              : k + (static_cast<std::int64_t>(token) * kv_heads + (head - q_heads)) * kHeadDim;
  const T* w = is_q ? q_w : k_w;

  // Lane l holds elements l*kPer/2 .. in the first half and the matching ones in the second half, so
  // the rotation's partner of every element is in the same lane.
  constexpr int kHalf = kHeadDim / 2;
  constexpr int kPerHalf = kPer / 2;
  float v[kPer];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < kPerHalf; ++j) {
    const int i = lane * kPerHalf + j;
    v[j] = to_float(x[i]);
    v[kPerHalf + j] = to_float(x[i + kHalf]);
    sq += v[j] * v[j] + v[kPerHalf + j] * v[kPerHalf + j];
  }
  const float r = rsqrtf(warp_sum(sq) / static_cast<float>(kHeadDim) + eps);
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = j < kPerHalf ? lane * kPerHalf + j : kHalf + lane * kPerHalf + (j - kPerHalf);
    v[j] = round_to<T>(to_float(w[i]) * round_to<T>(v[j] * r));  // rms_norm output in the dtype
  }
  const float pos = static_cast<float>(positions[token]);
#pragma unroll
  for (int j = 0; j < kPerHalf; ++j) {
    const int i = lane * kPerHalf + j;  // frequency index, same for i and i + half
    const float inv_freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(kHeadDim));
    const float freq = pos * inv_freq;
    const float c = round_to<T>(cosf(freq));
    const float s = round_to<T>(sinf(freq));
    const float a = v[j];
    const float b = v[kPerHalf + j];
    // first half: a*cos + (-b)*sin; second half: b*cos + a*sin (each product and the sum rounded)
    x[i] = from_float<T>(round_to<T>(a * c) + round_to<T>(-b * s));
    x[i + kHalf] = from_float<T>(round_to<T>(b * c) + round_to<T>(a * s));
  }
}

void qk_norm_rope(at::Tensor& q, at::Tensor& k, const at::Tensor& q_w, const at::Tensor& k_w,
                  const at::Tensor& positions, double theta, double eps) {
  for (const at::Tensor* t : std::initializer_list<const at::Tensor*>{&q, &k, &q_w, &k_w, &positions}) {
    FORGE_CHECK_INPUT(*t);
  }
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3, "qk_norm_rope: q and k must be (tokens, heads, head_dim)");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(2) == k.size(2), "qk_norm_rope: q and k must agree");
  TORCH_CHECK(positions.scalar_type() == at::kLong && positions.numel() == q.size(0),
              "qk_norm_rope: positions must be int64 (tokens,)");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q_w.scalar_type() == q.scalar_type() &&
                  k_w.scalar_type() == q.scalar_type(),
              "qk_norm_rope: all tensors must share a dtype");
  const int tokens = static_cast<int>(q.size(0));
  const int head_dim = static_cast<int>(q.size(2));
  TORCH_CHECK(q_w.numel() == head_dim && k_w.numel() == head_dim, "qk_norm_rope: norm weights must be (head_dim,)");
  const int q_heads = static_cast<int>(q.size(1));
  const int kv_heads = static_cast<int>(k.size(1));
  const std::int64_t warps = static_cast<std::int64_t>(tokens) * (q_heads + kv_heads);
  if (warps == 0) return;
  const auto blocks = static_cast<unsigned>((warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
  FORGE_DISPATCH_FLOAT_BF16(q.scalar_type(), "qk_norm_rope", [&] {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto args = [&](auto kernel) {
      kernel<<<blocks, kWarpsPerBlock * 32, 0, stream>>>(ptr<scalar_t>(q), ptr<scalar_t>(k), ptr<scalar_t>(q_w),
                                                         ptr<scalar_t>(k_w), positions.data_ptr<std::int64_t>(), tokens,
                                                         q_heads, kv_heads, static_cast<float>(theta),
                                                         static_cast<float>(eps));
    };
    if (head_dim == 128) {
      args(qk_norm_rope_kernel<scalar_t, 128>);
    } else if (head_dim == 64) {
      args(qk_norm_rope_kernel<scalar_t, 64>);
    } else {
      TORCH_CHECK(false, "qk_norm_rope: head_dim must be 64 or 128, got ", head_dim);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("qk_norm_rope", &forge::ops::qk_norm_rope); }
