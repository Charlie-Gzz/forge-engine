// Paged attention for decode steps (one new query token per sequence), with split-K, plus the kernel
// that writes a step's new keys and values into the paged cache.
//
// Cache layout per layer (forge/reference/runner.py): (num_blocks, block_size, kv_heads, head_dim);
// token p of a sequence lives in block block_tables[s][p / block_size], slot p % block_size.
//
// Work split: one CTA per (partition of kPartition tokens, kv head, sequence). A CTA computes attention
// for every query head that shares its kv head (GQA group, up to kMaxGroup), so each key and value is
// read from memory once per group instead of once per query head. Long sequences are cut into
// partitions that run in parallel (split-K, "flash-decoding"): each writes its partial max, sum of
// exponentials and normalized output, and a second kernel combines them. A sequence that fits in one
// partition is written directly and skips the combine.
//
//   1. scores: each warp takes tokens in turn; lanes hold head_dim/32 values of q and k, dot product
//      by warp reduction, scaled scores go to shared memory.
//   2. softmax: per query head, block max and block sum over the partition's scores.
//   3. values: warps take tokens in turn, lanes accumulate p[t] * v[t] for head_dim/32 values each;
//      the warps' partial sums are added in a fixed order.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include "../common.cuh"

namespace forge::ops {
namespace {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;
constexpr int kPartition = 256;  // tokens per CTA
constexpr int kMaxGroup = 8;     // query heads per kv head

template <typename T, int kHeadDim>
__global__ void __launch_bounds__(kThreads)
    paged_decode_kernel(const T* __restrict__ q, const T* __restrict__ k_cache, const T* __restrict__ v_cache,
                        const std::int32_t* __restrict__ block_tables, const std::int32_t* __restrict__ seq_lens,
                        T* __restrict__ out, float* __restrict__ part_out, float* __restrict__ part_max,
                        float* __restrict__ part_sum, int q_heads, int kv_heads, int block_size, int max_blocks,
                        int max_parts, float scale) {
  constexpr int kPer = kHeadDim / 32;
  const int part = static_cast<int>(blockIdx.x);
  const int kvh = static_cast<int>(blockIdx.y);
  const int seq = static_cast<int>(blockIdx.z);
  const int len = seq_lens[seq];
  const int start = part * kPartition;
  if (start >= len) return;
  const int end = min(start + kPartition, len);
  const int n = end - start;
  const int group = q_heads / kv_heads;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;

  __shared__ float q_s[kMaxGroup][kHeadDim];
  __shared__ float scores[kMaxGroup][kPartition];
  __shared__ float scratch[32];

  for (int i = static_cast<int>(threadIdx.x); i < group * kHeadDim; i += kThreads) {
    const int g = i / kHeadDim;
    const int d = i % kHeadDim;
    q_s[g][d] = to_float(q[(static_cast<std::int64_t>(seq) * q_heads + kvh * group + g) * kHeadDim + d]);
  }
  __syncthreads();

  // 1. scores
  const std::int32_t* table = block_tables + static_cast<std::int64_t>(seq) * max_blocks;
  const std::int64_t token_stride = static_cast<std::int64_t>(kv_heads) * kHeadDim;
  for (int t = start + warp; t < end; t += kWarps) {
    const std::int64_t slot = static_cast<std::int64_t>(table[t / block_size]) * block_size + t % block_size;
    const T* kp = k_cache + slot * token_stride + static_cast<std::int64_t>(kvh) * kHeadDim + lane * kPer;
    float kv[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) kv[j] = to_float(kp[j]);
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) dot += q_s[g][lane * kPer + j] * kv[j];
        dot = warp_sum(dot);
        if (lane == 0) scores[g][t - start] = dot * scale;
      }
    }
  }
  __syncthreads();

  // 2. softmax over this partition, per query head
  float maxes[kMaxGroup];
  float sums[kMaxGroup];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    if (g < group) {
      float m = -INFINITY;
      for (int t = static_cast<int>(threadIdx.x); t < n; t += kThreads) m = fmaxf(m, scores[g][t]);
      m = block_max(m, scratch);
      float s = 0.0f;
      for (int t = static_cast<int>(threadIdx.x); t < n; t += kThreads) {
        const float e = expf(scores[g][t] - m);
        scores[g][t] = e;
        s += e;
      }
      sums[g] = block_sum(s, scratch);
      maxes[g] = m;
    }
  }
  __syncthreads();

  // 3. values: warps take tokens in turn (as in step 1), lanes hold head_dim/32 values; the warps'
  // partial sums are added in a fixed order through shared memory.
  const bool single = len <= kPartition;
  float acc[kMaxGroup][kPer] = {};
#pragma unroll 2
  for (int t = start + warp; t < end; t += kWarps) {
    const std::int64_t slot = static_cast<std::int64_t>(table[t / block_size]) * block_size + t % block_size;
    const T* vp = v_cache + slot * token_stride + static_cast<std::int64_t>(kvh) * kHeadDim + lane * kPer;
    float vv[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) vv[j] = to_float(vp[j]);
#pragma unroll
    for (int g = 0; g < kMaxGroup; ++g) {
      if (g < group) {
        const float p = scores[g][t - start];
#pragma unroll
        for (int j = 0; j < kPer; ++j) acc[g][j] += p * vv[j];
      }
    }
  }
  __shared__ float partial[kWarps][kMaxGroup][kHeadDim];
#pragma unroll
  for (int g = 0; g < kMaxGroup; ++g) {
    if (g < group) {
#pragma unroll
      for (int j = 0; j < kPer; ++j) partial[warp][g][lane * kPer + j] = acc[g][j];
    }
  }
  __syncthreads();
  for (int i = static_cast<int>(threadIdx.x); i < group * kHeadDim; i += kThreads) {
    const int g = i / kHeadDim;
    const int d = i % kHeadDim;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += partial[w][g][d];
    const int qh = kvh * group + g;
    const float o = sum / sums[g];
    if (single) {
      out[(static_cast<std::int64_t>(seq) * q_heads + qh) * kHeadDim + d] = from_float<T>(o);
    } else {
      const std::int64_t row = (static_cast<std::int64_t>(seq) * q_heads + qh) * max_parts + part;
      part_out[row * kHeadDim + d] = o;
      if (d == 0) {
        part_max[row] = maxes[g];
        part_sum[row] = sums[g];
      }
    }
  }
}

// Combine the partitions of each (sequence, query head): weights exp(max_p - max) * sum_p.
template <typename T, int kHeadDim>
__global__ void __launch_bounds__(kThreads)
    combine_kernel(const float* __restrict__ part_out, const float* __restrict__ part_max,
                   const float* __restrict__ part_sum, const std::int32_t* __restrict__ seq_lens, T* __restrict__ out,
                   int q_heads, int max_parts) {
  const int qh = static_cast<int>(blockIdx.x);
  const int seq = static_cast<int>(blockIdx.y);
  const int len = seq_lens[seq];
  if (len <= kPartition) return;  // written directly by the main kernel
  const int parts = (len + kPartition - 1) / kPartition;
  const std::int64_t row0 = (static_cast<std::int64_t>(seq) * q_heads + qh) * max_parts;
  float m = -INFINITY;
  for (int p = 0; p < parts; ++p) m = fmaxf(m, part_max[row0 + p]);
  float total = 0.0f;
  for (int p = 0; p < parts; ++p) total += expf(part_max[row0 + p] - m) * part_sum[row0 + p];
  for (int d = static_cast<int>(threadIdx.x); d < kHeadDim; d += kThreads) {
    float acc = 0.0f;
    for (int p = 0; p < parts; ++p) {
      acc += expf(part_max[row0 + p] - m) * part_sum[row0 + p] * part_out[(row0 + p) * kHeadDim + d];
    }
    out[(static_cast<std::int64_t>(seq) * q_heads + qh) * kHeadDim + d] = from_float<T>(acc / total);
  }
}

at::Tensor paged_decode_attention(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
                                  const at::Tensor& block_tables, const at::Tensor& seq_lens, std::int64_t max_seq_len,
                                  double scale) {
  FORGE_CHECK_INPUT(q);
  FORGE_CHECK_INPUT(k_cache);
  FORGE_CHECK_INPUT(v_cache);
  FORGE_CHECK_INPUT(block_tables);
  FORGE_CHECK_INPUT(seq_lens);
  TORCH_CHECK(q.dim() == 3, "paged_decode_attention: q must be (seqs, q_heads, head_dim)");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(),
              "paged_decode_attention: caches must be (num_blocks, block_size, kv_heads, head_dim)");
  TORCH_CHECK(q.scalar_type() == k_cache.scalar_type() && q.scalar_type() == v_cache.scalar_type(),
              "paged_decode_attention: q and caches must share a dtype");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt && seq_lens.scalar_type() == at::kInt,
              "paged_decode_attention: block_tables and seq_lens must be int32");
  const int seqs = static_cast<int>(q.size(0));
  const int q_heads = static_cast<int>(q.size(1));
  const int head_dim = static_cast<int>(q.size(2));
  const int block_size = static_cast<int>(k_cache.size(1));
  const int kv_heads = static_cast<int>(k_cache.size(2));
  TORCH_CHECK(k_cache.size(3) == head_dim, "paged_decode_attention: head_dim mismatch");
  TORCH_CHECK(q_heads % kv_heads == 0 && q_heads / kv_heads <= kMaxGroup,
              "paged_decode_attention: q_heads must be a multiple of kv_heads, at most ", kMaxGroup, " per kv head");
  TORCH_CHECK(block_tables.dim() == 2 && block_tables.size(0) == seqs && seq_lens.numel() == seqs,
              "paged_decode_attention: block_tables (seqs, max_blocks) and seq_lens (seqs,)");
  TORCH_CHECK(max_seq_len > 0 && max_seq_len <= block_tables.size(1) * block_size,
              "paged_decode_attention: max_seq_len must be in (0, max_blocks * block_size]");
  at::Tensor out = at::empty_like(q);
  if (seqs == 0) return out;
  const int max_parts = static_cast<int>((max_seq_len + kPartition - 1) / kPartition);
  const auto f32 = q.options().dtype(at::kFloat);
  at::Tensor part_out, part_max, part_sum;
  if (max_parts > 1) {
    part_out = at::empty({seqs, q_heads, max_parts, head_dim}, f32);
    part_max = at::empty({seqs, q_heads, max_parts}, f32);
    part_sum = at::empty({seqs, q_heads, max_parts}, f32);
  }
  auto fptr = [](const at::Tensor& t) { return t.defined() ? t.data_ptr<float>() : nullptr; };
  const dim3 grid(static_cast<unsigned>(max_parts), static_cast<unsigned>(kv_heads), static_cast<unsigned>(seqs));
  auto stream = at::cuda::getCurrentCUDAStream();
  FORGE_DISPATCH_FLOAT_BF16(q.scalar_type(), "paged_decode_attention", [&] {
    auto run = [&](auto main_kernel, auto combine) {
      main_kernel<<<grid, kThreads, 0, stream>>>(
          ptr<scalar_t>(q), ptr<scalar_t>(k_cache), ptr<scalar_t>(v_cache), block_tables.data_ptr<std::int32_t>(),
          seq_lens.data_ptr<std::int32_t>(), ptr<scalar_t>(out), fptr(part_out), fptr(part_max), fptr(part_sum),
          q_heads, kv_heads, block_size, static_cast<int>(block_tables.size(1)), max_parts, static_cast<float>(scale));
      C10_CUDA_KERNEL_LAUNCH_CHECK();
      if (max_parts > 1) {
        combine<<<dim3(static_cast<unsigned>(q_heads), static_cast<unsigned>(seqs)), kThreads, 0, stream>>>(
            fptr(part_out), fptr(part_max), fptr(part_sum), seq_lens.data_ptr<std::int32_t>(), ptr<scalar_t>(out),
            q_heads, max_parts);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      }
    };
    if (head_dim == 128) {
      run(paged_decode_kernel<scalar_t, 128>, combine_kernel<scalar_t, 128>);
    } else if (head_dim == 64) {
      run(paged_decode_kernel<scalar_t, 64>, combine_kernel<scalar_t, 64>);
    } else {
      TORCH_CHECK(false, "paged_decode_attention: head_dim must be 64 or 128, got ", head_dim);
    }
  });
  return out;
}

// cache[slot_mapping[i]] = new[i] for keys and values; one block per token.
template <typename T>
__global__ void write_kv_kernel(const T* __restrict__ k, const T* __restrict__ v, T* __restrict__ k_cache,
                                T* __restrict__ v_cache, const std::int64_t* __restrict__ slots, int width) {
  const std::int64_t token = blockIdx.x;
  const std::int64_t slot = slots[token];
  for (int i = static_cast<int>(threadIdx.x); i < width; i += blockDim.x) {
    k_cache[slot * width + i] = k[token * width + i];
    v_cache[slot * width + i] = v[token * width + i];
  }
}

void write_kv(const at::Tensor& k, const at::Tensor& v, at::Tensor& k_cache, at::Tensor& v_cache,
              const at::Tensor& slot_mapping) {
  FORGE_CHECK_INPUT(k);
  FORGE_CHECK_INPUT(v);
  FORGE_CHECK_INPUT(k_cache);
  FORGE_CHECK_INPUT(v_cache);
  FORGE_CHECK_INPUT(slot_mapping);
  TORCH_CHECK(k.dim() == 3 && k.sizes() == v.sizes(), "write_kv: k and v must be (tokens, kv_heads, head_dim)");
  TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(2) == k.size(1) && k_cache.size(3) == k.size(2) &&
                  k_cache.sizes() == v_cache.sizes(),
              "write_kv: caches must be (num_blocks, block_size, kv_heads, head_dim)");
  TORCH_CHECK(k.scalar_type() == k_cache.scalar_type() && v.scalar_type() == v_cache.scalar_type(),
              "write_kv: dtype mismatch");
  TORCH_CHECK(slot_mapping.scalar_type() == at::kLong && slot_mapping.numel() == k.size(0),
              "write_kv: slot_mapping must be int64 (tokens,)");
  const auto tokens = static_cast<unsigned>(k.size(0));
  if (tokens == 0) return;
  const int width = static_cast<int>(k.size(1) * k.size(2));
  FORGE_DISPATCH_FLOAT_BF16(k.scalar_type(), "write_kv", [&] {
    write_kv_kernel<scalar_t><<<tokens, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        ptr<scalar_t>(k), ptr<scalar_t>(v), ptr<scalar_t>(k_cache), ptr<scalar_t>(v_cache),
        slot_mapping.data_ptr<std::int64_t>(), width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) {
  m.impl("paged_decode_attention", &forge::ops::paged_decode_attention);
  m.impl("write_kv", &forge::ops::write_kv);
}
