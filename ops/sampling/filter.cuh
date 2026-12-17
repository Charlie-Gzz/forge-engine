// Shared by the sampler and speculative decoding: argmax, and the temperature / top-k / top-p filter of one
// row of logits, computed by one CTA of kThreads threads.
//
// Reference (forge/reference/sampling.py): greedy = argmax (first index on ties). Otherwise
// s = logits / temperature; top-k keeps values >= the k-th largest; top-p keeps a token if the
// probability mass ranked strictly above it is < top_p (the top token is always kept).
//
// No sort: both cut-offs are found by binary search over the 32-bit ordered key of a float
// (key(a) < key(b) iff a < b), each step a block-wide count or sum over the vocabulary.
#pragma once

#include <cstdint>

#include "../common.cuh"

namespace forge::ops::sampling {

constexpr int kThreads = 1024;

__device__ __forceinline__ std::uint32_t ordered_key(float x) {
  const std::uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}

// Thread-0 results broadcast through shared memory.
struct Shared {
  float scratch[32];
  float thread_sums[kThreads];
  float best_v[32];
  int best_i[32];
  long long chosen;
  float value;
};

// Index of the largest value, first on ties; token 0 if every value is -inf or NaN. Result in *out
// (thread 0 writes it; read it after a __syncthreads()).
__device__ inline void argmax_row(const float* x, int vocab, Shared& sh, long long* out) {
  float bv = -INFINITY;
  int bi = vocab;  // so any real index wins
  for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  const int lane = static_cast<int>(threadIdx.x) % 32;
  const int warp = static_cast<int>(threadIdx.x) / 32;
  if (lane == 0) {
    sh.best_v[warp] = bv;
    sh.best_i[warp] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float v = sh.best_v[0];
    int idx = sh.best_i[0];
    for (int w = 1; w < kThreads / 32; ++w) {
      if (sh.best_v[w] > v || (sh.best_v[w] == v && sh.best_i[w] < idx)) {
        v = sh.best_v[w];
        idx = sh.best_i[w];
      }
    }
    *out = idx < vocab ? idx : 0;
  }
}

// Temperature t > 0: writes the unnormalized kept probabilities exp(s - max) (0 for filtered tokens) to e
// and returns their sum z, the same value in every thread.
__device__ inline float filter_row(const float* x, int vocab, float t, int k, float pp, float* e, Shared& sh) {
  // Max of the scaled logits, and the top-k cut-off key.
  float m = -INFINITY;
  for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) m = fmaxf(m, x[i] / t);
  m = block_max(m, sh.scratch);
  const std::uint32_t max_key = ordered_key(m);
  std::uint32_t k_key = 0;  // keep everything
  if (k > 0 && k < vocab) {
    std::uint32_t lo = 0, hi = max_key;  // largest K with count(key >= K) >= k
    while (lo < hi) {
      const std::uint32_t mid = lo + (hi - lo + 1) / 2;
      float c = 0.0f;
      for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) c += ordered_key(x[i] / t) >= mid;
      if (block_sum(c, sh.scratch) >= static_cast<float>(k)) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    k_key = lo;
  }

  // Unnormalized probabilities of the kept tokens.
  float z = 0.0f;
  for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
    const float s = x[i] / t;
    const float p = ordered_key(s) >= k_key ? expf(s - m) : 0.0f;
    e[i] = p;
    z += p;
  }
  z = block_sum(z, sh.scratch);

  // Top-p: the smallest key K whose mass strictly above it is < top_p * z; keep keys >= K.
  if (pp < 1.0f) {
    const float limit = pp * z;
    std::uint32_t lo = k_key, hi = max_key;
    while (lo < hi) {
      const std::uint32_t mid = lo + (hi - lo) / 2;
      float above = 0.0f;
      for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
        if (ordered_key(x[i] / t) > mid) above += e[i];
      }
      if (block_sum(above, sh.scratch) < limit) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    const std::uint32_t p_key = lo;
    z = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < vocab; i += kThreads) {
      if (ordered_key(x[i] / t) < p_key) e[i] = 0.0f;
      z += e[i];
    }
    z = block_sum(z, sh.scratch);
  }
  return z;
}

// One draw from the unnormalized weights e (sum z) by inverse CDF in index order, with the uniform number
// u in (0, 1]. Each thread owns a contiguous chunk. Returns the token in thread 0 (other threads: -1).
// Rounding that leaves the target past the total picks the last kept token.
__device__ inline long long draw_row(const float* e, int vocab, float z, float u, Shared& sh) {
  const int chunk = (vocab + kThreads - 1) / kThreads;
  const int begin = static_cast<int>(threadIdx.x) * chunk;
  const int stop = min(begin + chunk, vocab);
  float mine = 0.0f;
  for (int i = begin; i < stop; ++i) mine += e[i];
  sh.thread_sums[threadIdx.x] = mine;
  __syncthreads();
  long long idx = -1;
  if (threadIdx.x == 0) {
    const float target = u * z;
    float acc = 0.0f;
    int owner = -1;
    for (int j = 0; j < kThreads; ++j) {
      if (sh.thread_sums[j] > 0.0f && acc + sh.thread_sums[j] >= target) {
        owner = j;
        break;
      }
      acc += sh.thread_sums[j];
    }
    if (owner >= 0) {
      const int b = owner * chunk;
      const int s = min(b + chunk, vocab);
      for (int i = b; i < s; ++i) {
        if (e[i] > 0.0f) {
          idx = i;  // the last kept token so far: the answer if rounding leaves target above the chunk sum
          acc += e[i];
          if (acc >= target) break;
        }
      }
    } else {
      for (int i = vocab - 1; i >= 0 && idx < 0; --i) {
        if (e[i] > 0.0f) idx = i;
      }
    }
    if (idx < 0) idx = 0;
  }
  __syncthreads();  // thread_sums may be reused right after
  return idx;
}

}  // namespace forge::ops::sampling
