// Prefill attention over the paged KV cache: a chunk of n new query tokens per sequence attends to
// every cached token before it plus the chunk itself (causal, offset by the tokens already cached).
// The chunk's own keys and values are written to the cache first (write_kv), so all keys come from it.
//
// BF16: FlashAttention-2-style forward. One CTA = 128 query rows of one (sequence, query head); 8 warps,
// 16 rows each. S = Q K^T and O += P V run on tensor cores (mma.sync m16n8k16 bf16 -> fp32); softmax is
// online (running max and sum per row, rescaling O when the max grows), so the n x length score matrix
// never exists in memory.
//   - Q fragments are loaded once into registers (they are reused for every key tile).
//   - Keys and values stream through shared memory in tiles of 64 tokens, double-buffered with cp.async:
//     tile i + 1 is in flight while tile i is computed. Rows are padded by 8 elements, so ldmatrix reads
//     are free of bank conflicts. 68 KB of shared memory for head_dim 128 (sm_120: 99 KB per block).
//   - K comes out of shared memory with ldmatrix (already the B-operand layout of Q K^T); V with
//     ldmatrix.trans (P V needs V transposed).
//   - P goes from the S accumulator layout straight into the A-operand layout of P V (two adjacent n8
//     accumulator tiles = one k16 operand tile), without a trip through shared memory.
//   - Causal skipping: a warp skips key tiles that start after its last query row; the CTA stops loading
//     at the last key its rows can see.
//
// fp32 (golden tests only): one warp per (query row, query head), scalar online softmax.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include "../common.cuh"

namespace forge::ops {
namespace {

constexpr int kRows = 128;  // query rows per CTA
constexpr int kKeys = 64;   // keys per tile
constexpr int kPad = 8;     // bf16 elements of padding per shared-memory row
constexpr int kThreads = 256;
constexpr int kStages = 2;
constexpr float kLog2e = 1.4426950408889634f;

struct SeqArgs {
  const std::int32_t* block_tables;
  const std::int32_t* cu_q;     // (seqs + 1,) row offsets into q
  const std::int32_t* q_start;  // (seqs,) position of each chunk's first token
  int max_blocks;
  int block_size;
};

__device__ __forceinline__ std::int64_t slot_of(const SeqArgs& s, int seq, int pos) {
  return static_cast<std::int64_t>(s.block_tables[static_cast<std::int64_t>(seq) * s.max_blocks + pos / s.block_size]) *
             s.block_size +
         pos % s.block_size;
}

__device__ __forceinline__ std::uint32_t pack_bf16(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&v);
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                         std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared without passing through registers; `valid == false` writes zeros.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending) : "memory");
}

// Four 8x8 bf16 matrices; lanes 8i..8i+7 give the row addresses of matrix i.
__device__ __forceinline__ void ldmatrix_x4(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p))
               : "memory");
}
__device__ __forceinline__ void ldmatrix_x4_trans(std::uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_addr(p))
               : "memory");
}

template <int kD>
__global__ void __launch_bounds__(kThreads)
    prefill_bf16_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                        const __nv_bfloat16* __restrict__ v_cache, __nv_bfloat16* __restrict__ out, SeqArgs sa,
                        int q_heads, int kv_heads, float scale) {
  constexpr int kStride = kD + kPad;
  constexpr int kTile = kKeys * kStride;  // elements of one K or V tile
  constexpr int kDTiles = kD / 8;         // n8 tiles of the output
  constexpr int kDSteps = kD / 16;        // k16 steps of Q K^T
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* kv_s = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [stage][K, V][kKeys][kStride]

  const int seq = static_cast<int>(blockIdx.z);
  const int head = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * kRows;
  const int q_base = sa.cu_q[seq];
  const int n = sa.cu_q[seq + 1] - q_base;
  if (row0 >= n) return;
  const int start = sa.q_start[seq];
  const int kvh = head / (q_heads / kv_heads);
  const int kv_end = start + min(row0 + kRows, n);  // keys this CTA's rows can see
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % 32;
  const int warp = tid / 32;
  const int g = lane >> 2;
  const int t = lane & 3;
  const std::int64_t q_row_stride = static_cast<std::int64_t>(q_heads) * kD;
  const std::int64_t kv_row_stride = static_cast<std::int64_t>(kv_heads) * kD;

  // K and V tile loads: 16-byte chunks, rows past kv_end are zero-filled.
  auto load_tile = [&](int kt, int stage) {
    __nv_bfloat16* ks = kv_s + stage * 2 * kTile;
    __nv_bfloat16* vs = ks + kTile;
    for (int i = tid; i < kKeys * kD / 8; i += kThreads) {
      const int r = i / (kD / 8);
      const int c = (i % (kD / 8)) * 8;
      const bool ok = kt + r < kv_end;
      const std::int64_t off =
          ok ? slot_of(sa, seq, kt + r) * kv_row_stride + static_cast<std::int64_t>(kvh) * kD + c : 0;
      cp_async16(ks + r * kStride + c, k_cache + off, ok);
      cp_async16(vs + r * kStride + c, v_cache + off, ok);
    }
  };
  const int tiles = (kv_end + kKeys - 1) / kKeys;
  load_tile(0, 0);
  cp_async_commit();

  // This warp's 16 rows: Q fragments in registers (rows past the chunk are zero).
  const int warp_row0 = row0 + warp * 16;
  const bool warp_active = warp_row0 < n;
  const int warp_last_pos = start + min(warp_row0 + 15, n - 1);
  std::uint32_t qf[kDSteps][4];
  {
    const int r0 = warp_row0 + g;
    const int r1 = r0 + 8;
    auto ld = [&](int r, int c) -> std::uint32_t {
      return r < n ? *reinterpret_cast<const std::uint32_t*>(q + (q_base + r) * q_row_stride +
                                                             static_cast<std::int64_t>(head) * kD + c)
                   : 0u;
    };
#pragma unroll
    for (int kk = 0; kk < kDSteps; ++kk) {
      qf[kk][0] = ld(r0, kk * 16 + t * 2);
      qf[kk][1] = ld(r1, kk * 16 + t * 2);
      qf[kk][2] = ld(r0, kk * 16 + 8 + t * 2);
      qf[kk][3] = ld(r1, kk * 16 + 8 + t * 2);
    }
  }

  const int pos0 = start + warp_row0 + g;  // this thread's rows: pos0 and pos0 + 8
  const int pos1 = pos0 + 8;
  float m_run[2] = {-INFINITY, -INFINITY};
  float l_run[2] = {0.0f, 0.0f};  // per-thread partial sums; reduced over the 4-thread group at the end
  float o[kDTiles][4] = {};
  const float scale_log2 = scale * kLog2e;

  for (int i = 0; i < tiles; ++i) {
    const int kt = i * kKeys;
    if (i + 1 < tiles) {
      load_tile(kt + kKeys, (i + 1) % kStages);
      cp_async_commit();
      cp_async_wait<1>();  // tile i has landed, tile i + 1 may still be in flight
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    if (warp_active && kt <= warp_last_pos) {
      const __nv_bfloat16* ks = kv_s + (i % kStages) * 2 * kTile;
      const __nv_bfloat16* vs = ks + kTile;

      // S = Q K^T: 16 rows x 64 keys (8 n8 tiles); one ldmatrix.x4 gives the B operands of two n8 tiles
      float s[kKeys / 8][4] = {};
#pragma unroll
      for (int kk = 0; kk < kDSteps; ++kk) {
#pragma unroll
        for (int np = 0; np < kKeys / 16; ++np) {
          std::uint32_t b[4];
          ldmatrix_x4(b, ks + ((np * 2 + (lane >> 4)) * 8 + (lane & 7)) * kStride + kk * 16 + ((lane >> 3) & 1) * 8);
          mma_bf16(s[2 * np], qf[kk], b[0], b[1]);
          mma_bf16(s[2 * np + 1], qf[kk], b[2], b[3]);
        }
      }

      // mask, scale (log2 domain), online softmax
      float tile_max[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int nt = 0; nt < kKeys / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int key = kt + nt * 8 + t * 2 + (e & 1);
          const int pos = e < 2 ? pos0 : pos1;
          s[nt][e] = key <= pos ? s[nt][e] * scale_log2 : -INFINITY;
          tile_max[e >> 1] = fmaxf(tile_max[e >> 1], s[nt][e]);
        }
      }
      float alpha[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffu, tile_max[r], 1));
        tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffu, tile_max[r], 2));
        const float m_new = fmaxf(m_run[r], tile_max[r]);
        alpha[r] = m_new == -INFINITY ? 1.0f : exp2f(m_run[r] - m_new);
        m_run[r] = m_new;
      }
#pragma unroll
      for (int nt = 0; nt < kKeys / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float m = m_run[e >> 1];
          s[nt][e] = m == -INFINITY ? 0.0f : exp2f(s[nt][e] - m);
        }
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int nt = 0; nt < kKeys / 8; ++nt) sum += s[nt][2 * r] + s[nt][2 * r + 1];
        l_run[r] = l_run[r] * alpha[r] + sum;
      }
#pragma unroll
      for (int dt = 0; dt < kDTiles; ++dt) {
        o[dt][0] *= alpha[0];
        o[dt][1] *= alpha[0];
        o[dt][2] *= alpha[1];
        o[dt][3] *= alpha[1];
      }

      // O += P V: P's accumulator tiles 2kk and 2kk+1 form the A operand of k-step kk; one
      // ldmatrix.x4.trans gives the B operands of two n8 output tiles
#pragma unroll
      for (int kk = 0; kk < kKeys / 16; ++kk) {
        std::uint32_t a[4];
        a[0] = pack_bf16(s[2 * kk][0], s[2 * kk][1]);
        a[1] = pack_bf16(s[2 * kk][2], s[2 * kk][3]);
        a[2] = pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
        a[3] = pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
        for (int dp = 0; dp < kDTiles / 2; ++dp) {
          std::uint32_t b[4];
          ldmatrix_x4_trans(b,
                            vs + (kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kStride + (dp * 2 + (lane >> 4)) * 8);
          mma_bf16(o[2 * dp], a, b[0], b[1]);
          mma_bf16(o[2 * dp + 1], a, b[2], b[3]);
        }
      }
    }
    __syncthreads();  // everyone is done with this stage before the next prefetch overwrites it
  }

  // normalize and write
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l_run[r] += __shfl_xor_sync(0xffffffffu, l_run[r], 1);
    l_run[r] += __shfl_xor_sync(0xffffffffu, l_run[r], 2);
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = warp_row0 + g + 8 * r;
    if (row >= n) continue;
    __nv_bfloat16* dst = out + (q_base + row) * q_row_stride + static_cast<std::int64_t>(head) * kD;
    const float inv = 1.0f / l_run[r];
#pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + dt * 8 + t * 2) =
          __floats2bfloat162_rn(o[dt][2 * r] * inv, o[dt][2 * r + 1] * inv);
    }
  }
}

// fp32: one warp per (query row, query head); lanes hold head_dim / 32 values.
template <int kD>
__global__ void prefill_fp32_kernel(const float* __restrict__ q, const float* __restrict__ k_cache,
                                    const float* __restrict__ v_cache, float* __restrict__ out, SeqArgs sa, int seqs,
                                    int total_rows, int q_heads, int kv_heads, float scale) {
  constexpr int kPer = kD / 32;
  const std::int64_t w = (static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = static_cast<int>(threadIdx.x) % 32;
  if (w >= static_cast<std::int64_t>(total_rows) * q_heads) return;
  const int row = static_cast<int>(w / q_heads);
  const int head = static_cast<int>(w % q_heads);
  int seq = 0;
  while (seq + 1 < seqs && sa.cu_q[seq + 1] <= row) ++seq;
  const int pos = sa.q_start[seq] + (row - sa.cu_q[seq]);
  const int kvh = head / (q_heads / kv_heads);
  float qv[kPer];
  float acc[kPer] = {};
  for (int j = 0; j < kPer; ++j) qv[j] = q[(static_cast<std::int64_t>(row) * q_heads + head) * kD + lane * kPer + j];
  float m = -INFINITY;
  float l = 0.0f;
  for (int key = 0; key <= pos; ++key) {
    const std::int64_t off = slot_of(sa, seq, key) * kv_heads * kD + static_cast<std::int64_t>(kvh) * kD + lane * kPer;
    float dot = 0.0f;
    for (int j = 0; j < kPer; ++j) dot += qv[j] * k_cache[off + j];
    const float sc = warp_sum(dot) * scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = expf(m - m_new);
    const float p = expf(sc - m_new);
    l = l * alpha + p;
    for (int j = 0; j < kPer; ++j) acc[j] = acc[j] * alpha + p * v_cache[off + j];
    m = m_new;
  }
  for (int j = 0; j < kPer; ++j)
    out[(static_cast<std::int64_t>(row) * q_heads + head) * kD + lane * kPer + j] = acc[j] / l;
}

at::Tensor prefill_attention(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
                             const at::Tensor& block_tables, const at::Tensor& cu_q, const at::Tensor& q_start,
                             std::int64_t max_q_len, double scale) {
  for (const at::Tensor* x : {&q, &k_cache, &v_cache, &block_tables, &cu_q, &q_start}) {
    FORGE_CHECK_INPUT(*x);
  }
  TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes(),
              "prefill_attention: q (rows, q_heads, head_dim), caches (num_blocks, block_size, kv_heads, head_dim)");
  TORCH_CHECK(q.scalar_type() == k_cache.scalar_type() && q.scalar_type() == v_cache.scalar_type(),
              "prefill_attention: dtype mismatch");
  TORCH_CHECK(
      block_tables.scalar_type() == at::kInt && cu_q.scalar_type() == at::kInt && q_start.scalar_type() == at::kInt,
      "prefill_attention: block_tables, cu_q and q_start must be int32");
  const int seqs = static_cast<int>(q_start.numel());
  TORCH_CHECK(cu_q.numel() == seqs + 1 && block_tables.dim() == 2 && block_tables.size(0) == seqs,
              "prefill_attention: cu_q (seqs + 1,), block_tables (seqs, max_blocks)");
  const int rows = static_cast<int>(q.size(0));
  const int q_heads = static_cast<int>(q.size(1));
  const int d = static_cast<int>(q.size(2));
  const int kv_heads = static_cast<int>(k_cache.size(2));
  TORCH_CHECK(k_cache.size(3) == d && q_heads % kv_heads == 0, "prefill_attention: head shape mismatch");
  at::Tensor out = at::empty_like(q);
  if (rows == 0 || seqs == 0) return out;
  const SeqArgs sa{block_tables.data_ptr<std::int32_t>(), cu_q.data_ptr<std::int32_t>(),
                   q_start.data_ptr<std::int32_t>(), static_cast<int>(block_tables.size(1)),
                   static_cast<int>(k_cache.size(1))};
  auto stream = at::cuda::getCurrentCUDAStream();
  const auto fscale = static_cast<float>(scale);
  if (q.scalar_type() == at::kBFloat16) {
    const dim3 grid(static_cast<unsigned>((max_q_len + kRows - 1) / kRows), static_cast<unsigned>(q_heads),
                    static_cast<unsigned>(seqs));
    auto launch = [&](auto kernel, int head_dim) {
      const size_t smem = static_cast<size_t>(kStages) * 2 * kKeys * (head_dim + kPad) * sizeof(__nv_bfloat16);
      C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      kernel<<<grid, kThreads, smem, stream>>>(ptr<__nv_bfloat16>(q), ptr<__nv_bfloat16>(k_cache),
                                               ptr<__nv_bfloat16>(v_cache), ptr<__nv_bfloat16>(out), sa, q_heads,
                                               kv_heads, fscale);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (d == 128) {
      launch(prefill_bf16_kernel<128>, 128);
    } else if (d == 64) {
      launch(prefill_bf16_kernel<64>, 64);
    } else {
      TORCH_CHECK(false, "prefill_attention: head_dim must be 64 or 128");
    }
  } else if (q.scalar_type() == at::kFloat) {
    const std::int64_t warps = static_cast<std::int64_t>(rows) * q_heads;
    const auto blocks = static_cast<unsigned>((warps * 32 + 255) / 256);
    auto launch = [&](auto kernel) {
      kernel<<<blocks, 256, 0, stream>>>(q.data_ptr<float>(), k_cache.data_ptr<float>(), v_cache.data_ptr<float>(),
                                         out.data_ptr<float>(), sa, seqs, rows, q_heads, kv_heads, fscale);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    if (d == 128) {
      launch(prefill_fp32_kernel<128>);
    } else if (d == 64) {
      launch(prefill_fp32_kernel<64>);
    } else {
      TORCH_CHECK(false, "prefill_attention: head_dim must be 64 or 128");
    }
  } else {
    TORCH_CHECK(false, "prefill_attention: float32 or bfloat16");
  }
  return out;
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("prefill_attention", &forge::ops::prefill_attention); }
