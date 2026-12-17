// Operator schemas for the "forge" namespace. Kernels register their implementations next to their
// sources with TORCH_LIBRARY_IMPL, so this file is the one list of every op Forge adds to PyTorch.
#include <torch/library.h>

#include <cstdint>

namespace {

// Bumped whenever an op schema changes, so Python can refuse a stale build.
std::int64_t abi_version() { return 6; }

// True when the CUTLASS sm_120a FP8 GEMM was compiled in (ops/CMakeLists.txt, FORGE_CUTLASS).
#ifdef FORGE_WITH_CUTLASS
bool cutlass_available() { return true; }
#else
bool cutlass_available() { return false; }
#endif

}  // namespace

TORCH_LIBRARY(forge, m) {
  m.def("abi_version() -> int", &abi_version);
  m.def("cutlass_available() -> bool", &cutlass_available);
  // Scaffold op: y = x + 1 on the GPU. Proves the build, the registration and the CUDA path.
  m.def("add_one(Tensor x) -> Tensor");

  // Core kernels. float32 (golden tests) and bfloat16 inputs; math in fp32.
  m.def("rms_norm(Tensor x, Tensor weight, float eps) -> Tensor");
  // residual += x in place, then returns rms_norm(residual)
  m.def("fused_add_rms_norm(Tensor x, Tensor(a!) residual, Tensor weight, float eps) -> Tensor");
  // per-head RMSNorm then RoPE, in place; q (tokens, q_heads, head_dim), k (tokens, kv_heads, head_dim)
  m.def(
      "qk_norm_rope(Tensor(a!) q, Tensor(b!) k, Tensor q_weight, Tensor k_weight, Tensor positions, float theta, "
      "float eps) -> ()");
  m.def("silu_mul(Tensor gate, Tensor up) -> Tensor");
  // k_cache.view(-1, kv_heads, head_dim)[slot_mapping] = k (same for v)
  m.def("write_kv(Tensor k, Tensor v, Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor slot_mapping) -> ()");
  // one query token per sequence; int32 block_tables (seqs, max_blocks) and seq_lens (seqs,)
  m.def(
      "paged_decode_attention(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_tables, Tensor seq_lens, "
      "int max_seq_len, float scale) -> Tensor");
  // per-row temperature (0 = greedy), top_k (0 = off), top_p (1 = off), Philox seed and offset -> int64 ids
  m.def(
      "sample(Tensor logits, Tensor temperature, Tensor top_k, Tensor top_p, Tensor seeds, Tensor offsets) -> "
      "Tensor");
  // Speculative decoding (ops/sampling/speculative.cu). The sampler's filter as a distribution: fp32
  // (rows, vocab) probabilities after temperature, top-k and top-p (one-hot for temperature 0).
  m.def("filtered_probs(Tensor logits, Tensor temperature, Tensor top_k, Tensor top_p) -> Tensor");
  // one draw per row from given probabilities, Philox stream 1 (the draft's draws)
  m.def("sample_probs(Tensor probs, Tensor seeds, Tensor offsets) -> Tensor");
  // rejection sampling over each request's verified rows: cu_rows (R + 1,) int32 row offsets into
  // target_logits (request r has cu_rows[r + 1] - cu_rows[r] = n_r + 1 rows for n_r drafted tokens),
  // draft_probs (sum n_r, vocab), draft_tokens (R, max n) int64 -> (tokens (R, max n + 1) int64, -1 padded;
  // num_accepted (R,) int32)
  m.def(
      "spec_verify(Tensor target_logits, Tensor draft_probs, Tensor draft_tokens, Tensor cu_rows, "
      "Tensor temperature, Tensor top_k, Tensor top_p, Tensor seeds, Tensor offsets) -> (Tensor, Tensor)");
  // Constrained decoding (ops/sampling/bitmask.cu): logits[rows[m], i] = -inf where bit i of
  // bitmask[m] is 0 (xgrammar's layout: 32 tokens per int32 word, least significant bit first)
  m.def("apply_token_bitmask(Tensor(a!) logits, Tensor bitmask, Tensor rows) -> ()");

  // Per-token FP8 (e4m3) quantization: returns (q (rows, k) e4m3, scale (rows, 1) float32), x ~= q * scale.
  m.def("quantize_fp8_per_token(Tensor x) -> (Tensor, Tensor)");
  // decode-shaped FP8 GEMM, rows <= 64: out (m, n) bf16 = (a * sa) @ (w * sw)^T; w (n, k) e4m3, sw per output row
  m.def("fp8_gemm(Tensor a, Tensor sa, Tensor w, Tensor sw) -> Tensor");
  // the same math from CUTLASS sm_120 collectives, for any m (used above 64 rows); k % 16 == 0, n % 8 == 0
  m.def("fp8_gemm_cutlass(Tensor a, Tensor sa, Tensor w, Tensor sw) -> Tensor");
  // causal prefill over the paged cache; q rows of all sequences packed, cu_q (seqs + 1,) row offsets,
  // q_start (seqs,) position of each chunk's first token; the chunk's keys are already in the cache
  m.def(
      "prefill_attention(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_tables, Tensor cu_q, Tensor q_start, "
      "int max_q_len, float scale) -> Tensor");
}
