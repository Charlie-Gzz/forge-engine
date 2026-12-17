// Paged KV cache manager (bookkeeping only; the KV tensors live in the model runner).
//
// A C++ port of forge/reference/kv.py that must make exactly the same decisions (level L1D: byte-identical
// decision logs). The rules, in short (full text in the Python file):
// - Free blocks are a stack; block 0 starts on top. Released uncached blocks are pushed tail first.
// - A full, computed block is registered in the prefix cache under a chained FNV-1a hash of all tokens up
//   to and including it (so the cache is a radix tree over blocks). A hit also compares the tokens.
// - A cached block nobody uses is "evictable". New blocks come from the free stack first, then evict the
//   evictable block with the smallest (last_access, -depth, id): children before parents.
// - A lookup matches at most (len(tokens) - 1) / block_size blocks (the last prompt token is recomputed).
// - Copy-on-write before writing into a block shared after fork().
//
// Ownership: blocks are indices into one vector; reference counts are explicit fields; sequences are
// keyed by id. The decision log is borrowed (not owned) and may be shared with the scheduler.
#pragma once

#include <cstdint>
#include <set>
#include <span>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "forge/decision_log.hpp"

namespace forge {

class KVCacheManager {
 public:
  enum class CowStatus { kNotNeeded, kCopied, kOutOfBlocks };
  struct CowResult {
    CowStatus status;
    std::int32_t src = -1;
    std::int32_t dst = -1;
  };

  // `log` may be null (no logging). It must outlive the manager.
  KVCacheManager(std::int32_t num_blocks, std::int32_t block_size, bool prefix_cache, DecisionLog* log);

  // ---- queries ----
  [[nodiscard]] std::int32_t num_blocks() const noexcept { return static_cast<std::int32_t>(blocks_.size()); }
  [[nodiscard]] std::int32_t block_size() const noexcept { return block_size_; }
  [[nodiscard]] bool prefix_cache() const noexcept { return prefix_cache_; }
  // Blocks a new allocation can use: truly free plus evictable cached blocks.
  [[nodiscard]] std::int32_t num_free() const noexcept;
  [[nodiscard]] std::int32_t num_seqs() const noexcept { return static_cast<std::int32_t>(seqs_.size()); }
  [[nodiscard]] bool has_seq(std::int64_t seq_id) const { return seqs_.contains(seq_id); }
  [[nodiscard]] std::int32_t blocks_needed(std::int64_t seq_id, std::int64_t total_tokens) const;
  [[nodiscard]] const std::vector<std::int32_t>& table(std::int64_t seq_id) const;
  [[nodiscard]] DecisionLog* log() const noexcept { return log_; }

  // ---- operations (same names and results as the Python reference) ----
  // Start a sequence: reuse cached prefix blocks. Returns the number of cached tokens.
  std::int64_t lookup(std::int64_t seq_id, std::span<const std::int32_t> tokens);
  // Grow the table to hold `total_tokens`. All or nothing.
  bool allocate(std::int64_t seq_id, std::int64_t total_tokens);
  // Register every newly full block of `tokens` (tokens whose KV is now computed) in the prefix cache.
  void commit(std::int64_t seq_id, std::span<const std::int32_t> tokens);
  // Release a sequence's blocks, tail first. Cached blocks stay in the cache as evictable.
  void free(std::int64_t seq_id);
  // The child shares every block of the parent.
  void fork(std::int64_t parent_id, std::int64_t child_id);
  // Before writing the token at `position`: copy its block if it is shared.
  CowResult copy_on_write(std::int64_t seq_id, std::int64_t position);

  // Throws std::logic_error if the bookkeeping is inconsistent.
  void check_invariants() const;

 private:
  struct Block {
    std::int32_t id = 0;
    std::int32_t ref_count = 0;
    bool cached = false;  // registered in the prefix cache (then `hash` and `tokens` are set)
    std::uint64_t hash = 0;
    std::vector<std::int32_t> tokens;
    std::int32_t depth = 0;  // index of this block in the table that filled it
    std::int64_t last_access = 0;
  };
  struct SeqState {
    std::vector<std::int32_t> table;
    std::vector<std::uint64_t> hashes;  // chained hashes of this sequence's full, committed blocks
  };
  // Eviction order: smallest (last_access, -depth, id) first. Keys never change while a block is evictable.
  using EvictKey = std::tuple<std::int64_t, std::int32_t, std::int32_t>;
  static EvictKey evict_key(const Block& b) noexcept { return {b.last_access, -b.depth, b.id}; }

  SeqState& seq(std::int64_t seq_id);
  const SeqState& seq(std::int64_t seq_id) const;
  void acquire(std::int32_t bid);
  std::int32_t take_block(std::vector<std::int64_t>& evicted);
  void emit(std::string_view kind, std::vector<Field> fields) const;

  std::int32_t block_size_;
  bool prefix_cache_;
  std::vector<Block> blocks_;
  std::vector<std::int32_t> free_stack_;
  std::set<EvictKey> evictable_;
  std::unordered_map<std::uint64_t, std::int32_t> cached_;  // hash -> block id
  std::unordered_map<std::int64_t, SeqState> seqs_;
  std::int64_t clock_ = 0;
  DecisionLog* log_;  // borrowed, may be null
};

}  // namespace forge
