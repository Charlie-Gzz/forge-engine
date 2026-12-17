#include "forge/kv_cache.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "forge/hash.hpp"

namespace forge {
namespace {

using Ints = std::vector<std::int64_t>;

Ints to_ints(const std::vector<std::int32_t>& v) { return Ints(v.begin(), v.end()); }

void require(bool ok, const std::string& what) {
  if (!ok) throw std::logic_error(what);
}

}  // namespace

KVCacheManager::KVCacheManager(std::int32_t num_blocks, std::int32_t block_size, bool prefix_cache, DecisionLog* log)
    : block_size_(block_size), prefix_cache_(prefix_cache), log_(log) {
  if (num_blocks <= 0 || block_size <= 0) throw std::invalid_argument("num_blocks and block_size must be positive");
  blocks_.resize(static_cast<std::size_t>(num_blocks));
  for (std::int32_t i = 0; i < num_blocks; ++i) blocks_[static_cast<std::size_t>(i)].id = i;
  free_stack_.reserve(blocks_.size());
  for (std::int32_t i = num_blocks - 1; i >= 0; --i) free_stack_.push_back(i);  // block 0 on top
}

std::int32_t KVCacheManager::num_free() const noexcept {
  return static_cast<std::int32_t>(free_stack_.size() + evictable_.size());
}

std::int32_t KVCacheManager::blocks_needed(std::int64_t seq_id, std::int64_t total_tokens) const {
  const auto it = seqs_.find(seq_id);
  const std::int64_t have = it == seqs_.end() ? 0 : static_cast<std::int64_t>(it->second.table.size());
  const std::int64_t blocks = (total_tokens + block_size_ - 1) / block_size_;
  return static_cast<std::int32_t>(std::max<std::int64_t>(0, blocks - have));
}

const std::vector<std::int32_t>& KVCacheManager::table(std::int64_t seq_id) const { return seq(seq_id).table; }

KVCacheManager::SeqState& KVCacheManager::seq(std::int64_t seq_id) {
  const auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) throw std::out_of_range("unknown sequence " + std::to_string(seq_id));
  return it->second;
}

const KVCacheManager::SeqState& KVCacheManager::seq(std::int64_t seq_id) const {
  const auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) throw std::out_of_range("unknown sequence " + std::to_string(seq_id));
  return it->second;
}

void KVCacheManager::emit(std::string_view kind, std::vector<Field> fields) const {
  if (log_ != nullptr) log_->emit(kind, fields);
}

std::int64_t KVCacheManager::lookup(std::int64_t seq_id, std::span<const std::int32_t> tokens) {
  require(!seqs_.contains(seq_id), "sequence " + std::to_string(seq_id) + " already has a table");
  ++clock_;
  SeqState& state = seqs_[seq_id];
  if (prefix_cache_ && !tokens.empty()) {
    const auto bs = static_cast<std::size_t>(block_size_);
    const std::size_t max_blocks = (tokens.size() - 1) / bs;
    std::uint64_t h = kRootHash;
    for (std::size_t i = 0; i < max_blocks; ++i) {
      const auto chunk = tokens.subspan(i * bs, bs);
      h = block_hash(h, chunk);
      const auto hit = cached_.find(h);
      if (hit == cached_.end()) break;
      const Block& blk = blocks_[static_cast<std::size_t>(hit->second)];
      if (!std::equal(chunk.begin(), chunk.end(), blk.tokens.begin(), blk.tokens.end())) break;
      acquire(hit->second);
      state.table.push_back(hit->second);
      state.hashes.push_back(h);
    }
  }
  const std::int64_t cached_tokens = static_cast<std::int64_t>(state.table.size()) * block_size_;
  emit("hit", {{"seq", seq_id}, {"blocks", to_ints(state.table)}, {"tokens", cached_tokens}});
  return cached_tokens;
}

bool KVCacheManager::allocate(std::int64_t seq_id, std::int64_t total_tokens) {
  const std::int32_t need = blocks_needed(seq_id, total_tokens);
  if (need > num_free()) {
    emit("alloc_fail", {{"seq", seq_id}, {"need", std::int64_t{need}}, {"free", std::int64_t{num_free()}}});
    return false;
  }
  SeqState& state = seq(seq_id);
  Ints added, evicted;
  for (std::int32_t k = 0; k < need; ++k) {
    const std::int32_t bid = take_block(evicted);
    Block& blk = blocks_[static_cast<std::size_t>(bid)];
    blk.ref_count = 1;
    blk.depth = static_cast<std::int32_t>(state.table.size());
    blk.last_access = clock_;
    state.table.push_back(bid);
    added.push_back(bid);
  }
  if (need > 0) emit("alloc", {{"seq", seq_id}, {"blocks", added}, {"evicted", evicted}});
  return true;
}

void KVCacheManager::commit(std::int64_t seq_id, std::span<const std::int32_t> tokens) {
  if (!prefix_cache_) return;
  SeqState& state = seq(seq_id);
  const auto bs = static_cast<std::size_t>(block_size_);
  const std::size_t full = std::min(tokens.size() / bs, state.table.size());
  Ints registered;
  for (std::size_t i = state.hashes.size(); i < full; ++i) {
    const std::uint64_t parent = state.hashes.empty() ? kRootHash : state.hashes.back();
    const auto chunk = tokens.subspan(i * bs, bs);
    const std::uint64_t h = block_hash(parent, chunk);
    state.hashes.push_back(h);
    const std::int32_t bid = state.table[i];
    Block& blk = blocks_[static_cast<std::size_t>(bid)];
    if (!cached_.contains(h) && !blk.cached) {
      blk.cached = true;
      blk.hash = h;
      blk.tokens.assign(chunk.begin(), chunk.end());
      cached_.emplace(h, bid);
      registered.push_back(bid);
    }
  }
  if (!registered.empty()) emit("commit", {{"seq", seq_id}, {"blocks", registered}});
}

void KVCacheManager::free(std::int64_t seq_id) {
  ++clock_;
  const auto it = seqs_.find(seq_id);
  if (it == seqs_.end()) throw std::out_of_range("unknown sequence " + std::to_string(seq_id));
  const SeqState state = std::move(it->second);
  seqs_.erase(it);
  Ints to_cache, to_free;
  for (auto bit = state.table.rbegin(); bit != state.table.rend(); ++bit) {
    Block& blk = blocks_[static_cast<std::size_t>(*bit)];
    --blk.ref_count;
    require(blk.ref_count >= 0, "block " + std::to_string(*bit) + " ref count went negative");
    if (blk.ref_count == 0) {
      blk.last_access = clock_;
      if (blk.cached) {
        evictable_.insert(evict_key(blk));
        to_cache.push_back(*bit);
      } else {
        free_stack_.push_back(*bit);
        to_free.push_back(*bit);
      }
    }
  }
  emit("free", {{"seq", seq_id}, {"cached", to_cache}, {"freed", to_free}});
}

void KVCacheManager::fork(std::int64_t parent_id, std::int64_t child_id) {
  ++clock_;
  require(!seqs_.contains(child_id), "sequence " + std::to_string(child_id) + " already has a table");
  const SeqState parent = seq(parent_id);  // copy: inserting the child may rehash the map
  for (const std::int32_t bid : parent.table) acquire(bid);
  seqs_[child_id] = parent;
  emit("fork", {{"parent", parent_id}, {"child", child_id}, {"blocks", to_ints(parent.table)}});
}

KVCacheManager::CowResult KVCacheManager::copy_on_write(std::int64_t seq_id, std::int64_t position) {
  SeqState& state = seq(seq_id);
  const auto idx = static_cast<std::size_t>(position / block_size_);
  require(idx < state.table.size(), "copy_on_write past the end of the table");
  const std::int32_t src = state.table[idx];
  if (blocks_[static_cast<std::size_t>(src)].ref_count <= 1) return {CowStatus::kNotNeeded};
  if (num_free() == 0) {
    emit("cow_fail", {{"seq", seq_id}, {"block", std::int64_t{src}}});
    return {CowStatus::kOutOfBlocks};
  }
  Ints evicted;
  const std::int32_t dst = take_block(evicted);
  Block& d = blocks_[static_cast<std::size_t>(dst)];
  d.ref_count = 1;
  d.depth = static_cast<std::int32_t>(idx);
  d.last_access = clock_;
  --blocks_[static_cast<std::size_t>(src)].ref_count;
  state.table[idx] = dst;
  if (state.hashes.size() > idx) state.hashes.resize(idx);  // the copy is a private, unregistered block
  emit("cow", {{"seq", seq_id}, {"src", std::int64_t{src}}, {"dst", std::int64_t{dst}}, {"evicted", evicted}});
  return {CowStatus::kCopied, src, dst};
}

void KVCacheManager::acquire(std::int32_t bid) {
  Block& blk = blocks_[static_cast<std::size_t>(bid)];
  if (blk.ref_count == 0) evictable_.erase(evict_key(blk));  // before last_access changes the key
  ++blk.ref_count;
  blk.last_access = clock_;
}

std::int32_t KVCacheManager::take_block(std::vector<std::int64_t>& evicted) {
  if (!free_stack_.empty()) {
    const std::int32_t bid = free_stack_.back();
    free_stack_.pop_back();
    return bid;
  }
  require(!evictable_.empty(), "take_block with no free or evictable block");
  const std::int32_t bid = std::get<2>(*evictable_.begin());
  evictable_.erase(evictable_.begin());
  Block& blk = blocks_[static_cast<std::size_t>(bid)];
  cached_.erase(blk.hash);
  blk.cached = false;
  blk.hash = 0;
  blk.tokens.clear();
  evicted.push_back(bid);
  return bid;
}

void KVCacheManager::check_invariants() const {
  std::vector<std::int32_t> users(blocks_.size(), 0);
  for (const auto& [id, state] : seqs_) {
    std::vector<std::int32_t> sorted = state.table;
    std::sort(sorted.begin(), sorted.end());
    require(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end(), "a table lists the same block twice");
    for (const std::int32_t bid : state.table) ++users[static_cast<std::size_t>(bid)];
  }
  std::vector<char> in_free(blocks_.size(), 0);
  for (const std::int32_t bid : free_stack_) {
    require(!in_free[static_cast<std::size_t>(bid)], "a block is on the free stack twice");
    in_free[static_cast<std::size_t>(bid)] = 1;
  }
  std::size_t num_cached = 0;
  for (const Block& blk : blocks_) {
    const auto i = static_cast<std::size_t>(blk.id);
    require(blk.ref_count == users[i], "block " + std::to_string(blk.id) + ": ref count != users");
    const bool evict = evictable_.contains(evict_key(blk));
    if (blk.ref_count > 0) {
      require(!in_free[i] && !evict, "block " + std::to_string(blk.id) + " in use but also free");
    } else {
      require(static_cast<bool>(in_free[i]) != evict,
              "block " + std::to_string(blk.id) + " unused but not exactly one of free/evictable");
    }
    if (evict) require(blk.cached, "evictable block without a hash");
    if (blk.cached) {
      ++num_cached;
      const auto it = cached_.find(blk.hash);
      require(it != cached_.end() && it->second == blk.id,
              "block " + std::to_string(blk.id) + " hash not mapped to it");
    }
  }
  require(cached_.size() == num_cached, "cache map size != cached blocks");
  require(evictable_.size() + free_stack_.size() +
                  static_cast<std::size_t>(
                      std::count_if(blocks_.begin(), blocks_.end(), [](const Block& b) { return b.ref_count > 0; })) ==
              blocks_.size(),
          "free + evictable + in use != all blocks");
}

}  // namespace forge
