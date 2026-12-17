// forge::KVCacheManager: unit tests for each rule, plus a randomized run that checks the invariants after
// every operation (the byte-for-byte comparison with the Python reference is in tests/differential).
#include <gtest/gtest.h>

#include <cstdint>
#include <random>
#include <vector>

#include "forge/decision_log.hpp"
#include "forge/kv_cache.hpp"

namespace {

using forge::DecisionLog;
using forge::KVCacheManager;
using Tokens = std::vector<std::int32_t>;

Tokens seq_tokens(std::int32_t n, std::int32_t start = 100) {
  Tokens t;
  for (std::int32_t i = 0; i < n; ++i) t.push_back(start + i);
  return t;
}

TEST(KVCache, FreeStackStartsAtBlockZeroAndFreesTailFirst) {
  DecisionLog log;
  KVCacheManager kv(8, 4, true, &log);
  EXPECT_EQ(kv.lookup(1, seq_tokens(10)), 0);
  ASSERT_TRUE(kv.allocate(1, 10));
  EXPECT_EQ(kv.table(1), (std::vector<std::int32_t>{0, 1, 2}));
  kv.free(1);
  ASSERT_EQ(kv.lookup(2, seq_tokens(3, 900)), 0);
  ASSERT_TRUE(kv.allocate(2, 3));
  EXPECT_EQ(kv.table(2), (std::vector<std::int32_t>{0}));  // the head of the freed table is reused first
  kv.check_invariants();
  EXPECT_EQ(log.lines().at(1), "alloc seq=1 blocks=0,1,2 evicted=-");
  EXPECT_EQ(log.lines().at(2), "free seq=1 cached=- freed=2,1,0");
}

TEST(KVCache, PrefixHitSkipsTheLastPromptToken) {
  KVCacheManager kv(16, 4, true, nullptr);
  const Tokens prompt = seq_tokens(12);  // exactly 3 blocks
  kv.lookup(1, prompt);
  ASSERT_TRUE(kv.allocate(1, 12));
  kv.commit(1, prompt);
  // Same 12 tokens: only (12 - 1) / 4 = 2 blocks may hit, the last token is recomputed.
  EXPECT_EQ(kv.lookup(2, prompt), 8);
  EXPECT_EQ(kv.table(2), (std::vector<std::int32_t>{0, 1}));
  kv.check_invariants();
}

TEST(KVCache, HashHitAlsoComparesTokens) {
  KVCacheManager kv(16, 4, true, nullptr);
  kv.lookup(1, seq_tokens(9));
  ASSERT_TRUE(kv.allocate(1, 9));
  kv.commit(1, seq_tokens(9));
  Tokens other = seq_tokens(9);
  other[5] = 7;  // second block differs: only the first block may hit
  EXPECT_EQ(kv.lookup(2, other), 4);
}

TEST(KVCache, EvictsLeastRecentDeepestFirst) {
  DecisionLog log;
  KVCacheManager kv(4, 2, true, &log);
  const Tokens a = seq_tokens(5);  // 3 blocks, 2 full and committed
  kv.lookup(1, a);
  ASSERT_TRUE(kv.allocate(1, 5));
  kv.commit(1, a);
  kv.free(1);  // blocks 0 and 1 cached (evictable), block 2 freed
  EXPECT_EQ(kv.num_free(), 4);
  kv.lookup(2, seq_tokens(7, 500));
  ASSERT_TRUE(kv.allocate(2, 7));  // takes 2 and 3 from the free stack, then evicts 1 (deeper) before 0
  EXPECT_EQ(log.lines().back(), "alloc seq=2 blocks=2,3,1,0 evicted=1,0");
  kv.check_invariants();
}

TEST(KVCache, AllocateIsAllOrNothing) {
  DecisionLog log;
  KVCacheManager kv(2, 4, true, &log);
  kv.lookup(1, seq_tokens(1));
  EXPECT_FALSE(kv.allocate(1, 12));
  EXPECT_TRUE(kv.table(1).empty());
  EXPECT_EQ(log.lines().back(), "alloc_fail seq=1 need=3 free=2");
}

TEST(KVCache, ForkSharesAndCopyOnWriteSplits) {
  KVCacheManager kv(8, 4, true, nullptr);
  kv.lookup(1, seq_tokens(6));
  ASSERT_TRUE(kv.allocate(1, 6));
  kv.fork(1, 2);
  EXPECT_EQ(kv.table(2), kv.table(1));
  const auto r = kv.copy_on_write(2, 5);
  ASSERT_EQ(r.status, KVCacheManager::CowStatus::kCopied);
  EXPECT_EQ(r.src, 1);
  EXPECT_NE(kv.table(2).at(1), kv.table(1).at(1));
  EXPECT_EQ(kv.copy_on_write(2, 5).status, KVCacheManager::CowStatus::kNotNeeded);
  kv.check_invariants();
}

TEST(KVCache, Errors) {
  KVCacheManager kv(4, 4, true, nullptr);
  kv.lookup(1, seq_tokens(2));
  EXPECT_THROW(kv.lookup(1, seq_tokens(2)), std::logic_error);
  EXPECT_THROW(kv.free(9), std::out_of_range);
  EXPECT_THROW(KVCacheManager(0, 4, true, nullptr), std::invalid_argument);
}

// Random operations on a small cache (lots of eviction and sharing); invariants after every step.
TEST(KVCache, RandomizedInvariants) {
  for (std::uint32_t seed = 0; seed < 20; ++seed) {
    std::mt19937 rng(seed);
    KVCacheManager kv(24, 4, true, nullptr);
    std::vector<std::int64_t> live;
    std::vector<Tokens> toks(1000);
    std::int64_t next = 0;
    auto pick = [&](std::size_t n) { return static_cast<std::size_t>(rng() % n); };
    for (int step = 0; step < 2000; ++step) {
      const auto r = rng() % 100;
      if (r < 25 || live.empty()) {
        Tokens t;
        const auto n = 1 + rng() % 30;
        for (std::uint32_t i = 0; i < n; ++i) t.push_back(static_cast<std::int32_t>(2 + rng() % 3));
        kv.lookup(next, t);
        toks[static_cast<std::size_t>(next)] = t;
        live.push_back(next++);
      } else if (r < 55) {
        const auto s = live[pick(live.size())];
        auto& t = toks[static_cast<std::size_t>(s)];
        const auto add = 1 + rng() % 9;
        const auto before = t.size();
        for (std::uint32_t i = 0; i < add; ++i) t.push_back(static_cast<std::int32_t>(2 + rng() % 3));
        if (!kv.allocate(s, static_cast<std::int64_t>(t.size()))) t.resize(before);
      } else if (r < 70) {
        const auto s = live[pick(live.size())];
        kv.commit(s, toks[static_cast<std::size_t>(s)]);
      } else if (r < 85) {
        const auto i = pick(live.size());
        kv.free(live[i]);
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(i));
      } else if (r < 92 && next < 999) {
        const auto s = live[pick(live.size())];
        kv.fork(s, next);
        toks[static_cast<std::size_t>(next)] = toks[static_cast<std::size_t>(s)];
        live.push_back(next++);
      } else {
        const auto s = live[pick(live.size())];
        const auto& table = kv.table(s);
        if (!table.empty()) kv.copy_on_write(s, static_cast<std::int64_t>(table.size()) * 4 - 1);
      }
      ASSERT_NO_THROW(kv.check_invariants()) << "seed " << seed << " step " << step;
      if (next >= 999) break;
    }
  }
}

}  // namespace
