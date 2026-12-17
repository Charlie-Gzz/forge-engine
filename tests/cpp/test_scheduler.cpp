// forge::Scheduler: the rules of forge/reference/scheduler.py, one test each, plus a randomized run that
// checks the invariants after every step (the byte-for-byte log comparison is in tests/differential).
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "forge/decision_log.hpp"
#include "forge/kv_cache.hpp"
#include "forge/scheduler.hpp"

namespace {

using forge::DecisionLog;
using forge::KVCacheManager;
using forge::Lane;
using forge::Request;
using forge::Scheduler;
using forge::SchedulerConfig;
using forge::Status;
using forge::StepPlan;

Request req(std::int64_t id, std::int32_t n_prompt, std::int64_t max_tokens = 4, Lane lane = Lane::kInteractive,
            std::int64_t arrival = 0, std::int32_t first = 10) {
  Request r;
  r.id = id;
  for (std::int32_t i = 0; i < n_prompt; ++i) r.tokens.push_back(first + i);
  r.prompt_len = n_prompt;
  r.max_tokens = max_tokens;
  r.lane = lane;
  r.arrival_ms = arrival;
  return r;
}

// One KV manager + scheduler, owned together (the scheduler borrows the manager and the log).
struct Fixture {
  DecisionLog log;
  KVCacheManager kv;
  Scheduler s;
  explicit Fixture(SchedulerConfig config, std::int32_t num_blocks = 64, std::int32_t block_size = 4)
      : kv(num_blocks, block_size, true, &log), s(kv, config, nullptr) {}

  StepPlan step(std::int64_t now = 0, std::int32_t token = 5) {
    StepPlan plan = s.schedule(now);
    std::unordered_map<std::int64_t, std::int32_t> sampled;
    for (const auto& it : plan.items) {
      if (it.sample) sampled[it.request_id] = token;
    }
    s.update(plan, sampled);
    return plan;
  }
};

SchedulerConfig cfg(std::int64_t budget = 2048, std::int64_t max_seqs = 64, std::int64_t aging_ms = 5000) {
  return {budget, max_seqs, aging_ms};
}

TEST(Scheduler, LongPromptIsChunkedByTheTokenBudget) {
  Fixture f(cfg(16));
  f.s.add(req(0, 40));
  std::vector<std::tuple<std::int64_t, std::int64_t, bool>> chunks;
  for (int i = 0; i < 3; ++i) {
    const auto plan = f.step();
    ASSERT_EQ(plan.items.size(), 1U);
    chunks.emplace_back(plan.items[0].start, plan.items[0].num_tokens, plan.items[0].sample);
  }
  EXPECT_EQ(chunks, (decltype(chunks){{0, 16, false}, {16, 16, false}, {32, 8, true}}));
}

TEST(Scheduler, DecodesAreScheduledBeforeNewPrefills) {
  Fixture f(cfg(8));
  f.s.add(req(0, 4));
  f.step();
  f.s.add(req(1, 30, 4, Lane::kInteractive, 1));
  const auto plan = f.step(1);
  ASSERT_EQ(plan.items.size(), 2U);
  EXPECT_EQ(plan.items[0].request_id, 0);
  EXPECT_EQ(plan.items[0].num_tokens, 1);
  EXPECT_EQ(plan.items[1].request_id, 1);
  EXPECT_EQ(plan.items[1].num_tokens, 7);
}

TEST(Scheduler, InteractiveIsAdmittedBeforeAnEarlierBatchRequest) {
  Fixture f(cfg(2048, 1));
  f.s.add(req(0, 4, 4, Lane::kBatch, 0));
  f.s.add(req(1, 4, 4, Lane::kInteractive, 10));
  EXPECT_EQ(f.step(10).admitted, (std::vector<std::int64_t>{1}));
}

TEST(Scheduler, AgingPromotesAWaitingBatchRequest) {
  Fixture f(cfg(2048, 1, 100));
  f.s.add(req(0, 4, 4, Lane::kBatch, 0));
  f.s.add(req(1, 4, 4, Lane::kInteractive, 150));
  EXPECT_EQ(f.step(150).admitted, (std::vector<std::int64_t>{0}));
}

TEST(Scheduler, LanePreemptionMakesRoomForInteractive) {
  Fixture f(cfg(2048, 64, 10'000), 6, 4);
  f.s.add(req(0, 12, 4, Lane::kBatch));
  f.step();  // the batch request holds 3 of 6 blocks
  f.s.add(req(1, 16, 4, Lane::kInteractive, 1, 500));
  const auto plan = f.step(1);
  EXPECT_EQ(plan.preempted, (std::vector<std::int64_t>{0}));
  EXPECT_EQ(plan.admitted, (std::vector<std::int64_t>{1}));
  EXPECT_EQ(f.s.request(0).status, Status::kWaiting);
  EXPECT_EQ(f.s.request(0).preemptions, 1);
  EXPECT_EQ(f.s.num_preemptions(), 1);
}

TEST(Scheduler, MemoryPreemptionTakesTheLowestPriorityAndBlocksAdmission) {
  Fixture f(cfg(2048, 64, 10'000), 4, 4);
  f.s.add(req(0, 8, 8, Lane::kInteractive, 0));  // 8 + 8 tokens: exactly the whole cache
  f.s.add(req(1, 7, 8, Lane::kInteractive, 1, 300));
  f.step(1);  // 2 + 2 blocks: the cache is full
  f.s.add(req(2, 2, 4, Lane::kInteractive, 2, 700));
  const auto plan = f.step(2);  // request 0 needs a third block: request 1 (lower priority) is preempted
  EXPECT_EQ(plan.preempted, (std::vector<std::int64_t>{1}));
  EXPECT_TRUE(plan.admitted.empty());  // nothing is admitted in a step that preempted for memory
  EXPECT_EQ(f.s.request(1).status, Status::kWaiting);
  EXPECT_EQ(f.s.request(1).num_computed, 0);
}

TEST(Scheduler, StopTokenAndLengthFinish) {
  Fixture f(cfg());
  Request a = req(0, 4, 10);
  a.stop_ids = {5};
  f.s.add(std::move(a));
  Request b = req(1, 4, 2, Lane::kInteractive, 0, 300);
  b.stop_ids = {5};
  b.ignore_eos = true;
  f.s.add(std::move(b));
  f.step(0, 5);
  EXPECT_EQ(f.s.request(0).finish_reason, "stop");
  EXPECT_EQ(f.s.request(1).status, Status::kRunning);
  f.step(0, 5);
  EXPECT_EQ(f.s.request(1).finish_reason, "length");
  EXPECT_EQ(f.s.request(1).num_output(), 2);
  EXPECT_FALSE(f.s.has_work());
  EXPECT_EQ(f.kv.num_free(), f.kv.num_blocks());
}

TEST(Scheduler, CancelFreesBlocksAndSkipsTheItemInUpdate) {
  Fixture f(cfg());
  f.s.add(req(0, 8, 10));
  const StepPlan plan = f.s.schedule(0);
  f.s.cancel(0);  // cancelled while the step "runs"
  EXPECT_TRUE(f.s.update(plan, {{0, 5}}).empty());
  EXPECT_EQ(f.s.request(0).status, Status::kCancelled);
  EXPECT_EQ(f.kv.num_free(), f.kv.num_blocks());
  f.s.forget(0);
  EXPECT_FALSE(f.s.has_request(0));
}

TEST(Scheduler, RejectsWhatCanNeverFitAndLogsIt) {
  Fixture f(cfg(), 4, 4);
  EXPECT_THROW(f.s.add(req(0, 10, 7)), std::invalid_argument);  // 17 tokens > 16
  EXPECT_FALSE(f.s.has_request(0));
  EXPECT_EQ(f.log.lines().back(), "reject req=0 need=17 capacity=16");
}

TEST(Scheduler, ForgetRefusesLiveRequests) {
  Fixture f(cfg());
  f.s.add(req(0, 4));
  EXPECT_THROW(f.s.forget(0), std::logic_error);
}

// Randomized: arrivals, steps, cancels and clock jumps; after every step the scheduler and the KV manager
// must agree (every running request has a table, no waiting one does), budgets hold, and all work drains.
TEST(Scheduler, RandomizedInvariants) {
  for (std::uint32_t seed = 0; seed < 30; ++seed) {
    Fixture f(cfg(64, 8, 3000), 48, 4);
    std::mt19937 rng(seed);
    auto pick = [&](std::int64_t lo, std::int64_t hi) {
      return std::uniform_int_distribution<std::int64_t>(lo, hi)(rng);
    };
    std::uniform_real_distribution<double> u(0, 1);
    std::int64_t now = 0;
    std::int64_t next_id = 0;
    auto check = [&](const StepPlan& plan) {
      ASSERT_LE(plan.num_tokens(), 64);
      ASSERT_LE(f.s.running().size(), 8U);
      for (const auto id : f.s.running()) ASSERT_TRUE(f.kv.has_seq(id)) << "seed " << seed;
      for (const auto id : f.s.waiting()) ASSERT_FALSE(f.kv.has_seq(id)) << "seed " << seed;
      ASSERT_EQ(f.kv.num_seqs(), static_cast<std::int32_t>(f.s.running().size()));
      f.kv.check_invariants();
    };
    for (int e = 0; e < 300; ++e) {
      const double r = u(rng);
      if (r < 0.30) {
        Request q = req(next_id, static_cast<std::int32_t>(pick(1, 80)), pick(1, 40),
                        u(rng) < 0.7 ? Lane::kInteractive : Lane::kBatch, now, static_cast<std::int32_t>(pick(2, 5)));
        q.stop_ids = {1};
        try {
          f.s.add(std::move(q));
        } catch (const std::invalid_argument&) {
        }
        ++next_id;
      } else if (r < 0.35 && next_id > 0) {
        f.s.cancel(pick(0, next_id - 1));
      } else if (r < 0.45) {
        now += pick(1, 2000);
      } else {
        check(f.step(now, static_cast<std::int32_t>(pick(1, 30))));
        now += 5;
      }
    }
    for (int i = 0; i < 5000 && f.s.has_work(); ++i) {
      check(f.step(now, 7));
      now += 5;
    }
    ASSERT_FALSE(f.s.has_work()) << "seed " << seed << " did not drain";
    ASSERT_EQ(f.kv.num_seqs(), 0);
  }
}

}  // namespace

// Glass-box events: what one request at a time sees, in the order the scheduler records it.
TEST(Scheduler, RecordsGlassBoxEventsInOrder) {
  using forge::Event;
  using forge::EventKind;
  using Row = std::tuple<std::int64_t, EventKind, std::int64_t, std::int64_t, std::int64_t, std::int64_t>;
  Fixture f(cfg(2048, 1));
  f.s.add(req(0, 4, 2));
  f.s.add(req(1, 4, 2));
  f.step(10);  // admits 0; 1 waits for a seat
  f.step(20);  // 0 decodes its second token and finishes
  f.step(30);  // admits 1
  std::vector<Event> events;
  f.s.events().drain(events);
  std::vector<Row> got;
  for (const auto& e : events) got.emplace_back(e.t_us, e.kind, e.request_id, e.a, e.b, e.step);
  const std::vector<Row> want = {
      {0, EventKind::kQueued, 0, 4, 0, 0},       {0, EventKind::kQueued, 1, 4, 0, 0},
      {10000, EventKind::kAdmitted, 0, 0, 0, 1}, {10000, EventKind::kWait, 1, 1, 1, 1},
      {10000, EventKind::kChunk, 0, 0, 4, 1},    {10000, EventKind::kStep, -1, 4, 1, 1},
      {20000, EventKind::kWait, 1, 1, 1, 2},     {20000, EventKind::kChunk, 0, 4, 1, 2},
      {20000, EventKind::kStep, -1, 1, 1, 2},    {20000, EventKind::kFinished, 0, 2, 1, 2},
      {30000, EventKind::kAdmitted, 1, 0, 0, 3}, {30000, EventKind::kChunk, 1, 0, 4, 3},
      {30000, EventKind::kStep, -1, 4, 1, 3},
  };
  EXPECT_EQ(got, want);
  EXPECT_EQ(f.s.events().dropped(), 0U);
}

TEST(Scheduler, RecordsCancelAndMemoryWait) {
  using forge::Event;
  using forge::EventKind;
  Fixture f(cfg(), /*num_blocks=*/3, /*block_size=*/4);
  f.s.add(req(0, 9, 1));  // its prompt takes all three blocks
  f.s.add(req(1, 4, 1));  // fits the cache, but no block is free this step
  f.step(5);
  f.s.cancel(1);
  std::vector<Event> events;
  f.s.events().drain(events);
  const auto has = [&](EventKind k, std::int64_t rid, std::int64_t a) {
    return std::any_of(events.begin(), events.end(),
                       [&](const Event& e) { return e.kind == k && e.request_id == rid && e.a == a; });
  };
  EXPECT_TRUE(has(EventKind::kWait, 1, 2));  // blocked on KV blocks
  EXPECT_TRUE(has(EventKind::kCancelled, 1, 0));
}
