// Threads: the request queue (many producers, one consumer), the event ring (one producer, one consumer)
// and an engine loop that ties them to the scheduler. These are the tests TSan runs for data races.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "forge/event_ring.hpp"
#include "forge/kv_cache.hpp"
#include "forge/request_queue.hpp"
#include "forge/scheduler.hpp"

namespace {

using namespace std::chrono_literals;
using forge::Event;
using forge::EventKind;
using forge::EventRing;
using forge::RequestQueue;

TEST(RequestQueue, ManyProducersKeepPerProducerOrderAndLoseNothing) {
  constexpr int kProducers = 4;
  constexpr int kPerProducer = 5000;
  RequestQueue<std::pair<int, int>> q;
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&q, p] {
      for (int i = 0; i < kPerProducer; ++i) ASSERT_TRUE(q.push({p, i}));
    });
  }
  std::vector<int> next(kProducers, 0);
  int received = 0;
  while (received < kProducers * kPerProducer) {
    for (const auto& [p, i] : q.drain(10ms)) {
      ASSERT_EQ(i, next[static_cast<std::size_t>(p)]) << "producer " << p;
      ++next[static_cast<std::size_t>(p)];
      ++received;
    }
  }
  for (auto& t : producers) t.join();
  EXPECT_EQ(q.size(), 0U);
}

TEST(RequestQueue, CloseWakesTheConsumerAndRefusesPushes) {
  RequestQueue<int> q;
  ASSERT_TRUE(q.push(1));
  std::thread closer([&q] {
    std::this_thread::sleep_for(20ms);
    q.close();
  });
  EXPECT_EQ(q.drain(1s), (std::vector<int>{1}));  // already there: returns at once
  const auto t0 = std::chrono::steady_clock::now();
  EXPECT_TRUE(q.drain(10s).empty());  // woken by close(), not by the 10 s timeout
  EXPECT_LT(std::chrono::steady_clock::now() - t0, 5s);
  closer.join();
  EXPECT_FALSE(q.push(2));
}

TEST(EventRing, SpscKeepsOrderAndCountsDrops) {
  EventRing ring(1024);
  constexpr std::int64_t kEvents = 200'000;
  std::atomic<bool> done{false};
  std::thread producer([&] {
    for (std::int64_t i = 0; i < kEvents; ++i) ring.push(Event{i, EventKind::kStep, i, 0, 0});
    done.store(true, std::memory_order_release);
  });
  std::vector<Event> got;
  std::int64_t last = -1;
  std::size_t received = 0;
  for (;;) {
    const bool finished = done.load(std::memory_order_acquire);
    got.clear();
    ring.drain(got, 256);
    for (const auto& e : got) {
      ASSERT_GT(e.t_us, last);          // in order (gaps are drops)
      ASSERT_EQ(e.request_id, e.t_us);  // no torn slot
      last = e.t_us;
    }
    received += got.size();
    if (finished && got.empty()) break;
  }
  producer.join();
  EXPECT_EQ(received + ring.dropped(), static_cast<std::uint64_t>(kEvents));
  EXPECT_EQ(ring.pushed(), received);
}

TEST(EventRing, FullRingDropsNewEventsWithoutBlocking) {
  EventRing ring(3);  // rounds up to 4
  EXPECT_EQ(ring.capacity(), 4U);
  for (int i = 0; i < 6; ++i) ring.push(Event{i, EventKind::kStep, -1, 0, 0});
  EXPECT_EQ(ring.dropped(), 2U);
  std::vector<Event> out;
  EXPECT_EQ(ring.drain(out), 4U);
  EXPECT_EQ(out.front().t_us, 0);
  EXPECT_EQ(out.back().t_us, 3);
}

// An engine loop like the server's: API threads submit and cancel through the queue; the loop drains it,
// steps the scheduler with a fake model and records events; a reader thread drains the event ring.
struct Submit {
  forge::Request req;
};
struct Cancel {
  std::int64_t id;
};
using Command = std::variant<Submit, Cancel>;

TEST(EngineLoop, ThreadsSubmitCancelAndEverythingDrains) {
  forge::KVCacheManager kv(256, 16, true, nullptr);
  forge::Scheduler sched(kv, forge::SchedulerConfig{512, 32, 200}, nullptr);
  RequestQueue<Command> inbox;
  EventRing events(1 << 16);
  constexpr int kClients = 4;
  constexpr int kPerClient = 100;
  std::atomic<int> clients_done{0};

  std::vector<std::thread> clients;
  for (int c = 0; c < kClients; ++c) {
    clients.emplace_back([&, c] {
      for (int i = 0; i < kPerClient; ++i) {
        const std::int64_t id = c * 1000 + i;
        forge::Request r;
        r.id = id;
        for (int k = 0; k < 20 + (i % 7) * 30; ++k) r.tokens.push_back(2 + (k % 5) + (c == 0 ? 0 : k % 3));
        r.prompt_len = static_cast<std::int64_t>(r.tokens.size());
        r.max_tokens = 8 + i % 24;
        r.lane = i % 3 == 0 ? forge::Lane::kBatch : forge::Lane::kInteractive;
        r.stop_ids = {1};
        inbox.push(Submit{std::move(r)});
        if (i % 9 == 0) inbox.push(Cancel{id});
        std::this_thread::sleep_for(50us);
      }
      clients_done.fetch_add(1);
    });
  }

  std::atomic<bool> loop_done{false};
  std::vector<Event> seen;
  std::thread reader([&] {
    while (!loop_done.load(std::memory_order_acquire)) {
      events.drain(seen);
      std::this_thread::sleep_for(100us);
    }
    events.drain(seen);
  });

  std::int64_t now = 0;
  std::int64_t finished = 0;
  std::int64_t cancelled = 0;
  std::unordered_map<std::int64_t, int> produced;
  for (int guard = 0; guard < 1'000'000; ++guard) {
    const bool all_in = clients_done.load() == kClients;
    for (auto& cmd : inbox.drain(sched.has_work() ? 0ms : 1ms)) {
      if (auto* s = std::get_if<Submit>(&cmd)) {
        s->req.arrival_ms = now;
        const std::int64_t id = s->req.id;
        sched.add(std::move(s->req));
        events.push(Event{now * 1000, EventKind::kQueued, id, 0, 0});
      } else {
        const std::int64_t id = std::get<Cancel>(cmd).id;
        if (sched.has_request(id) && sched.request(id).status != forge::Status::kFinished) {
          sched.cancel(id);
          ++cancelled;
          events.push(Event{now * 1000, EventKind::kCancelled, id, 0, 0});
        }
      }
    }
    if (sched.has_work()) {
      const auto plan = sched.schedule(now);
      std::unordered_map<std::int64_t, std::int32_t> sampled;
      for (const auto& it : plan.items) {
        events.push(Event{now * 1000, EventKind::kChunk, it.request_id, it.start, it.num_tokens});
        if (it.sample) sampled[it.request_id] = 2 + (produced[it.request_id]++ % 9);
      }
      for (const auto id : sched.update(plan, sampled)) {
        ++finished;
        events.push(Event{now * 1000, EventKind::kFinished, id, 0, 0});
      }
      now += 5;
    } else if (all_in && inbox.size() == 0) {
      break;
    }
  }
  loop_done.store(true, std::memory_order_release);
  for (auto& t : clients) t.join();
  reader.join();

  EXPECT_FALSE(sched.has_work());
  EXPECT_EQ(finished + cancelled, kClients * kPerClient);
  EXPECT_EQ(kv.num_seqs(), 0);
  EXPECT_EQ(kv.num_free(), kv.num_blocks());
  kv.check_invariants();
  ASSERT_EQ(events.dropped(), 0U);
  std::int64_t finished_events = 0;
  for (const auto& e : seen) finished_events += e.kind == EventKind::kFinished;
  EXPECT_EQ(finished_events, finished);
}

}  // namespace
