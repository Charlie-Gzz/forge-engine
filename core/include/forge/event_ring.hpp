// EventRing: a fixed-size single-producer / single-consumer ring of engine events for the glass box.
//
// The engine loop (producer) records what happened to each request (queued, admitted, chunk run,
// preempted, cache hit, finished) without locks or allocation; a drain thread (consumer) copies events
// out. When the ring is full, new events are dropped and counted, never blocking the engine: a slow
// reader can lose detail but cannot slow down serving. Capacity is rounded up to a power of two.
//
// Memory ordering: the producer writes the slot, then publishes `head_` with release; the consumer
// reads `head_` with acquire, so it sees the slot's contents. Symmetrically for `tail_`.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace forge {

// What the scheduler records (forge/reference/scheduler.py records the same, see forge/obs/events.py):
//   kQueued     a = prompt tokens, b = lane                 kAdmitted  a = cached tokens, b = preemptions so far
//   kChunk      a = start position, b = tokens this step    kPreempted a = tokens lost, b = 0 lane / 1 memory
//   kFinished   a = output tokens, b = 0 stop / 1 length    kCancelled (no fields)
//   kStep       a = tokens planned, b = items (request_id -1; closes the step's scheduling)
//   kWait       the head of the queue was not admitted: a = 0 token budget / 1 seats / 2 blocks / 3 memory
//               preemption this step, b = running requests
// kCacheHit is reserved (the cached share travels with kAdmitted).
enum class EventKind : std::int32_t {
  kQueued = 0,
  kAdmitted = 1,
  kChunk = 2,
  kPreempted = 3,
  kCacheHit = 4,
  kFinished = 5,
  kCancelled = 6,
  kStep = 7,
  kWait = 8,
};

struct Event {
  std::int64_t t_us = 0;  // engine clock, microseconds
  EventKind kind = EventKind::kStep;
  std::int64_t request_id = -1;
  std::int64_t a = 0;     // kind-specific, see above
  std::int64_t b = 0;     // kind-specific, see above
  std::int64_t step = 0;  // scheduler step the event belongs to
};

class EventRing {
 public:
  explicit EventRing(std::size_t capacity) : slots_(round_up(capacity)), mask_(slots_.size() - 1) {}

  // Producer only. Returns false if the ring was full (the event is dropped and counted).
  bool push(const Event& e) noexcept {
    const std::uint64_t head = head_.load(std::memory_order_relaxed);
    if (head - tail_.load(std::memory_order_acquire) == slots_.size()) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    slots_[head & mask_] = e;
    head_.store(head + 1, std::memory_order_release);
    return true;
  }

  // Consumer only. Appends up to `max` events to `out`; returns how many.
  std::size_t drain(std::vector<Event>& out, std::size_t max = SIZE_MAX) {
    const std::uint64_t tail = tail_.load(std::memory_order_relaxed);
    const std::uint64_t head = head_.load(std::memory_order_acquire);
    const std::uint64_t n = std::min<std::uint64_t>(head - tail, max);
    for (std::uint64_t i = 0; i < n; ++i) out.push_back(slots_[(tail + i) & mask_]);
    tail_.store(tail + n, std::memory_order_release);
    return static_cast<std::size_t>(n);
  }

  [[nodiscard]] std::size_t capacity() const noexcept { return slots_.size(); }
  [[nodiscard]] std::uint64_t dropped() const noexcept { return dropped_.load(std::memory_order_relaxed); }
  [[nodiscard]] std::uint64_t pushed() const noexcept { return head_.load(std::memory_order_acquire); }

 private:
  static std::size_t round_up(std::size_t n) {
    std::size_t p = 2;
    while (p < n) p <<= 1;
    return p;
  }

  std::vector<Event> slots_;
  std::size_t mask_;
  // On separate cache lines so the producer and the consumer don't invalidate each other's line.
  alignas(64) std::atomic<std::uint64_t> head_{0};  // next slot to write (producer)
  alignas(64) std::atomic<std::uint64_t> tail_{0};  // next slot to read (consumer)
  alignas(64) std::atomic<std::uint64_t> dropped_{0};
};

}  // namespace forge
