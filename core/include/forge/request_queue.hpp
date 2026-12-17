// RequestQueue<T>: the thread-safe handoff from API threads (any number of producers) to the engine loop
// (one consumer). The engine loop drains everything that arrived since its last step in one call, and
// blocks only when it has no work: `drain(timeout)` waits up to `timeout` for the first item.
//
// A mutex and a condition variable, not a lock-free queue: a step takes milliseconds and holds the lock
// for one vector swap, so contention is negligible and the code is easy to check (TSan tests in
// tests/cpp/test_concurrency.cpp).
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

namespace forge {

template <typename T>
class RequestQueue {
 public:
  // Returns false (and drops the item) if the queue was closed.
  bool push(T item) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (closed_) return false;
      items_.push_back(std::move(item));
    }
    cv_.notify_one();
    return true;
  }

  // Everything queued so far, in push order; waits up to `timeout` if the queue is empty.
  // Returns an empty vector on timeout or once the queue is closed and empty.
  template <typename Rep, typename Period>
  std::vector<T> drain(std::chrono::duration<Rep, Period> timeout) {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait_for(lock, timeout, [this] { return !items_.empty() || closed_; });
    std::vector<T> out;
    out.swap(items_);
    return out;
  }

  std::vector<T> drain() { return drain(std::chrono::milliseconds(0)); }

  // Wake the consumer and refuse further pushes (shutdown). Items already queued can still be drained.
  void close() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      closed_ = true;
    }
    cv_.notify_all();
  }

  [[nodiscard]] bool closed() const {
    std::lock_guard<std::mutex> lock(mu_);
    return closed_;
  }

  [[nodiscard]] std::size_t size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return items_.size();
  }

 private:
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<T> items_;
  bool closed_ = false;
};

}  // namespace forge
