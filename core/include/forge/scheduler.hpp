// Scheduler: continuous batching, chunked prefill, preemption by recompute, priority lanes with aging.
//
// A C++ port of forge/reference/scheduler.py that must make the same decisions (L1D: byte-identical
// decision logs). Rules per step, in order:
// 0. Lane preemption: if the first waiting request has rank 0 and its first chunk does not fit in free
//    blocks, running rank-1 requests are preempted, lowest priority first, until it fits or none are left.
// 1. Running requests, highest priority first: each gets the tokens it still has to compute, capped by the
//    token budget. If its blocks can't be allocated, the lowest-priority running request is preempted,
//    repeatedly, until the allocation succeeds or the request itself was preempted.
// 2. If nothing was preempted in rule 1: admit waiting requests, highest priority first, while there is
//    budget and room for another sequence; the first that doesn't fit stops admission (no skipping).
// Priority key: (rank, arrival_ms, id). Rank 0 = interactive or a batch request older than aging_ms.
//
// Ownership: the scheduler owns every Request by value (one map keyed by id); the running and waiting
// queues and the step plans hold ids. The KV manager and the decision log are borrowed.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "forge/decision_log.hpp"
#include "forge/event_ring.hpp"
#include "forge/kv_cache.hpp"

namespace forge {

enum class Lane : std::int32_t { kInteractive = 0, kBatch = 1 };
enum class Status : std::int32_t { kWaiting = 0, kRunning = 1, kFinished = 2, kCancelled = 3 };

struct Request {
  std::int64_t id = 0;
  std::vector<std::int32_t> tokens;  // prompt followed by the output generated so far
  std::int64_t prompt_len = 0;
  std::int64_t max_tokens = 0;
  Lane lane = Lane::kInteractive;
  std::int64_t arrival_ms = 0;
  std::vector<std::int32_t> stop_ids;
  bool ignore_eos = false;
  Status status = Status::kWaiting;
  std::int64_t num_computed = 0;   // tokens whose KV is in the cache
  std::int64_t cached_tokens = 0;  // prefix-cache hit at the last admission
  std::int32_t preemptions = 0;
  std::string finish_reason;  // empty until finished or cancelled

  [[nodiscard]] std::int64_t num_tokens() const noexcept { return static_cast<std::int64_t>(tokens.size()); }
  [[nodiscard]] std::int64_t num_output() const noexcept { return num_tokens() - prompt_len; }
};

struct StepItem {
  std::int64_t request_id;
  std::int64_t start;  // first position computed this step
  std::int64_t num_tokens;
  bool sample;  // this step ends at the request's last known token, so a new token is sampled
};

struct StepPlan {
  std::vector<StepItem> items;
  std::vector<std::int64_t> preempted;
  std::vector<std::int64_t> admitted;
  [[nodiscard]] std::int64_t num_tokens() const noexcept;
};

struct SchedulerConfig {
  std::int64_t max_batched_tokens = 2048;
  std::int64_t max_seqs = 64;
  std::int64_t aging_ms = 5000;
};

class Scheduler {
 public:
  // `log` may be null: then the KV manager's log is used (as in the Python reference).
  Scheduler(KVCacheManager& kv, SchedulerConfig config, DecisionLog* log);

  // Queue a request. Throws std::invalid_argument if it could never fit in the whole KV cache.
  void add(Request req);
  void cancel(std::int64_t request_id);
  [[nodiscard]] bool has_work() const noexcept { return !waiting_.empty() || !running_.empty(); }

  StepPlan schedule(std::int64_t now_ms);
  // Apply one step's results: `sampled` maps request id -> token for items with sample = true.
  // Returns the ids of the requests that finished in this step.
  std::vector<std::int64_t> update(const StepPlan& plan, const std::unordered_map<std::int64_t, std::int32_t>& sampled);

  [[nodiscard]] const Request& request(std::int64_t request_id) const;
  [[nodiscard]] bool has_request(std::int64_t request_id) const { return requests_.contains(request_id); }
  // Drop a finished or cancelled request (the server forgets requests once their results are sent).
  void forget(std::int64_t request_id);
  [[nodiscard]] std::vector<std::int64_t> request_ids() const;

  [[nodiscard]] const std::vector<std::int64_t>& running() const noexcept { return running_; }
  [[nodiscard]] const std::vector<std::int64_t>& waiting() const noexcept { return waiting_; }
  [[nodiscard]] std::int64_t step_index() const noexcept { return step_index_; }
  [[nodiscard]] std::int64_t num_preemptions() const noexcept { return num_preemptions_; }
  [[nodiscard]] const SchedulerConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] KVCacheManager& kv() const noexcept { return kv_; }
  [[nodiscard]] DecisionLog* log() const noexcept { return log_; }
  // Glass-box events: the scheduler is the producer; one consumer drains them.
  [[nodiscard]] EventRing& events() noexcept { return events_; }

 private:
  using Key = std::tuple<std::int32_t, std::int64_t, std::int64_t>;
  [[nodiscard]] std::int32_t rank(const Request& r, std::int64_t now_ms) const noexcept;
  [[nodiscard]] Key key(std::int64_t id, std::int64_t now_ms) const;
  void sort_by_priority(std::vector<std::int64_t>& ids, std::int64_t now_ms) const;
  StepItem item(const Request& r, std::int64_t n) const noexcept;
  void preempt(Request& r, const char* reason);
  void emit(std::string_view kind, std::vector<Field> fields) const;
  void record(EventKind kind, std::int64_t request_id, std::int64_t a = 0, std::int64_t b = 0) noexcept;
  Request& get(std::int64_t id);

  KVCacheManager& kv_;
  SchedulerConfig cfg_;
  DecisionLog* log_;
  std::unordered_map<std::int64_t, Request> requests_;
  std::vector<std::int64_t> waiting_;
  std::vector<std::int64_t> running_;
  std::int64_t step_index_ = 0;
  std::int64_t num_preemptions_ = 0;
  std::int64_t now_ms_ = 0;  // clock of the last schedule() (or add()), for event times
  EventRing events_{std::size_t{1} << 16};
};

}  // namespace forge
