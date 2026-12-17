#include "forge/scheduler.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace forge {

std::int64_t StepPlan::num_tokens() const noexcept {
  std::int64_t n = 0;
  for (const auto& it : items) n += it.num_tokens;
  return n;
}

Scheduler::Scheduler(KVCacheManager& kv, SchedulerConfig config, DecisionLog* log)
    : kv_(kv), cfg_(config), log_(log != nullptr ? log : kv.log()) {}

void Scheduler::emit(std::string_view kind, std::vector<Field> fields) const {
  if (log_ != nullptr && log_->enabled()) log_->emit(kind, fields);
}

void Scheduler::record(EventKind kind, std::int64_t request_id, std::int64_t a, std::int64_t b) noexcept {
  events_.push(Event{now_ms_ * 1000, kind, request_id, a, b, step_index_});
}

Request& Scheduler::get(std::int64_t id) {
  const auto it = requests_.find(id);
  if (it == requests_.end()) throw std::out_of_range("unknown request " + std::to_string(id));
  return it->second;
}

const Request& Scheduler::request(std::int64_t request_id) const {
  const auto it = requests_.find(request_id);
  if (it == requests_.end()) throw std::out_of_range("unknown request " + std::to_string(request_id));
  return it->second;
}

std::vector<std::int64_t> Scheduler::request_ids() const {
  std::vector<std::int64_t> ids;
  ids.reserve(requests_.size());
  for (const auto& [id, r] : requests_) ids.push_back(id);
  std::sort(ids.begin(), ids.end());
  return ids;
}

void Scheduler::forget(std::int64_t request_id) {
  const auto it = requests_.find(request_id);
  if (it == requests_.end()) return;
  if (it->second.status == Status::kWaiting || it->second.status == Status::kRunning)
    throw std::logic_error("cannot forget live request " + std::to_string(request_id));
  requests_.erase(it);
}

// ---- intake --------------------------------------------------------------------------------------
void Scheduler::add(Request req) {
  if (requests_.contains(req.id)) throw std::logic_error("duplicate request id " + std::to_string(req.id));
  const std::int64_t need = req.prompt_len + req.max_tokens;
  const std::int64_t capacity = std::int64_t{kv_.num_blocks()} * kv_.block_size();
  if (need > capacity) {
    emit("reject", {{"req", req.id}, {"need", need}, {"capacity", capacity}});
    throw std::invalid_argument("request " + std::to_string(req.id) + " needs " + std::to_string(need) +
                                " tokens of KV cache; capacity is " + std::to_string(capacity));
  }
  const std::int64_t id = req.id;
  now_ms_ = std::max(now_ms_, req.arrival_ms);
  record(EventKind::kQueued, id, req.prompt_len, static_cast<std::int32_t>(req.lane));
  emit("arrive", {{"req", id},
                  {"lane", std::int64_t{static_cast<std::int32_t>(req.lane)}},
                  {"prompt", req.prompt_len},
                  {"max_tokens", req.max_tokens}});
  requests_.emplace(id, std::move(req));
  waiting_.push_back(id);
}

void Scheduler::cancel(std::int64_t request_id) {
  const auto it = requests_.find(request_id);
  if (it == requests_.end()) return;
  Request& r = it->second;
  if (r.status == Status::kFinished || r.status == Status::kCancelled) return;
  if (const auto pos = std::find(running_.begin(), running_.end(), request_id); pos != running_.end()) {
    running_.erase(pos);
    kv_.free(request_id);
  } else {
    waiting_.erase(std::find(waiting_.begin(), waiting_.end(), request_id));
  }
  r.status = Status::kCancelled;
  r.finish_reason = "cancelled";
  record(EventKind::kCancelled, request_id);
  emit("cancel", {{"req", request_id}});
}

// ---- priority ------------------------------------------------------------------------------------
std::int32_t Scheduler::rank(const Request& r, std::int64_t now_ms) const noexcept {
  return (r.lane == Lane::kInteractive || now_ms - r.arrival_ms >= cfg_.aging_ms) ? 0 : 1;
}

Scheduler::Key Scheduler::key(std::int64_t id, std::int64_t now_ms) const {
  const Request& r = request(id);
  return {rank(r, now_ms), r.arrival_ms, r.id};
}

void Scheduler::sort_by_priority(std::vector<std::int64_t>& ids, std::int64_t now_ms) const {
  // Keys are unique (they end in the id), so this order is total and matches Python's stable sort.
  std::sort(ids.begin(), ids.end(), [&](std::int64_t a, std::int64_t b) { return key(a, now_ms) < key(b, now_ms); });
}

StepItem Scheduler::item(const Request& r, std::int64_t n) const noexcept {
  return {r.id, r.num_computed, n, r.num_computed + n == r.num_tokens()};
}

void Scheduler::preempt(Request& r, const char* reason) {
  record(EventKind::kPreempted, r.id, r.num_computed, std::string_view(reason) == "lane" ? 0 : 1);
  kv_.free(r.id);
  r.num_computed = 0;
  r.cached_tokens = 0;
  r.status = Status::kWaiting;
  ++r.preemptions;
  ++num_preemptions_;
  waiting_.push_back(r.id);
  emit("preempt", {{"req", r.id}, {"reason", std::string(reason)}});
}

// ---- one step ------------------------------------------------------------------------------------
StepPlan Scheduler::schedule(std::int64_t now_ms) {
  ++step_index_;
  now_ms_ = now_ms;
  emit("step", {{"n", step_index_},
                {"now", now_ms},
                {"running", static_cast<std::int64_t>(running_.size())},
                {"waiting", static_cast<std::int64_t>(waiting_.size())}});
  sort_by_priority(running_, now_ms);
  sort_by_priority(waiting_, now_ms);
  StepPlan plan;
  std::int64_t budget = cfg_.max_batched_tokens;
  const std::int64_t bs = kv_.block_size();

  // Rule 0: lane preemption for the first waiting request.
  if (!waiting_.empty() && rank(get(waiting_.front()), now_ms) == 0) {
    const Request& head = get(waiting_.front());
    const std::int64_t need = (std::min(head.num_tokens() - head.num_computed, budget) + bs - 1) / bs;
    while (need > kv_.num_free() && !running_.empty() && rank(get(running_.back()), now_ms) == 1) {
      const std::int64_t victim = running_.back();
      running_.pop_back();
      preempt(get(victim), "lane");
      plan.preempted.push_back(victim);
    }
  }

  // Rule 1: running requests.
  bool memory_preempted = false;
  std::size_t i = 0;
  while (i < running_.size() && budget > 0) {
    Request& r = get(running_[i]);
    const std::int64_t n = std::min(r.num_tokens() - r.num_computed, budget);
    while (!kv_.allocate(r.id, r.num_computed + n)) {
      const std::int64_t victim = running_.back();
      running_.pop_back();
      preempt(get(victim), "memory");
      plan.preempted.push_back(victim);
      memory_preempted = true;
      if (victim == r.id) break;
    }
    if (r.status != Status::kRunning) break;  // the request preempted itself; everything after it is gone
    plan.items.push_back(item(r, n));
    budget -= n;
    ++i;
  }

  // Rule 2: admit waiting requests.
  std::int64_t wait_reason = 3;  // memory preemption this step: no admission at all
  if (!memory_preempted) {
    while (true) {
      if (waiting_.empty()) break;
      if (budget <= 0) {
        wait_reason = 0;
        break;
      }
      if (static_cast<std::int64_t>(running_.size()) >= cfg_.max_seqs) {
        wait_reason = 1;
        break;
      }
      Request& r = get(waiting_.front());
      r.cached_tokens = kv_.lookup(r.id, r.tokens);
      r.num_computed = r.cached_tokens;
      const std::int64_t n = std::min(r.num_tokens() - r.num_computed, budget);
      if (!kv_.allocate(r.id, r.num_computed + n)) {
        kv_.free(r.id);
        r.num_computed = 0;
        r.cached_tokens = 0;
        wait_reason = 2;
        break;
      }
      waiting_.erase(waiting_.begin());
      r.status = Status::kRunning;
      running_.push_back(r.id);
      plan.admitted.push_back(r.id);
      record(EventKind::kAdmitted, r.id, r.cached_tokens, r.preemptions);
      emit("admit", {{"req", r.id}, {"cached", r.cached_tokens}, {"resumed", r.preemptions > 0}});
      plan.items.push_back(item(r, n));
      budget -= n;
    }
  }
  if (!waiting_.empty()) {
    record(EventKind::kWait, waiting_.front(), wait_reason, static_cast<std::int64_t>(running_.size()));
  }

  for (const auto& it : plan.items) {
    record(EventKind::kChunk, it.request_id, it.start, it.num_tokens);
    emit("run", {{"req", it.request_id}, {"start", it.start}, {"n", it.num_tokens}, {"sample", it.sample}});
  }
  record(EventKind::kStep, -1, plan.num_tokens(), static_cast<std::int64_t>(plan.items.size()));
  return plan;
}

std::vector<std::int64_t> Scheduler::update(const StepPlan& plan,
                                            const std::unordered_map<std::int64_t, std::int32_t>& sampled) {
  std::vector<std::int64_t> finished;
  for (const auto& it : plan.items) {
    Request& r = get(it.request_id);
    if (r.status != Status::kRunning) continue;  // cancelled while the step ran
    r.num_computed += it.num_tokens;
    kv_.commit(r.id, std::span<const std::int32_t>(r.tokens).first(static_cast<std::size_t>(r.num_computed)));
    if (!it.sample) continue;
    const auto s = sampled.find(r.id);
    if (s == sampled.end()) throw std::invalid_argument("no sampled token for request " + std::to_string(r.id));
    const std::int32_t token = s->second;
    r.tokens.push_back(token);
    const char* reason = nullptr;
    if (!r.ignore_eos && std::find(r.stop_ids.begin(), r.stop_ids.end(), token) != r.stop_ids.end()) {
      reason = "stop";
    } else if (r.num_output() >= r.max_tokens) {
      reason = "length";
    }
    if (reason != nullptr) {
      running_.erase(std::find(running_.begin(), running_.end(), r.id));
      kv_.free(r.id);
      r.status = Status::kFinished;
      r.finish_reason = reason;
      record(EventKind::kFinished, r.id, r.num_output(), std::string_view(reason) == "stop" ? 0 : 1);
      emit("finish", {{"req", r.id}, {"reason", std::string(reason)}, {"tokens", r.num_output()}});
      finished.push_back(r.id);
    }
  }
  return finished;
}

}  // namespace forge
