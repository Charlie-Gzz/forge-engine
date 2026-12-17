// forge._core: Python bindings for the C++ host core (nanobind).
// C++ exceptions become Python exceptions here, at the boundary (nanobind translates std exceptions).
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "forge/decision_log.hpp"
#ifdef FORGE_WITH_GRAMMAR
#include "forge/grammar.hpp"
#endif
#include "forge/hash.hpp"
#include "forge/kv_cache.hpp"
#include "forge/scheduler.hpp"

namespace nb = nanobind;

namespace {

// Python value -> log field value. bool is checked before int (bool is an int subclass in Python).
forge::FieldValue to_field(const nb::handle& v) {
  if (nb::isinstance<nb::bool_>(v)) return nb::cast<bool>(v);
  if (nb::isinstance<nb::int_>(v)) return nb::cast<std::int64_t>(v);
  if (nb::isinstance<nb::str>(v)) return nb::cast<std::string>(v);
  if (nb::isinstance<nb::list>(v) || nb::isinstance<nb::tuple>(v)) {
    std::vector<std::int64_t> out;
    for (nb::handle item : v) out.push_back(nb::cast<std::int64_t>(item));
    return out;
  }
  return nb::cast<std::string>(nb::str(v));  // anything else prints like Python's str()
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "Forge C++ host core";
  m.attr("__version__") = FORGE_VERSION;
  m.attr("ROOT_HASH") = forge::kRootHash;

  m.def(
      "block_hash",
      [](std::uint64_t parent, const std::vector<std::int32_t>& tokens) { return forge::block_hash(parent, tokens); },
      nb::arg("parent"), nb::arg("tokens"), "Chained FNV-1a hash of one full KV block.");

  nb::class_<forge::DecisionLog>(m, "DecisionLog")
      .def(nb::init<bool>(), nb::arg("enabled") = true)
      .def(
          "emit",
          [](forge::DecisionLog& log, const std::string& kind, nb::kwargs fields) {
            if (!log.enabled()) return;
            std::vector<forge::Field> out;
            out.reserve(fields.size());
            for (auto [key, value] : fields) out.emplace_back(nb::cast<std::string>(key), to_field(value));
            log.emit(kind, out);
          },
          nb::arg("kind"), nb::arg("fields"))
      .def_prop_ro("enabled", &forge::DecisionLog::enabled)
      .def_prop_ro("lines", &forge::DecisionLog::lines)
      .def("text", &forge::DecisionLog::text);

  // Same interface as forge.reference.kv.KVCacheManager, so the scheduler can use either.
  using KV = forge::KVCacheManager;
  nb::class_<KV>(m, "KVCacheManager")
      .def(nb::init<std::int32_t, std::int32_t, bool, forge::DecisionLog*>(), nb::arg("num_blocks"),
           nb::arg("block_size") = 16, nb::arg("prefix_cache") = true, nb::arg("log").none() = nb::none(),
           nb::keep_alive<1, 5>())  // the manager borrows the log: keep it alive as long as the manager
      .def_prop_ro("num_blocks", &KV::num_blocks)
      .def_prop_ro("block_size", &KV::block_size)
      .def_prop_ro("prefix_cache", &KV::prefix_cache)
      .def_prop_ro("log", [](const KV& kv) { return nb::find(kv.log()); })  // the same Python object
      .def("num_free", &KV::num_free)
      .def("num_seqs", &KV::num_seqs)
      .def("has_seq", &KV::has_seq)
      .def("blocks_needed", &KV::blocks_needed)
      .def("table", &KV::table)
      .def("lookup",
           [](KV& kv, std::int64_t seq, const std::vector<std::int32_t>& tokens) { return kv.lookup(seq, tokens); })
      .def("allocate", &KV::allocate)
      .def("commit", [](KV& kv, std::int64_t seq, const std::vector<std::int32_t>& tokens) { kv.commit(seq, tokens); })
      .def("free", &KV::free)
      .def("fork", &KV::fork)
      .def(
          "copy_on_write",
          [](KV& kv, std::int64_t seq, std::int64_t position) -> nb::object {
            const auto r = kv.copy_on_write(seq, position);
            if (r.status == KV::CowStatus::kNotNeeded) return nb::none();
            if (r.status == KV::CowStatus::kOutOfBlocks) return nb::bool_(false);
            return nb::make_tuple(r.src, r.dst);
          },
          "Returns (src, dst) to copy, None if no copy was needed, False if out of blocks.")
      .def("check_invariants", [](const KV& kv) {
        try {
          kv.check_invariants();
        } catch (const std::logic_error& e) {  // AssertionError, like the Python reference
          PyErr_SetString(PyExc_AssertionError, e.what());
          throw nb::python_error();
        }
      });

  // The C++ scheduler. forge.cpp_backend.CppScheduler wraps it in the reference Scheduler interface;
  // plans cross the boundary as plain tuples (request_id, start, num_tokens, sample).
  using Sched = forge::Scheduler;
  using ItemTuple = std::tuple<std::int64_t, std::int64_t, std::int64_t, bool>;
  nb::class_<Sched>(m, "Scheduler")
      .def(
          "__init__",
          [](Sched* self, KV& kv, std::int64_t max_batched_tokens, std::int64_t max_seqs, std::int64_t aging_ms,
             forge::DecisionLog* log) {
            new (self) Sched(kv, forge::SchedulerConfig{max_batched_tokens, max_seqs, aging_ms}, log);
          },
          nb::arg("kv"), nb::arg("max_batched_tokens"), nb::arg("max_seqs"), nb::arg("aging_ms"),
          nb::arg("log").none() = nb::none(), nb::keep_alive<1, 2>(),  // borrows the KV manager
          nb::keep_alive<1, 6>())                                      // and the log
      .def(
          "add",
          [](Sched& s, std::int64_t id, std::vector<std::int32_t> prompt, std::int64_t max_tokens, std::int32_t lane,
             std::int64_t arrival_ms, std::vector<std::int32_t> stop_ids, bool ignore_eos) {
            forge::Request r;
            r.id = id;
            r.prompt_len = static_cast<std::int64_t>(prompt.size());
            r.tokens = std::move(prompt);
            r.max_tokens = max_tokens;
            r.lane = static_cast<forge::Lane>(lane);
            r.arrival_ms = arrival_ms;
            r.stop_ids = std::move(stop_ids);
            r.ignore_eos = ignore_eos;
            s.add(std::move(r));  // std::invalid_argument -> ValueError when it can never fit
          },
          nb::arg("id"), nb::arg("prompt"), nb::arg("max_tokens"), nb::arg("lane"), nb::arg("arrival_ms"),
          nb::arg("stop_ids"), nb::arg("ignore_eos"))
      .def("cancel", &Sched::cancel)
      .def("has_work", &Sched::has_work)
      .def(
          "schedule",
          [](Sched& s, std::int64_t now_ms) {
            const forge::StepPlan plan = s.schedule(now_ms);
            std::vector<ItemTuple> items;
            items.reserve(plan.items.size());
            for (const auto& it : plan.items) items.emplace_back(it.request_id, it.start, it.num_tokens, it.sample);
            return std::make_tuple(std::move(items), plan.preempted, plan.admitted);
          },
          nb::arg("now_ms"), "Returns (items, preempted ids, admitted ids).")
      .def(
          "update",
          [](Sched& s, const std::vector<ItemTuple>& items,
             const std::unordered_map<std::int64_t, std::int32_t>& sampled) {
            forge::StepPlan plan;
            plan.items.reserve(items.size());
            for (const auto& [id, start, n, sample] : items) plan.items.push_back({id, start, n, sample});
            return s.update(plan, sampled);
          },
          nb::arg("items"), nb::arg("sampled"), "Returns the ids of the requests that finished.")
      .def(
          "state",
          [](const Sched& s, std::int64_t id) {
            const forge::Request& r = s.request(id);
            return std::make_tuple(static_cast<std::int32_t>(r.status), r.num_computed, r.cached_tokens, r.preemptions,
                                   r.num_output(), r.finish_reason);
          },
          nb::arg("id"), "(status, num_computed, cached_tokens, preemptions, num_output, finish_reason)")
      .def("forget", &Sched::forget)
      .def("has_request", &Sched::has_request)
      .def("running", [](const Sched& s) { return s.running(); })
      .def("waiting", [](const Sched& s) { return s.waiting(); })
      .def_prop_ro("step_index", &Sched::step_index)
      .def_prop_ro("num_preemptions", &Sched::num_preemptions)
      // Glass-box events as tuples (t_us, kind, request_id, a, b, step); see forge/obs/events.py.
      .def(
          "drain_events",
          [](Sched& s) {
            std::vector<forge::Event> out;
            s.events().drain(out);
            std::vector<std::tuple<std::int64_t, std::int32_t, std::int64_t, std::int64_t, std::int64_t, std::int64_t>>
                rows;
            rows.reserve(out.size());
            for (const auto& e : out)
              rows.emplace_back(e.t_us, static_cast<std::int32_t>(e.kind), e.request_id, e.a, e.b, e.step);
            return rows;
          },
          "Every event recorded since the last drain, oldest first.")
      .def_prop_ro("events_dropped", [](Sched& s) { return s.events().dropped(); });

#ifdef FORGE_WITH_GRAMMAR
  // Constrained decoding: xgrammar matchers keyed by request id; see core/include/forge/grammar.hpp.
  using Mask = nb::ndarray<std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
  m.attr("HAS_GRAMMAR") = true;
  nb::class_<forge::GrammarEngine>(m, "GrammarEngine")
      .def(nb::init<const std::vector<std::string>&, int, const std::vector<std::int32_t>&, int>(), nb::arg("vocab"),
           nb::arg("vocab_size"), nb::arg("stop_ids"), nb::arg("threads") = 4)
      .def("add", &forge::GrammarEngine::add, nb::arg("request_id"), nb::arg("kind"), nb::arg("spec"),
           nb::call_guard<nb::gil_scoped_release>())
      .def("remove", &forge::GrammarEngine::remove, nb::arg("request_id"))
      .def("__contains__", &forge::GrammarEngine::contains)
      .def("__len__", &forge::GrammarEngine::size)
      .def(
          "fill",
          [](const forge::GrammarEngine& g, const std::vector<std::int64_t>& ids, Mask out) {
            if (out.shape(0) < ids.size() || out.shape(1) != static_cast<std::size_t>(g.bitmask_words())) {
              throw std::invalid_argument("bitmask buffer has the wrong shape");
            }
            nb::gil_scoped_release release;
            g.fill(ids, out.data());
          },
          nb::arg("request_ids"), nb::arg("out"), "Write one bitmask row per request id into out[:len(ids)].")
      .def("accept", &forge::GrammarEngine::accept, nb::arg("request_id"), nb::arg("token"))
      .def("rollback", &forge::GrammarEngine::rollback, nb::arg("request_id"), nb::arg("tokens"))
      .def("terminated", &forge::GrammarEngine::terminated, nb::arg("request_id"))
      .def_prop_ro("bitmask_words", &forge::GrammarEngine::bitmask_words)
      .def_prop_ro("vocab_size", &forge::GrammarEngine::vocab_size);
#else
  m.attr("HAS_GRAMMAR") = false;
#endif
}
