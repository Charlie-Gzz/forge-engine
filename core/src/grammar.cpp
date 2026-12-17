// GrammarEngine on xgrammar (see grammar.hpp).
#include "forge/grammar.hpp"

#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace forge {

struct GrammarEngine::Impl {
  xgrammar::TokenizerInfo info;
  xgrammar::GrammarCompiler compiler;
  std::unordered_map<std::int64_t, xgrammar::GrammarMatcher> matchers;

  Impl(const std::vector<std::string>& vocab, int vocab_size, const std::vector<std::int32_t>& stop_ids, int threads)
      : info(vocab, xgrammar::VocabType::BYTE_LEVEL, vocab_size, stop_ids), compiler(info, threads) {}

  xgrammar::GrammarMatcher& get(std::int64_t id) {
    const auto it = matchers.find(id);
    if (it == matchers.end()) throw std::out_of_range("no grammar for request " + std::to_string(id));
    return it->second;
  }
};

GrammarEngine::GrammarEngine(const std::vector<std::string>& vocab, int vocab_size,
                             const std::vector<std::int32_t>& stop_ids, int threads)
    : impl_(std::make_unique<Impl>(vocab, vocab_size, stop_ids, threads)),
      vocab_size_(vocab_size),
      words_(xgrammar::GetBitmaskSize(vocab_size)) {}

GrammarEngine::~GrammarEngine() = default;

void GrammarEngine::add(std::int64_t request_id, const std::string& kind, const std::string& spec) {
  if (impl_->matchers.contains(request_id)) throw std::logic_error("request already has a grammar");
  std::optional<xgrammar::CompiledGrammar> grammar;
  try {
    if (kind == "json_schema") {
      // No free whitespace (it can loop until max_tokens); separators as Python's json.dumps writes them.
      grammar = impl_->compiler.CompileJSONSchema(spec, /*any_whitespace=*/false);
    } else if (kind == "json_object") {
      grammar = impl_->compiler.CompileBuiltinJSONGrammar();
    } else {
      throw std::invalid_argument("unknown grammar kind '" + kind + "'");
    }
  } catch (const std::invalid_argument&) {
    throw;
  } catch (const std::exception& e) {  // xgrammar reports bad schemas with its own exception types
    throw std::invalid_argument(std::string("grammar: ") + e.what());
  }
  impl_->matchers.emplace(request_id, xgrammar::GrammarMatcher(*grammar));
}

void GrammarEngine::remove(std::int64_t request_id) noexcept { impl_->matchers.erase(request_id); }

bool GrammarEngine::contains(std::int64_t request_id) const noexcept { return impl_->matchers.contains(request_id); }

std::size_t GrammarEngine::size() const noexcept { return impl_->matchers.size(); }

void GrammarEngine::fill(const std::vector<std::int64_t>& request_ids, std::int32_t* out) const {
  std::int64_t shape = words_;
  for (std::size_t r = 0; r < request_ids.size(); ++r) {
    DLTensor row{};
    row.data = out + r * static_cast<std::size_t>(words_);
    row.device = DLDevice{kDLCPU, 0};
    row.ndim = 1;
    row.dtype = DLDataType{kDLInt, 32, 1};
    row.shape = &shape;
    impl_->get(request_ids[r]).FillNextTokenBitmask(&row);
  }
}

bool GrammarEngine::accept(std::int64_t request_id, std::int32_t token) {
  return impl_->get(request_id).AcceptToken(token);
}

void GrammarEngine::rollback(std::int64_t request_id, int tokens) { impl_->get(request_id).Rollback(tokens); }

bool GrammarEngine::terminated(std::int64_t request_id) const { return impl_->get(request_id).IsTerminated(); }

}  // namespace forge
