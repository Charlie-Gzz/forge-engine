// GrammarEngine: constrained decoding on xgrammar's C++ core, behind a small API keyed by request id.
//
// One tokenizer description and one grammar compiler (with xgrammar's compile cache) per engine; one
// matcher per constrained request. Each step the engine asks for one bitmask row per constrained request
// (bit i set = token i allowed; 32 tokens per int32 word), applies the rows to the logits on the GPU, and
// then reports the sampled token back with accept(). xgrammar's headers stay in grammar.cpp (pimpl).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace forge {

class GrammarEngine {
 public:
  // vocab: the tokenizer's tokens in id order, byte-level encoded ("Ġthe"); special tokens as "" (never
  // allowed). vocab_size: the model's (may exceed vocab.size(); the extra ids are never allowed).
  GrammarEngine(const std::vector<std::string>& vocab, int vocab_size, const std::vector<std::int32_t>& stop_ids,
                int threads = 4);
  ~GrammarEngine();
  GrammarEngine(const GrammarEngine&) = delete;
  GrammarEngine& operator=(const GrammarEngine&) = delete;

  // kind: "json_schema" (spec = the schema as JSON text) or "json_object" (spec ignored). Compiling may
  // throw std::invalid_argument for a schema xgrammar rejects.
  void add(std::int64_t request_id, const std::string& kind, const std::string& spec);
  void remove(std::int64_t request_id) noexcept;
  [[nodiscard]] bool contains(std::int64_t request_id) const noexcept;
  [[nodiscard]] std::size_t size() const noexcept;

  // One row of bitmask_words() int32 per id, written to out (rows in the order of ids).
  void fill(const std::vector<std::int64_t>& request_ids, std::int32_t* out) const;
  // False if the token is not allowed (the matcher is unchanged then).
  bool accept(std::int64_t request_id, std::int32_t token);
  void rollback(std::int64_t request_id, int tokens);
  [[nodiscard]] bool terminated(std::int64_t request_id) const;

  [[nodiscard]] int bitmask_words() const noexcept { return words_; }
  [[nodiscard]] int vocab_size() const noexcept { return vocab_size_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int vocab_size_;
  int words_;
};

}  // namespace forge
