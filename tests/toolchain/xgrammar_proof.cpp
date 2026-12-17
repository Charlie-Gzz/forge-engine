// xgrammar C++ core proof: compile a JSON schema over a tiny hand-made vocabulary, then walk
// a valid output token by token, checking the token bitmask allows each next token and
// rejects an invalid one.
#include <dlpack/dlpack.h>
#include <xgrammar/xgrammar.h>

#include <cstdio>
#include <string>
#include <vector>

using namespace xgrammar;

int main() {
  const std::vector<std::string> vocab = {"<eos>", "{", "}", "\"", "a", ":", "1", "2", " ", "\"a\"", ","};
  const int eos = 0;
  TokenizerInfo info(vocab, VocabType::RAW, std::nullopt, std::vector<int32_t>{eos});
  GrammarCompiler compiler(info, /*max_threads=*/1);
  const std::string schema =
      R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false})";
  // Compact separators: the default follows Python's json.dumps, which puts a space after ':' and ','.
  CompiledGrammar grammar = compiler.CompileJSONSchema(
      schema, /*any_whitespace=*/false, /*indent=*/std::nullopt, std::make_pair(std::string(","), std::string(":")));
  GrammarMatcher matcher(grammar);

  const int words = GetBitmaskSize(int(vocab.size()));
  std::vector<int32_t> mask(words);
  int64_t shape = words;
  DLTensor tensor{};
  tensor.data = mask.data();
  tensor.device = DLDevice{kDLCPU, 0};
  tensor.ndim = 1;
  tensor.dtype = DLDataType{kDLInt, 32, 1};
  tensor.shape = &shape;

  auto allowed = [&](int token) { return ((mask[token / 32] >> (token % 32)) & 1) != 0; };

  // Output: {"a":1} then end of sequence.
  const std::vector<int> sequence = {1, 9, 5, 6, 2, eos};
  int failures = 0;
  for (size_t step = 0; step < sequence.size(); ++step) {
    matcher.FillNextTokenBitmask(&tensor);
    const int token = sequence[step];
    if (!allowed(token)) {
      std::printf("xgrammar: step %zu token %s not allowed\n", step, vocab[token].c_str());
      ++failures;
    }
    if (step == 0 && allowed(2)) {
      std::printf("xgrammar: '}' allowed at the start\n");
      ++failures;
    }
    if (!matcher.AcceptToken(token)) {
      std::printf("xgrammar: step %zu token %s rejected\n", step, vocab[token].c_str());
      ++failures;
    }
  }
  if (!matcher.IsTerminated()) {
    std::printf("xgrammar: matcher not terminated after <eos>\n");
    ++failures;
  }
  std::printf("xgrammar: %s\n", failures == 0 ? "OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
