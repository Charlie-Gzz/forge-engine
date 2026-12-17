// Decision log: one line per scheduler or KV-cache decision, `kind key=value key=value`.
// The format is the contract between the Python reference and the C++ core (level L1D): the same
// event sequence must give byte-identical text. See forge/reference/decisions.py.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace forge {

// A field value: integer, flag (printed 1/0), text, or a list of integers (comma-joined, "-" if empty).
using FieldValue = std::variant<std::int64_t, bool, std::string, std::vector<std::int64_t>>;
using Field = std::pair<std::string, FieldValue>;

class DecisionLog {
 public:
  explicit DecisionLog(bool enabled = true) : enabled_(enabled) {}

  void emit(std::string_view kind, const std::vector<Field>& fields);

  [[nodiscard]] bool enabled() const noexcept { return enabled_; }
  [[nodiscard]] const std::vector<std::string>& lines() const noexcept { return lines_; }
  // All lines, each ending in a newline (empty string when there are none).
  [[nodiscard]] std::string text() const;

 private:
  bool enabled_;
  std::vector<std::string> lines_;
};

// One value as it appears in the log.
std::string format_value(const FieldValue& value);

}  // namespace forge
