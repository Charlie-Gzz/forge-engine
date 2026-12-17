#include "forge/decision_log.hpp"

#include <type_traits>

namespace forge {

std::string format_value(const FieldValue& value) {
  return std::visit(
      [](const auto& v) -> std::string {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, bool>) {
          return v ? "1" : "0";
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
          return std::to_string(v);
        } else if constexpr (std::is_same_v<T, std::string>) {
          return v;
        } else {
          if (v.empty()) return "-";
          std::string out;
          for (std::size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out += ',';
            out += std::to_string(v[i]);
          }
          return out;
        }
      },
      value);
}

void DecisionLog::emit(std::string_view kind, const std::vector<Field>& fields) {
  if (!enabled_) return;
  std::string line(kind);
  for (const auto& [key, value] : fields) {
    line += ' ';
    line += key;
    line += '=';
    line += format_value(value);
  }
  lines_.push_back(std::move(line));
}

std::string DecisionLog::text() const {
  std::string out;
  for (const auto& line : lines_) {
    out += line;
    out += '\n';
  }
  return out;
}

}  // namespace forge
