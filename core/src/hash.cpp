#include "forge/hash.hpp"

namespace forge {
namespace {

constexpr std::uint64_t fnv_bytes(std::uint64_t h, std::uint64_t value, int num_bytes) noexcept {
  for (int i = 0; i < num_bytes; ++i) {
    h ^= (value >> (8 * i)) & 0xFFU;  // little-endian byte order, independent of the host
    h *= kFnvPrime;                   // unsigned overflow wraps: the same as Python's & MASK64
  }
  return h;
}

}  // namespace

std::uint64_t block_hash(std::uint64_t parent, std::span<const std::int32_t> tokens) noexcept {
  std::uint64_t h = fnv_bytes(kFnvOffset, parent, 8);
  for (const std::int32_t t : tokens) {
    h = fnv_bytes(h, static_cast<std::uint32_t>(t), 4);  // two's complement, as Python's t & 0xFFFFFFFF
  }
  return h;
}

}  // namespace forge
