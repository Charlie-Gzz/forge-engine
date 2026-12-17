// Prefix-cache block hash: FNV-1a 64-bit, chained through the parent block's hash.
// Must equal forge/reference/kv.py:block_hash bit for bit (the decision logs print block ids chosen by it).
#pragma once

#include <cstdint>
#include <span>

namespace forge {

inline constexpr std::uint64_t kFnvOffset = 0xCBF29CE484222325ULL;
inline constexpr std::uint64_t kFnvPrime = 0x100000001B3ULL;
inline constexpr std::uint64_t kRootHash = kFnvOffset;

// Hash of one full block: FNV-1a over the parent hash (8 bytes, little-endian), then each token
// (4 bytes, little-endian).
std::uint64_t block_hash(std::uint64_t parent, std::span<const std::int32_t> tokens) noexcept;

}  // namespace forge
