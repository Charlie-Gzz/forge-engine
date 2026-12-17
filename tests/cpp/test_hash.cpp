#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "forge/hash.hpp"

namespace {

// Expected values computed with forge/reference/kv.py:block_hash (the Python reference).
TEST(BlockHash, MatchesPythonReference) {
  EXPECT_EQ(forge::block_hash(forge::kRootHash, std::vector<std::int32_t>{}), 0xF4ED18EBF16AA5CCULL);
  EXPECT_EQ(forge::block_hash(forge::kRootHash, std::vector<std::int32_t>{1, 2, 3, 4}), 0x58CC85C45867F1C8ULL);
  EXPECT_EQ(forge::block_hash(123456789, std::vector<std::int32_t>{151643, 0, 7}), 0x1C577E951E1B9277ULL);
}

TEST(BlockHash, NegativeTokensUseTwosComplement) {
  // Python masks with t & 0xFFFFFFFF; C++ casts to uint32. Value from the Python reference.
  EXPECT_EQ(forge::block_hash(forge::kRootHash, std::vector<std::int32_t>{-1, -100}), 0xEEF0311CDA143117ULL);
}

TEST(BlockHash, ChainDependsOnParentAndOrder) {
  const std::vector<std::int32_t> a{1, 2}, b{2, 1};
  EXPECT_NE(forge::block_hash(forge::kRootHash, a), forge::block_hash(forge::kRootHash, b));
  EXPECT_NE(forge::block_hash(1, a), forge::block_hash(2, a));
}

}  // namespace
