#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "forge/decision_log.hpp"

namespace {

using forge::DecisionLog;
using forge::Field;
using Ints = std::vector<std::int64_t>;

TEST(DecisionLog, FormatsLikeThePythonReference) {
  DecisionLog log;
  log.emit("alloc", {Field{"seq", std::int64_t{3}}, Field{"blocks", Ints{4, 5, 6}}, Field{"evicted", Ints{}}});
  log.emit("admit", {Field{"req", std::int64_t{3}}, Field{"cached", std::int64_t{0}}, Field{"resumed", false}});
  log.emit("finish", {Field{"req", std::int64_t{3}}, Field{"reason", std::string{"length"}}});
  log.emit("step", {});
  EXPECT_EQ(log.text(),
            "alloc seq=3 blocks=4,5,6 evicted=-\n"
            "admit req=3 cached=0 resumed=0\n"
            "finish req=3 reason=length\n"
            "step\n");
}

TEST(DecisionLog, DisabledLogRecordsNothing) {
  DecisionLog log(false);
  log.emit("alloc", {Field{"seq", std::int64_t{1}}});
  EXPECT_TRUE(log.lines().empty());
  EXPECT_EQ(log.text(), "");
}

TEST(DecisionLog, NegativeNumbersAndFlags) {
  DecisionLog log;
  log.emit("x", {Field{"a", std::int64_t{-7}}, Field{"b", true}, Field{"c", Ints{-1, 0}}});
  EXPECT_EQ(log.lines().at(0), "x a=-7 b=1 c=-1,0");
}

}  // namespace
