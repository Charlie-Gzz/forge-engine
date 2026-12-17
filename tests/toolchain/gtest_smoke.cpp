// GoogleTest proof. Run plain, under ASan+UBSan, and under TSan: all must pass with no reports.
#include <gtest/gtest.h>

#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

TEST(Smoke, VectorSum) {
  std::vector<int> v(100);
  std::iota(v.begin(), v.end(), 1);
  EXPECT_EQ(std::accumulate(v.begin(), v.end(), 0), 5050);
}

TEST(Smoke, UniquePtrOwnership) {
  auto p = std::make_unique<std::vector<int>>(10, 7);
  auto q = std::move(p);
  EXPECT_EQ(p, nullptr);
  EXPECT_EQ(q->size(), 10u);
}

TEST(Smoke, MutexCounterAcrossThreads) {
  int counter = 0;
  std::mutex mu;
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t) {
    threads.emplace_back([&] {
      for (int i = 0; i < 10000; ++i) {
        std::lock_guard<std::mutex> lock(mu);
        ++counter;
      }
    });
  }
  for (auto& th : threads) th.join();
  EXPECT_EQ(counter, 40000);
}
