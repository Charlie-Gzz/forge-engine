// Deliberately buggy program. Each mode has one bug that a sanitizer must report:
//   heap -> AddressSanitizer (heap-buffer-overflow)
//   ub   -> UndefinedBehaviorSanitizer (signed integer overflow)
//   race -> ThreadSanitizer (data race)
// run_proofs.py expects a non-zero exit and the sanitizer's report in each case.
#include <climits>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  volatile int sink = 0;
  if (std::strcmp(argv[1], "heap") == 0) {
    std::vector<int> v(4);
    int* p = v.data();
    sink = p[4];  // one past the end
  } else if (std::strcmp(argv[1], "ub") == 0) {
    volatile int x = INT_MAX;
    sink = x + 1;  // signed overflow
  } else if (std::strcmp(argv[1], "race") == 0) {
    int shared = 0;
    std::thread a([&] { for (int i = 0; i < 100000; ++i) ++shared; });
    std::thread b([&] { for (int i = 0; i < 100000; ++i) ++shared; });
    a.join();
    b.join();
    sink = shared;
  }
  std::printf("canary finished without a report (%d)\n", int(sink));
  return 0;
}
