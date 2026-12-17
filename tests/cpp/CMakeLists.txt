# GoogleTest suites for forge_core (host only; these also run under ASan/UBSan and TSan).
add_executable(forge_core_tests
  test_hash.cpp
  test_decision_log.cpp
  test_kv_cache.cpp
  test_scheduler.cpp
  test_concurrency.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(forge_core_tests PRIVATE forge_core forge_warnings GTest::gtest_main Threads::Threads)

include(GoogleTest)
gtest_discover_tests(forge_core_tests DISCOVERY_MODE PRE_TEST)
