# forge_core: the host-side C++ core. No CUDA, no libtorch, so it builds anywhere and runs under
# ASan/UBSan/TSan and in CPU-only CI.
add_library(forge_core STATIC
  src/decision_log.cpp
  src/hash.cpp
  src/kv_cache.cpp
  src/scheduler.cpp
)
target_include_directories(forge_core PUBLIC include)
target_link_libraries(forge_core PRIVATE forge_warnings)
target_compile_definitions(forge_core PUBLIC FORGE_VERSION="${PROJECT_VERSION}")
