# Forge: one CMake project, three targets.
#   forge_core     plain C++20 static library (KV manager, scheduler, queue, events); no CUDA, no libtorch
#   forge_core_py  nanobind module exposing forge_core to Python (installed as forge._core)
#   forge_ops      CUDA C++ kernels registered as PyTorch custom operators (installed as forge/_ops.so)
# Built by scikit-build-core for `uv pip install -e .`, or directly with the presets in CMakePresets.json.
cmake_minimum_required(VERSION 3.26)
project(forge VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FORGE_BUILD_PYTHON "Build the nanobind module forge_core_py" ON)
option(FORGE_BUILD_OPS "Build the CUDA ops (needs CUDA and libtorch)" ON)
option(FORGE_BUILD_TESTS "Build the GoogleTest suites" OFF)
option(FORGE_WERROR "Treat warnings as errors" OFF)
set(FORGE_SANITIZE "" CACHE STRING "Sanitizers for host-only builds: address,undefined or thread")
set(FORGE_DEPS_DIR "$ENV{FORGE_DEPS_DIR}" CACHE PATH "Pinned C++ sources (GoogleTest, CUTLASS, xgrammar)")

if(FORGE_SANITIZE)
  if(FORGE_BUILD_OPS)
    message(FATAL_ERROR "Sanitizer builds are host-only: set FORGE_BUILD_OPS=OFF")
  endif()
  add_compile_options(-fsanitize=${FORGE_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${FORGE_SANITIZE})
endif()

# Warnings for our own C++ (not for third-party code or CUDA sources).
add_library(forge_warnings INTERFACE)
target_compile_options(forge_warnings INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${FORGE_WERROR}>>:-Werror>)

add_subdirectory(core)

if(FORGE_BUILD_PYTHON)
  add_subdirectory(core_py)
endif()

if(FORGE_BUILD_OPS)
  add_subdirectory(ops)
endif()

if(FORGE_BUILD_TESTS)
  enable_testing()
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  if(FORGE_DEPS_DIR AND EXISTS "${FORGE_DEPS_DIR}/googletest")
    add_subdirectory(${FORGE_DEPS_DIR}/googletest ${CMAKE_BINARY_DIR}/googletest EXCLUDE_FROM_ALL)
  else()  # CI runners: same pinned tag, fetched at configure time
    include(cmake/deps.cmake)
    forge_fetch_googletest()
  endif()
  add_subdirectory(tests/cpp)
endif()
