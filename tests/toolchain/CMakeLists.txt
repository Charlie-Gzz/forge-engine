# Toolchain proofs for the dev container.
# Each target is a tiny, self-checking program; run_proofs.py builds and runs them.
cmake_minimum_required(VERSION 3.26)
project(forge_toolchain_proofs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(PROOF_CUDA "Build the CUDA, libtorch, nanobind and xgrammar proofs" ON)
set(PROOF_SANITIZE "" CACHE STRING "Sanitizer list for host-only builds, e.g. address,undefined or thread")
set(DEPS_DIR "$ENV{FORGE_DEPS_DIR}")

if(PROOF_SANITIZE)
  add_compile_options(-fsanitize=${PROOF_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer -g)
  add_link_options(-fsanitize=${PROOF_SANITIZE})
endif()

find_package(Threads REQUIRED)

# GoogleTest from the pinned source tree in the image.
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
add_subdirectory(${DEPS_DIR}/googletest ${CMAKE_BINARY_DIR}/googletest EXCLUDE_FROM_ALL)

add_executable(gtest_smoke gtest_smoke.cpp)
target_link_libraries(gtest_smoke PRIVATE GTest::gtest_main Threads::Threads)

# Deliberately buggy program: proves each sanitizer actually reports errors.
add_executable(san_canary san_canary.cpp)
target_link_libraries(san_canary PRIVATE Threads::Threads)

if(PROOF_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 20)

  add_executable(vec_add vec_add.cu)

  # The same FP8 MMA source built for the generic and the arch-specific target.
  add_executable(fp8_mma_sm120 fp8_mma.cu)
  set_property(TARGET fp8_mma_sm120 PROPERTY CUDA_ARCHITECTURES 120)
  add_executable(fp8_mma_sm120a fp8_mma.cu)
  set_property(TARGET fp8_mma_sm120a PROPERTY CUDA_ARCHITECTURES 120a)

  # nanobind module.
  find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
                  OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(nb_proof nb_proof.cpp)

  # PyTorch custom operator library (TORCH_LIBRARY), loaded with torch.ops.load_library.
  execute_process(COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
                  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
  list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX})
  find_package(Torch REQUIRED)
  add_library(torch_proof SHARED torch_op.cu)
  target_link_libraries(torch_proof PRIVATE ${TORCH_LIBRARIES})

  # xgrammar C++ core (no Python bindings).
  set(XGRAMMAR_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)
  set(XGRAMMAR_ENABLE_CPPTRACE OFF CACHE BOOL "" FORCE)
  add_subdirectory(${DEPS_DIR}/xgrammar ${CMAKE_BINARY_DIR}/xgrammar EXCLUDE_FROM_ALL)
  add_executable(xgrammar_proof xgrammar_proof.cpp)
  target_link_libraries(xgrammar_proof PRIVATE xgrammar)
endif()
