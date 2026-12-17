# forge_ops: CUDA C++ kernels registered as PyTorch custom operators (TORCH_LIBRARY namespace "forge").
# Loaded from Python with torch.ops.load_library (see forge/ops.py). Local builds target sm_120 only.
enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "52")
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

find_package(Python 3.12 COMPONENTS Interpreter REQUIRED)
execute_process(COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
                OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
list(APPEND CMAKE_PREFIX_PATH ${TORCH_CMAKE_PREFIX})
# PyTorch's CMake ignores CMAKE_CUDA_ARCHITECTURES and picks its own list: the visible GPU, or (in a
# container started without --gpus) every architecture, including ones CUDA 13 no longer supports.
if(NOT DEFINED TORCH_CUDA_ARCH_LIST AND NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST})
  set(TORCH_CUDA_ARCH_LIST "12.0")
endif()
find_package(Torch REQUIRED)

add_library(forge_ops SHARED
  registration.cpp
  util/add_one.cu
  norm/rms_norm.cu
  rope/qk_norm_rope.cu
  act/silu_mul.cu
  attention/paged_decode.cu
  attention/prefill.cu
  gemm/fp8_gemm.cu
  sampling/sampler.cu
  sampling/speculative.cu
  sampling/bitmask.cu
)
set_target_properties(forge_ops PROPERTIES OUTPUT_NAME _ops PREFIX "")

# CUTLASS FP8 GEMM for steps above 64 rows. CUTLASS's sm_120 collectives need the arch-specific target
# sm_120a, so that one file is an object library in its own directory, built for sm_120a only. Off when the
# build has no sm_120 target (the sm_89 sanitizer build on Modal) or no pinned CUTLASS checkout.
option(FORGE_CUTLASS "Build the CUTLASS sm_120a FP8 GEMM" ON)
# The architectures actually compiled are PyTorch's -gencode flags in CMAKE_CUDA_FLAGS (from
# TORCH_CUDA_ARCH_LIST), not CMAKE_CUDA_ARCHITECTURES (CUDA 13's default, 75, when nothing sets it).
if(FORGE_CUTLASS AND CMAKE_CUDA_FLAGS MATCHES "arch=compute_120" AND EXISTS "${FORGE_DEPS_DIR}/cutlass/include/cutlass/cutlass.h")
  add_subdirectory(gemm/cutlass)
  target_sources(forge_ops PRIVATE $<TARGET_OBJECTS:forge_ops_cutlass>)
  target_compile_definitions(forge_ops PRIVATE FORGE_WITH_CUTLASS=1)
  message(STATUS "forge_ops: CUTLASS sm_120a FP8 GEMM on")
else()
  message(STATUS "forge_ops: CUTLASS FP8 GEMM off (fp8_gemm_cutlass raises; cutlass_available() is false)")
endif()
target_compile_options(forge_ops PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
target_link_libraries(forge_ops PRIVATE ${TORCH_LIBRARIES})

install(TARGETS forge_ops LIBRARY DESTINATION forge)
