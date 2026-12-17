# forge_ops_cutlass: the CUTLASS FP8 GEMM, compiled for sm_120a only (see ops/CMakeLists.txt).
# PyTorch's CMake appends its own -gencode flags (from TORCH_CUDA_ARCH_LIST) to CMAKE_CUDA_FLAGS; they are
# removed here, in this directory's copy of the variable, so the object holds sm_120a code and nothing else.
# CMake's regex has no escapes inside [...], so optional brackets ("code=[compute_X,sm_X]") are matched
# outside the class. Checked in build.ninja: this object's only -gencode is sm_120a.
string(REGEX REPLACE "-gencode[= ]+arch=compute_[0-9a-z]+,code=\\[?[a-z_0-9,]+\\]?" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")

add_library(forge_ops_cutlass OBJECT ../fp8_gemm_cutlass.cu)
set_target_properties(forge_ops_cutlass PROPERTIES CUDA_ARCHITECTURES OFF POSITION_INDEPENDENT_CODE ON)
target_include_directories(forge_ops_cutlass SYSTEM PRIVATE
  ${FORGE_DEPS_DIR}/cutlass/include ${FORGE_DEPS_DIR}/cutlass/tools/util/include)
target_compile_options(forge_ops_cutlass PRIVATE
  "-gencode=arch=compute_120a,code=sm_120a" --expt-relaxed-constexpr -lineinfo)
target_link_libraries(forge_ops_cutlass PRIVATE ${TORCH_LIBRARIES})
