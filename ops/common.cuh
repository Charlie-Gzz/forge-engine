// Helpers shared by Forge's kernels: dtype conversion, warp and block reductions, input checks.
//
// Every kernel is templated on its storage type (float or __nv_bfloat16) and does its math in fp32.
// Where the Python reference rounds an intermediate to the model dtype (for example RMSNorm casts the
// normalized value back before the weight multiply), the kernel rounds at the same point with
// `round_to<T>`, so BF16 results match the reference up to summation order.
#pragma once

#include <ATen/ATen.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace forge::ops {

template <typename T>
__device__ __forceinline__ float to_float(T x);
template <>
__device__ __forceinline__ float to_float<float>(float x) {
  return x;
}
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <>
__device__ __forceinline__ float from_float<float>(float x) {
  return x;
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

// The value a PyTorch op would produce in dtype T: fp32 math, then one rounding.
template <typename T>
__device__ __forceinline__ float round_to(float x) {
  return to_float<T>(from_float<T>(x));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

// Sum over the whole block; every thread gets the result. `scratch` needs one float per warp.
__device__ __forceinline__ float block_sum(float v, float* scratch) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int warps = (blockDim.x + 31) / 32;
  v = warp_sum(v);
  __syncthreads();  // scratch may still be read by a previous call
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = lane < warps ? scratch[lane] : 0.0f;
  return warp_sum(v);
}

__device__ __forceinline__ float block_max(float v, float* scratch) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int warps = (blockDim.x + 31) / 32;
  v = warp_max(v);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  v = lane < warps ? scratch[lane] : -INFINITY;
  return warp_max(v);
}

// Typed pointer to a tensor's data (data_ptr<T>() is not instantiated for CUDA's own bf16 type).
template <typename T>
inline T* ptr(const at::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}

}  // namespace forge::ops

// Storage types Forge's kernels accept: fp32 (golden tests) and BF16 (production).
#define FORGE_DISPATCH_FLOAT_BF16(dtype, NAME, ...)                                     \
  [&] {                                                                                 \
    if ((dtype) == at::kFloat) {                                                        \
      using scalar_t = float;                                                           \
      return __VA_ARGS__();                                                             \
    }                                                                                   \
    if ((dtype) == at::kBFloat16) {                                                     \
      using scalar_t = __nv_bfloat16;                                                   \
      return __VA_ARGS__();                                                             \
    }                                                                                   \
    TORCH_CHECK(false, NAME ": unsupported dtype ", (dtype), " (float32 or bfloat16)"); \
  }()

#define FORGE_CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define FORGE_CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define FORGE_CHECK_INPUT(x) \
  FORGE_CHECK_CUDA(x);       \
  FORGE_CHECK_CONTIGUOUS(x)
