// FP8 tensor-core proof: one warp runs mma.sync m16n8k32 with e4m3 inputs and fp32 accumulation.
// D (16x8, fp32) = A (16x32, e4m3, row-major) * B (32x8, e4m3, column-major).
// Inputs are small multiples of 0.5, which e4m3 holds exactly, so the result must match exactly.
// Fragment layouts follow the PTX ISA section "Matrix Fragments for mma.m16n8k32".
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

__device__ uint32_t pack4(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__global__ void mma_e4m3(const uint8_t* A, const uint8_t* B, float* D) {
  const int lane = threadIdx.x;
  const int g = lane >> 2;  // group id: row of A, column of B
  const int t = lane & 3;   // thread id in group
  uint32_t a[4], b[2];
  a[0] = pack4(A + g * 32 + t * 4);
  a[1] = pack4(A + (g + 8) * 32 + t * 4);
  a[2] = pack4(A + g * 32 + 16 + t * 4);
  a[3] = pack4(A + (g + 8) * 32 + 16 + t * 4);
  b[0] = pack4(B + g * 32 + t * 4);  // column-major: element (k, n) at B[n * 32 + k]
  b[1] = pack4(B + g * 32 + 16 + t * 4);
  float c[4] = {0.f, 0.f, 0.f, 0.f};
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  D[g * 8 + t * 2] = c[0];
  D[g * 8 + t * 2 + 1] = c[1];
  D[(g + 8) * 8 + t * 2] = c[2];
  D[(g + 8) * 8 + t * 2 + 1] = c[3];
}

int main() {
  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> pick(-4, 4);  // values -2.0 .. 2.0 in steps of 0.5
  std::vector<uint8_t> A(16 * 32), B(32 * 8);
  std::vector<float> Af(16 * 32), Bf(32 * 8);
  for (size_t i = 0; i < A.size(); ++i) {
    __nv_fp8_e4m3 v(0.5f * float(pick(rng)));
    A[i] = v.__x;
    Af[i] = float(v);
  }
  for (size_t i = 0; i < B.size(); ++i) {
    __nv_fp8_e4m3 v(0.5f * float(pick(rng)));
    B[i] = v.__x;
    Bf[i] = float(v);
  }
  uint8_t *dA, *dB;
  float* dD;
  cudaMalloc(&dA, A.size());
  cudaMalloc(&dB, B.size());
  cudaMalloc(&dD, 16 * 8 * sizeof(float));
  cudaMemcpy(dA, A.data(), A.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B.data(), B.size(), cudaMemcpyHostToDevice);
  mma_e4m3<<<1, 32>>>(dA, dB, dD);
  std::vector<float> D(16 * 8);
  cudaError_t err = cudaMemcpy(D.data(), dD, D.size() * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dD);
  if (err != cudaSuccess) {
    std::printf("fp8_mma: CUDA error %s\n", cudaGetErrorString(err));
    return 1;
  }
  int bad = 0;
  for (int m = 0; m < 16; ++m) {
    for (int n = 0; n < 8; ++n) {
      float ref = 0.f;
      for (int k = 0; k < 32; ++k) ref += Af[m * 32 + k] * Bf[n * 32 + k];
      if (D[m * 8 + n] != ref) ++bad;
    }
  }
  std::printf("fp8_mma: %s (%d of 128 outputs wrong)\n", bad == 0 ? "OK" : "FAIL", bad);
  return bad == 0 ? 0 : 1;
}
