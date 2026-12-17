// FP8 GEMM for prefill-sized steps (more than 64 rows), built from CUTLASS's sm_120 collectives.
//
// out (m, n) bf16 = sa[m] * sw[n] * (a (m, k) e4m3 @ w (n, k)^T e4m3), accumulated in fp32: the same
// math as FP8Linear's torch._scaled_mm path, one scale per token and one per output channel.
//
// CUTLASS pieces: the sm_120 mainloop (TMA loads, warp-specialized, FP8 MMA; it needs the arch-specific
// target sm_120a, so this file is built on its own, see ops/CMakeLists.txt) and an epilogue visitor tree
// (EVT) that multiplies the accumulator by a per-column scale (Sm90RowBroadcast: one value per n) and a
// per-row scale (Sm90ColBroadcast: one value per m) before the bf16 store. Both operands are K-major
// ("TN"), which is how the weights are stored and the only layout CUTLASS's sm_120 FP8 builder accepts.
//
// The decode-shaped kernel in fp8_gemm.cu stays Forge's own; this one is for large, compute-bound shapes.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_compute_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace forge::ops {
namespace {

using namespace cute;

using ElementA = cutlass::float_e4m3_t;
using ElementB = cutlass::float_e4m3_t;
using ElementD = cutlass::bfloat16_t;
using ElementAcc = float;
using LayoutA = cutlass::layout::RowMajor;     // a (m, k), k contiguous
using LayoutB = cutlass::layout::ColumnMajor;  // w (n, k) read as B (k, n) column-major: k contiguous
using LayoutD = cutlass::layout::RowMajor;
constexpr int kAlignAB = 16;  // elements: 16 bytes of FP8
constexpr int kAlignD = 8;    // elements: 16 bytes of bf16

using TileShape = Shape<_128, _128, _128>;
using ClusterShape = Shape<_1, _1, _1>;  // sm_120 has no multicast clusters

// D = sa[m] * (sw[n] * acc), then rounded to bf16 once.
namespace fusion = cutlass::epilogue::fusion;
using ScaleW = fusion::Sm90RowBroadcast<0, TileShape, float, float, Stride<_0, _1, _0>>;  // varies along n
using ScaleA = fusion::Sm90ColBroadcast<0, TileShape, float, float, Stride<_1, _0, _0>>;  // varies along m
using TimesW =
    fusion::Sm90EVT<fusion::Sm90Compute<cutlass::multiplies, float, float, cutlass::FloatRoundStyle::round_to_nearest>,
                    ScaleW, fusion::Sm90AccFetch>;
using Epilogue = fusion::Sm90EVT<
    fusion::Sm90Compute<cutlass::multiplies, ElementD, float, cutlass::FloatRoundStyle::round_to_nearest>, ScaleA,
    TimesW>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, float, void, LayoutD, kAlignD, ElementD, LayoutD,
    kAlignD, cutlass::epilogue::collective::EpilogueScheduleAuto, Epilogue>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, ElementA, LayoutA, kAlignAB, ElementB, LayoutB, kAlignAB,
    ElementAcc, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel =
    cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

bool aligned16(const at::Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0; }

at::Tensor fp8_gemm_cutlass(const at::Tensor& a, const at::Tensor& sa, const at::Tensor& w, const at::Tensor& sw) {
  TORCH_CHECK(a.is_cuda() && w.is_cuda() && sa.is_cuda() && sw.is_cuda(), "fp8_gemm_cutlass: CUDA tensors only");
  TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && w.scalar_type() == at::kFloat8_e4m3fn,
              "fp8_gemm_cutlass: a and w must be float8_e4m3fn");
  TORCH_CHECK(sa.scalar_type() == at::kFloat && sw.scalar_type() == at::kFloat, "fp8_gemm_cutlass: fp32 scales");
  TORCH_CHECK(a.dim() == 2 && w.dim() == 2 && a.size(1) == w.size(1), "fp8_gemm_cutlass: a (m, k), w (n, k)");
  TORCH_CHECK(a.is_contiguous() && w.is_contiguous() && sa.is_contiguous() && sw.is_contiguous(),
              "fp8_gemm_cutlass: contiguous inputs");
  const int m = static_cast<int>(a.size(0)), n = static_cast<int>(w.size(0)), k = static_cast<int>(a.size(1));
  TORCH_CHECK(sa.numel() == m && sw.numel() == n, "fp8_gemm_cutlass: sa (m,) and sw (n,)");
  TORCH_CHECK(k % kAlignAB == 0 && n % kAlignD == 0, "fp8_gemm_cutlass: k % 16 == 0 and n % 8 == 0");
  TORCH_CHECK(aligned16(a) && aligned16(w), "fp8_gemm_cutlass: a and w must be 16-byte aligned");
  at::Tensor out = at::empty({m, n}, a.options().dtype(at::kBFloat16));
  if (m == 0) return out;

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  const StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, make_shape(m, k, 1));
  const StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, make_shape(n, k, 1));
  const StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, make_shape(m, n, 1));

  const auto* sa_ptr = static_cast<const float*>(sa.data_ptr());
  const auto* sw_ptr = static_cast<const float*>(sw.data_ptr());
  // EVT arguments mirror the tree: {child arguments..., node arguments}
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {static_cast<const ElementA*>(a.data_ptr()), stride_a, static_cast<const ElementB*>(w.data_ptr()), stride_b},
      {{{sa_ptr}, {{sw_ptr}, {}, {}}, {}}, nullptr, stride_d, static_cast<ElementD*>(out.data_ptr()), stride_d}};

  Gemm gemm;
  TORCH_CHECK(gemm.can_implement(args) == cutlass::Status::kSuccess, "fp8_gemm_cutlass: shape not supported");
  const size_t workspace_bytes = Gemm::get_workspace_size(args);
  at::Tensor workspace = at::empty({static_cast<std::int64_t>(workspace_bytes)}, a.options().dtype(at::kByte));
  const auto stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(gemm.initialize(args, workspace.data_ptr(), stream) == cutlass::Status::kSuccess,
              "fp8_gemm_cutlass: initialize failed");
  TORCH_CHECK(gemm.run(stream) == cutlass::Status::kSuccess, "fp8_gemm_cutlass: launch failed");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace
}  // namespace forge::ops

TORCH_LIBRARY_IMPL(forge, CUDA, m) { m.impl("fp8_gemm_cutlass", &forge::ops::fp8_gemm_cutlass); }
