#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/gemm/kernel/gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

 
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

using namespace cute;
using Element = cutlass::bfloat16_t;
using Accumulator = float;
using Instruction = cutlass::gemm::GemmShape<16, 8, 16>;

template <typename T>
struct Identity {
  CUTLASS_HOST_DEVICE T operator()(T const& value) const { return value; }
};

 
 
 
 
 
 
 
template <typename ThreadblockShape, typename WarpShape, int Stages,
          int AlignmentOutput = 8>
struct FlowOGatedResidual {
  static constexpr int kAlignmentA = 8;
  static constexpr int kAlignmentB = 8;
  static constexpr int kAlignmentOutput = AlignmentOutput;
  static constexpr int kEpilogueStages = 1;

  using OutputTileThreadMap =
      cutlass::epilogue::threadblock::OutputTileThreadLayout<
          ThreadblockShape, WarpShape, Element, kAlignmentOutput,
          kEpilogueStages>;
  using Accum = cutlass::epilogue::threadblock::VisitorAccFetch;
  using RoundProjection = cutlass::epilogue::threadblock::VisitorCompute<
      Identity, Element, Accumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using RoundedProjection = cutlass::epilogue::threadblock::Sm80EVT<
      RoundProjection, Accum>;
  using Gate = cutlass::epilogue::threadblock::VisitorRowBroadcast<
      OutputTileThreadMap, Element,
      cute::Stride<_0, _1, std::int64_t>>;
  using MultiplyGate = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::multiplies, Element, Accumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using GatedProjection = cutlass::epilogue::threadblock::Sm80EVT<
      MultiplyGate, RoundedProjection, Gate>;
  using Residual = cutlass::epilogue::threadblock::VisitorAuxLoad<
      OutputTileThreadMap, Element,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using Add = cutlass::epilogue::threadblock::VisitorCompute<
      cutlass::plus, Element, Accumulator,
      cutlass::FloatRoundStyle::round_to_nearest>;
  using AddResidual = cutlass::epilogue::threadblock::Sm80EVT<
      Add, GatedProjection, Residual>;
  using Store = cutlass::epilogue::threadblock::VisitorAuxStore<
      OutputTileThreadMap, Element,
      cutlass::FloatRoundStyle::round_to_nearest,
      cute::Stride<std::int64_t, _1, std::int64_t>>;
  using EVT = cutlass::epilogue::threadblock::Sm80EVT<Store, AddResidual>;
  using GemmKernel =
      typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
          Element, cutlass::layout::RowMajor,
          cutlass::ComplexTransform::kNone, kAlignmentA,
          Element, cutlass::layout::ColumnMajor,
          cutlass::ComplexTransform::kNone, kAlignmentB,
          Element, cutlass::layout::RowMajor, kAlignmentOutput,
          Accumulator, Accumulator, cutlass::arch::OpClassTensorOp,
          cutlass::arch::Sm80, ThreadblockShape, WarpShape, Instruction,
          EVT, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,
          Stages, cutlass::arch::OpMultiplyAdd,
          kEpilogueStages>::GemmKernel;
  using Device = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

using FlowO0GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowO1GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowO2GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<32, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowO3GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<32, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 3>;
using FlowO4GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 3>;
using FlowO5GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowO6GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 64, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 5>;
using FlowO7GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 4>;
using FlowO8GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 128, 32>,
    cutlass::gemm::GemmShape<16, 64, 32>, 5>;
 
 
 
 
using FlowO9GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 4>;
using FlowO10GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 5>;
using FlowO11GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 6>;
using FlowO12GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 7>;
using FlowO13GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 8>;
using FlowO14GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 9>;
using FlowO15GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 10>;
using FlowO16GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 11>;
using FlowO17GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 32, 32>, 12>;
 
 
 
 
 
using FlowO18GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 5, 4>;
using FlowO19GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 7, 4>;
using FlowO20GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 9, 4>;
using FlowO21GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 11, 4>;
 
 
 
 
using FlowO22GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 4, 4>;
using FlowO23GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 6, 4>;
using FlowO24GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 32, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 8, 4>;
 
 
 
 
 
using FlowO25GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 5, 2>;
using FlowO26GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 7, 2>;
using FlowO27GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 9, 2>;
using FlowO28GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::gemm::GemmShape<16, 8, 32>, 11, 2>;
 
 
 
using FlowO29GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 64>,
    cutlass::gemm::GemmShape<16, 16, 64>, 3, 4>;
using FlowO30GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 64>,
    cutlass::gemm::GemmShape<16, 16, 64>, 4, 4>;
using FlowO31GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 64>,
    cutlass::gemm::GemmShape<16, 16, 64>, 5, 4>;
using FlowO32GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 64>,
    cutlass::gemm::GemmShape<16, 16, 64>, 6, 4>;
using FlowO33GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 64>,
    cutlass::gemm::GemmShape<16, 16, 64>, 7, 4>;
 
 
 
using FlowO34GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 6, 4>;
using FlowO35GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 8, 4>;
using FlowO36GatedResidual = FlowOGatedResidual<
    cutlass::gemm::GemmShape<16, 16, 32>,
    cutlass::gemm::GemmShape<16, 16, 32>, 10, 4>;

template <typename Configuration>
void launch(
    const torch::Tensor& input, const torch::Tensor& weight,
    const torch::Tensor& gate, const torch::Tensor& residual,
    torch::Tensor& output, cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using EVT = typename Configuration::EVT;
  constexpr int kRows = 10;
  constexpr int kColumns = 1024;
  constexpr int kWidth = 2048;
  const auto* a = reinterpret_cast<const Element*>(input.data_ptr());
  const auto* b = reinterpret_cast<const Element*>(weight.data_ptr());
  auto* gate_pointer = reinterpret_cast<Element*>(gate.data_ptr());
  auto* residual_pointer = reinterpret_cast<Element*>(residual.data_ptr());
  auto* result = reinterpret_cast<Element*>(output.data_ptr());

  typename EVT::Arguments callbacks{
      {   
          {   
              {   
                  {},   
                  {},   
              },
              {gate_pointer, Element(0),
               {_0{}, _1{}, std::int64_t(kColumns)}},
              {},
          },
          {residual_pointer, Element(0),
           {std::int64_t(kColumns), _1{},
            std::int64_t(kRows) * kColumns}},
          {},
      },
      {result,
       {std::int64_t(kColumns), _1{},
        std::int64_t(kRows) * kColumns}},
  };
  typename Device::Arguments arguments(
      cutlass::gemm::GemmUniversalMode::kGemm,
      {kRows, kColumns, kWidth}, 1, callbacks,
      a, b, nullptr, nullptr,
      std::int64_t(kRows) * kWidth,
      std::int64_t(kWidth) * kColumns, 0, 0,
      kWidth, kWidth, 0, 0);
  Device operation;
  const cutlass::Status implementable = operation.can_implement(arguments);
  TORCH_CHECK(
      implementable == cutlass::Status::kSuccess,
      "CUTLASS fused Flow O/gated residual cannot implement: ",
      cutlassGetStatusString(implementable));
  TORCH_CHECK(operation.get_workspace_size(arguments) == 0,
              "fused Flow O/gated residual unexpectedly needs workspace");
  const cutlass::Status initialized =
      operation.initialize(arguments, nullptr, stream);
  TORCH_CHECK(
      initialized == cutlass::Status::kSuccess,
      "CUTLASS fused Flow O/gated residual initialize failed: ",
      cutlassGetStatusString(initialized));
  const cutlass::Status launched = operation(stream);
  TORCH_CHECK(
      launched == cutlass::Status::kSuccess,
      "CUTLASS fused Flow O/gated residual launch failed: ",
      cutlassGetStatusString(launched));
}

}   

void cutlass_flow_o_bf16_gated_residual_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor gate,
    torch::Tensor residual, torch::Tensor output, std::int64_t variant) {
  TORCH_CHECK(
      input.is_cuda() && weight.is_cuda() && gate.is_cuda() &&
          residual.is_cuda() && output.is_cuda(),
      "fused Flow O tensors must be CUDA");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          weight.scalar_type() == torch::kBFloat16 &&
          gate.scalar_type() == torch::kBFloat16 &&
          residual.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16,
      "fused Flow O tensors must be BF16");
  TORCH_CHECK(
      input.sizes() == torch::IntArrayRef({10, 2048}) &&
          weight.sizes() == torch::IntArrayRef({1024, 2048}) &&
          gate.numel() == 1024 &&
          residual.sizes() == torch::IntArrayRef({10, 1024}) &&
          output.sizes() == torch::IntArrayRef({10, 1024}),
      "fused Flow O supports only M10 N1024 K2048");
  TORCH_CHECK(
      input.is_contiguous() && weight.is_contiguous() &&
          gate.is_contiguous() && residual.is_contiguous() &&
          output.is_contiguous(),
      "fused Flow O tensors must be contiguous");
  TORCH_CHECK(
      input.device() == weight.device() && input.device() == gate.device() &&
          input.device() == residual.device() &&
          input.device() == output.device(),
      "fused Flow O tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  switch (variant) {
    case 0:
      launch<FlowO0GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 1:
      launch<FlowO1GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 2:
      launch<FlowO2GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 3:
      launch<FlowO3GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 4:
      launch<FlowO4GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 5:
      launch<FlowO5GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 6:
      launch<FlowO6GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 7:
      launch<FlowO7GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 8:
      launch<FlowO8GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 9:
      launch<FlowO9GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 10:
      launch<FlowO10GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 11:
      launch<FlowO11GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 12:
      launch<FlowO12GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 13:
      launch<FlowO13GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 14:
      launch<FlowO14GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 15:
      launch<FlowO15GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 16:
      launch<FlowO16GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 17:
      launch<FlowO17GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 18:
      launch<FlowO18GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 19:
      launch<FlowO19GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 20:
      launch<FlowO20GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 21:
      launch<FlowO21GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 22:
      launch<FlowO22GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 23:
      launch<FlowO23GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 24:
      launch<FlowO24GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 25:
      launch<FlowO25GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 26:
      launch<FlowO26GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 27:
      launch<FlowO27GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 28:
      launch<FlowO28GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 29:
      launch<FlowO29GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 30:
      launch<FlowO30GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 31:
      launch<FlowO31GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 32:
      launch<FlowO32GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 33:
      launch<FlowO33GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 34:
      launch<FlowO34GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 35:
      launch<FlowO35GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    case 36:
      launch<FlowO36GatedResidual>(input, weight, gate, residual, output, stream);
      break;
    default:
      TORCH_CHECK(false, "unsupported fused Flow O variant: ", variant);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
