#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <array>
#include <cstdint>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/layout/matrix.h"
#include "../third_party/cutlass/examples/45_dual_gemm/device/dual_gemm.h"

namespace at::cuda {
cublasHandle_t getCurrentCUDABlasHandle();
}

namespace {

constexpr int kSiglipHidden = 1152;

// The optional third output of CUTLASS's dual-GEMM example is intentionally
// disabled below.  The functor remains part of the type contract, but is never
// evaluated or stored by the StoreD2=false specialization.
struct SelectFirstBf16 {
  struct Params {};

  CUTLASS_HOST_DEVICE explicit SelectFirstBf16(Params const& = Params()) {}
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}

  CUTLASS_HOST_DEVICE cutlass::bfloat16_t operator()(
      cutlass::bfloat16_t const& first,
      cutlass::bfloat16_t const&) const {
    return first;
  }

  template <int Count>
  CUTLASS_HOST_DEVICE cutlass::Array<cutlass::bfloat16_t, Count> operator()(
      cutlass::Array<cutlass::bfloat16_t, Count> const& first,
      cutlass::Array<cutlass::bfloat16_t, Count> const&) const {
    return first;
  }
};

template <typename ThreadblockShape, typename WarpShape, int Stages>
struct SiglipDualBf16Configuration {
  using Element = cutlass::bfloat16_t;
  using OutputOp = cutlass::epilogue::thread::LinearCombination<
      Element, 8, float, float,
      cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
  using Device = cutlass::gemm::device::DualGemm<
      Element, cutlass::layout::RowMajor,
      Element, cutlass::layout::ColumnMajor,
      cutlass::layout::ColumnMajor,
      Element, cutlass::layout::RowMajor,
      float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      ThreadblockShape, WarpShape,
      cutlass::gemm::GemmShape<16, 8, 16>,
      OutputOp, OutputOp, SelectFirstBf16,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,
      Stages,
      true, true, false, false,
      8, 8, cutlass::arch::OpMultiplyAdd>;
};

using SiglipDual128x64 = SiglipDualBf16Configuration<
    cutlass::gemm::GemmShape<128, 64, 32>,
    cutlass::gemm::GemmShape<64, 32, 32>, 3>;
using SiglipDual64x64 = SiglipDualBf16Configuration<
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, 3>;

template <typename Configuration>
void launch_siglip_dual_linear(
    const torch::Tensor& input, const torch::Tensor& weight,
    const torch::Tensor& bias, torch::Tensor& output,
    cudaStream_t stream) {
  using Device = typename Configuration::Device;
  using Element = typename Configuration::Element;
  const int m = static_cast<int>(input.size(1));
  const int k = static_cast<int>(input.size(2));
  const int n = static_cast<int>(weight.size(0));
  const auto* weight_ptr = reinterpret_cast<Element const*>(weight.data_ptr());
  const auto* first_input = reinterpret_cast<Element const*>(input.data_ptr());
  const auto* second_input = first_input + static_cast<std::int64_t>(m) * k;
  (void)bias;
  auto* first_output = reinterpret_cast<Element*>(output.data_ptr());
  auto* second_output = first_output + static_cast<std::int64_t>(n) * m;

  using LayoutA = cutlass::layout::RowMajor;
  using LayoutB = cutlass::layout::ColumnMajor;
  using LayoutC = cutlass::layout::RowMajor;
  using TensorRefA = cutlass::TensorRef<Element const, LayoutA>;
  using TensorRefB = cutlass::TensorRef<Element const, LayoutB>;
  using TensorRefC = cutlass::TensorRef<Element const, LayoutC>;
  using TensorRefD = cutlass::TensorRef<Element, LayoutC>;

  // Row-major [tokens, features] is the same physical storage as the
  // column-major transposed view [features, tokens].  The two camera inputs
  // therefore become B0/B1 while a single W tile is operand A.
  TensorRefA ref_weight(weight_ptr, LayoutA(k));
  TensorRefB ref_first_input(first_input, LayoutB(k));
  TensorRefB ref_second_input(second_input, LayoutB(k));
  TensorRefC ref_zero;
  TensorRefD ref_first_output(first_output, LayoutC(m));
  TensorRefD ref_second_output(second_output, LayoutC(m));

  typename Device::Arguments arguments{
      cutlass::gemm::DualGemmMode::kGemm,
      {n, m, k},
      ref_weight,
      ref_first_input,
      ref_zero,
      ref_first_output,
      ref_second_input,
      ref_zero,
      ref_second_output,
      ref_first_output,
      {1.0f, 0.0f},
      {1.0f, 0.0f},
      {},
      1};
  Device operation;
  const auto status = operation(arguments, nullptr, stream);
  TORCH_CHECK(
      status == cutlass::Status::kSuccess,
      "SigLIP shared-weight dual BF16 GEMM failed: ",
      cutlassGetStatusString(status));
}

__global__ void fill_siglip_qkv_bias_kernel(
    const __nv_bfloat16* __restrict__ q_bias,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ v_bias,
    __nv_bfloat16* __restrict__ q_output,
    __nv_bfloat16* __restrict__ k_output,
    __nv_bfloat16* __restrict__ v_output,
    const __nv_bfloat16* q_weight,
    const __nv_bfloat16* k_weight,
    const __nv_bfloat16* v_weight,
    const __nv_bfloat16* input,
    std::uint64_t* __restrict__ pointer_workspace,
    int elements) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    pointer_workspace[0] = reinterpret_cast<std::uint64_t>(q_weight);
    pointer_workspace[1] = reinterpret_cast<std::uint64_t>(k_weight);
    pointer_workspace[2] = reinterpret_cast<std::uint64_t>(v_weight);
    pointer_workspace[3] = reinterpret_cast<std::uint64_t>(input);
    pointer_workspace[4] = reinterpret_cast<std::uint64_t>(input);
    pointer_workspace[5] = reinterpret_cast<std::uint64_t>(input);
    pointer_workspace[6] = reinterpret_cast<std::uint64_t>(q_output);
    pointer_workspace[7] = reinterpret_cast<std::uint64_t>(k_output);
    pointer_workspace[8] = reinterpret_cast<std::uint64_t>(v_output);
  }
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < elements;
       index += blockDim.x * gridDim.x) {
    const int column = index % kSiglipHidden;
    q_output[index] = q_bias[column];
    k_output[index] = k_bias[column];
    v_output[index] = v_bias[column];
  }
}

void check_bf16_cuda_contiguous(const torch::Tensor& tensor,
                                const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(tensor.scalar_type() == torch::kBFloat16,
              name, " must be BF16");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_cublas(cublasStatus_t status, const char* operation) {
  TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, operation,
              " failed with cuBLAS status ", static_cast<int>(status));
}

}  // namespace

void siglip_grouped_qkv_bf16_out_cuda(
    torch::Tensor input,
    torch::Tensor q_weight,
    torch::Tensor q_bias,
    torch::Tensor k_weight,
    torch::Tensor k_bias,
    torch::Tensor v_weight,
    torch::Tensor v_bias,
    torch::Tensor q_output,
    torch::Tensor k_output,
    torch::Tensor v_output,
    torch::Tensor pointer_workspace) {
  check_bf16_cuda_contiguous(input, "input");
  check_bf16_cuda_contiguous(q_weight, "q_weight");
  check_bf16_cuda_contiguous(k_weight, "k_weight");
  check_bf16_cuda_contiguous(v_weight, "v_weight");
  check_bf16_cuda_contiguous(q_bias, "q_bias");
  check_bf16_cuda_contiguous(k_bias, "k_bias");
  check_bf16_cuda_contiguous(v_bias, "v_bias");
  check_bf16_cuda_contiguous(q_output, "q_output");
  check_bf16_cuda_contiguous(k_output, "k_output");
  check_bf16_cuda_contiguous(v_output, "v_output");
  TORCH_CHECK(pointer_workspace.is_cuda(), "pointer_workspace must be CUDA");
  TORCH_CHECK(pointer_workspace.scalar_type() == torch::kInt64,
              "pointer_workspace must be int64");
  TORCH_CHECK(pointer_workspace.is_contiguous(),
              "pointer_workspace must be contiguous");
  TORCH_CHECK(pointer_workspace.numel() >= 9,
              "pointer_workspace must contain at least 9 elements");
  TORCH_CHECK(pointer_workspace.device() == input.device(),
              "pointer_workspace must be on the input device");

  TORCH_CHECK(input.dim() == 2 && input.size(1) == kSiglipHidden,
              "input must have shape [M, 1152]");
  const int rows = static_cast<int>(input.size(0));
  TORCH_CHECK(rows > 0, "input must have at least one row");
  for (const auto& weight : {q_weight, k_weight, v_weight}) {
    TORCH_CHECK(weight.dim() == 2 && weight.size(0) == kSiglipHidden &&
                    weight.size(1) == kSiglipHidden,
                "each weight must have shape [1152, 1152]");
    TORCH_CHECK(weight.device() == input.device(),
                "all tensors must be on the same device");
  }
  for (const auto& bias : {q_bias, k_bias, v_bias}) {
    TORCH_CHECK(bias.dim() == 1 && bias.numel() == kSiglipHidden,
                "each bias must have shape [1152]");
    TORCH_CHECK(bias.device() == input.device(),
                "all tensors must be on the same device");
  }
  for (const auto& output : {q_output, k_output, v_output}) {
    TORCH_CHECK(output.dim() == 2 && output.size(0) == rows &&
                    output.size(1) == kSiglipHidden,
                "each output must have shape [M, 1152]");
    TORCH_CHECK(output.device() == input.device(),
                "all tensors must be on the same device");
  }

  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  const int elements = rows * kSiglipHidden;
  constexpr int threads = 256;
  const int blocks = (elements + threads - 1) / threads;
  fill_siglip_qkv_bias_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q_bias.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_bias.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_bias.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(q_output.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(k_output.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(v_output.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(v_weight.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
      reinterpret_cast<std::uint64_t*>(pointer_workspace.data_ptr()),
      elements);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream");

  // Row-major X @ W^T is column-major W @ X^T. Keeping Q/K/V as three
  // independent grouped members avoids the changed reduction tree caused by
  // concatenating their N dimensions. C already contains the broadcast bias;
  // beta=1 keeps bias in the GEMM accumulation/epilogue rather than adding it
  // with a second model-visible BF16 rounding.
  const std::array<cublasOperation_t, 1> transa{CUBLAS_OP_T};
  const std::array<cublasOperation_t, 1> transb{CUBLAS_OP_N};
  const std::array<int, 1> m{kSiglipHidden};
  const std::array<int, 1> n{rows};
  const std::array<int, 1> k{kSiglipHidden};
  const std::array<int, 1> lda{kSiglipHidden};
  const std::array<int, 1> ldb{kSiglipHidden};
  const std::array<int, 1> ldc{kSiglipHidden};
  const std::array<int, 1> group_size{3};
  const std::array<float, 1> alpha{1.0f};
  const std::array<float, 1> beta{1.0f};
  // cuBLAS grouped GEMM requires the arrays of matrix pointers themselves to
  // reside on the device. They are populated by the preceding bias-fill
  // kernel so the operation remains allocation-free and graph-capturable.
  auto* pointer_base = reinterpret_cast<void**>(pointer_workspace.data_ptr());
  const auto* weights =
      reinterpret_cast<const void* const*>(pointer_workspace.data_ptr());
  const auto* inputs = reinterpret_cast<const void* const*>(
      static_cast<std::uint64_t*>(pointer_workspace.data_ptr()) + 3);
  auto* outputs = pointer_base + 6;

  check_cublas(
      cublasGemmGroupedBatchedEx(
          handle, transa.data(), transb.data(), m.data(), n.data(), k.data(),
          alpha.data(), weights, CUDA_R_16BF, lda.data(), inputs,
          CUDA_R_16BF, ldb.data(), beta.data(), outputs, CUDA_R_16BF,
          ldc.data(), 1, group_size.data(), CUBLAS_COMPUTE_32F),
      "cublasGemmGroupedBatchedEx");
}

void siglip_dual_linear_bf16_out_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor output, std::int64_t variant) {
  check_bf16_cuda_contiguous(input, "input");
  check_bf16_cuda_contiguous(weight, "weight");
  check_bf16_cuda_contiguous(bias, "bias");
  check_bf16_cuda_contiguous(output, "output");
  TORCH_CHECK(
      input.dim() == 3 && input.size(0) == 2 && input.size(1) == 256,
      "SigLIP dual input must have shape [2, 256, K]");
  TORCH_CHECK(
      weight.dim() == 2 && weight.size(1) == input.size(2),
      "SigLIP dual weight must have shape [N, K]");
  TORCH_CHECK(
      bias.dim() == 1 && bias.numel() == weight.size(0),
      "SigLIP dual bias must have shape [N]");
  TORCH_CHECK(
      output.sizes() ==
          torch::IntArrayRef({2, weight.size(0), 256}),
      "diagnostic SigLIP dual output must have shape [2, N, 256]");
  TORCH_CHECK(
      input.device() == weight.device() && input.device() == bias.device() &&
          input.device() == output.device(),
      "SigLIP dual tensors must share one device");
  TORCH_CHECK(
      (input.size(2) == 1152 || input.size(2) == 4304) &&
          (weight.size(0) == 1152 || weight.size(0) == 4304),
      "SigLIP dual kernel supports only the frozen pi0.5 linear shapes");
  TORCH_CHECK(variant == 0 || variant == 1,
              "SigLIP dual variant must be 0 or 1");

  c10::cuda::CUDAGuard guard(input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
  if (variant == 0) {
    launch_siglip_dual_linear<SiglipDual128x64>(
        input, weight, bias, output, stream);
  } else {
    launch_siglip_dual_linear<SiglipDual64x64>(
        input, weight, bias, output, stream);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
