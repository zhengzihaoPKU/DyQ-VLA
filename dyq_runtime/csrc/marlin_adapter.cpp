// Marlin adapter, Apache-2.0. The pinned upstream implementation and the
// DyQ BF16 extension are recorded in THIRD_PARTY_NOTICES.md.

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cuda_runtime_api.h>

int marlin_cuda(const void* input, const void* packed_weight, void* output,
                void* scale, int m, int n, int k, void* workspace,
                int groupsize, int device, cudaStream_t stream,
                int thread_k, int thread_n, int sms, int max_parallel);
int marlin_bf16_cuda(const void* input, const void* packed_weight, void* output,
                     void* scale, int m, int n, int k, void* workspace,
                     int device, cudaStream_t stream, int thread_k,
                     int thread_n, int sms, int max_parallel);
int marlin_canonical_bf16_cuda(
    const void* input, const void* packed_weight, void* output, void* scale,
    int m, int n, int k, void* workspace, int device, cudaStream_t stream,
    int thread_k, int thread_n, int sms, int max_parallel);
int marlin_canonical_bf16_qdq_cuda(
    const void* input, const void* packed_weight, void* output, void* scale,
    int m, int n, int k, void* workspace, int device, cudaStream_t stream,
    int thread_k, int thread_n, int sms, int max_parallel);
int marlin_canonical_bf16_residual_cuda(
    const void* input, const void* packed_weight, void* output, void* scale,
    int m, int n, int k, void* workspace, const void* residual,
    const void* gate, int device, cudaStream_t stream, int thread_k,
    int thread_n, int sms, int max_parallel);
int marlin_canonical_bf16_gate_up_cuda(
    const void* input, const void* packed_weight, void* output, void* scale,
    int m, int n, int k, void* workspace, void* scratch, int device,
    cudaStream_t stream, int thread_k, int thread_n, int sms,
    int max_parallel);

namespace {
void marlin_w4bf16_out_impl(torch::Tensor input,
                            torch::Tensor packed_weight,
                            torch::Tensor packed_scale,
                            torch::Tensor workspace,
                            torch::Tensor output,
                            std::int64_t thread_k,
                            std::int64_t thread_n,
                            std::int64_t max_parallel) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() && packed_scale.is_cuda() &&
                  workspace.is_cuda() && output.is_cuda(),
              "Marlin BF16 tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16,
              "Marlin BF16 input/output must be bfloat16");
  TORCH_CHECK(packed_weight.scalar_type() == torch::kInt32 &&
                  packed_scale.scalar_type() == torch::kFloat16 &&
                  workspace.scalar_type() == torch::kInt32,
              "Marlin BF16 requires matching W4 storage, fp16 scale, and int32 workspace");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 &&
                  packed_scale.dim() == 2 && output.dim() == 2,
              "Marlin BF16 tensors must be rank 2");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  packed_scale.is_contiguous() && workspace.is_contiguous() &&
                  output.is_contiguous(),
              "Marlin BF16 tensors must be contiguous");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(packed_scale.size(1));
  TORCH_CHECK(packed_scale.size(0) == 1,
              "Marlin BF16 currently requires per-output-channel scales");
  TORCH_CHECK(output.size(0) == m && output.size(1) == n,
              "Marlin BF16 output shape mismatch");
  TORCH_CHECK(workspace.numel() >= n / 128 * max_parallel,
              "Marlin BF16 workspace is too small");
  TORCH_CHECK(output.device() == input.device() &&
                  packed_weight.device() == input.device() &&
                  packed_scale.device() == input.device() &&
                  workspace.device() == input.device(),
              "all Marlin BF16 tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const int error = marlin_bf16_cuda(
      input.data_ptr(), packed_weight.data_ptr(), output.data_ptr(),
      packed_scale.data_ptr(), m, n, k, workspace.data_ptr(),
      input.get_device(), c10::cuda::getCurrentCUDAStream(input.get_device()),
      static_cast<int>(thread_k), static_cast<int>(thread_n), -1,
      static_cast<int>(max_parallel));
  TORCH_CHECK(error == 0,
              "Marlin BF16 rejected shape with error code ", error);
}
}  // namespace

void marlin_w4bf16_out_cuda(torch::Tensor input, torch::Tensor packed_weight,
                            torch::Tensor packed_scale, torch::Tensor workspace,
                            torch::Tensor output, std::int64_t thread_k,
                            std::int64_t thread_n, std::int64_t max_parallel) {
  marlin_w4bf16_out_impl(input, packed_weight, packed_scale, workspace, output,
                         thread_k, thread_n, max_parallel);
}

void marlin_canonical_w4bf16_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor output, std::int64_t thread_k,
    std::int64_t thread_n, std::int64_t max_parallel,
    std::int64_t sms) {
  TORCH_CHECK(
      input.is_cuda() && packed_weight.is_cuda() && packed_scale.is_cuda() &&
          workspace.is_cuda() && output.is_cuda(),
      "canonical Marlin BF16 tensors must be CUDA");
  TORCH_CHECK(
      input.scalar_type() == torch::kBFloat16 &&
          output.scalar_type() == torch::kBFloat16 &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_scale.scalar_type() == torch::kFloat16 &&
          workspace.scalar_type() == torch::kInt32,
      "canonical Marlin requires BF16 input/output, uint8 W4, FP16 scales, "
      "and INT32 workspace");
  TORCH_CHECK(
      input.dim() == 2 && packed_weight.dim() == 2 &&
          packed_scale.dim() == 2 && output.dim() == 2,
      "canonical Marlin tensors must be rank 2");
  TORCH_CHECK(
      input.is_contiguous() && packed_weight.is_contiguous() &&
          packed_scale.is_contiguous() && workspace.is_contiguous() &&
          output.is_contiguous(),
      "canonical Marlin tensors must be contiguous");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(output.size(1));
  TORCH_CHECK(
      packed_weight.size(0) == n && packed_weight.size(1) == k / 2 &&
          packed_scale.size(0) == 1 && packed_scale.size(1) == n &&
          output.size(0) == m,
      "canonical Marlin shape mismatch");
  TORCH_CHECK(workspace.numel() >= n / 128 * max_parallel,
              "canonical Marlin workspace is too small");
  TORCH_CHECK(
      input.device() == packed_weight.device() &&
          input.device() == packed_scale.device() &&
          input.device() == workspace.device() &&
          input.device() == output.device(),
      "canonical Marlin tensors must share one device");

  c10::cuda::CUDAGuard guard(input.device());
  const int error = marlin_canonical_bf16_cuda(
      input.data_ptr(), packed_weight.data_ptr(), output.data_ptr(),
      packed_scale.data_ptr(), m, n, k, workspace.data_ptr(),
      input.get_device(), c10::cuda::getCurrentCUDAStream(input.get_device()),
      static_cast<int>(thread_k), static_cast<int>(thread_n),
      static_cast<int>(sms),
      static_cast<int>(max_parallel));
  TORCH_CHECK(error == 0,
              "canonical Marlin BF16 rejected shape with error code ", error);
}

void marlin_canonical_w4bf16_qdq_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor output, std::int64_t thread_k,
    std::int64_t thread_n, std::int64_t max_parallel,
    std::int64_t sms) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  packed_scale.is_cuda() && workspace.is_cuda() &&
                  output.is_cuda(),
              "exact canonical Marlin tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  packed_scale.scalar_type() == torch::kFloat32 &&
                  workspace.scalar_type() == torch::kInt32,
              "invalid exact canonical Marlin dtypes (scale must be FP32)");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 &&
                  packed_scale.dim() == 2 && output.dim() == 2 &&
                  input.is_contiguous() && packed_weight.is_contiguous() &&
                  packed_scale.is_contiguous() && workspace.is_contiguous() &&
                  output.is_contiguous(),
              "exact canonical Marlin tensors must be contiguous matrices");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(output.size(1));
  TORCH_CHECK(packed_weight.size(0) == n && packed_weight.size(1) == k / 2 &&
                  packed_scale.size(0) == 1 && packed_scale.size(1) == n &&
                  output.size(0) == m &&
                  workspace.numel() >= n / 128 * max_parallel,
              "exact canonical Marlin shape mismatch");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == packed_scale.device() &&
                  input.device() == workspace.device() &&
                  input.device() == output.device(),
              "exact canonical Marlin tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const int error = marlin_canonical_bf16_qdq_cuda(
      input.data_ptr(), packed_weight.data_ptr(), output.data_ptr(),
      packed_scale.data_ptr(), m, n, k, workspace.data_ptr(),
      input.get_device(), c10::cuda::getCurrentCUDAStream(input.get_device()),
      static_cast<int>(thread_k), static_cast<int>(thread_n),
      static_cast<int>(sms), static_cast<int>(max_parallel));
  TORCH_CHECK(error == 0,
              "exact canonical Marlin rejected shape with error code ", error);
}

void marlin_canonical_w4bf16_gate_up_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor scratch, torch::Tensor output) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  packed_scale.is_cuda() && workspace.is_cuda() &&
                  scratch.is_cuda() && output.is_cuda(),
              "canonical Marlin GateUp tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  scratch.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  packed_scale.scalar_type() == torch::kFloat16 &&
                  workspace.scalar_type() == torch::kInt32,
              "invalid canonical Marlin GateUp dtypes");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 &&
                  packed_scale.dim() == 2 && scratch.dim() == 2 &&
                  output.dim() == 2 &&
                  input.is_contiguous() && packed_weight.is_contiguous() &&
                  packed_scale.is_contiguous() && workspace.is_contiguous() &&
                  scratch.is_contiguous() && output.is_contiguous(),
              "canonical Marlin GateUp tensors must be contiguous matrices");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(packed_weight.size(0));
  // This first fused path is restricted to the frozen pi0.5 prefix width.
  // Keep a full-shape graph-pool scratch tensor only for the small subset of
  // slices requiring Marlin's exact cross-CTA BF16 partial reduction. Final
  // projection values are otherwise never written to or read from DRAM.
  TORCH_CHECK(m > 0 && m <= 968 && m % 16 == 0 &&
                  n == 32768 && k == 2048,
              "fused GateUp supports only 16-aligned pi0.5 prefix "
              "M<=968 N32768 K2048");
  TORCH_CHECK(packed_weight.size(1) == k / 2 &&
                  packed_scale.size(0) == 1 && packed_scale.size(1) == n &&
                  scratch.size(0) == m && scratch.size(1) == n &&
                  output.size(0) == m && output.size(1) == n / 2,
              "canonical Marlin GateUp shape mismatch");
  TORCH_CHECK(workspace.numel() >= n / 128 * 16,
              "canonical Marlin GateUp workspace is too small");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == packed_scale.device() &&
                  input.device() == workspace.device() &&
                  input.device() == scratch.device() &&
                  input.device() == output.device(),
              "canonical Marlin GateUp tensors must share one device");
  c10::cuda::CUDAGuard guard(input.device());
  const int error = marlin_canonical_bf16_gate_up_cuda(
      input.data_ptr(), packed_weight.data_ptr(), output.data_ptr(),
      packed_scale.data_ptr(), m, n, k, workspace.data_ptr(),
      scratch.data_ptr(), input.get_device(),
      c10::cuda::getCurrentCUDAStream(input.get_device()), 64, 256, -1, 16);
  TORCH_CHECK(error == 0,
              "canonical Marlin GateUp rejected shape with error code ",
              error);
}

namespace {
void marlin_canonical_w4bf16_residual_out_impl(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor residual, const torch::Tensor* gate,
    torch::Tensor output, std::int64_t thread_k,
    std::int64_t thread_n, std::int64_t max_parallel) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() &&
                  packed_scale.is_cuda() && workspace.is_cuda() &&
                  residual.is_cuda() && output.is_cuda(),
              "canonical Marlin residual tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16 &&
                  residual.scalar_type() == torch::kBFloat16 &&
                  output.scalar_type() == torch::kBFloat16 &&
                  packed_weight.scalar_type() == torch::kUInt8 &&
                  packed_scale.scalar_type() == torch::kFloat16 &&
                  workspace.scalar_type() == torch::kInt32,
              "invalid canonical Marlin residual dtypes");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 &&
                  packed_scale.dim() == 2 && residual.dim() == 2 &&
                  output.dim() == 2,
              "canonical Marlin residual tensors must be rank 2");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() &&
                  packed_scale.is_contiguous() && workspace.is_contiguous() &&
                  residual.is_contiguous() && output.is_contiguous(),
              "canonical Marlin residual tensors must be contiguous");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(output.size(1));
  TORCH_CHECK(packed_weight.size(0) == n &&
                  packed_weight.size(1) == k / 2 &&
                  packed_scale.size(0) == 1 && packed_scale.size(1) == n &&
                  output.size(0) == m && residual.sizes() == output.sizes(),
              "canonical Marlin residual shape mismatch");
  TORCH_CHECK(workspace.numel() >= n / 128 * max_parallel,
              "canonical Marlin residual workspace is too small");
  TORCH_CHECK(input.device() == packed_weight.device() &&
                  input.device() == packed_scale.device() &&
                  input.device() == workspace.device() &&
                  input.device() == residual.device() &&
                  input.device() == output.device(),
              "canonical Marlin residual tensors must share one device");
  const void* gate_pointer = nullptr;
  if (gate != nullptr) {
    TORCH_CHECK(gate->is_cuda() && gate->is_contiguous() &&
                    gate->scalar_type() == torch::kBFloat16 &&
                    gate->dim() == 1 && gate->numel() == n &&
                    gate->device() == input.device(),
                "canonical Marlin gate must be contiguous BF16 [N]");
    gate_pointer = gate->data_ptr();
  }
  c10::cuda::CUDAGuard guard(input.device());
  const int error = marlin_canonical_bf16_residual_cuda(
      input.data_ptr(), packed_weight.data_ptr(), output.data_ptr(),
      packed_scale.data_ptr(), m, n, k, workspace.data_ptr(),
      residual.data_ptr(), gate_pointer, input.get_device(),
      c10::cuda::getCurrentCUDAStream(input.get_device()),
      static_cast<int>(thread_k), static_cast<int>(thread_n), -1,
      static_cast<int>(max_parallel));
  TORCH_CHECK(error == 0,
              "canonical Marlin residual rejected shape with error code ",
              error);
}
}  // namespace

void marlin_canonical_w4bf16_residual_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor residual, torch::Tensor output,
    std::int64_t thread_k, std::int64_t thread_n,
    std::int64_t max_parallel) {
  marlin_canonical_w4bf16_residual_out_impl(
      input, packed_weight, packed_scale, workspace, residual, nullptr,
      output, thread_k, thread_n, max_parallel);
}

void marlin_canonical_w4bf16_gated_residual_out_cuda(
    torch::Tensor input, torch::Tensor packed_weight,
    torch::Tensor packed_scale, torch::Tensor workspace,
    torch::Tensor gate, torch::Tensor residual, torch::Tensor output,
    std::int64_t thread_k, std::int64_t thread_n,
    std::int64_t max_parallel) {
  marlin_canonical_w4bf16_residual_out_impl(
      input, packed_weight, packed_scale, workspace, residual, &gate,
      output, thread_k, thread_n, max_parallel);
}

void marlin_w4a16_oracle_out_cuda(torch::Tensor input,
                                  torch::Tensor packed_weight,
                                  torch::Tensor packed_scale,
                                  torch::Tensor workspace,
                                  torch::Tensor output,
                                  std::int64_t thread_k,
                                  std::int64_t thread_n,
                                  std::int64_t max_parallel) {
  TORCH_CHECK(input.is_cuda() && packed_weight.is_cuda() && packed_scale.is_cuda() && workspace.is_cuda() && output.is_cuda(),
              "Marlin tensors must be CUDA");
  TORCH_CHECK(input.scalar_type() == torch::kFloat16, "Marlin oracle input must be fp16");
  TORCH_CHECK(packed_weight.scalar_type() == torch::kInt32, "Marlin packed weight must be int32");
  TORCH_CHECK(packed_scale.scalar_type() == torch::kFloat16, "Marlin scales must be fp16");
  TORCH_CHECK(workspace.scalar_type() == torch::kInt32, "Marlin workspace must be int32");
  TORCH_CHECK(input.dim() == 2 && packed_weight.dim() == 2 && packed_scale.dim() == 2,
              "Marlin tensors must be rank 2");
  TORCH_CHECK(input.is_contiguous() && packed_weight.is_contiguous() && packed_scale.is_contiguous() && workspace.is_contiguous() && output.is_contiguous(),
              "Marlin tensors must be contiguous");
  const int m = static_cast<int>(input.size(0));
  const int k = static_cast<int>(input.size(1));
  const int n = static_cast<int>(packed_scale.size(1));
  TORCH_CHECK(workspace.numel() >= n / 128 * max_parallel, "Marlin workspace is too small");
  TORCH_CHECK(output.scalar_type() == torch::kFloat16 && output.dim() == 2 &&
                  output.size(0) == m && output.size(1) == n,
              "Marlin output must be FP16 with shape [M, N]");
  TORCH_CHECK(output.device() == input.device() && packed_weight.device() == input.device() &&
                  packed_scale.device() == input.device() && workspace.device() == input.device(),
              "all Marlin tensors must be on the same device");
  c10::cuda::CUDAGuard guard(input.device());
  const int groupsize = packed_scale.size(0) == 1 ? -1 : k / packed_scale.size(0);
  const int error = marlin_cuda(
      input.data_ptr(), packed_weight.data_ptr(), output.data_ptr(),
      packed_scale.data_ptr(), m, n, k, workspace.data_ptr(), groupsize,
      input.get_device(), c10::cuda::getCurrentCUDAStream(input.get_device()),
      static_cast<int>(thread_k), static_cast<int>(thread_n), -1,
      static_cast<int>(max_parallel));
  TORCH_CHECK(error == 0, "Marlin oracle rejected shape with error code ", error);
}

torch::Tensor marlin_w4a16_oracle_cuda(torch::Tensor input,
                                       torch::Tensor packed_weight,
                                       torch::Tensor packed_scale,
                                       torch::Tensor workspace,
                                       std::int64_t thread_k,
                                       std::int64_t thread_n,
                                       std::int64_t max_parallel) {
  auto output = torch::empty(
      {input.size(0), packed_scale.size(1)}, input.options());
  marlin_w4a16_oracle_out_cuda(
      input, packed_weight, packed_scale, workspace, output,
      thread_k, thread_n, max_parallel);
  return output;
}
