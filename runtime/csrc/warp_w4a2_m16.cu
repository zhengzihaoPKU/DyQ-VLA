#include "cutlass/aligned_buffer.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/warp/default_mma_sparse_tensor_op.h"
#include "cutlass/tensor_ref.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

namespace dyq_w4a2_m16_internal {

using Element = cutlass::int4b_t;
using ElementAccumulator = std::int32_t;
using ElementOutput = cutlass::bfloat16_t;
using ElementE = std::uint32_t;

using WarpShape = cutlass::gemm::GemmShape<16, 64, 256>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 128>;
using LayoutA = cutlass::layout::RowMajorTensorOpMultiplicandCrosswise<4, 128>;
using LayoutB = cutlass::layout::ColumnMajorTensorOpMultiplicandCrosswise<4, 256>;
using WarpMma = typename cutlass::gemm::warp::DefaultSparseMmaTensorOp<
    WarpShape, InstructionShape, Element, LayoutA, Element, LayoutB,
    ElementAccumulator, cutlass::layout::RowMajor,
    cutlass::arch::OpMultiplyAddSaturate>::Type;

static_assert(WarpMma::kSparse == 2, "unexpected sparse ratio");
static_assert(WarpMma::kElementsPerElementE == 32,
              "unexpected sparse metadata packing");
static_assert(sizeof(typename WarpMma::ElementE) == sizeof(ElementE),
              "unexpected sparse metadata element");

constexpr int kTileM = 16;
constexpr int kTileN = 64;
constexpr int kTileK = 256;
constexpr int kCompressedK = kTileK / WarpMma::kSparse;
constexpr int kMetadataWords =
    kTileM * kTileK / WarpMma::kSparse / WarpMma::kElementsPerElementE;

struct SharedStorage {
  cutlass::AlignedBuffer<Element, 3 * kTileM * kCompressedK, 16> a;
  cutlass::AlignedBuffer<Element, 3 * kTileK * kTileN, 16> b;
  cutlass::AlignedBuffer<ElementE, 3 * kMetadataWords, 16> e;
};

__device__ __forceinline__ std::uint32_t shared_address(const void* pointer) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void copy_async_16(
    void* shared, const void* global) {
  const std::uint32_t address = shared_address(shared);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               : : "r"(address), "l"(global));
}

__device__ __forceinline__ void commit_async() {
  asm volatile("cp.async.commit_group;\n" : :);
}

__device__ __forceinline__ void wait_async() {
  asm volatile("cp.async.wait_group 0;\n" : :);
}

template <int Pending>
__device__ __forceinline__ void wait_async_prior() {
  asm volatile("cp.async.wait_group %0;\n" : : "n"(Pending));
}

// Fixed-shape PI0.5 Flow kernel. A single warp computes the ten live rows in
// an M16 sparse Tensor Core tile. CUTLASS's threadblock mainloop pads this case
// to M32; the warp primitive avoids that second, entirely dead, instruction
// row while preserving the exact INT32 accumulation.
__global__ void warp_w4a2_m16_kernel(
    const Element* packed_a, const float* input_scale,
    const ElementE* reordered_metadata, const Element* packed_b,
    const float* weight_scale, ElementOutput* output,
    int rows, int columns, int reduction) {
  __shared__ SharedStorage storage;
  const int lane = int(threadIdx.x);
  const int column_origin = int(blockIdx.x) * kTileN;

  typename WarpMma::FragmentC accumulator;
  accumulator.clear();

  const LayoutA shared_layout_a = LayoutA::packed({kTileM, kCompressedK});
  const LayoutB shared_layout_b = LayoutB::packed({kTileK, kTileN});

  // CUTLASS's const subbyte TensorRef selects a different storage word type
  // than its mutable counterpart.  These refs are read-only in this kernel;
  // retaining the mutable wrapper keeps the canonical UINT8 nibble storage.
  const auto* global_a_bytes =
      reinterpret_cast<const std::uint8_t*>(packed_a);
  const auto* global_b_bytes =
      reinterpret_cast<const std::uint8_t*>(packed_b);
  auto* shared_a_bytes = reinterpret_cast<std::uint8_t*>(storage.a.data());
  auto* shared_b_bytes = reinterpret_cast<std::uint8_t*>(storage.b.data());
  auto* shared_e_bytes = reinterpret_cast<std::uint8_t*>(storage.e.data());

  auto issue_tile = [&](int stage, int k_origin) {
    // Both CUTLASS crosswise layouts preserve each aligned 128-bit access as
    // a unit and only permute those units. Move one full unit per instruction
    // instead of assigning individual INT4 subbyte references.
    constexpr int kElementsPerVector = 32;
    constexpr int kBytesPerVector = 16;
    constexpr int kAVectorsPerRow = kCompressedK / kElementsPerVector;
    for (int vector = lane; vector < kTileM * kAVectorsPerRow;
         vector += 32) {
      const int row = vector / kAVectorsPerRow;
      const int vector_in_row = vector - row * kAVectorsPerRow;
      const auto destination_element =
          shared_layout_a({row, vector_in_row * kElementsPerVector});
      const std::int64_t source_byte =
          std::int64_t(row) * (reduction / 4) + k_origin / 4 +
          vector_in_row * kBytesPerVector;
      copy_async_16(
          shared_a_bytes + stage * (kTileM * kCompressedK / 2) +
              destination_element / 2,
          global_a_bytes + source_byte);
    }
    constexpr int kBVectorsPerColumn = kTileK / kElementsPerVector;
    for (int vector = lane; vector < kTileN * kBVectorsPerColumn;
         vector += 32) {
      const int column = vector / kBVectorsPerColumn;
      const int vector_in_column = vector - column * kBVectorsPerColumn;
      const auto destination_element =
          shared_layout_b({vector_in_column * kElementsPerVector, column});
      const std::int64_t source_byte =
          std::int64_t(column_origin + column) * (reduction / 2) +
          k_origin / 2 + vector_in_column * kBytesPerVector;
      copy_async_16(
          shared_b_bytes + stage * (kTileK * kTileN / 2) +
              destination_element / 2,
          global_b_bytes + source_byte);
    }

    // The global metadata is already in CUTLASS's reordered layout. A K256
    // tile spans four adjacent K64 columns and is one contiguous 16x4 block.
    const int metadata_offset = (k_origin / kTileK) * kMetadataWords;
    constexpr int kMetadataVectors = kMetadataWords * sizeof(ElementE) / 16;
    for (int vector = lane; vector < kMetadataVectors; vector += 32) {
      copy_async_16(
          shared_e_bytes + stage * (kMetadataWords * sizeof(ElementE)) +
              vector * 16,
          reinterpret_cast<const std::uint8_t*>(reordered_metadata) +
              metadata_offset * sizeof(ElementE) + vector * 16);
    }
    commit_async();
  };

  const int tiles = reduction / kTileK;
  issue_tile(0, 0);
  issue_tile(1, kTileK);
  wait_async_prior<1>();
  __syncwarp();
  for (int tile = 0; tile < tiles; ++tile) {
    const int stage = tile % 3;
    if (tile + 2 < tiles) {
      issue_tile((tile + 2) % 3, (tile + 2) * kTileK);
    }

    typename WarpMma::LayoutE layout_e = WarpMma::LayoutE::packed(
        {kTileM * WarpMma::kInterleaved,
         kTileK / WarpMma::kSparse / WarpMma::kElementsPerElementE /
             WarpMma::kInterleaved});
    typename WarpMma::IteratorA iterator_a(
        {reinterpret_cast<Element*>(
             shared_a_bytes + stage * (kTileM * kCompressedK / 2)),
         shared_layout_a},
        cutlass::arch::LaneId());
    typename WarpMma::IteratorB iterator_b(
        {reinterpret_cast<Element*>(
             shared_b_bytes + stage * (kTileK * kTileN / 2)),
         shared_layout_b},
        cutlass::arch::LaneId());
    typename WarpMma::IteratorE iterator_e(
        {reinterpret_cast<typename WarpMma::ElementE*>(
             storage.e.data() + stage * kMetadataWords),
         layout_e}, cutlass::arch::LaneId());

    WarpMma mma;
    CUTLASS_PRAGMA_UNROLL
    for (int k = 0; k < kTileK; k += WarpMma::Policy::MmaShape::kK) {
      typename WarpMma::FragmentA fragment_a;
      typename WarpMma::FragmentB fragment_b;
      typename WarpMma::FragmentE fragment_e;
      iterator_a.load(fragment_a);
      iterator_b.load(fragment_b);
      iterator_e.load(fragment_e);
      ++iterator_a;
      ++iterator_b;
      ++iterator_e;
      mma(accumulator, fragment_a, fragment_b, accumulator, fragment_e);
    }
    if (tile + 1 < tiles) {
      wait_async_prior<1>();
      __syncwarp();
    }
  }
  wait_async();

  // SM80 m16n8 accumulators are lane-mapped as two adjacent columns for row
  // lane/4 and the same two columns for row lane/4+8.  Store and scale the
  // registers directly, avoiding a 4-KiB shared-memory round trip.
  const int row0 = lane >> 2;
  const int column_pair = (lane & 3) * 2;
  CUTLASS_PRAGMA_UNROLL
  for (int n8 = 0; n8 < kTileN / 8; ++n8) {
    const int column = column_origin + n8 * 8 + column_pair;
    if (row0 < rows) {
      const float weight0 = weight_scale[column];
      const float weight1 = weight_scale[column + 1];
      output[std::int64_t(row0) * columns + column] = ElementOutput(
          (float(accumulator[n8 * 4]) * weight0) * input_scale[row0]);
      output[std::int64_t(row0) * columns + column + 1] = ElementOutput(
          (float(accumulator[n8 * 4 + 1]) * weight1) * input_scale[row0]);
    }
    const int row1 = row0 + 8;
    if (row1 < rows) {
      const float weight0 = weight_scale[column];
      const float weight1 = weight_scale[column + 1];
      output[std::int64_t(row1) * columns + column] = ElementOutput(
          (float(accumulator[n8 * 4 + 2]) * weight0) * input_scale[row1]);
      output[std::int64_t(row1) * columns + column + 1] = ElementOutput(
          (float(accumulator[n8 * 4 + 3]) * weight1) * input_scale[row1]);
    }
  }
}

}  // namespace dyq_w4a2_m16_internal

void warp_w4a2_m16_scaled_out_cuda(
    torch::Tensor packed_input, torch::Tensor input_scale,
    torch::Tensor reordered_metadata, torch::Tensor packed_weight,
    torch::Tensor weight_scale, torch::Tensor output,
    std::int64_t logical_rows, std::int64_t logical_k) {
  using namespace dyq_w4a2_m16_internal;
  TORCH_CHECK(
      packed_input.is_cuda() && packed_input.is_contiguous() &&
          packed_input.scalar_type() == torch::kUInt8 &&
          packed_input.dim() == 2 && packed_input.size(0) == kTileM &&
          input_scale.is_cuda() && input_scale.is_contiguous() &&
          input_scale.scalar_type() == torch::kFloat32 &&
          input_scale.numel() == kTileM && reordered_metadata.is_cuda() &&
          reordered_metadata.is_contiguous() &&
          reordered_metadata.scalar_type() == torch::kInt32 &&
          packed_weight.is_cuda() && packed_weight.is_contiguous() &&
          packed_weight.scalar_type() == torch::kUInt8 &&
          packed_weight.dim() == 2 && weight_scale.is_cuda() &&
          weight_scale.is_contiguous() &&
          weight_scale.scalar_type() == torch::kFloat32 && output.is_cuda() &&
          output.is_contiguous() &&
          output.scalar_type() == torch::kBFloat16 && output.dim() == 2,
      "invalid warp W4A2 M16 tensors");
  const int rows = int(logical_rows);
  const int columns = int(packed_weight.size(0));
  const int reduction = int(logical_k);
  TORCH_CHECK(
      rows > 0 && rows <= kTileM && columns % kTileN == 0 && reduction > 0 &&
          reduction % kTileK == 0 && packed_input.size(1) * 4 == reduction &&
          packed_weight.size(1) * 2 == reduction &&
          reordered_metadata.numel() == kTileM * (reduction / 64) &&
          weight_scale.numel() == columns &&
          output.sizes() == torch::IntArrayRef({rows, columns}),
      "warp W4A2 M16 shape mismatch");
  TORCH_CHECK(
      packed_input.device() == input_scale.device() &&
          packed_input.device() == reordered_metadata.device() &&
          packed_input.device() == packed_weight.device() &&
          packed_input.device() == weight_scale.device() &&
          packed_input.device() == output.device(),
      "warp W4A2 M16 tensors must share one device");
  c10::cuda::CUDAGuard guard(packed_input.device());
  const auto stream = c10::cuda::getCurrentCUDAStream();
  const int blocks = (columns + kTileN - 1) / kTileN;
  warp_w4a2_m16_kernel<<<blocks, 32, 0, stream>>>(
      reinterpret_cast<const Element*>(packed_input.data_ptr<std::uint8_t>()),
      input_scale.data_ptr<float>(),
      reinterpret_cast<const ElementE*>(
          reordered_metadata.data_ptr<std::int32_t>()),
      reinterpret_cast<const Element*>(packed_weight.data_ptr<std::uint8_t>()),
      weight_scale.data_ptr<float>(),
      reinterpret_cast<ElementOutput*>(output.data_ptr<at::BFloat16>()),
      rows, columns, reduction);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
