 

 

#pragma once

#include <algorithm>                            
#include <array>                                
#include <random>                               

#include "cute/numeric/numeric_types.hpp"       
#include "cute/tensor.hpp"                      
#include "cutlass/arch/arch.h"                  
#include "cutlass/detail/dependent_false.hpp"   
#include "cutlass/gemm/gemm.h"                  
#include "cutlass/fast_math.h"                  
#include "cutlass/numeric_size.h"               

#include "cutlass/transform/kernel/sm90_sparse_gemm_compressor.hpp"

namespace cutlass::transform::kernel {

template<
  class ProblemShape_,
  class ElementA_,
  class LayoutATag_,
  class SparseConfig_
>
class StructuredSparseCompressorUtility {
public:
  using SparseConfig = SparseConfig_;
  using ProblemShape = ProblemShape_;

   
  using ElementA = ElementA_;
  using LayoutATag = LayoutATag_;
  using StrideA = cutlass::gemm::TagToStrideA_t<LayoutATag>;
  using ElementAMmaRaw = typename SparseConfig::ElementAMmaRaw;
  using ElementASparsity = typename SparseConfig::ElementASparsity;
  using ElementAMmaSparsity = typename SparseConfig::ElementAMmaSparsity;

   
  using ElementEMmaRaw = typename SparseConfig::ElementEMmaRaw;
  using ElementEMmaSparsity = typename SparseConfig::ElementEMmaSparsity;

   
  using TensorEAtom = typename SparseConfig::TensorEAtom;
  using TensorEAtomK = typename SparseConfig::TensorEAtomK;
  using TensorEAtomM = typename SparseConfig::TensorEAtomM;

  static constexpr int ElemsARawPerElementAMmaRaw = typename SparseConfig::ElemsARawPerElementAMmaRaw{};
  static constexpr int LogicalElemsAPerChunk = typename SparseConfig::LogicalElemsAPerChunk{};
  static constexpr int PhysicalElemsAPerChunk = typename SparseConfig::PhysicalElemsAPerChunk{};
  static constexpr int LogicalElemsAMmaRawPerChunk = cutlass::ceil_div(LogicalElemsAPerChunk, ElemsARawPerElementAMmaRaw);
  static constexpr int PhysicalElemsAMmaRawPerChunk = cutlass::ceil_div(PhysicalElemsAPerChunk, ElemsARawPerElementAMmaRaw);

   
  static constexpr int TensorEAlignmentM = typename SparseConfig::TensorEAlignmentM{};
  static constexpr int TensorEAlignmentK = typename SparseConfig::TensorEAlignmentK{};
  static constexpr int TensorAAlignmentK = typename SparseConfig::TensorAAlignmentK{};
  static constexpr int TensorAAlignmentM = typename SparseConfig::TensorAAlignmentM{};

  StructuredSparseCompressorUtility() = default;

  StructuredSparseCompressorUtility(ProblemShape problem, StrideA dA) {
    set_problem_size(problem, dA);
  }

  void set_problem_size(ProblemShape problem, StrideA dA_) {
    M = cute::size<0>(problem);
    K = cute::size<2>(problem);
    L = cute::size<3>(problem);

     
    K_alignedA  = round_up(K, TensorAAlignmentK);
    M_alignedA  = round_up(M, TensorAAlignmentM);
    K_alignedE = round_up(K, TensorEAlignmentK);
    M_alignedE = round_up(M, TensorEAlignmentM);

    dA = dA_;
  }

   
  int get_metadata_m_physical() const {
    return M_alignedE;
  }

   
  int get_metadata_k_physical() const {
    return K_alignedE / ElementEMmaSparsity{};
  }

   
  int get_tensorA_k_physical() const {
    return K_alignedA / ElementASparsity{};
  }

   
  int get_tensorA_m_physical() const {
    return M_alignedA;
  }

   
  uint64_t get_compressed_tensor_A_bytes() const {
    const auto tensor_a_comp_num_elt_a = get_tensorA_m_physical() * get_tensorA_k_physical() * L;
    const auto tensor_a_comp_bytes = cutlass::bits_to_bytes<uint64_t>(tensor_a_comp_num_elt_a * cute::sizeof_bits_v<ElementA>);
    return tensor_a_comp_bytes;
  }

   
  uint64_t get_raw_tensor_A_bytes() const {
    const auto tensor_a_num_elt_a = uint64_t(M) * uint64_t(K) * uint64_t(L);
    const auto tensor_a_bytes = cutlass::bits_to_bytes<uint64_t>(tensor_a_num_elt_a * cute::sizeof_bits_v<ElementA>);
    return tensor_a_bytes;
  }

   
  uint64_t get_tensor_E_bytes() const {
    const auto tensor_e_num_elt_a = uint64_t(get_metadata_m_physical()) * uint64_t(get_metadata_k_physical()) * uint64_t(L);
    const auto tensor_e_bytes = cutlass::bits_to_bytes<uint64_t>(tensor_e_num_elt_a * cute::sizeof_bits_v<ElementEMmaRaw>);
    return tensor_e_bytes;
  }

  constexpr auto fill_layoutA_from_compressor() const {
    return SparseConfig::fill_layoutA(cute::make_tuple(M,_1{},K,L));
  }

  constexpr auto fill_layoutE_from_compressor() const {
    return SparseConfig::fill_layoutE(cute::make_tuple(M,_1{},K,L));
  }

  void structure_sparse_zero_mask_fill(void* host_a_ptr, uint64_t seed) {
    
    constexpr int ChunkSize = LogicalElemsAMmaRawPerChunk;
    using ChunkElement = cute::uint_bit_t<cute::sizeof_bits_v<ElementAMmaRaw>>;

    cute::Tensor gA_eltA = cute::make_tensor(
        cute::recast_ptr<ElementA>(host_a_ptr),
        cute::make_layout(make_shape(M, K, L), dA));

     
    cute::Tensor gA = cute::recast<ChunkElement>(gA_eltA);

     
    Tensor gA_chunk = cute::zipped_divide(gA, cute::Shape<_1,cute::Int<ChunkSize>>{});  

     
    std::array<int, ChunkSize> nnzb_indicator{};
    for (size_t i = 1; i < nnzb_indicator.size(); i += 2) {
      nnzb_indicator.at(i) = 1;
    }

    std::mt19937 rng(seed);
    auto rest_shape = cute::shape<1>(gA_chunk);
    for (auto iter = cute::make_coord_iterator(rest_shape); iter != cute::ForwardCoordIteratorSentinel{}; ++iter) {
      std::shuffle(nnzb_indicator.begin(), nnzb_indicator.end(), rng);
      for (int c = 0; c < size<0>(gA_chunk); ++c) {                         
        if (nnzb_indicator[c] == 0) {
          gA_chunk(c, *iter) = ChunkElement{0};
        }
      }   
    }     
  }

  int M{-1};
  int K{-1};
  int L{-1};
  StrideA dA{};

private:
  int K_alignedA{-1};
  int M_alignedA{-1};
  int K_alignedE{-1};
  int M_alignedE{-1};
};

 

template<
  class ProblemShape,
  class ElementA,
  class LayoutATag,
  class SparseConfig,
  class ArchTag
>
struct StructuredSparseCompressorSelector {
  static_assert(cutlass::detail::dependent_false<ArchTag>,
      "Could not select a structured sparse compressor for given parameters.");
};

template<
  class ProblemShape,
  class ElementA,
  class LayoutATag,
  class SparseConfig
>
struct StructuredSparseCompressorSelector<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig,
    arch::Sm90> {
  using Compressor = SM90StructuredSparseCompressor<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig
  >;
};

template<
  class ProblemShape,
  class ElementA,
  class LayoutATag,
  class SparseConfig
>
struct StructuredSparseCompressorSelector<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig,
    arch::Sm100> {
  using Compressor = SM90StructuredSparseCompressor<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig
  >;
};

template<
  class ProblemShape,
  class ElementA,
  class LayoutATag,
  class SparseConfig
>
struct StructuredSparseCompressorSelector<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig,
    arch::Sm120> {
  using Compressor = SM90StructuredSparseCompressor<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig
  >;
};

template<
  class ProblemShape,
  class ElementA,
  class LayoutATag,
  class SparseConfig,
  class ArchTag
>
using StructuredSparseCompressor = typename StructuredSparseCompressorSelector<
    ProblemShape,
    ElementA,
    LayoutATag,
    SparseConfig,
    ArchTag
>::Compressor;

}  
