 
 

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"
#include "cutlass/transform/threadblock/predicated_scale_bias_vector_iterator.h"
#include "cutlass/gemm/threadblock/mma_base.h"
#include "cutlass/gemm/warp/layernorm_scale_bias_transform.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
 
template <
     
    typename Shape_,
     
    typename ElementScaleBias_,
     
    typename LayoutScaleBias_,
     
    typename Policy_,
     
    typename WarpIteratorGammaBeta_,
     
    int Stages,
     
    typename Enable = bool>
class MmaMainloopFusionBase {
 public:
   
  using Shape = Shape_;

   
  using ElementScaleBias = ElementScaleBias_;

   
  using LayoutScaleBias = LayoutScaleBias_;

   
  using Policy = Policy_;

   
  using WarpIteratorGammaBeta = WarpIteratorGammaBeta_;

   
   
   

   
  using Operator = typename Policy::Operator;

   
   
  using WarpGemm = typename Policy::Operator::Shape;

   
  using WarpCount = cutlass::gemm::GemmShape<Shape::kM / WarpGemm::kM,
                                             Shape::kN / WarpGemm::kN,
                                             Shape::kK / WarpGemm::kK>;

   
  static int const kWarpGemmIterations =
      (WarpGemm::kK / Operator::Policy::MmaShape::kK);

   
  static int const kStages = Stages;

   
  using TensorRefA = TensorRef<typename Operator::ElementA, typename Operator::LayoutA>;

   
  using TensorRefGammaBeta = TensorRef<ElementScaleBias, LayoutScaleBias>;

   
  using TensorRefB = TensorRef<typename Operator::ElementB, typename Operator::LayoutB>;

   
   
   

   
  class SharedStorage {
   public:
     
     
     

     
    using ShapeA = MatrixShape<Shape::kM + Policy::SmemPaddingA::kRow,
                               Shape::kK * kStages +
                                   Policy::SmemPaddingA::kColumn>;

     
    using ShapeGammaBeta =
        MatrixShape<1 + Policy::SmemPaddingA::kRow,
                    2 * Shape::kK * kStages + Policy::SmemPaddingA::kColumn>;

     
    using ShapeB =
        MatrixShape<Shape::kK * kStages + Policy::SmemPaddingB::kRow,
                    Shape::kN + Policy::SmemPaddingB::kColumn>;

   public:
     
     
     

     
    AlignedBuffer<typename Operator::ElementA, ShapeA::kCount> operand_A;

     
    AlignedBuffer<typename Operator::ElementB, ShapeB::kCount> operand_B;

     
    AlignedBuffer<ElementScaleBias, ShapeGammaBeta::kCount> operand_A_gamma_beta;

   public:

     
     
     

     
    CUTLASS_DEVICE
    static typename Operator::LayoutA LayoutA() {
      return Operator::LayoutA::packed({ShapeA::kRow, ShapeA::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    static typename Operator::LayoutB LayoutB() {
      return Operator::LayoutB::packed({ShapeB::kRow, ShapeB::kColumn});
    }

     
    CUTLASS_DEVICE
    static LayoutScaleBias LayoutScaleBias() {
      return LayoutScaleBias::packed(
          {ShapeGammaBeta::kRow, ShapeGammaBeta::kColumn});
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefA operand_A_ref() {
      return TensorRefA{operand_A.data(), LayoutA()};
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefB operand_B_ref() {
      return TensorRefB{operand_B.data(), LayoutB()};
    }

     
    CUTLASS_HOST_DEVICE
    TensorRefGammaBeta operand_A_gamma_beta_ref() {
      return TensorRefGammaBeta{operand_A_gamma_beta.data(), LayoutScaleBias()};
    }
  };

 protected:

   
   
   

   
  typename Operator::IteratorA warp_tile_iterator_A_;

   
   
  WarpIteratorGammaBeta warp_tile_iterator_A_gamma_beta_;

   
  typename Operator::IteratorB warp_tile_iterator_B_;

public:

   
  CUTLASS_DEVICE
  MmaMainloopFusionBase(
       
      SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx)
      : warp_tile_iterator_A_(shared_storage.operand_A_ref(), lane_idx),
        warp_tile_iterator_A_gamma_beta_(
            shared_storage.operand_A_gamma_beta_ref(), lane_idx),
        warp_tile_iterator_B_(shared_storage.operand_B_ref(), lane_idx) {}
};


 
 
template <
     
    typename Shape_,
     
     
     
    typename IteratorA_,
     
     
    typename SmemIteratorA_,
     
    cutlass::arch::CacheOperation::Kind CacheOpA,
     
     
     
    typename IteratorB_,
     
     
    typename SmemIteratorB_,
     
    cutlass::arch::CacheOperation::Kind CacheOpB,
     
     
     
    typename IteratorVarMean_,
     
     
     
    typename IteratorGammaBeta_,
     
     
    typename SmemIteratorGammaBeta_,
     
    cutlass::arch::CacheOperation::Kind CacheOpGammaBeta,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Policy_,
     
    typename WarpIteratorGammaBeta_,
     
    int Stages,
     
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
     
    typename Enable = bool>
class MmaLayernormMainloopFusionMultistage : 
  public MmaMainloopFusionBase<Shape_, typename IteratorGammaBeta_::Element,
                       typename IteratorGammaBeta_::Layout, Policy_, WarpIteratorGammaBeta_, Stages> {
public:
   
  using Shape = Shape_;
   
  using IteratorA = IteratorA_;
   
  using IteratorB = IteratorB_;
   
  using IteratorVarMean = IteratorVarMean_;
   
  using IteratorGammaBeta = IteratorGammaBeta_;
   
  using WarpIteratorGammaBeta = WarpIteratorGammaBeta_;
   
  using Policy = Policy_;

   
  using Base = MmaMainloopFusionBase<Shape_, typename IteratorGammaBeta::Element, 
                                     typename IteratorGammaBeta::Layout, Policy,
                                     WarpIteratorGammaBeta, Stages>;

   
  using ElementC = ElementC_;
   
  using LayoutC = LayoutC_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;
  using SmemIteratorGammaBeta = SmemIteratorGammaBeta_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;
  static cutlass::arch::CacheOperation::Kind const kCacheOpGammaBeta =
      CacheOpGammaBeta;

   
   
   

   
  using FragmentC = typename Policy::Operator::FragmentC;

   
  using Operator = typename Policy::Operator;

   
  using ArchTag = arch::Sm80;
  
   
  static ComplexTransform const kTransformA = Operator::kTransformA;

   
  static ComplexTransform const kTransformB = Operator::kTransformB;

   
  struct Detail {

    static_assert(Base::kWarpGemmIterations > 1,
                  "The pipelined structure requires at least two warp-level "
                  "GEMM operations.");

     
    static int const AsyncCopyIterationsPerStageA =
        IteratorA::ThreadMap::Iterations::kCount;

     
    static int const AsyncCopyIterationsPerStageB =
        IteratorB::ThreadMap::Iterations::kCount;

     
    static int const kStages = Stages;

     
    static int const kAccessesPerGroupA =
        (AsyncCopyIterationsPerStageA + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

     
    static int const kAccessesPerGroupB =
        (AsyncCopyIterationsPerStageB + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;
  };

 private:

  using WarpLoadedFragmentA = typename Operator::FragmentA;
  using WarpLoadedFragmentB = typename Operator::FragmentB;
  using WarpTransformedFragmentA = typename Operator::TransformedFragmentA;
  using WarpTransformedFragmentB = typename Operator::TransformedFragmentB;

  using WarpLoadedFragmentVarMean = typename IteratorVarMean::Fragment;
  using WarpLoadedFragmentGammaBeta =
      typename WarpIteratorGammaBeta::Fragment;


 private:

   
   
   

   
  SmemIteratorA smem_iterator_A_;

   
  SmemIteratorGammaBeta smem_iterator_A_gamma_beta_;

   
  SmemIteratorB smem_iterator_B_;

  int warp_idx_m_;

  int warp_idx_n_;

public:

   
  CUTLASS_DEVICE
  MmaLayernormMainloopFusionMultistage(
       
      typename Base::SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx
    ):
      Base(shared_storage, thread_idx, warp_idx, lane_idx),
      smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
      smem_iterator_A_gamma_beta_(shared_storage.operand_A_gamma_beta_ref(),
                                  thread_idx),
      smem_iterator_B_(shared_storage.operand_B_ref(), thread_idx)
  {
     
     
     
     
     

    int warp_idx_mn = warp_idx % (Base::WarpCount::kM * Base::WarpCount::kN);
    int warp_idx_k = warp_idx / (Base::WarpCount::kM * Base::WarpCount::kN);

    warp_idx_m_ = warp_idx_mn % Base::WarpCount::kM;
    warp_idx_n_ = warp_idx_mn / Base::WarpCount::kM;

     
    this->warp_tile_iterator_A_.add_tile_offset(
        {warp_idx_m_, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_A_gamma_beta_.add_tile_offset(
        {warp_idx_m_, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_B_.add_tile_offset(
        {Base::kWarpGemmIterations * warp_idx_k, warp_idx_n_});
  }

  CUTLASS_DEVICE
  void copy_tiles_and_advance(IteratorA &iterator_A,
                              IteratorGammaBeta &iterator_A_gamma_beta,
                              IteratorB &iterator_B,
                              int group_start_A = 0, int group_start_B = 0) {
    iterator_A.set_iteration_index(group_start_A *
                                   IteratorA::kAccessesPerVector);
    this->smem_iterator_A_.set_iteration_index(group_start_A);

     
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupA; ++j) {
      if (group_start_A + j < Detail::AsyncCopyIterationsPerStageA) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                this->smem_iterator_A_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                              IteratorA::ThreadMap::kElementsPerAccess /
                              IteratorA::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_A.get();

          if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
                dst_ptr + v, gmem_ptr, iterator_A.valid());
          } else {
            cutlass::arch::cp_async<kSrcBytes, kCacheOpA>(
                dst_ptr + v, gmem_ptr, iterator_A.valid());
          }

          ++iterator_A;
        }

        ++this->smem_iterator_A_;
      }
    }

     
     
    if (group_start_A == 0) {
      typename IteratorGammaBeta::AccessType *dst_ptr =
          reinterpret_cast<typename IteratorGammaBeta::AccessType *>(
              this->smem_iterator_A_gamma_beta_.get());

      int const kSrcBytes =
          sizeof_bits<typename IteratorGammaBeta::Element>::value *
          IteratorGammaBeta::kElementsPerAccess / 8;

      cutlass::arch::cp_async<kSrcBytes, kCacheOpGammaBeta>(
          dst_ptr, iterator_A_gamma_beta.get(), iterator_A_gamma_beta.valid());
    }

    iterator_B.set_iteration_index(group_start_B *
                                   IteratorB::kAccessesPerVector);
    this->smem_iterator_B_.set_iteration_index(group_start_B);

     
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupB; ++j) {
      if (group_start_B + j < Detail::AsyncCopyIterationsPerStageB) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                this->smem_iterator_B_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorB::Element>::value *
                              IteratorB::ThreadMap::kElementsPerAccess /
                              IteratorB::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_B.get();

          if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B.valid());
          } else {
            cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B.valid());
          }

          ++iterator_B;
        }
        ++this->smem_iterator_B_;
      }
    }
  }

   
  CUTLASS_DEVICE
  void operator()(
       
      int gemm_k_iterations,
       
      FragmentC &accum,
       
      IteratorA iterator_A,
       
      IteratorB iterator_B,
       
      IteratorVarMean iterator_var_mean,
       
      IteratorGammaBeta iterator_A_gamma_beta,
       
      FragmentC const &src_accum) {

     
     
     
     

    WarpLoadedFragmentVarMean warp_loaded_frag_var_mean;
    iterator_var_mean.add_tile_offset({0, warp_idx_m_});
    iterator_var_mean.load(warp_loaded_frag_var_mean);

    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Base::kStages - 1;
         ++stage, --gemm_k_iterations) {

      iterator_A.clear_mask(gemm_k_iterations == 0);
      iterator_A_gamma_beta.clear_mask(gemm_k_iterations == 0);
      iterator_B.clear_mask(gemm_k_iterations == 0);

      iterator_A.set_iteration_index(0);
      this->smem_iterator_A_.set_iteration_index(0);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                this->smem_iterator_A_.get());

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          int const kSrcBytes =
              sizeof_bits<typename IteratorA::Element>::value *
              IteratorA::ThreadMap::kElementsPerAccess /
              IteratorA::kAccessesPerVector / 8;

          int src_bytes = (iterator_A.valid() ? kSrcBytes : 0);

          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
              dst_ptr + v, iterator_A.get(), iterator_A.valid());

          ++iterator_A;
        }

        ++this->smem_iterator_A_;
      }

       
       
      {
        typename IteratorGammaBeta::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorGammaBeta::AccessType *>(
                this->smem_iterator_A_gamma_beta_.get());

        int const kSrcBytes =
            sizeof_bits<typename IteratorGammaBeta::Element>::value *
            IteratorGammaBeta::kElementsPerAccess / 8;

        cutlass::arch::cp_async<kSrcBytes, kCacheOpGammaBeta>(
            dst_ptr, iterator_A_gamma_beta.get(), iterator_A_gamma_beta.valid());
      }

      iterator_B.set_iteration_index(0);
      this->smem_iterator_B_.set_iteration_index(0);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                this->smem_iterator_B_.get());

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          int const kSrcBytes =
              sizeof_bits<typename IteratorB::Element>::value *
              IteratorB::ThreadMap::kElementsPerAccess /
              IteratorB::kAccessesPerVector / 8;

          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
              dst_ptr + v, iterator_B.get(), iterator_B.valid());

          ++iterator_B;
        }

        ++this->smem_iterator_B_;
      }

       
      iterator_A.add_tile_offset({0, 1});
      iterator_A_gamma_beta.add_tile_offset({0, 1});
      iterator_B.add_tile_offset({1, 0});

      this->smem_iterator_A_.add_tile_offset({0, 1});
      this->smem_iterator_A_gamma_beta_.add_tile_offset({0, 1});
      this->smem_iterator_B_.add_tile_offset({1, 0});

       
      cutlass::arch::cp_async_fence();
    }

     
    accum = src_accum;

     
    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    __syncthreads();

     
     
    WarpLoadedFragmentA warp_loaded_frag_A[2];
    WarpLoadedFragmentB warp_loaded_frag_B[2];
    WarpLoadedFragmentGammaBeta warp_loaded_frag_A_gamma_beta[2];
    WarpTransformedFragmentA warp_transformed_frag_A[2];
    WarpTransformedFragmentB warp_transformed_frag_B[2];

    Operator warp_mma;
    cutlass::gemm::warp::LayernormScaleBiasTransform<WarpTransformedFragmentA,
                                            WarpLoadedFragmentVarMean,
                                            WarpLoadedFragmentGammaBeta>
                         elementwise_transform;
 
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_gamma_beta_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.set_kgroup_index(0);

    this->warp_tile_iterator_A_.load(warp_loaded_frag_A[0]);
    this->warp_tile_iterator_A_gamma_beta_.load(
        warp_loaded_frag_A_gamma_beta[0]);
    this->warp_tile_iterator_B_.load(warp_loaded_frag_B[0]);

    ++this->warp_tile_iterator_A_;
    ++this->warp_tile_iterator_A_gamma_beta_;
    ++this->warp_tile_iterator_B_;

    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_A_gamma_beta.clear_mask(gemm_k_iterations == 0);
    iterator_B.clear_mask(gemm_k_iterations == 0);

    int smem_write_stage_idx = Base::kStages - 1;
    int smem_read_stage_idx = 0;

    warp_mma.transform(warp_transformed_frag_A[0], warp_transformed_frag_B[0],
                       warp_loaded_frag_A[0], warp_loaded_frag_B[0]);

    elementwise_transform(warp_transformed_frag_A[0],
                         warp_loaded_frag_var_mean,
                         warp_loaded_frag_A_gamma_beta[0]);

     
     
     

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1);) {
       
       
       

       
       
      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations;
           ++warp_mma_k) {

         
         

        this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_A_gamma_beta_.set_kgroup_index(
            (warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        
        this->warp_tile_iterator_A_.load(warp_loaded_frag_A[(warp_mma_k + 1) % 2]);
        this->warp_tile_iterator_A_gamma_beta_.load(
            warp_loaded_frag_A_gamma_beta[(warp_mma_k + 1) % 2]);
        this->warp_tile_iterator_B_.load(warp_loaded_frag_B[(warp_mma_k + 1) % 2]);

        ++this->warp_tile_iterator_A_;
        ++this->warp_tile_iterator_A_gamma_beta_;
        ++this->warp_tile_iterator_B_;

        if (warp_mma_k > 0) {
          warp_mma.transform(warp_transformed_frag_A[warp_mma_k % 2],
                             warp_transformed_frag_B[warp_mma_k % 2],
                             warp_loaded_frag_A[warp_mma_k % 2],
                             warp_loaded_frag_B[warp_mma_k % 2]);

          elementwise_transform(warp_transformed_frag_A[warp_mma_k % 2],
                               warp_loaded_frag_var_mean,
                               warp_loaded_frag_A_gamma_beta[warp_mma_k % 2]);
        }

        warp_mma(
          accum, 
          warp_transformed_frag_A[warp_mma_k % 2],
          warp_transformed_frag_B[warp_mma_k % 2], 
          accum
        );

         
        if (warp_mma_k < Base::kWarpGemmIterations - 1) {
          int group_start_iteration_A, group_start_iteration_B;

          group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
          group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;

          copy_tiles_and_advance(iterator_A, iterator_A_gamma_beta, iterator_B,
	  		       group_start_iteration_A, 
                               group_start_iteration_B);
        }

        if (warp_mma_k + 2 == Base::kWarpGemmIterations) {
          int group_start_iteration_A, group_start_iteration_B;
          group_start_iteration_A =
              (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
          group_start_iteration_B =
              (warp_mma_k + 1) * Detail::kAccessesPerGroupB;

          copy_tiles_and_advance(iterator_A, iterator_A_gamma_beta, iterator_B,
	                               group_start_iteration_A, 
                                 group_start_iteration_B);

           
          cutlass::arch::cp_async_fence();

           
          arch::cp_async_wait<Base::kStages - 2>();
          __syncthreads();

           
          iterator_A.add_tile_offset({0, 1});
          iterator_A_gamma_beta.add_tile_offset({0, 1});
          iterator_B.add_tile_offset({1, 0});

          this->smem_iterator_A_.add_tile_offset({0, 1});
          this->smem_iterator_A_gamma_beta_.add_tile_offset({0, 1});
          this->smem_iterator_B_.add_tile_offset({1, 0});

           
           
          if (smem_write_stage_idx == (Base::kStages - 1)) {
            this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
            this->smem_iterator_A_gamma_beta_.add_tile_offset({0, -Base::kStages});
            this->smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
            smem_write_stage_idx = 0;
          } else {
            ++smem_write_stage_idx;
          }

          if (smem_read_stage_idx == (Base::kStages - 1)) {
            this->warp_tile_iterator_A_.add_tile_offset(
                {0, -Base::kStages * Policy::kPartitionsK *
                        Base::kWarpGemmIterations});
            this->warp_tile_iterator_A_gamma_beta_.add_tile_offset(
                {0, -Base::kStages * Policy::kPartitionsK *
                        Base::kWarpGemmIterations});
            this->warp_tile_iterator_B_.add_tile_offset(
                {-Base::kStages * Policy::kPartitionsK *
                     Base::kWarpGemmIterations,
                 0});
            smem_read_stage_idx = 0;
          } else {
            ++smem_read_stage_idx;
          }

          --gemm_k_iterations;
          iterator_A.clear_mask(gemm_k_iterations == 0);
          iterator_A_gamma_beta.clear_mask(gemm_k_iterations == 0);
          iterator_B.clear_mask(gemm_k_iterations == 0);
        }

         
         
        if (warp_mma_k + 1 == Base::kWarpGemmIterations) {
          warp_mma.transform(warp_transformed_frag_A[(warp_mma_k + 1) % 2],
                             warp_transformed_frag_B[(warp_mma_k + 1) % 2],
                             warp_loaded_frag_A[(warp_mma_k + 1) % 2],
                             warp_loaded_frag_B[(warp_mma_k + 1) % 2]);

          elementwise_transform(
              warp_transformed_frag_A[(warp_mma_k + 1) % 2],
              warp_loaded_frag_var_mean,
              warp_loaded_frag_A_gamma_beta[(warp_mma_k + 1) % 2]);
        }
      }

    }
    
     
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();

  }
};

 

}   
}   
}   

 
