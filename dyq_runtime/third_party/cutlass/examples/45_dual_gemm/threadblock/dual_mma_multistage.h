 
 

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/threadblock/mma_base.h"
#include "dual_mma_base.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
 
template <
     
    typename Shape_,
     
     
     
    typename IteratorA_,
     
     
    typename SmemIteratorA_,
     
    cutlass::arch::CacheOperation::Kind CacheOpA,
     
     
     
    typename IteratorB0_,
     
     
    typename SmemIteratorB0_,
     
    cutlass::arch::CacheOperation::Kind CacheOpB,
     
     
     
    typename IteratorB1_,
     
     
    typename SmemIteratorB1_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Policy0_,
     
    typename Policy1_,
     
    int Stages,
     
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
     
    typename Enable = bool>
class DualMmaMultistage : 
  public DualMmaBase<Shape_, Policy0_, Policy1_, Stages> {
public:
   
  using Base = DualMmaBase<Shape_, Policy0_, Policy1_, Stages>;
   
  using Shape = Shape_;
   
  using IteratorA = IteratorA_;
   
  using IteratorB0 = IteratorB0_;
   
  using IteratorB1 = IteratorB1_;
   
  using ElementC = ElementC_;
   
  using LayoutC = LayoutC_;
   
  using Policy0 = Policy0_;
  using Policy1 = Policy1_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB0 = SmemIteratorB0_;
  using SmemIteratorB1 = SmemIteratorB1_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

   
   
   

   
  using FragmentC = typename Policy0::Operator::FragmentC;

   
  using Operator0 = typename Policy0::Operator;
  using Operator1 = typename Policy1::Operator;

   
  using ArchTag = arch::Sm80;
  
   
  static ComplexTransform const kTransformA = Operator0::kTransformA;

   
  static ComplexTransform const kTransformB0 = Operator0::kTransformB;
  static ComplexTransform const kTransformB1 = Operator1::kTransformB;

   
  struct Detail {

     
    static int const AsyncCopyIterationsPerStageA =
        IteratorA::ThreadMap::Iterations::kCount;

     
    static int const AsyncCopyIterationsPerStageB =
        IteratorB0::ThreadMap::Iterations::kCount;

     
    static int const kStages = Stages;

     
    static int const kAccessesPerGroupA =
        (AsyncCopyIterationsPerStageA + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

     
    static int const kAccessesPerGroupB =
        (AsyncCopyIterationsPerStageB + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;
  };

 private:

  using WarpLoadedFragmentA = typename Operator0::FragmentA;
  using WarpLoadedFragmentB0 = typename Operator0::FragmentB;
  using WarpLoadedFragmentB1 = typename Operator1::FragmentB;
  using WarpTransformedFragmentA = typename Operator0::TransformedFragmentA;
  using WarpTransformedFragmentB0 = typename Operator0::TransformedFragmentB;
  using WarpTransformedFragmentB1 = typename Operator1::TransformedFragmentB;

 private:

   
   
   

   
  SmemIteratorA smem_iterator_A_;

   
  SmemIteratorB0 smem_iterator_B0_;
  SmemIteratorB1 smem_iterator_B1_;

public:

   
  CUTLASS_DEVICE
  DualMmaMultistage(
       
      typename Base::SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx
    ):
      Base(shared_storage, thread_idx, warp_idx, lane_idx),
      smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
      smem_iterator_B0_(shared_storage.operand_B0_ref(), thread_idx),
      smem_iterator_B1_(shared_storage.operand_B1_ref(), thread_idx)
  {
     
     
     
     
     

    int warp_idx_mn = warp_idx % (Base::WarpCount::kM * Base::WarpCount::kN);
    int warp_idx_k = warp_idx / (Base::WarpCount::kM * Base::WarpCount::kN);

    int warp_idx_m = warp_idx_mn % Base::WarpCount::kM;
    int warp_idx_n = warp_idx_mn / Base::WarpCount::kM;

     
    this->warp_tile_iterator_A_.add_tile_offset(
        {warp_idx_m, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_B0_.add_tile_offset(
        {Base::kWarpGemmIterations * warp_idx_k, warp_idx_n});
    this->warp_tile_iterator_B1_.add_tile_offset(
        {Base::kWarpGemmIterations * warp_idx_k, warp_idx_n});
  }


  CUTLASS_DEVICE
  void copy_tiles_and_advance(IteratorA &iterator_A, IteratorB0 &iterator_B0, IteratorB1 &iterator_B1,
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

    iterator_B0.set_iteration_index(group_start_B *
                                   IteratorB0::kAccessesPerVector);
    iterator_B1.set_iteration_index(group_start_B *
                                   IteratorB1::kAccessesPerVector);
    this->smem_iterator_B0_.set_iteration_index(group_start_B);
    this->smem_iterator_B1_.set_iteration_index(group_start_B);

     
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupB; ++j) {
      if (group_start_B + j < Detail::AsyncCopyIterationsPerStageB) {
        typename IteratorB0::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB0::AccessType *>(
                this->smem_iterator_B0_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorB0::Element>::value *
                              IteratorB0::ThreadMap::kElementsPerAccess /
                              IteratorB0::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB0::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_B0.get();

          if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B0.valid());
          } else {
            cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B0.valid());
          }

          ++iterator_B0;
        }
        ++this->smem_iterator_B0_;
      }
    }
     
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupB; ++j) {
      if (group_start_B + j < Detail::AsyncCopyIterationsPerStageB) {
        typename IteratorB1::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB1::AccessType *>(
                this->smem_iterator_B1_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorB1::Element>::value *
                              IteratorB1::ThreadMap::kElementsPerAccess /
                              IteratorB1::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB1::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_B1.get();

          if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B1.valid());
          } else {
            cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B1.valid());
          }

          ++iterator_B1;
        }
        ++this->smem_iterator_B1_;
      }
    }
  }

   
  CUTLASS_DEVICE
  void operator()(
       
      int gemm_k_iterations,
       
      FragmentC &accum0,
      FragmentC &accum1,
       
      IteratorA iterator_A,
       
      IteratorB0 iterator_B0,
      IteratorB1 iterator_B1,
       
      FragmentC const &src_accum0,
      FragmentC const &src_accum1
    ) {

     
     
     

     
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Base::kStages - 1;
         ++stage, --gemm_k_iterations) {

      iterator_A.clear_mask(gemm_k_iterations == 0);
      iterator_B0.clear_mask(gemm_k_iterations == 0);
      iterator_B1.clear_mask(gemm_k_iterations == 0);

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

      iterator_B0.set_iteration_index(0);
      iterator_B1.set_iteration_index(0);
      this->smem_iterator_B0_.set_iteration_index(0);
      this->smem_iterator_B1_.set_iteration_index(0);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
        typename IteratorB0::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB0::AccessType *>(
                this->smem_iterator_B0_.get());

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB0::kAccessesPerVector; ++v) {
          int const kSrcBytes =
              sizeof_bits<typename IteratorB0::Element>::value *
              IteratorB0::ThreadMap::kElementsPerAccess /
              IteratorB0::kAccessesPerVector / 8;

          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
              dst_ptr + v, iterator_B0.get(), iterator_B0.valid());

          ++iterator_B0;
        }

        ++this->smem_iterator_B0_;
      }
       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
        typename IteratorB1::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB1::AccessType *>(
                this->smem_iterator_B1_.get());

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB1::kAccessesPerVector; ++v) {
          int const kSrcBytes =
              sizeof_bits<typename IteratorB1::Element>::value *
              IteratorB1::ThreadMap::kElementsPerAccess /
              IteratorB1::kAccessesPerVector / 8;

          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
              dst_ptr + v, iterator_B1.get(), iterator_B1.valid());

          ++iterator_B1;
        }

        ++this->smem_iterator_B1_;
      }

       
      iterator_A.add_tile_offset({0, 1});
      iterator_B0.add_tile_offset({1, 0});
      iterator_B1.add_tile_offset({1, 0});

      this->smem_iterator_A_.add_tile_offset({0, 1});
      this->smem_iterator_B0_.add_tile_offset({1, 0});
      this->smem_iterator_B1_.add_tile_offset({1, 0});

       
      cutlass::arch::cp_async_fence();
    }

     
    accum0 = src_accum0;
    accum1 = src_accum1;

     
     
     
     

    if (SharedMemoryClear == SharedMemoryClearOption::kClearLastStage) {

       
      SmemIteratorA last_smem_iterator_A(this->smem_iterator_A_);

      typename IteratorA::AccessType zero_A;
      zero_A.clear();

      last_smem_iterator_A.set_iteration_index(0);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {

        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                last_smem_iterator_A.get());

        *dst_ptr = zero_A;

        ++last_smem_iterator_A;
      }

      typename IteratorB0::AccessType zero_B;
      zero_B.clear();

       
      SmemIteratorB0 last_smem_iterator_B0(this->smem_iterator_B0_);
      last_smem_iterator_B0.set_iteration_index(0);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
        typename IteratorB0::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB0::AccessType *>(
                last_smem_iterator_B0.get());

        *dst_ptr = zero_B;

        ++last_smem_iterator_B0;
      }

       
      SmemIteratorB1 last_smem_iterator_B1(this->smem_iterator_B1_);
      last_smem_iterator_B1.set_iteration_index(0);
      typename IteratorB1::AccessType zero_B1;
      zero_B1.clear();

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {

        typename IteratorB1::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB1::AccessType *>(
                last_smem_iterator_B1.get());

        *dst_ptr = zero_B1;

        ++last_smem_iterator_B1;
      }
    }

     
     
     
     
    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    __syncthreads();

     
     
    WarpLoadedFragmentA warp_loaded_frag_A[2];
    WarpLoadedFragmentB0 warp_loaded_frag_B0[2];
    WarpLoadedFragmentB1 warp_loaded_frag_B1[2];
    WarpTransformedFragmentA warp_transformed_frag_A[2];
    WarpTransformedFragmentB0 warp_transformed_frag_B0[2];
    WarpTransformedFragmentB1 warp_transformed_frag_B1[2];

    Operator0 warp_mma0;
    Operator1 warp_mma1;

    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_B0_.set_kgroup_index(0);
    this->warp_tile_iterator_B1_.set_kgroup_index(0);

    this->warp_tile_iterator_A_.load(warp_loaded_frag_A[0]);
    this->warp_tile_iterator_B0_.load(warp_loaded_frag_B0[0]);
    this->warp_tile_iterator_B1_.load(warp_loaded_frag_B1[0]);

    ++this->warp_tile_iterator_A_;
    ++this->warp_tile_iterator_B0_;
    ++this->warp_tile_iterator_B1_;

    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_B0.clear_mask(gemm_k_iterations == 0);
    iterator_B1.clear_mask(gemm_k_iterations == 0);

    int smem_write_stage_idx = Base::kStages - 1;
    int smem_read_stage_idx = 0;

    warp_mma0.transform(warp_transformed_frag_A[0], warp_transformed_frag_B0[0],
                        warp_loaded_frag_A[0], warp_loaded_frag_B0[0]);
    warp_mma1.transform(warp_transformed_frag_A[0], warp_transformed_frag_B1[0],
                        warp_loaded_frag_A[0], warp_loaded_frag_B1[0]);

     
     
     
    plus<FragmentC> plus_accum;

    FragmentC tmp_accum0, tmp_accum1;

    if (platform::is_same<typename Operator0::MathOperator,
                          arch::OpMultiplyAddFastF32>::value
      || platform::is_same<typename Operator0::MathOperator,
                           arch::OpMultiplyAddComplexFastF32>::value) {

      tmp_accum0.clear();
      tmp_accum1.clear();
    }

     
     
     

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1);) {
       
       
       

       
       
      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations;
           ++warp_mma_k) {

        const int current_fragment = warp_mma_k % 2;
        const int next_fragment = (warp_mma_k + 1) % 2;

         
         

        this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_B0_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_B1_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        
        this->warp_tile_iterator_A_.load(warp_loaded_frag_A[next_fragment]);
        this->warp_tile_iterator_B0_.load(warp_loaded_frag_B0[next_fragment]);
        this->warp_tile_iterator_B1_.load(warp_loaded_frag_B1[next_fragment]);

        ++this->warp_tile_iterator_A_;
        ++this->warp_tile_iterator_B0_;
        ++this->warp_tile_iterator_B1_;

        if (warp_mma_k > 0) {
          warp_mma0.transform(warp_transformed_frag_A[current_fragment],
                              warp_transformed_frag_B0[current_fragment],
                              warp_loaded_frag_A[current_fragment],
                              warp_loaded_frag_B0[current_fragment]);
          warp_mma1.transform(warp_transformed_frag_A[current_fragment],
                              warp_transformed_frag_B1[current_fragment],
                              warp_loaded_frag_A[current_fragment],
                              warp_loaded_frag_B1[current_fragment]);
        }

        if (platform::is_same<typename Operator0::MathOperator,
                              arch::OpMultiplyAddFastF32>::value
          || platform::is_same<typename Operator0::MathOperator,
                               arch::OpMultiplyAddComplexFastF32>::value) {

          warp_mma0(
            tmp_accum0,
            warp_transformed_frag_A[current_fragment],
            warp_transformed_frag_B0[current_fragment], 
            tmp_accum0
          );
          warp_mma1(
            tmp_accum1,
            warp_transformed_frag_A[current_fragment],
            warp_transformed_frag_B1[current_fragment], 
            tmp_accum1
          );

          if (warp_mma_k == 0) {
            accum0 = plus_accum(accum0, tmp_accum0);
            accum1 = plus_accum(accum1, tmp_accum1);
            tmp_accum0.clear();
            tmp_accum1.clear();
          }
        } else {
          warp_mma0(
            accum0,
            warp_transformed_frag_A[current_fragment],
            warp_transformed_frag_B0[current_fragment],
            accum0
          );
          warp_mma1(
            accum1,
            warp_transformed_frag_A[current_fragment],
            warp_transformed_frag_B1[current_fragment],
            accum1
          );
        }

         
        if (warp_mma_k < Base::kWarpGemmIterations - 1) {
          int group_start_iteration_A, group_start_iteration_B;

          group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
          group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;

          copy_tiles_and_advance(iterator_A, iterator_B0, iterator_B1, group_start_iteration_A, 
                               group_start_iteration_B);
        }

        if (warp_mma_k + 2 == Base::kWarpGemmIterations) {
          int group_start_iteration_A, group_start_iteration_B;
          group_start_iteration_A =
              (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
          group_start_iteration_B =
              (warp_mma_k + 1) * Detail::kAccessesPerGroupB;

          copy_tiles_and_advance(iterator_A, iterator_B0, iterator_B1, group_start_iteration_A, 
                               group_start_iteration_B);

           
          cutlass::arch::cp_async_fence();

           
          arch::cp_async_wait<Base::kStages - 2>();
          __syncthreads();

           
          iterator_A.add_tile_offset({0, 1});
          iterator_B0.add_tile_offset({1, 0});
          iterator_B1.add_tile_offset({1, 0});

          this->smem_iterator_A_.add_tile_offset({0, 1});
          this->smem_iterator_B0_.add_tile_offset({1, 0});
          this->smem_iterator_B1_.add_tile_offset({1, 0});

           
           
          if (smem_write_stage_idx == (Base::kStages - 1)) {
            this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
            this->smem_iterator_B0_.add_tile_offset({-Base::kStages, 0});
            this->smem_iterator_B1_.add_tile_offset({-Base::kStages, 0});
            smem_write_stage_idx = 0;
          } else {
            ++smem_write_stage_idx;
          }

          if (smem_read_stage_idx == (Base::kStages - 1)) {
            this->warp_tile_iterator_A_.add_tile_offset(
                {0, -Base::kStages * Policy0::kPartitionsK *
                        Base::kWarpGemmIterations});
            this->warp_tile_iterator_B0_.add_tile_offset(
                {-Base::kStages * Policy0::kPartitionsK *
                     Base::kWarpGemmIterations,
                 0});
            this->warp_tile_iterator_B1_.add_tile_offset(
                {-Base::kStages * Policy1::kPartitionsK *
                     Base::kWarpGemmIterations,
                 0});
            smem_read_stage_idx = 0;
          } else {
            ++smem_read_stage_idx;
          }

          --gemm_k_iterations;
          iterator_A.clear_mask(gemm_k_iterations == 0);
          iterator_B0.clear_mask(gemm_k_iterations == 0);
          iterator_B1.clear_mask(gemm_k_iterations == 0);
        }

         
         
        if (warp_mma_k + 1 == Base::kWarpGemmIterations) {
          warp_mma0.transform(warp_transformed_frag_A[next_fragment],
                              warp_transformed_frag_B0[next_fragment],
                              warp_loaded_frag_A[next_fragment],
                              warp_loaded_frag_B0[next_fragment]);
          warp_mma1.transform(warp_transformed_frag_A[next_fragment],
                              warp_transformed_frag_B1[next_fragment],
                              warp_loaded_frag_A[next_fragment],
                              warp_loaded_frag_B1[next_fragment]);
        }
      }

    }

    if (platform::is_same<typename Operator0::MathOperator,
                          arch::OpMultiplyAddFastF32>::value
      || platform::is_same<typename Operator0::MathOperator,
                           arch::OpMultiplyAddComplexFastF32>::value) {
      accum0 = plus_accum(accum0, tmp_accum0); 
      accum1 = plus_accum(accum1, tmp_accum1); 
    }
 
     
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();
  }
};

 

}   
}   
}   

 
