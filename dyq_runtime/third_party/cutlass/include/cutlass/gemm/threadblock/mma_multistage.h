 
 

#pragma once


#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/threadblock/mma_base.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
 
 
 
struct NoopSharedStageTransform {
  static bool const kEnabled = false;

  template <typename SharedStorage>
  CUTLASS_DEVICE NoopSharedStageTransform(SharedStorage &, int) {}

  CUTLASS_DEVICE void operator()(int) {}
};

 

 
 
template <
     
    typename Shape_,
     
     
     
    typename IteratorA_,
     
     
    typename SmemIteratorA_,
     
    cutlass::arch::CacheOperation::Kind CacheOpA,
     
     
     
    typename IteratorB_,
     
     
    typename SmemIteratorB_,
     
    cutlass::arch::CacheOperation::Kind CacheOpB,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename Policy_,
     
    int Stages,
     
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
     
    typename Enable = bool,
     
    typename SharedStageTransform_ = NoopSharedStageTransform>
class MmaMultistage : 
  public MmaBase<Shape_, Policy_, Stages> {
public:
   
  using Base = MmaBase<Shape_, Policy_, Stages>;
   
  using Shape = Shape_;
   
  using IteratorA = IteratorA_;
   
  using IteratorB = IteratorB_;
   
  using ElementC = ElementC_;
   
  using LayoutC = LayoutC_;
   
  using Policy = Policy_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;
  using SharedStageTransform = SharedStageTransform_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

   
   
   

   
  using FragmentC = typename Policy::Operator::FragmentC;

   
  using Operator = typename Policy::Operator;

   
  using ArchTag = arch::Sm80;

   
  static ComplexTransform const kTransformA = Operator::kTransformA;

   
  static ComplexTransform const kTransformB = Operator::kTransformB;

   
  struct Detail {

     
    static int const AsyncCopyIterationsPerStageA =
        IteratorA::ThreadMap::Iterations::kCount;

     
    static int const AsyncCopyIterationsPerStageB =
        IteratorB::ThreadMap::Iterations::kCount;

     
    static int const kStages = Stages;

     
    static int const kAccessesPerGroupA =
        (AsyncCopyIterationsPerStageA + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

     
    static int const kAccessesPerGroupB =
        (AsyncCopyIterationsPerStageB + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

     
     
     
     
    static bool const kStagedAccumulation = arch::detail::UseStagedAccumulation<Operator>::value;
  };

 private:


   
  struct PipeState {

    using WarpLoadedFragmentA = typename Operator::FragmentA;
    using WarpLoadedFragmentB = typename Operator::FragmentB;
    using WarpTransformedFragmentA = typename Operator::TransformedFragmentA;
    using WarpTransformedFragmentB = typename Operator::TransformedFragmentB;

     
    FragmentC tmp_accum_;

     
    WarpLoadedFragmentA warp_loaded_frag_A_[2];
    WarpTransformedFragmentA warp_transformed_frag_A_[2];

     
    WarpLoadedFragmentB warp_loaded_frag_B_[2];
    WarpTransformedFragmentB warp_transformed_frag_B_[2];
  };


 private:

   
   
   

   
  Operator warp_mma_;

   
  SmemIteratorA smem_iterator_A_;

   
  SmemIteratorB smem_iterator_B_;

   
  int smem_write_stage_idx_;

   
  int smem_read_stage_idx_;

   
   
  SharedStageTransform shared_stage_transform_;


public:

   
  CUTLASS_DEVICE
  MmaMultistage(
       
      typename Base::SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx
    ):
      Base(shared_storage, thread_idx, warp_idx, lane_idx),
      smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
      smem_iterator_B_(shared_storage.operand_B_ref(), thread_idx),
      smem_write_stage_idx_(0),
      smem_read_stage_idx_(0),
      shared_stage_transform_(shared_storage, thread_idx)
  {
     
     
     
     
     

    int warp_idx_mn = warp_idx % (Base::WarpCount::kM * Base::WarpCount::kN);
    int warp_idx_k = warp_idx / (Base::WarpCount::kM * Base::WarpCount::kN);

    int warp_idx_m = warp_idx_mn % Base::WarpCount::kM;
    int warp_idx_n = warp_idx_mn / Base::WarpCount::kM;

     
    this->warp_tile_iterator_A_.add_tile_offset(
        {warp_idx_m, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_B_.add_tile_offset(
        {Base::kWarpGemmIterations * warp_idx_k, warp_idx_n});
  }

   
  CUTLASS_DEVICE
  void advance_smem_read_stage()
  {
    ++smem_read_stage_idx_;

    if (smem_read_stage_idx_ == Base::kStages) {
       
      this->warp_tile_iterator_A_.add_tile_offset({0, -Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations});
      this->warp_tile_iterator_B_.add_tile_offset({-Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations, 0});
      smem_read_stage_idx_ = 0;
    }
  }

   
  CUTLASS_DEVICE
  void advance_smem_write_stage(
    IteratorA &iterator_A,
    IteratorB &iterator_B)
  {
     
    iterator_A.add_tile_offset({0, 1});
    iterator_B.add_tile_offset({1, 0});

     
    smem_iterator_A_.add_tile_offset({0, 1});
    smem_iterator_B_.add_tile_offset({1, 0});

     
    ++smem_write_stage_idx_;

    if (smem_write_stage_idx_ == Base::kStages) {
       
      smem_iterator_A_.add_tile_offset({0, -Base::kStages});
      smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
      smem_write_stage_idx_ = 0;
    }
  }

  CUTLASS_DEVICE
  void copy_tiles_and_advance(IteratorA &iterator_A, IteratorB &iterator_B,
                              int group_start_A = 0, int group_start_B = 0,
                              bool issue_copy_A = true,
                              bool issue_copy_B = true) {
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

          if (issue_copy_A) {
            if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
              cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
                  dst_ptr + v, gmem_ptr, iterator_A.valid());
            } else {
              cutlass::arch::cp_async<kSrcBytes, kCacheOpA>(
                  dst_ptr + v, gmem_ptr, iterator_A.valid());
            }
          }

          ++iterator_A;
        }

        ++this->smem_iterator_A_;
      }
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

          if (issue_copy_B) {
            if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
              cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                  dst_ptr + v, gmem_ptr, iterator_B.valid());
            } else {
              cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(
                  dst_ptr + v, gmem_ptr, iterator_B.valid());
            }
          }

          ++iterator_B;
        }
        ++this->smem_iterator_B_;
      }
    }
  }

   
   
  CUTLASS_DEVICE
  void prologue(
    IteratorA &iterator_A,       
    IteratorB &iterator_B,       
    int &gemm_k_iterations)      
  {
     
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Base::kStages - 1; ++stage, --gemm_k_iterations) {

       
      iterator_A.clear_mask(gemm_k_iterations == 0);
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

       
      advance_smem_write_stage(iterator_A, iterator_B);

       
      cutlass::arch::cp_async_fence();
    }

     
     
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

       
      SmemIteratorB last_smem_iterator_B(this->smem_iterator_B_);
      typename IteratorB::AccessType zero_B;

      zero_B.clear();
      last_smem_iterator_B.set_iteration_index(0);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {

        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                last_smem_iterator_B.get());

        *dst_ptr = zero_B;

        ++last_smem_iterator_B;
      }
    }
  }


   
  CUTLASS_DEVICE
  void gmem_wait(int transform_stage)
  {
     
    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    if constexpr (SharedStageTransform::kEnabled) {
       
       
       
       
       
      shared_stage_transform_(transform_stage);
    } else {
      __syncthreads();
    }
  }


   
  template <bool SkipStaticZeroAvTiles>
  CUTLASS_DEVICE
  void mac_loop_iter_impl(
    PipeState &pipe_state,           
    FragmentC &accum,                
    IteratorA &iterator_A,           
    IteratorB &iterator_B,           
    int &gemm_k_iterations,          
    int logical_k_tile)              
  {
     
    CUTLASS_PRAGMA_UNROLL
    for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k) {

       
      this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
      this->warp_tile_iterator_A_.load(
          pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2]);
      ++this->warp_tile_iterator_A_;

       
      this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
      this->warp_tile_iterator_B_.load(
          pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      ++this->warp_tile_iterator_B_;

       
      if (warp_mma_k > 0) {
        warp_mma_.transform(
          pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
          pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
          pipe_state.warp_loaded_frag_A_[warp_mma_k % 2],
          pipe_state.warp_loaded_frag_B_[warp_mma_k % 2]);
      }

       
       
       
       
       
       
      bool execute_mma = true;
      if constexpr (SkipStaticZeroAvTiles) {
        execute_mma = !(
            (logical_k_tile >= 17 && logical_k_tile < 24) ||
            (logical_k_tile >= 26 && logical_k_tile < 30));
      }
      if (Detail::kStagedAccumulation) {
        if (execute_mma) {
        warp_mma_(
          pipe_state.tmp_accum_,
          pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
          pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
          pipe_state.tmp_accum_
        );
        }

        if (warp_mma_k == 0) {
          plus<FragmentC> plus_accum;
          accum = plus_accum(accum, pipe_state.tmp_accum_);
          pipe_state.tmp_accum_.clear();
        }
      } else {
        if (execute_mma) {
        warp_mma_(
          accum,
          pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
          pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
          accum
        );
        }
      }

       
       
      if (warp_mma_k < Base::kWarpGemmIterations - 1) {

        int group_start_iteration_A, group_start_iteration_B;
        group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
        group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;

        const int prefetched_logical_k_tile =
            logical_k_tile + Base::kStages - 1;
        const bool issue_copy_B =
            !SkipStaticZeroAvTiles ||
            !((prefetched_logical_k_tile >= 17 &&
               prefetched_logical_k_tile < 24) ||
              (prefetched_logical_k_tile >= 26 &&
               prefetched_logical_k_tile < 30));
        copy_tiles_and_advance(
            iterator_A,
            iterator_B,
            group_start_iteration_A,
            group_start_iteration_B,
            true,
            issue_copy_B);
      }

       
       
       
      if (warp_mma_k + 2 == Base::kWarpGemmIterations) {

         
        int group_start_iteration_A = (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
        int group_start_iteration_B = (warp_mma_k + 1) * Detail::kAccessesPerGroupB;

        const int prefetched_logical_k_tile =
            logical_k_tile + Base::kStages - 1;
        const bool issue_copy_B =
            !SkipStaticZeroAvTiles ||
            !((prefetched_logical_k_tile >= 17 &&
               prefetched_logical_k_tile < 24) ||
              (prefetched_logical_k_tile >= 26 &&
               prefetched_logical_k_tile < 30));
        copy_tiles_and_advance(
          iterator_A,
          iterator_B,
          group_start_iteration_A,
          group_start_iteration_B,
          true,
          issue_copy_B);

         
        cutlass::arch::cp_async_fence();

         
        gmem_wait((smem_read_stage_idx_ + 1) % Base::kStages);

         
        advance_smem_write_stage(iterator_A, iterator_B);
        advance_smem_read_stage();

         
        --gemm_k_iterations;
        iterator_A.clear_mask(gemm_k_iterations == 0);
        iterator_B.clear_mask(gemm_k_iterations == 0);
      }

       
       
       
      if (warp_mma_k + 1 == Base::kWarpGemmIterations) {

        warp_mma_.transform(
          pipe_state.warp_transformed_frag_A_[(warp_mma_k + 1) % 2],
          pipe_state.warp_transformed_frag_B_[(warp_mma_k + 1) % 2],
          pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
          pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      }

    }
  }


   
   
  template <bool SkipStaticZeroAvTiles>
  CUTLASS_DEVICE
  void gemm_iters_impl(
      int gemm_k_iterations,         
      FragmentC &accum,              
      IteratorA &iterator_A,         
      IteratorB &iterator_B)         
  {
    PipeState pipe_state;

     
    iterator_A.clear_mask(gemm_k_iterations == 0);
    iterator_B.clear_mask(gemm_k_iterations == 0);

     
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[0]);
    ++this->warp_tile_iterator_A_;

     
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[0]);
    ++this->warp_tile_iterator_B_;

     
    warp_mma_.transform(
      pipe_state.warp_transformed_frag_A_[0],
      pipe_state.warp_transformed_frag_B_[0],
      pipe_state.warp_loaded_frag_A_[0],
      pipe_state.warp_loaded_frag_B_[0]);

    if (Detail::kStagedAccumulation) {
      pipe_state.tmp_accum_.clear();
    }

     
    int logical_k_tile = 0;
    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1);) {
      mac_loop_iter_impl<SkipStaticZeroAvTiles>(
        pipe_state,
        accum,
        iterator_A,
        iterator_B,
        gemm_k_iterations,
        logical_k_tile);
      ++logical_k_tile;
    }

    if (Detail::kStagedAccumulation) {
      plus<FragmentC> plus_accum;
      accum = plus_accum(accum, pipe_state.tmp_accum_);
    }

     
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();

  }


   
  CUTLASS_DEVICE
  void wind_down()
  {
     

     
     
    #pragma unroll
    for (int warp_mma_k = 1; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k)
    {
      this->warp_tile_iterator_A_.set_kgroup_index(warp_mma_k);
      this->warp_tile_iterator_B_.set_kgroup_index(warp_mma_k);

      ++this->warp_tile_iterator_A_;
      ++this->warp_tile_iterator_B_;
    }
    smem_read_stage_idx_++;

     
    static const int kStageIters = Policy::kPartitionsK * Base::kWarpGemmIterations;
    if (smem_read_stage_idx_ > 1)
    {
      this->warp_tile_iterator_A_.add_tile_offset({0, (-2 * kStageIters)});
      this->warp_tile_iterator_B_.add_tile_offset({(-2 * kStageIters), 0});
    }
    else
    {
      this->warp_tile_iterator_A_.add_tile_offset({0, ((Base::kStages - 2) * kStageIters)});
      this->warp_tile_iterator_B_.add_tile_offset({((Base::kStages - 2) * kStageIters), 0});
    }
    smem_read_stage_idx_ = smem_write_stage_idx_;
  }


   
  CUTLASS_DEVICE
  void operator()(
       
      int gemm_k_iterations,
       
      FragmentC &accum,
       
      IteratorA iterator_A,
       
      IteratorB iterator_B,
       
      FragmentC const &src_accum) {

     
    prologue(iterator_A, iterator_B, gemm_k_iterations);

     
    gmem_wait(smem_read_stage_idx_);

     
    accum = src_accum;

     
    gemm_iters_impl<false>(
        gemm_k_iterations, accum, iterator_A, iterator_B);
  }

   
   
   
  CUTLASS_DEVICE
  void sparse_static_zero_av(
      int gemm_k_iterations,
      FragmentC &accum,
      IteratorA iterator_A,
      IteratorB iterator_B,
      FragmentC const &src_accum) {
    prologue(iterator_A, iterator_B, gemm_k_iterations);
    gmem_wait(smem_read_stage_idx_);
    accum = src_accum;
    gemm_iters_impl<true>(
        gemm_k_iterations, accum, iterator_A, iterator_B);
  }
};

 

}   
}   
}   

 
