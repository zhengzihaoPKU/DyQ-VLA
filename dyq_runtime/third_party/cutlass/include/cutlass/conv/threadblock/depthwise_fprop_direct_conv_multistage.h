 
 

#pragma once

#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"
#include "cutlass/arch/cache_operation.h"
#include "cutlass/conv/threadblock/depthwise_mma_base.h"

 

namespace cutlass {
namespace conv {
namespace threadblock {

 

 
 
template <
     
    typename Shape_,
     
     
     
    typename IteratorA_,
     
     
    typename SmemIteratorA_,
     
    cutlass::arch::CacheOperation::Kind CacheOpA,
     
     
     
    typename IteratorB_,
     
     
    typename SmemIteratorB_,
     
    cutlass::arch::CacheOperation::Kind CacheOpB,
     
    typename Policy_,
     
    int Stages,
     
    typename Epilogue_,
     
    conv::IteratorAlgorithm IteratorAlgorithm_ = conv::IteratorAlgorithm::kOptimized,
     
    typename Enable = bool>
class DepthwiseFpropDirectConvMultipleStage :
   public DepthwiseDirectConvMmaBase<Shape_, Policy_, Stages> {
public:
   
  using Base = DepthwiseDirectConvMmaBase<Shape_, Policy_, Stages>;
   
  using Shape = Shape_;
   
  using IteratorA = IteratorA_;
   
  using IteratorB = IteratorB_;
   
  using Policy = Policy_;

  using Epilogue = Epilogue_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

  static conv::IteratorAlgorithm const kItertorAlgorithm = IteratorAlgorithm_;

   
   
   

   

  using ElementC = typename Policy::Operator::ElementC;
  using FragmentC = typename Policy::Operator::FragmentC;

   
  using Operator = typename Policy::Operator;
  
   
  struct Detail {

     
    static int const AsyncCopyIterationsPerStageA =
        IteratorA::ThreadMap::Iterations::kCount;

     
    static int const AsyncCopyIterationsPerStageB =
        IteratorB::ThreadMap::Iterations::kCount;

     
    static int const kStages = Stages;

     
    static int const kAccessesPerGroupB = 
        (AsyncCopyIterationsPerStageB + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;
  };

 private:

  using WarpLoadedFragmentA = typename Operator::FragmentA;
  using WarpLoadedFragmentB = typename Operator::FragmentB;
  using WarpTransformedFragmentA = typename Operator::TransformedFragmentA;
  using WarpTransformedFragmentB = typename Operator::TransformedFragmentB;

 private:

   
   
   

   
  SmemIteratorA smem_iterator_A_;

   
  SmemIteratorB smem_iterator_B_;

public:

   
  CUTLASS_DEVICE
  DepthwiseFpropDirectConvMultipleStage(
       
      typename Base::SharedStorage &shared_storage,
       
      int thread_idx,
       
      int warp_idx,
       
      int lane_idx
    ):
      Base(shared_storage, thread_idx, warp_idx, lane_idx),
      smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
      smem_iterator_B_(shared_storage.operand_B_ref(), thread_idx)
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
  void copy_tiles_and_advance(IteratorA &iterator_A,
                              IteratorB &iterator_B,
                              int group_start_A = 0,
                              int group_start_B = 0) {
    if (kItertorAlgorithm == conv::IteratorAlgorithm::kFixedStrideDilation) {
       
      iterator_A.set_iteration_index(group_start_A * IteratorA::kAccessesPerVector);
      this->smem_iterator_A_.set_iteration_index(group_start_A);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(this->smem_iterator_A_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                              IteratorA::ThreadMap::kElementsPerAccess /
                              IteratorA::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
              dst_ptr + v, iterator_A.get(), iterator_A.valid());

          ++iterator_A;
        }
        ++this->smem_iterator_A_;
      }
    } else {
       
      iterator_A.set_iteration_index(group_start_A * IteratorA::kAccessesPerVector);
      this->smem_iterator_A_.set_iteration_index(group_start_A);

       
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < iterator_A.get_iteration_num(); ++j) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(this->smem_iterator_A_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                              IteratorA::ThreadMap::kElementsPerAccess /
                              IteratorA::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
              dst_ptr + v, iterator_A.get(), iterator_A.valid());

          ++iterator_A;
        }
        ++this->smem_iterator_A_;
      }
    }
  }

   
  CUTLASS_DEVICE
  void operator()(
       
      int gemm_k_iterations,
       
      FragmentC &accum,
       
      IteratorA &iterator_A,
       
      typename IteratorA::Params const &iterator_a_params,
       
      IteratorB &iterator_B,
       
      typename IteratorB::Params const &iterator_b_params,
       
      FragmentC const &src_accum,
       
      Epilogue &epilogue, 
       
      typename Epilogue::OutputOp const &output_op, 
       
      typename Epilogue::OutputTileIterator &destination_iterator,
       
      typename Epilogue::OutputTileIterator &source_iterator,

      int split_k_slices = 1
      ) {

     
     
     

     
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Base::kStages - 1; ++stage, --gemm_k_iterations) {

      if (stage == 0) {
        iterator_B.set_iteration_index(0);
        this->smem_iterator_B_.set_iteration_index(0);

         
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
          typename IteratorB::AccessType *dst_ptr =
              reinterpret_cast<typename IteratorB::AccessType *>(this->smem_iterator_B_.get());

          CUTLASS_PRAGMA_UNROLL
          for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
            int const kSrcBytes = sizeof_bits<typename IteratorB::Element>::value *
                                  IteratorB::ThreadMap::kElementsPerAccess /
                                  IteratorB::kAccessesPerVector / 8;

            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                dst_ptr + v, iterator_B.get(), iterator_B.valid());
            
            ++iterator_B;
          }

          ++this->smem_iterator_B_;
        }
      }

      if(kItertorAlgorithm == conv::IteratorAlgorithm::kFixedStrideDilation){
         
        iterator_A.set_iteration_index(0);
        this->smem_iterator_A_.set_iteration_index(0);

         
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {
          typename IteratorA::AccessType *dst_ptr =
              reinterpret_cast<typename IteratorA::AccessType *>(this->smem_iterator_A_.get());

          CUTLASS_PRAGMA_UNROLL
          for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
            int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                                  IteratorA::ThreadMap::kElementsPerAccess /
                                  IteratorA::kAccessesPerVector / 8;

            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
                dst_ptr + v, iterator_A.get(), iterator_A.valid());
          
            ++iterator_A;
          }

          ++this->smem_iterator_A_;
        }

      } else {
         
        iterator_A.set_iteration_index(0);
        this->smem_iterator_A_.set_iteration_num(iterator_A.get_iteration_num());
        this->smem_iterator_A_.set_iteration_index(0);


         
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < iterator_A.get_iteration_num(); ++j) {
          typename IteratorA::AccessType *dst_ptr =
              reinterpret_cast<typename IteratorA::AccessType *>(this->smem_iterator_A_.get());

          CUTLASS_PRAGMA_UNROLL
          for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
            int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                                  IteratorA::ThreadMap::kElementsPerAccess /
                                  IteratorA::kAccessesPerVector / 8;

            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
                dst_ptr + v, iterator_A.get(), iterator_A.valid());

            ++iterator_A;
          }

          ++this->smem_iterator_A_;
        }
      }

       
      iterator_A.advance();

      this->smem_iterator_A_.add_tile_offset({1, 0});

       
      cutlass::arch::cp_async_fence();
    }

     
     
    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    __syncthreads();

     
     
    WarpLoadedFragmentA warp_loaded_frag_A[2];
    WarpLoadedFragmentB warp_loaded_frag_B[2];
    WarpTransformedFragmentA warp_transformed_frag_A[2];
    WarpTransformedFragmentB warp_transformed_frag_B[2];

    Operator warp_mma;

    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.set_kgroup_index(0);

    this->warp_tile_iterator_A_.setup_initial_status(iterator_a_params);


    this->warp_tile_iterator_A_.load(warp_loaded_frag_A[0]);
    this->warp_tile_iterator_B_.load(warp_loaded_frag_B[0]);

    ++this->warp_tile_iterator_A_;
    ++this->warp_tile_iterator_B_;

    int smem_write_stage_idx = Base::kStages - 1;
    int smem_read_stage_idx = 0;

    warp_mma.transform(warp_transformed_frag_A[0], warp_transformed_frag_B[0],
                       warp_loaded_frag_A[0], warp_loaded_frag_B[0]);

     
     
     

    unsigned int iterations = 0;
    constexpr int inner_loop_iterations = round_up(Base::kWarpGemmIterations, 2);

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1);) {    

      accum.clear();
    
       
       
       

       
       

      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < inner_loop_iterations; ++warp_mma_k) {
        if (Base::kWarpGemmIterations % 2 == 0 || warp_mma_k + 1 != Base::kWarpGemmIterations) {
           
           

          this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Shape::kK);
          this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Shape::kK);

          this->warp_tile_iterator_A_.load(warp_loaded_frag_A[(warp_mma_k + 1) % 2]);
          this->warp_tile_iterator_B_.load(warp_loaded_frag_B[(warp_mma_k + 1) % 2]);

          ++this->warp_tile_iterator_A_;
          ++this->warp_tile_iterator_B_;
        }

        if (warp_mma_k > 0)
          warp_mma.transform(warp_transformed_frag_A[warp_mma_k % 2],
                              warp_transformed_frag_B[warp_mma_k % 2],
                              warp_loaded_frag_A[warp_mma_k % 2],
                              warp_loaded_frag_B[warp_mma_k % 2]);

         
        int group_start_iteration_A, group_start_iteration_B;

        if (warp_mma_k == 0) {
          group_start_iteration_A = 0;
          group_start_iteration_B = 0;
          copy_tiles_and_advance(
              iterator_A, iterator_B, group_start_iteration_A, group_start_iteration_B);
        }

        if (warp_mma_k < Base::kWarpGemmIterations) {
          warp_mma(
            accum, 
            warp_transformed_frag_A[warp_mma_k % 2],
            warp_transformed_frag_B[warp_mma_k % 2], 
            accum
          );
        }

        if (warp_mma_k + 1 == inner_loop_iterations)
          warp_mma.transform(warp_transformed_frag_A[(warp_mma_k + 1) % 2],
                              warp_transformed_frag_B[(warp_mma_k + 1) % 2],
                              warp_loaded_frag_A[(warp_mma_k + 1) % 2],
                              warp_loaded_frag_B[(warp_mma_k + 1) % 2]);

        if (warp_mma_k + 2 == inner_loop_iterations) {
           
          cutlass::arch::cp_async_fence();

           
          arch::cp_async_wait<Base::kStages - 2>();
          __syncthreads();

           
          iterator_A.advance();

          this->smem_iterator_A_.add_tile_offset({1, 0});

           
           
          if (smem_write_stage_idx == (Base::kStages - 1)) {
            this->smem_iterator_A_.add_tile_offset({-Base::kStages, 0});
   
            smem_write_stage_idx = 0;
          } else {
            ++smem_write_stage_idx;
          }

          if (smem_read_stage_idx == (Base::kStages - 1)) {
            this->warp_tile_iterator_A_.advance(- (Base::kStages-1) * iterator_A.get_load_size());
            smem_read_stage_idx = 0;
          } else {
            this->warp_tile_iterator_A_.advance(iterator_A.get_load_size());
            ++smem_read_stage_idx;
          }

          if (kItertorAlgorithm == conv::IteratorAlgorithm::kFixedStrideDilation) {
            this->warp_tile_iterator_A_.setup_initial_status(iterator_a_params);
          }

           
          this->warp_tile_iterator_B_.add_tile_offset({-Policy::kPartitionsK * Shape::kK, 0});

          --gemm_k_iterations;
        }
      }

       
       
       
      int32_t smem_base_offset = iterator_B.get_load_size() + (iterations % Base::kStages) * iterator_A.get_load_size();

      destination_iterator.set_tile_index(iterations * split_k_slices);
      
      source_iterator.set_tile_index(iterations * split_k_slices);
    
      epilogue(output_op, destination_iterator, accum, source_iterator, smem_base_offset);

      ++iterations;
    }

     
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();

  }

};

 

}   
}   
}   

 
