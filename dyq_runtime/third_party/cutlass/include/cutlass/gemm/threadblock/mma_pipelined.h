 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/aligned_buffer.h"
#include "cutlass/numeric_conversion.h"

#include "cutlass/numeric_types.h"
#include "cutlass/matrix_shape.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/threadblock/mma_base.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
template <
   
  typename Shape_,
   
   
  typename IteratorA_,
   
   
  typename SmemIteratorA_,
   
   
  typename IteratorB_,
   
   
  typename SmemIteratorB_,
   
  typename ElementC_,
   
  typename LayoutC_,
   
  typename Policy_,
   
  typename TransformA_ = NumericArrayConverter<
    typename SmemIteratorA_::Element, 
    typename IteratorA_::Element, 
    IteratorA_::Fragment::kElements>,
   
   
  typename TransformB_ = NumericArrayConverter<
    typename SmemIteratorB_::Element, 
    typename IteratorB_::Element, 
    IteratorB_::Fragment::kElements>,
   
  typename Enable = bool
>
class MmaPipelined : public MmaBase<Shape_, Policy_, 2> {
public:

   
  using Base = MmaBase<Shape_, Policy_, 2>;

  using Shape = Shape_;              
  using IteratorA = IteratorA_;      
  using IteratorB = IteratorB_;      
  using ElementC = ElementC_;        
  using LayoutC = LayoutC_;          
  using Policy = Policy_;            

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;

  using TransformA = TransformA_;
  using TransformB = TransformB_;

   
   
   

   
  using FragmentA = typename IteratorA::Fragment;

   
  using FragmentB = typename IteratorB::Fragment;

   
  using FragmentC = typename Policy::Operator::FragmentC;

   
  using Operator = typename Policy::Operator;

   
  using ArchTag = typename Policy::Operator::ArchTag;

   
  static ComplexTransform const kTransformA = Operator::kTransformA;

   
  static ComplexTransform const kTransformB = Operator::kTransformB;

   
  static_assert((Base::kStages==2), "MmaPipelined requires kStages set to value 2");

protected:

   
   
   

   
  Operator warp_mma;

   
  SmemIteratorA smem_iterator_A_;

   
  SmemIteratorB smem_iterator_B_;

   
  TransformA transform_A_;

   
  TransformB transform_B_;

   
  int smem_write_stage_idx;

public:

   
  CUTLASS_DEVICE
  MmaPipelined(
    typename Base::SharedStorage &shared_storage,        
    int thread_idx,                                      
    int warp_idx,                                        
    int lane_idx,                                        
    TransformA transform_A = TransformA(),               
    TransformB transform_B = TransformB()                
  ):
    Base(shared_storage, thread_idx, warp_idx, lane_idx),
    smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
    smem_iterator_B_(shared_storage.operand_B_ref(), thread_idx),
    transform_A_(transform_A),
    transform_B_(transform_B),
    smem_write_stage_idx(0)
  {

     
     
     
     
     

    int warp_idx_mn = warp_idx % (Base::WarpCount::kM * Base::WarpCount::kN);
    int warp_idx_k = warp_idx / (Base::WarpCount::kM * Base::WarpCount::kN);

    int warp_idx_m = warp_idx_mn % Base::WarpCount::kM;
    int warp_idx_n = warp_idx_mn / Base::WarpCount::kM;

     
    this->warp_tile_iterator_A_.add_tile_offset({warp_idx_m, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_B_.add_tile_offset({Base::kWarpGemmIterations * warp_idx_k, warp_idx_n});
  }


   
  CUTLASS_DEVICE
  void advance_smem_write_stage()
  {
    ++this->smem_iterator_A_;
    ++this->smem_iterator_B_;

     
    if (smem_write_stage_idx == 1) {
      this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
      this->smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
    }

    smem_write_stage_idx ^= 1;
  }

   
  CUTLASS_DEVICE
  void advance_smem_stages()
  {
    ++this->smem_iterator_A_;
    ++this->smem_iterator_B_;

     
    if (smem_write_stage_idx == 1) {
       
      this->smem_iterator_A_.add_tile_offset({0, -Base::kStages});
      this->smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
    }
    else
    {
       
      this->warp_tile_iterator_A_.add_tile_offset(
        {0, -Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations});
      this->warp_tile_iterator_B_.add_tile_offset(
        {-Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations, 0});
    }

    smem_write_stage_idx ^= 1;
  }


   
   
  CUTLASS_DEVICE
  void prologue(
    IteratorA &iterator_A,       
    IteratorB &iterator_B,       
    int &gemm_k_iterations)      
  {
     

     
    FragmentA tb_frag_A;
    tb_frag_A.clear();
    iterator_A.load(tb_frag_A);
    ++iterator_A;

     
    FragmentB tb_frag_B;
    tb_frag_B.clear();
    iterator_B.load(tb_frag_B);
    ++iterator_B;

     
    this->smem_iterator_A_.store(transform_A_(tb_frag_A));
    this->smem_iterator_B_.store(transform_B_(tb_frag_B));

     
    advance_smem_write_stage();
  }

   
  CUTLASS_DEVICE
  void gmem_wait()
  {
    __syncthreads();
  }


   
   
  CUTLASS_DEVICE
  void gemm_iters(
    int gemm_k_iterations,         
    FragmentC &accum,              
    IteratorA &iterator_A,         
    IteratorB &iterator_B)         
  {
    using WarpFragmentA = typename Operator::FragmentA;
    using WarpFragmentB = typename Operator::FragmentB;

     
    WarpFragmentA warp_frag_A[2];
    WarpFragmentB warp_frag_B[2];

     
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(warp_frag_A[0]);
    ++this->warp_tile_iterator_A_;

     
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(warp_frag_B[0]);
    ++this->warp_tile_iterator_B_;

     
    FragmentA tb_frag_A;
    FragmentB tb_frag_B;

     
    iterator_A.clear_mask(gemm_k_iterations <= 1);
    iterator_B.clear_mask(gemm_k_iterations <= 1);

     
     
     

     
    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > 0; --gemm_k_iterations) {
       
       
       

      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k) {

         
         

        if (warp_mma_k == Base::kWarpGemmIterations - 1) {

           
          this->smem_iterator_A_.store(transform_A_(tb_frag_A));

          this->smem_iterator_B_.store(transform_B_(tb_frag_B));

           
          gmem_wait();

           
          advance_smem_stages();
        }

        this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
        this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);

        this->warp_tile_iterator_A_.load(warp_frag_A[(warp_mma_k + 1) % 2]);
        this->warp_tile_iterator_B_.load(warp_frag_B[(warp_mma_k + 1) % 2]);

        ++this->warp_tile_iterator_A_;
        ++this->warp_tile_iterator_B_;

        if (warp_mma_k == 0) {

           
          tb_frag_A.clear();
          iterator_A.load(tb_frag_A);
          ++iterator_A;

           
          tb_frag_B.clear();
          iterator_B.load(tb_frag_B);
          ++iterator_B;

           
          iterator_A.clear_mask(gemm_k_iterations <= 2);
          iterator_B.clear_mask(gemm_k_iterations <= 2);
        }

        warp_mma(
          accum,
          warp_frag_A[warp_mma_k % 2],
          warp_frag_B[warp_mma_k % 2],
          accum);
      }
    }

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

     
     
    if (smem_write_stage_idx == 0)
    {
      this->warp_tile_iterator_A_.add_tile_offset(
        {0, -Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations});
      this->warp_tile_iterator_B_.add_tile_offset(
        {-Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations, 0});
    }
  }

   
  CUTLASS_DEVICE
  void operator()(
    int gemm_k_iterations,                             
    FragmentC &accum,                                  
    IteratorA iterator_A,                              
    IteratorB iterator_B,                              
    FragmentC const &src_accum)                        
  {
     
    prologue(iterator_A, iterator_B, gemm_k_iterations);

     
    gmem_wait();

     
    accum = src_accum;

     
    gemm_iters(gemm_k_iterations, accum, iterator_A, iterator_B);
  }

};

 

}  
}  
}  

 
