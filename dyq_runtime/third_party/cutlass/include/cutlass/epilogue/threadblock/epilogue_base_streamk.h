 
 


#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/functional.h"
#include "cutlass/block_striped.h"

 

namespace cutlass {
namespace epilogue {
namespace threadblock {

 


 
template <
  typename Shape,                           
  int PartitionsK,
  typename WarpMmaOperator,                 
  typename AccumulatorFragmentIterator>     
class EpilogueBaseStreamK
{

protected:

   
  using AccumulatorTile = typename AccumulatorFragmentIterator::AccumulatorTile;

   
  using WarpCount = gemm::GemmShape<
                        Shape::kM / WarpMmaOperator::Shape::kM,
                        Shape::kN / WarpMmaOperator::Shape::kN,
                        PartitionsK>;

   
  static int const kBlockThreads = 32 * WarpCount::kCount;

   
  using ElementAccumulator = typename WarpMmaOperator::ElementC;

   
  using AccumulatorFragment = typename AccumulatorFragmentIterator::Fragment;

public:

   
  static int const kAccumulatorFragments = AccumulatorFragmentIterator::Policy::kIterations;

protected:

   
  static int const kOutputTileFragments = kBlockThreads * kAccumulatorFragments;

   
  using BlockStripedT = BlockStriped<kBlockThreads, AccumulatorFragment>;

   
  static const int kPeerFragmentStride = kOutputTileFragments * 2;

public:

   
  static size_t const kWorkspaceBytesPerBlock =sizeof(AccumulatorFragment) * kPeerFragmentStride;

public:

   
  int thread_idx;

public:

   
  CUTLASS_DEVICE
  EpilogueBaseStreamK(
      int thread_idx)                                        
  :
      thread_idx(thread_idx)
  {}


   
  CUTLASS_DEVICE
  void reduce(
      AccumulatorFragment &accum_fragment,                   
      int peer_idx_begin,
      int peer_idx_end,
      int reduce_fragment_idx,
      void *workspace_ptr)
  {
    plus<AccumulatorFragment> add_fragments;

    AccumulatorFragment *fragment_workspace = reinterpret_cast<AccumulatorFragment *>(workspace_ptr);

    int fragment_offset = (peer_idx_begin * kPeerFragmentStride) + (reduce_fragment_idx * kBlockThreads);

     
    BlockStripedT::load(accum_fragment, fragment_workspace + fragment_offset, this->thread_idx);

    fragment_offset += kPeerFragmentStride;          
    fragment_offset += kOutputTileFragments;         

     
    #pragma unroll 2
    for (; fragment_offset < peer_idx_end * kPeerFragmentStride; fragment_offset += kPeerFragmentStride)
    {
       
      AccumulatorFragment addend_fragment;
      BlockStripedT::load(addend_fragment, fragment_workspace + fragment_offset, this->thread_idx);

       
      accum_fragment = add_fragments(accum_fragment, addend_fragment);
    }
  }


   
  CUTLASS_DEVICE
  void share(
      int peer_idx,
      void *workspace_ptr,
      AccumulatorTile const &accumulators,
      bool started_tile)                       
  {
    AccumulatorFragment *fragment_workspace = reinterpret_cast<AccumulatorFragment *>(workspace_ptr);

    int fragment_offset = peer_idx * kPeerFragmentStride;

    if (!started_tile) {
       
      fragment_offset += kOutputTileFragments;
    }

    AccumulatorFragmentIterator accum_fragment_iterator(accumulators);

     
    CUTLASS_PRAGMA_UNROLL
    for (int iter = 0; iter < kAccumulatorFragments; ++iter)
    {
       
      AccumulatorFragment accum_fragment;
      accum_fragment_iterator.load(accum_fragment);
      ++accum_fragment_iterator;

       
      BlockStripedT::store(fragment_workspace + fragment_offset, accum_fragment, this->thread_idx);

      fragment_offset += kBlockThreads;
    }
  }

};



 

}  
}  
}  

 
