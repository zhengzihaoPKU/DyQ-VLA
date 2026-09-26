 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/tensor_ref.h"
#include "cutlass/transform/pitch_linear_thread_map.h"
#include "cutlass/epilogue/threadblock/output_tile_thread_map.h"
#include "cutlass/arch/arch.h"
#include "cutlass/arch/memory.h"
#include "cutlass/epilogue/threadblock/predicated_tile_iterator_params.h"

 

namespace cutlass {

 

namespace epilogue {
namespace threadblock {

 

 
 
 
 
template <
  typename ThreadMap_,        
  typename Element_           
>
class PredicatedTileIteratorPredicates {
public:
  using ThreadMap = ThreadMap_;
  using Shape = typename ThreadMap::Shape;

  using Element = Element_;

  using Layout = layout::RowMajor;
  using TensorRef = TensorRef<Element, Layout>;
  using ConstTensorRef = typename TensorRef::ConstTensorRef;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using TensorCoord = MatrixCoord;

  static int const kElementsPerAccess = ThreadMap::kElementsPerAccess;
  static int const kThreads = ThreadMap::kThreads;
  static int const kIterations = ThreadMap::Count::kTile;

  static_assert( ThreadMap::Iterations::kRow > 0,"ThreadMap::Iterations::kRow must be > 0");
  static_assert( ThreadMap::Iterations::kGroup > 0,"ThreadMap::Iterations::kGroup must be > 0");
  static_assert( ThreadMap::Iterations::kCluster > 0,"ThreadMap::Iterations::kCluster must be > 0");
  static_assert( ThreadMap::Iterations::kColumn > 0,"ThreadMap::Iterations::kColumn must be > 0");

   
  using Fragment = Array<
    Element, 
    ThreadMap::Iterations::kColumn * 
    ThreadMap::Iterations::kRow * 
    ThreadMap::Iterations::kGroup * 
    ThreadMap::Iterations::kCluster * ThreadMap::kElementsPerAccess>;

   
  using AccessType = AlignedArray<Element, ThreadMap::kElementsPerAccess>;

   
   
   

   
  struct Params : PredicatedTileIteratorParams {

    CUTLASS_HOST_DEVICE
    Params() { }

    CUTLASS_HOST_DEVICE
    Params(Layout const &layout): 
      PredicatedTileIteratorParams(
        layout.stride(0) * int(sizeof(AccessType)) / kElementsPerAccess,
        make_OutputTileThreadMapDesc<ThreadMap>()
      ) 
    {
        
    }
  };

   
  struct Mask {

    static int const kCount = ThreadMap::Iterations::kColumn;

     
    bool predicates[kCount];

     
     
     
    CUTLASS_HOST_DEVICE
    Mask() {
      enable();
    }

     
    CUTLASS_HOST_DEVICE void clear() {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kCount; ++i) {
        predicates[i] = false;
      }
    }

     
    CUTLASS_DEVICE void enable() {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kCount; ++i) {
        predicates[i] = true;
      }
    }
  };

private:

   
   
   

   
  PredicatedTileIteratorParams params_;

   
  Mask mask_;

   
  Index lower_extent_row_;
  Index upper_extent_row_;

   
  Index thread_start_row_;

   
  int state_[3];
 
   
   
   

  static_assert(sizeof(lower_extent_row_) == 4, "Expected 32b extents");
  static_assert(sizeof(upper_extent_row_) == 4, "Expected 32b extents");
  static_assert(sizeof(thread_start_row_) == 4, "Expected 32b extents");
  static_assert(sizeof(PredicatedTileIteratorParams::stride) == 8, "Expected 64b strides");

private:

   
   
   

public:

   
   
   

   
  CUTLASS_DEVICE
  PredicatedTileIteratorPredicates(
    PredicatedTileIteratorParams const & params,
    TensorCoord lower_extent,
    TensorCoord upper_extent,
    int thread_idx,
    TensorCoord threadblock_offset = TensorCoord()
  ): 
    params_(params)
  {

    TensorCoord thread_offset = ThreadMap::initial_offset(thread_idx) + threadblock_offset;

    lower_extent_row_ = lower_extent.row();
    upper_extent_row_ = upper_extent.row();
    thread_start_row_ = thread_offset.row();

     
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < ThreadMap::Iterations::kColumn; ++c) {

      mask_.predicates[c] = ((thread_offset.column() 
        + ThreadMap::Delta::kColumn * c) < upper_extent.column()) &&
        ((thread_offset.column() + ThreadMap::Delta::kColumn * c) >= lower_extent.column());
    }

     
    state_[0] = state_[1] = state_[2] = 0;
  }

   
  CUTLASS_HOST_DEVICE
  PredicatedTileIteratorPredicates &operator++() {

    ++state_[0];
    thread_start_row_ += ThreadMap::Shape::kRow;

    if (state_[0] == ThreadMap::Count::kRow) {

      state_[0] = 0;
      ++state_[1];

      thread_start_row_ += (ThreadMap::Shape::kGroup - 1) *
        ThreadMap::Shape::kRow * ThreadMap::Count::kRow;

      if (state_[1] == ThreadMap::Count::kGroup) {

        state_[1] = 0;
        ++state_[2];

        thread_start_row_ += ThreadMap::Count::kGroup *
          ThreadMap::Shape::kGroup * ThreadMap::Count::kRow * ThreadMap::Shape::kRow;

        if (state_[2] == ThreadMap::Count::kCluster) {
          state_[2] = 0;
        }
      }
    }

    return *this;
  }

   
  CUTLASS_DEVICE void clear_mask() {
    mask_.clear();
  }

   
  CUTLASS_DEVICE void enable_mask() {
    mask_.enable();
  }

   
  CUTLASS_DEVICE void get_mask(Mask &mask) {
    mask = mask_;
  }

   
  CUTLASS_DEVICE void set_mask(Mask const &mask) {
    mask_ = mask;
  }

   
  CUTLASS_DEVICE Index get_lower_extent_row() {
    return lower_extent_row_;
  }

   
  CUTLASS_DEVICE Index get_upper_extent_row() {
    return upper_extent_row_;
  }

   
  CUTLASS_DEVICE Index get_thread_start_row() {
    return thread_start_row_;
  }
};

 

}  
}  
}  

 
