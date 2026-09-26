 
 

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

 

template <typename Element_>
class DirectStoreEpilogueIterator {
public:

  using Element = Element_;

  using Layout = layout::RowMajor;
  using TensorRef = TensorRef<Element, Layout>;
  using ConstTensorRef = typename TensorRef::ConstTensorRef;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using TensorCoord = MatrixCoord;

  static int const kElementsPerAccess = 1;

   
  struct Params : PredicatedTileIteratorParams {
    using Base = PredicatedTileIteratorParams;

    CUTLASS_HOST_DEVICE
    Params() { }

    CUTLASS_HOST_DEVICE
    Params(Layout const &layout) {
      stride = layout.stride(0) * sizeof(Element);
    }

    CUTLASS_HOST_DEVICE
    Params(Base const &base) : 
      Base(base) { }
  };

public:

   
   
   

  Element *pointer;      

  LongIndex stride;      

  TensorCoord extent;    

  int thread_idx;        

  TensorCoord threadblock_offset;

public:

   
  CUTLASS_DEVICE
  DirectStoreEpilogueIterator(
    PredicatedTileIteratorParams const & params,
    Element *pointer_,
    TensorCoord extent_,
    int thread_idx_,
    TensorCoord threadblock_offset_ = TensorCoord(),
    int const * indices = nullptr
  ): 
    pointer(pointer_),
    stride(params.stride / sizeof(Element)),
    extent(extent_),
    thread_idx(thread_idx_),
    threadblock_offset(threadblock_offset_)
  {

  }
};

 

}  
}  
}  

 
