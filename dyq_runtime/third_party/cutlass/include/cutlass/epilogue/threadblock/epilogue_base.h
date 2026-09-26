 
 

#pragma once

#if !defined(__CUDACC_RTC__)
#include <type_traits>
#include <utility>
#endif

#include <cuda/std/cassert>

#include "cutlass/cutlass.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/layout/vector.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/tensor_coord.h"
#include "cutlass/aligned_buffer.h"

#include "cutlass/gemm/gemm.h"

#include "cutlass/transform/pitch_linear_thread_map.h"

 

namespace cutlass {
namespace epilogue {
namespace threadblock {

 

 
 
 
 
 
 
 
 
 
 

template<class> 
struct TypeSink {  typedef void type; };

template<class T> using TypeSinkT = typename TypeSink<T>::type;

template<class T, class=void> struct IsEpilogueFunctorHeavy {
  static bool const value = false;
};

template<class T> struct IsEpilogueFunctorHeavy<T, TypeSinkT< decltype( T::kIsHeavy ) > > {
  static bool const value = T::kIsHeavy;
};

 

 
template <
  typename Shape_,                           
  typename WarpShape_,                       
  int PartitionsK,                           
  typename AccumulatorFragmentIterator_,     
  typename WarpTileIterator_,                
  typename Padding_,                         
  int FragmentsPerIteration = 1
>
class EpilogueBase {
public:

  using Shape = Shape_;
  using WarpShape = WarpShape_;
  static int const kPartitionsK = PartitionsK;
  using AccumulatorFragmentIterator = AccumulatorFragmentIterator_;
  using WarpTileIterator = WarpTileIterator_;
  using Padding = Padding_;

   
  using Layout = layout::RowMajor;

   
  using AccumulatorTile = typename AccumulatorFragmentIterator::AccumulatorTile;

   
  using ElementAccumulator = typename AccumulatorTile::Element;

   
  using WarpCount = gemm::GemmShape<
    Shape::kM / WarpShape::kM,
    Shape::kN / WarpShape::kN,
    kPartitionsK
  >;

   
  static int const kFragmentsPerIteration = FragmentsPerIteration;

public:

   
  struct SharedStorage {
    
     
     
     

     
    using Element = typename WarpTileIterator::Element;

     
    using TensorRef = typename WarpTileIterator::TensorRef;

     
    using Layout = typename WarpTileIterator::Layout;
    
     
    using Shape = MatrixShape<
      WarpCount::kM * WarpTileIterator::Shape::kRow * WarpCount::kK,
      WarpCount::kN * WarpTileIterator::Shape::kColumn
    >;

     
    using StorageShape = MatrixShape<
      (Shape::kRow + Padding::kRow) * kFragmentsPerIteration, 
      Shape::kColumn + Padding::kColumn
    >;

     
     
     

    AlignedBuffer<Element, StorageShape::kCount> storage;

     
     
     

     
    CUTLASS_DEVICE
    Element *data() {
      return storage.data();
    }

     
    CUTLASS_DEVICE
    TensorRef reference() {
      return TensorRef(
        storage.data(), 
        Layout::packed({StorageShape::kRow, StorageShape::kColumn}));
    }
  };

protected:

   
   
   

  SharedStorage &shared_storage_;

   
  WarpTileIterator warp_tile_iterator_;

public:

   
  CUTLASS_DEVICE
  EpilogueBase(
    SharedStorage &shared_storage,     
    int thread_idx,                    
    int warp_idx,                      
    int lane_idx                       
  ):
    shared_storage_(shared_storage),
    warp_tile_iterator_(shared_storage.reference(), lane_idx) {

     
     
     
     
     

    int warp_k = warp_idx / (WarpCount::kM * WarpCount::kN);
    int warp_mn = warp_idx % (WarpCount::kM * WarpCount::kN);
    int warp_m = warp_mn % WarpCount::kM;
    int warp_n = warp_mn / WarpCount::kM;

    MatrixCoord warp_offset{warp_k * WarpCount::kM + warp_m, warp_n};

    warp_tile_iterator_.add_tile_offset(warp_offset);
  }
};

 

}  
}  
}  

 
