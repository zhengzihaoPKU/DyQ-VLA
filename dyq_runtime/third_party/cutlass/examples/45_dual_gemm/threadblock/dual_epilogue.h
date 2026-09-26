 
 

#pragma once

#include <cuda/std/cassert>

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/layout/vector.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/tensor_coord.h"
#include "cutlass/aligned_buffer.h"
#include "cutlass/functional.h"

#include "cutlass/gemm/gemm.h"

#include "cutlass/transform/pitch_linear_thread_map.h"
#include "cutlass/transform/threadblock/regular_tile_iterator.h"

#include "cutlass/epilogue/threadblock/epilogue_base.h"
#include "cutlass/epilogue/threadblock/predicated_tile_iterator.h"
#include "cutlass/numeric_types.h"

 

namespace cutlass {
namespace epilogue {
namespace threadblock {

 

 
template <
  typename Shape_,                           
  typename WarpMmaOperator_,                 
  int PartitionsK,                           
  typename OutputTileIterator_,              
  typename AccumulatorFragmentIterator_,     
  typename WarpTileIterator_,                
  typename SharedLoadIterator_,              
   
  typename OutputOp0_,
  typename OutputOp1_,
  typename OutputOp2_,
  typename Padding_,                         
  bool StoreD0 = true,
  bool StoreD1 = true,
  bool StoreD2 = true,
  int FragmentsPerPartition = 1,             
  int IterationsUnroll =                     
    (!IsEpilogueFunctorHeavy<OutputOp0_>::value)
>
class DualEpilogue {

public:

  using Base = EpilogueBase<
    Shape_, 
    typename WarpMmaOperator_::Shape, 
    PartitionsK, 
    AccumulatorFragmentIterator_, 
    WarpTileIterator_, 
    Padding_,
    FragmentsPerPartition>;

  using Shape = Shape_;
  using WarpMmaOperator = WarpMmaOperator_;
  static int const kPartitionsK = PartitionsK;
  static bool constexpr kStoreD0 = StoreD0;
  static bool constexpr kStoreD1 = StoreD1;
  static bool constexpr kStoreD2 = StoreD2;
  using OutputTileIterator = OutputTileIterator_;
  using AccumulatorFragmentIterator = AccumulatorFragmentIterator_;
  using WarpTileIterator = WarpTileIterator_;
  using SharedLoadIterator = SharedLoadIterator_;
  using OutputOp0 = OutputOp0_;
  using OutputOp1 = OutputOp1_;
  using OutputOp2 = OutputOp2_;
  using Padding = Padding_;

  using Layout = layout::RowMajor;
  using LongIndex = typename Layout::LongIndex;

   
  using AccumulatorTile = typename Base::AccumulatorTile;

   
  using ElementAccumulator = typename WarpTileIterator::Element;

   
  using ElementOutput = typename OutputTileIterator::Element;

   
  static int const kElementsPerAccess = OutputTileIterator::kElementsPerAccess;

   
  using TensorRef = typename OutputTileIterator::TensorRef;

   
  using SyncTensorRef = typename cutlass::TensorRef<int, cutlass::layout::PackedVectorLayout>;

   
  using ConstTensorRef = typename OutputTileIterator::ConstTensorRef;

   
  using OutputAccessType = Array<
    typename OutputTileIterator::Element, OutputTileIterator::kElementsPerAccess>;

   
  using AccumulatorAccessType = Array<typename WarpTileIterator::Element, OutputTileIterator::kElementsPerAccess>; 
  
   
  using WarpCount = typename Base::WarpCount;

  struct SharedStorage {
    using Element = typename WarpTileIterator::Element;

     
    using TensorRef = typename WarpTileIterator::TensorRef;

     
    using Shape = typename Base::Shape;

     
    using StorageShape = typename Base::SharedStorage::StorageShape;

     
     
     

    AlignedBuffer<Element, StorageShape::kCount> storage[2];

     
     
     

     
    CUTLASS_DEVICE
    TensorRef reference(int i) {
      return TensorRef(
        storage[i].data(), 
        Layout::packed({StorageShape::kRow, StorageShape::kColumn}));
    }
  };

  static int constexpr kSmemTiles = Base::kFragmentsPerIteration > 1 ? Base::kFragmentsPerIteration : kPartitionsK;
  static int constexpr kSmemPointerOffset = SharedStorage::StorageShape::kCount / kSmemTiles;

public:

  static_assert(SharedLoadIterator::Fragment::kElements == OutputTileIterator::Fragment::kElements,
    "Mismatch between shared load iterator and output tile iterator.");

  static_assert(OutputTileIterator::kElementsPerAccess, "OutputTileIterator::kElementsPerAccess must not be zero.");

  static_assert(!(OutputTileIterator::Fragment::kElements % OutputTileIterator::kElementsPerAccess), 
    "Divisibility");

private:

   
  SharedLoadIterator shared_load_iterator0_;
  SharedLoadIterator shared_load_iterator1_;

   
  WarpTileIterator warp_tile_iterator0_;
  WarpTileIterator warp_tile_iterator1_;

public:

   
  CUTLASS_DEVICE
  DualEpilogue(
    SharedStorage &shared_storage,     
    int thread_idx,                    
    int warp_idx,                      
    int lane_idx                      
  ):
    shared_load_iterator0_(shared_storage.reference(0), thread_idx),
    shared_load_iterator1_(shared_storage.reference(1), thread_idx),
    warp_tile_iterator0_(shared_storage.reference(0), lane_idx),
    warp_tile_iterator1_(shared_storage.reference(1), lane_idx)
  {
    int warp_k = warp_idx / (WarpCount::kM * WarpCount::kN);
    int warp_mn = warp_idx % (WarpCount::kM * WarpCount::kN);
    int warp_m = warp_mn % WarpCount::kM;
    int warp_n = warp_mn / WarpCount::kM;

    MatrixCoord warp_offset{warp_k * WarpCount::kM + warp_m, warp_n};

    warp_tile_iterator0_.add_tile_offset(warp_offset);
    warp_tile_iterator1_.add_tile_offset(warp_offset);
  }

   
  CUTLASS_DEVICE
  void operator()(
    OutputOp0 const &output_op0,
    OutputOp1 const &output_op1,
    OutputOp2 const &output_op2,
    OutputTileIterator dest0,
    OutputTileIterator dest1,
    OutputTileIterator dest2,
    AccumulatorTile const &accumulator0,
    AccumulatorTile const &accumulator1,
    OutputTileIterator source_iterator[2],
    bool writeToD2  
  ) {
     

    typename OutputTileIterator::Fragment source_fragment[2];
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 2; ++i) {
      source_fragment[i].clear();
    }

     
     
     

    AccumulatorFragmentIterator accum_fragment_iterator[2] = {accumulator0, accumulator1};

     
     
     

    #pragma unroll(IterationsUnroll ? OutputTileIterator::kIterations : 1)
    for (int iter = 0; iter < OutputTileIterator::kIterations; ++iter) {

       
       
       

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 2; ++i) {
        source_iterator[i].load(source_fragment[i]);
        ++source_iterator[i];
      }

       
       
       
      
      __syncthreads();

      acc2smem_source_needed<cutlass::make_index_sequence<OutputTileIterator::kIterations>>::push(
          iter, accum_fragment_iterator[0], this->warp_tile_iterator0_);
      acc2smem_source_needed<cutlass::make_index_sequence<OutputTileIterator::kIterations>>::push(
          iter, accum_fragment_iterator[1], this->warp_tile_iterator1_);

      __syncthreads();

       
       
       

      typename SharedLoadIterator::Fragment aligned_accum_fragment0[kPartitionsK];
      typename SharedLoadIterator::Fragment aligned_accum_fragment1[kPartitionsK];

      shared_load_iterator0_.load(aligned_accum_fragment0[0]);
      shared_load_iterator1_.load(aligned_accum_fragment1[0]);

       
      if (kPartitionsK > 1) {

        plus <typename SharedLoadIterator::Fragment> add_fragments;

        CUTLASS_PRAGMA_UNROLL
        for ( int i = 1; i < kPartitionsK; ++i) {
          shared_load_iterator0_.add_pointer_offset(kSmemPointerOffset);
          shared_load_iterator1_.add_pointer_offset(kSmemPointerOffset);
          shared_load_iterator0_.load(aligned_accum_fragment0[i]);
          shared_load_iterator1_.load(aligned_accum_fragment1[i]);
          aligned_accum_fragment0[0] = add_fragments(aligned_accum_fragment0[0], aligned_accum_fragment0[i]);
          aligned_accum_fragment1[0] = add_fragments(aligned_accum_fragment1[0], aligned_accum_fragment1[i]);
        }

        shared_load_iterator0_.add_pointer_offset((1 - kPartitionsK) * kSmemPointerOffset);
        shared_load_iterator1_.add_pointer_offset((1 - kPartitionsK) * kSmemPointerOffset);
      }

       
       
       
     
      typename OutputTileIterator::Fragment output_fragment[3];

      apply_output_operator_(output_fragment,
        output_op0, output_op1, output_op2,
        aligned_accum_fragment0[0], aligned_accum_fragment1[0],
        source_fragment);


       
       
       

      if (kStoreD0) {
        dest0.store(output_fragment[0]);
        ++dest0;
      }
      if (kStoreD1) {
        dest1.store(output_fragment[1]);
        ++dest1;
      }
      if (kStoreD2 && writeToD2) {
        dest2.store(output_fragment[2]);
        ++dest2;
      }
    }
  }

private:

  static_assert(kPartitionsK == 1 || Base::kFragmentsPerIteration == 1, "One of these must be exactly 1.");

  template<class Seq>
  struct acc2smem_source_needed;

  template <size_t... Seq>
  struct acc2smem_source_needed<cutlass::index_sequence<Seq...>> {
    template<int Advance>
    CUTLASS_DEVICE
    static void helper(AccumulatorFragmentIterator accum_fragment_iterator,
                       WarpTileIterator &warp_tile_iterator) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Advance; i++) {
        ++accum_fragment_iterator;
      }

      typename AccumulatorFragmentIterator::Fragment accum_fragment;
      accum_fragment_iterator.load(accum_fragment);
      warp_tile_iterator.store(accum_fragment);
    }

    CUTLASS_DEVICE
    static void push(size_t pos,
                     AccumulatorFragmentIterator const &iterator_begin,
                     WarpTileIterator &warp_tile_iterator) {
      int dummy[] = {(pos == Seq) && (helper<Seq>(iterator_begin, warp_tile_iterator), 0)...};
    }
  };

   
  CUTLASS_DEVICE
  void apply_output_operator_(
    typename OutputTileIterator::Fragment (&output_fragment)[3],
    OutputOp0 const &output_op0,
    OutputOp1 const &output_op1,
    OutputOp2 const &output_op2,
    typename SharedLoadIterator::Fragment const& aligned_accum_fragment0,
    typename SharedLoadIterator::Fragment const& aligned_accum_fragment1,
    typename OutputTileIterator::Fragment const (&source_fragment)[2]) {
      
    OutputAccessType* output_frag_ptr[3] = {
      reinterpret_cast<OutputAccessType *>(&output_fragment[0]),
      reinterpret_cast<OutputAccessType *>(&output_fragment[1]),
      reinterpret_cast<OutputAccessType *>(&output_fragment[2])
    };

    AccumulatorAccessType const *compute_frag_ptr[2] = {
      reinterpret_cast<AccumulatorAccessType const *>(&aligned_accum_fragment0),
      reinterpret_cast<AccumulatorAccessType const *>(&aligned_accum_fragment1)
    };

    OutputAccessType const *source_frag_ptr[2] = {
      reinterpret_cast<OutputAccessType const *>(&source_fragment[0]),
      reinterpret_cast<OutputAccessType const *>(&source_fragment[1])
    };

    int const kOutputOpIterations = 
      OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {

       
      output_frag_ptr[0][i] = output_op0(compute_frag_ptr[0][i], source_frag_ptr[0][i]);
      output_frag_ptr[1][i] = output_op1(compute_frag_ptr[1][i], source_frag_ptr[1][i]);
      if (kStoreD2) {
        output_frag_ptr[2][i] =
            output_op2(output_frag_ptr[0][i], output_frag_ptr[1][i]);
      }
    }
  }
};

 

}  
}  
}  

 
