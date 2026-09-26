 
 

#pragma once

#include <cuda/std/cassert>

#if defined(__CUDACC_RTC__)
#include <cuda/std/utility>
#else
#include <utility>
#endif

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/tensor_coord.h"
#include "cutlass/aligned_buffer.h"
#include "cutlass/functional.h"
#include "cutlass/fast_math.h"
#include "cutlass/layout/vector.h"
#include "cutlass/layout/tensor.h"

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
  typename ElementC_,
  typename ElementAccumulator_,
  typename ElementCompute_,
  typename ElementZ_,
  typename ElementT_,
  int ElementsPerAccess,
  bool StoreZ = true,
  bool StoreT = true
>
struct EpilogueWithBroadcastOpBase {
  
  using ElementOutput = ElementC_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;
  using ElementZ = ElementZ_;
  using ElementT = ElementT_;
  static int const kElementsPerAccess = ElementsPerAccess;

  using FragmentAccumulator = Array<ElementAccumulator, kElementsPerAccess>;
  using FragmentCompute = Array<ElementCompute, kElementsPerAccess>;
  using FragmentC = Array<ElementOutput, kElementsPerAccess>;
  using FragmentZ = Array<ElementZ, kElementsPerAccess>;
  using FragmentT = Array<ElementT, kElementsPerAccess>;

   
  static bool const kStoreZ = StoreZ;

   
  static bool const kStoreT = StoreT;

   
  struct Params { };

   
   
   

   
  EpilogueWithBroadcastOpBase(Params const &params_) { }

   
  bool is_source_needed() const {
    return true;
  }

  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition, int k_partition_count) { }

   
  CUTLASS_HOST_DEVICE
  void operator()(
    FragmentZ &frag_Z, 
    FragmentT &frag_T, 
    FragmentAccumulator const &AB,
    FragmentC const &frag_C1,
    FragmentC const &frag_C2,
    FragmentCompute const &V) const {

  }

   
  CUTLASS_HOST_DEVICE
  void operator()(
    FragmentZ &frag_Z, 
    FragmentT &frag_T, 
    FragmentAccumulator const &AB,
    FragmentCompute const &V) const {

  }
};

 

 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
template <
  typename Shape_,                           
  typename WarpMmaOperator_,                 
  int PartitionsK,                           
  typename OutputTileIterator_,              
  typename TensorTileIterator_,              
  typename ElementVector_,                   
  typename AccumulatorFragmentIterator_,     
  typename WarpTileIterator_,                
  typename SharedLoadIterator_,              
  typename OutputOp_,                        
  typename Padding_,                         
  int FragmentsPerPartition = 1,             
  int IterationsUnroll =                     
    (!IsEpilogueFunctorHeavy<OutputOp_>::value),
  bool IsSingleSource = OutputOp_::kIsSingleSource
>
class EpilogueWithBroadcast;

template <
  typename Shape_,
  typename WarpMmaOperator_,
  int PartitionsK,
  typename OutputTileIterator_,
  typename TensorTileIterator_,
  typename ElementVector_,
  typename AccumulatorFragmentIterator_,
  typename WarpTileIterator_,
  typename SharedLoadIterator_,
  typename OutputOp_,
  typename Padding_,
  int FragmentsPerPartition,
  int IterationsUnroll
>
class EpilogueWithBroadcast<
  Shape_,
  WarpMmaOperator_,
  PartitionsK,
  OutputTileIterator_,
  TensorTileIterator_,
  ElementVector_,
  AccumulatorFragmentIterator_,
  WarpTileIterator_,
  SharedLoadIterator_,
  OutputOp_,
  Padding_,
  FragmentsPerPartition,
  IterationsUnroll,
  false
> : 
  public EpilogueBase<
    Shape_, 
    typename WarpMmaOperator_::Shape, 
    PartitionsK, 
    AccumulatorFragmentIterator_, 
    WarpTileIterator_, 
    Padding_,
    FragmentsPerPartition> {

public:

  using Base = EpilogueBase<
    Shape_, 
    typename WarpMmaOperator_::Shape, 
    PartitionsK, 
    AccumulatorFragmentIterator_, 
    WarpTileIterator_, 
    Padding_,
    FragmentsPerPartition>;

  static bool const kIsSingleSource = false;
  using Shape = Shape_;
  using WarpMmaOperator = WarpMmaOperator_;
  static int const kPartitionsK = PartitionsK;
  using OutputTileIterator = OutputTileIterator_;
  using TensorTileIterator = TensorTileIterator_;
  using ElementVector = ElementVector_;
  using AccumulatorFragmentIterator = AccumulatorFragmentIterator_;
  using WarpTileIterator = WarpTileIterator_;
  using SharedLoadIterator = SharedLoadIterator_;
  using OutputOp = OutputOp_;
  using Padding = Padding_;

  using Layout = layout::RowMajor;
  using LongIndex = typename Layout::LongIndex;

   
  using AccumulatorTile = typename Base::AccumulatorTile;

   
  using ElementAccumulator = typename WarpTileIterator::Element;

   
  using ElementCompute = typename OutputOp::ElementCompute;

   
  using FragmentCompute = Array<ElementCompute, OutputTileIterator::Fragment::kElements>;

   
  using ThreadMap = typename OutputTileIterator::ThreadMap;

   
  using BroadcastFragment = Array<
    ElementCompute, 
    ThreadMap::Iterations::kColumn * ThreadMap::kElementsPerAccess>;

   
  using ElementOutput = typename OutputTileIterator::Element;

   
  using ElementTensor = typename TensorTileIterator::Element;

   
  static int const kElementsPerAccess = OutputTileIterator::kElementsPerAccess;

   
  using TensorRef = typename OutputTileIterator::TensorRef;

   
  using SyncTensorRef = typename cutlass::TensorRef<int, cutlass::layout::PackedVectorLayout>;

   
  using ConstTensorRef = typename OutputTileIterator::ConstTensorRef;

   
  using OutputAccessType = Array<
    typename OutputTileIterator::Element, OutputTileIterator::kElementsPerAccess>;

   
  using AccumulatorAccessType = Array<typename WarpTileIterator::Element, OutputTileIterator::kElementsPerAccess>; 

   
  using ComputeAccessType = Array<ElementCompute, OutputTileIterator::kElementsPerAccess>;

   
  using TensorAccessType = Array<ElementTensor, OutputTileIterator::kElementsPerAccess>;
  
   
  using WarpCount = typename Base::WarpCount;

   
  using BaseSharedStorage = typename Base::SharedStorage;

  static int constexpr kSmemTiles = Base::kFragmentsPerIteration > 1 ? Base::kFragmentsPerIteration : kPartitionsK;
  static int constexpr kSmemPointerOffset = Base::SharedStorage::StorageShape::kCount / kSmemTiles;

   
  struct BroadcastDetail {

     
    static int const kWarpSize = 32;

    static int const kElementsPerAccess = ThreadMap::kElementsPerAccess;

     
    static int const kColumnsPerThread = ThreadMap::Iterations::kColumn * ThreadMap::kElementsPerAccess;

     
    static int const kRowsPerThread = ThreadMap::Iterations::kCount / ThreadMap::Iterations::kColumn;

     
    static int const kThreadCount = kWarpSize * WarpCount::kCount;

     
    static int const kThreadsPerRow = (Shape::kN / kColumnsPerThread);

     
    static int const kThreadRows = kThreadCount / kThreadsPerRow;

     
    static int const kThreadAccessesPerRow = const_max(1, (Shape::kN + kThreadCount - 1) / kThreadCount);

     
    using StorageShape = MatrixShape<
      kThreadRows,
      Shape::kN
    >;

     
    CUTLASS_DEVICE
    static void print() {
#if 0
      printf("BroadcastDetail {\n");
      printf(
        "  kColumnsPerThread: %d\nkRowsPerThread: %d\n,kThreadCount: %d\nkThreadsPerRow: %d\n"
        "kThreadRows: %d\nThreadAccessesPerRow: %d\nStorageShape: %d x %d (count: %d)\n",
        kColumnsPerThread,
        kRowsPerThread,
        kThreadCount,
        kThreadsPerRow,
        kThreadRows,
        kThreadAccessesPerRow,
        StorageShape::kRow,
        StorageShape::kColumn,
        StorageShape::kCount
      );
      printf("};\n");
#endif
    }
  };

   
  struct SharedStorage {
    union {
      BaseSharedStorage base;
    };

    CUTLASS_HOST_DEVICE
    SharedStorage() { }
  };

public:


  static_assert(SharedLoadIterator::Fragment::kElements == OutputTileIterator::Fragment::kElements,
    "Mismatch between shared load iterator and output tile iterator.");

  static_assert(OutputTileIterator::kElementsPerAccess, "OutputTileIterator::kElementsPerAccess must not be zero.");

  static_assert(!(OutputTileIterator::Fragment::kElements % OutputTileIterator::kElementsPerAccess), 
    "Divisibility");

private:

   
  SharedLoadIterator shared_load_iterator_;

   
  int thread_idx_;

public:

   
  CUTLASS_DEVICE
  EpilogueWithBroadcast(
    SharedStorage &shared_storage,                     
    int thread_idx,                                    
    int warp_idx,                                      
    int lane_idx                                       
  ):
    Base(shared_storage.base, thread_idx, warp_idx, lane_idx),
    shared_load_iterator_(shared_storage.base.reference(), thread_idx),
    thread_idx_(thread_idx)
  {

  }

   
  CUTLASS_DEVICE
  void operator()(
    OutputOp const &output_op,                         
    ElementVector const * broadcast_ptr,               
    OutputTileIterator destination_iterator,           
    AccumulatorTile const &accumulators,               
    OutputTileIterator source_iterator1,               
    OutputTileIterator source_iterator2,               
    TensorTileIterator tensor_iterator,                
    MatrixCoord const &problem_size =                  
        MatrixCoord(Shape::kM, Shape::kN),
    MatrixCoord const &threadblock_offset =            
        MatrixCoord()) {
    
    BroadcastFragment broadcast_fragment;

    load_broadcast_fragment_(broadcast_fragment, broadcast_ptr, problem_size, threadblock_offset);

    if (!output_op.is_source_needed()) {
      compute_source_not_needed_(
        output_op, 
        broadcast_fragment, 
        destination_iterator, 
        accumulators,
        tensor_iterator);
    }
    else {
      compute_source_needed_(
        output_op, 
        broadcast_fragment, 
        destination_iterator, 
        accumulators, 
        source_iterator1,
        source_iterator2,
        tensor_iterator);
    }
  }

private:

  CUTLASS_DEVICE
  void load_broadcast_fragment_(
    BroadcastFragment & broadcast_fragment,       
    ElementVector const * broadcast_ptr,          
    MatrixCoord const &problem_size,              
    MatrixCoord const &threadblock_offset         
    ) {

    broadcast_fragment.clear();
    
     
    if (!broadcast_ptr) {
      return;
    }

    int thread_initial_column = ThreadMap::initial_offset(thread_idx_).column();

    int thread_column_idx = threadblock_offset.column() + thread_initial_column;
    broadcast_ptr += thread_initial_column;

    NumericArrayConverter<ElementCompute, ElementVector, BroadcastDetail::kElementsPerAccess> converter;
    using AccessType = AlignedArray<ElementVector, BroadcastDetail::kElementsPerAccess>;
    using ComputeFragmentType = Array<ElementCompute, BroadcastDetail::kElementsPerAccess>;

    ComputeFragmentType *frag_ptr = reinterpret_cast<ComputeFragmentType *>(&broadcast_fragment);

    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < ThreadMap::Iterations::kColumn; ++j) {

      AccessType loaded;

      loaded.clear();

      if (thread_column_idx < problem_size.column()) {
        loaded = *reinterpret_cast<AccessType const *>(broadcast_ptr);
      }

      ComputeFragmentType cvt = converter(loaded);
      frag_ptr[j] = cvt;

      thread_column_idx += ThreadMap::Delta::kColumn;
      broadcast_ptr += ThreadMap::Delta::kColumn;
    }
  }

  template <class Seq>
  struct acc2smem_source_not_needed;

  template <size_t... Seq>
  struct acc2smem_source_not_needed<cutlass::index_sequence<Seq...>> {
    template <int Advance>
    CUTLASS_DEVICE static void helper(AccumulatorFragmentIterator accum_fragment_iterator,
                                      WarpTileIterator &warp_tile_iterator) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Advance; i++) {
        ++accum_fragment_iterator;
      }

      CUTLASS_PRAGMA_UNROLL
      for (int p = 0; p < Base::kFragmentsPerIteration; ++p) {
        typename AccumulatorFragmentIterator::Fragment accum_fragment;

        accum_fragment_iterator.load(accum_fragment);
        ++accum_fragment_iterator;

        warp_tile_iterator.store(accum_fragment);
        if (p < Base::kFragmentsPerIteration - 1) {
          warp_tile_iterator.add_pointer_offset(kSmemPointerOffset);
        }
      }

      if (Base::kFragmentsPerIteration > 1) {
        warp_tile_iterator.add_pointer_offset(kSmemPointerOffset *
                                              (1 - Base::kFragmentsPerIteration));
      }
    }

    CUTLASS_DEVICE
    static void push(size_t pos,
                     AccumulatorFragmentIterator const &iterator_begin,
                     WarpTileIterator &warp_tile_iterator) {
      int dummy[] = {
          (pos == (Seq * Base::kFragmentsPerIteration)) &&
          (helper<Seq * Base::kFragmentsPerIteration>(iterator_begin, warp_tile_iterator), 0)...};

      CUTLASS_UNUSED(dummy[0]);
    }
  };

   
  CUTLASS_DEVICE
  void compute_source_not_needed_(
    OutputOp const &output_op,                         
    BroadcastFragment const &broadcast_fragment,       
    OutputTileIterator destination_iterator,           
    AccumulatorTile const &accumulators,               
    TensorTileIterator tensor_iterator                 
    ) { 

     
     
     

    AccumulatorFragmentIterator accum_fragment_iterator(accumulators);

     
     
     

     
    #pragma unroll(IterationsUnroll ? OutputTileIterator::kIterations / Base::kFragmentsPerIteration : 1)
    for (int iter = 0; iter < OutputTileIterator::kIterations; iter += Base::kFragmentsPerIteration) {

       
       
       
      

      __syncthreads();

      acc2smem_source_not_needed<
          cutlass::make_index_sequence<OutputTileIterator::kIterations /
                                   Base::kFragmentsPerIteration>>::push(iter,
                                                                        accum_fragment_iterator,
                                                                        this->warp_tile_iterator_);

      __syncthreads();

       
       
       

      CUTLASS_PRAGMA_UNROLL
      for (int p = 0; p < Base::kFragmentsPerIteration; ++p) {


        typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];

        shared_load_iterator_.load(aligned_accum_fragment[0]);

        if (p < Base::kFragmentsPerIteration - 1) {
          shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
        }
        else if (kPartitionsK > 1) {

          plus <typename SharedLoadIterator::Fragment> add_fragments;

          CUTLASS_PRAGMA_UNROLL
          for ( int i = 1; i < kPartitionsK; ++i) {
            shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
            shared_load_iterator_.load(aligned_accum_fragment[i]);
            aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
          }

          shared_load_iterator_.add_pointer_offset((1 - kPartitionsK) * kSmemPointerOffset);
        }

         
         
         

        typename OutputTileIterator::Fragment frag_Z;
        typename TensorTileIterator::Fragment frag_T;

        apply_output_operator_source_not_needed_(
          frag_Z,
          frag_T,
          output_op,
          aligned_accum_fragment[0],
          broadcast_fragment);

         
         
         

        if (OutputOp::kStoreZ) {
          destination_iterator.store(frag_Z);
          ++destination_iterator;
        }

        if (OutputOp::kStoreT) {
          tensor_iterator.store(frag_T);
          ++tensor_iterator;
        }
      }

      if (Base::kFragmentsPerIteration > 1) {
        shared_load_iterator_.add_pointer_offset(kSmemPointerOffset * (1 - Base::kFragmentsPerIteration));
      }
    }
  }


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
  void compute_source_needed_(
    OutputOp const &output_op,                     
    BroadcastFragment const &broadcast_fragment,   
    OutputTileIterator destination_iterator,       
    AccumulatorTile const &accumulators,           
    OutputTileIterator source_iterator1,           
    OutputTileIterator source_iterator2,           
    TensorTileIterator tensor_iterator             
    ) { 
    
    typename OutputTileIterator::Fragment source_fragment1;
    source_fragment1.clear();
    typename OutputTileIterator::Fragment source_fragment2;
    source_fragment2.clear();

     
     
     

    AccumulatorFragmentIterator accum_fragment_iterator(accumulators);

     
     
     

    #pragma unroll(IterationsUnroll ? OutputTileIterator::kIterations : 1)
    for (int iter = 0; iter < OutputTileIterator::kIterations; ++iter) {

       
       
       

      source_iterator1.load(source_fragment1);
      ++source_iterator1;

      source_iterator2.load(source_fragment2);
      ++source_iterator2;

       
       
       
      
      __syncthreads();

      acc2smem_source_needed<cutlass::make_index_sequence<OutputTileIterator::kIterations>>::push(
          iter, accum_fragment_iterator, this->warp_tile_iterator_);

      __syncthreads();

       
       
       

      typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];

      shared_load_iterator_.load(aligned_accum_fragment[0]);

       
      if (kPartitionsK > 1)
      {
        plus <typename SharedLoadIterator::Fragment> add_fragments;
        const int tile_row_offset = Base::SharedStorage::StorageShape::kRow / PartitionsK;

        CUTLASS_PRAGMA_UNROLL
        for ( int i = 1; i < kPartitionsK; ++i) {
          shared_load_iterator_.add_tile_offset({tile_row_offset , 0});
          shared_load_iterator_.load(aligned_accum_fragment[i]);
          aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
        }

        shared_load_iterator_.add_tile_offset({-1 * (kPartitionsK-1) * tile_row_offset, 0});
      }

       
       
       

      typename OutputTileIterator::Fragment frag_Z;
      typename TensorTileIterator::Fragment frag_T;

      apply_output_operator_(
        frag_Z,
        frag_T,
        output_op,
        aligned_accum_fragment[0],
        source_fragment1,
        source_fragment2,
        broadcast_fragment);

       
       
       

      if (OutputOp::kStoreZ) {
        destination_iterator.store(frag_Z);
        ++destination_iterator;
      }

      if (OutputOp::kStoreT) {
        tensor_iterator.store(frag_T);
        ++tensor_iterator;
      }
    }
  }

   
  CUTLASS_DEVICE
  void apply_output_operator_(
    typename OutputTileIterator::Fragment &frag_Z,
    typename TensorTileIterator::Fragment &frag_T,
    OutputOp const &output_op,
    typename SharedLoadIterator::Fragment const &frag_AB,
    typename OutputTileIterator::Fragment const &frag_C1,
    typename OutputTileIterator::Fragment const &frag_C2,
    BroadcastFragment const &frag_Broadcast) {

    using AccessTypeZ = Array<typename OutputTileIterator::Element, kElementsPerAccess>;
    using AccessTypeT = Array<typename TensorTileIterator::Element, kElementsPerAccess>;
    using AccessTypeBroadcast = Array<ElementCompute, kElementsPerAccess>;

    AccessTypeZ *frag_Z_ptr = reinterpret_cast<AccessTypeZ *>(&frag_Z);
    AccessTypeT *frag_T_ptr = reinterpret_cast<AccessTypeT *>(&frag_T);
    
    AccumulatorAccessType const *frag_AB_ptr = 
      reinterpret_cast<AccumulatorAccessType const *>(&frag_AB);

    OutputAccessType const *frag_C1_ptr =
      reinterpret_cast<OutputAccessType const *>(&frag_C1);

    OutputAccessType const *frag_C2_ptr =
      reinterpret_cast<OutputAccessType const *>(&frag_C2);

    AccessTypeBroadcast const *frag_Broadcast_ptr =
      reinterpret_cast<AccessTypeBroadcast const *>(&frag_Broadcast);

    int const kOutputOpIterations = 
      OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {
        output_op(
          frag_Z_ptr[i],
          frag_T_ptr[i],
          frag_AB_ptr[i],
          frag_C1_ptr[i],
          frag_C2_ptr[i],
          frag_Broadcast_ptr[i % ThreadMap::Iterations::kColumn]);
    }
  }

   
  CUTLASS_DEVICE
  void apply_output_operator_source_not_needed_(
    typename OutputTileIterator::Fragment &frag_Z,
    typename TensorTileIterator::Fragment &frag_T,
    OutputOp const &output_op,
    typename SharedLoadIterator::Fragment const &frag_AB,
    BroadcastFragment const &frag_Broadcast) {

    using AccessTypeZ = Array<typename OutputTileIterator::Element, kElementsPerAccess>;
    using AccessTypeT = Array<typename TensorTileIterator::Element, kElementsPerAccess>;
    using AccessTypeBroadcast = Array<ElementCompute, kElementsPerAccess>;

    AccessTypeZ *frag_Z_ptr = reinterpret_cast<AccessTypeZ *>(&frag_Z);
    AccessTypeT *frag_T_ptr = reinterpret_cast<AccessTypeT *>(&frag_T);
    
    AccumulatorAccessType const *frag_AB_ptr = 
      reinterpret_cast<AccumulatorAccessType const *>(&frag_AB);

    AccessTypeBroadcast const *frag_Broadcast_ptr =
      reinterpret_cast<AccessTypeBroadcast const *>(&frag_Broadcast);

    int const kOutputOpIterations = 
      OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {

      output_op(
        frag_Z_ptr[i], 
        frag_T_ptr[i], 
        frag_AB_ptr[i], 
        frag_Broadcast_ptr[i % ThreadMap::Iterations::kColumn]);
    }
  }

  public:
     
    CUTLASS_DEVICE
    void reduce(
        int reduce_fragment_idx,                         
        OutputOp const &output_op,                       
        ElementVector const * broadcast_ptr,             
        OutputTileIterator destination_iterator,         
        OutputTileIterator source_iterator1,             
        OutputTileIterator source_iterator2,             
        TensorTileIterator tensor_iterator,              
        MatrixCoord const &problem_size =                
            MatrixCoord(Shape::kM, Shape::kN),
        MatrixCoord const &threadblock_offset =          
            MatrixCoord()) 
    {

      BroadcastFragment broadcast_fragment;
      load_broadcast_fragment_(broadcast_fragment, broadcast_ptr, problem_size, threadblock_offset);

       
      typename OutputTileIterator::Fragment source_fragment1;
      source_fragment1.clear();
      typename OutputTileIterator::Fragment source_fragment2;
      source_fragment2.clear();

      if (output_op.is_source_needed())
      {
        source_iterator1 += reduce_fragment_idx;
        source_iterator1.load(source_fragment1);

        source_iterator2 += reduce_fragment_idx;
        source_iterator2.load(source_fragment2);
      }

       
      typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];
      shared_load_iterator_.load(aligned_accum_fragment[0]);

       
      if (kPartitionsK > 1)
      {
        plus <typename SharedLoadIterator::Fragment> add_fragments;

        CUTLASS_PRAGMA_UNROLL
        for ( int i = 1; i < kPartitionsK; ++i) {
          shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
          shared_load_iterator_.load(aligned_accum_fragment[i]);
          aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
        }
      }

       
       
       

      typename OutputTileIterator::Fragment frag_Z;
      typename TensorTileIterator::Fragment frag_T;

      if (!output_op.is_source_needed()) {
        apply_output_operator_source_not_needed_(
          frag_Z,
          frag_T,
          output_op,
          aligned_accum_fragment[0],
          broadcast_fragment);
      } else {
        apply_output_operator_(
          frag_Z,
          frag_T,
          output_op,
          aligned_accum_fragment[0],
          source_fragment1,
          source_fragment2,
          broadcast_fragment);
      }

       
       
       

      if (OutputOp::kStoreZ) {
        destination_iterator += reduce_fragment_idx;
        destination_iterator.store(frag_Z);
      }

      if (OutputOp::kStoreT) {
        tensor_iterator += reduce_fragment_idx;
        tensor_iterator.store(frag_T);
      }
    }
};


template <
  typename Shape_,
  typename WarpMmaOperator_,
  int PartitionsK,
  typename OutputTileIterator_,
  typename TensorTileIterator_,
  typename ElementVector_,
  typename AccumulatorFragmentIterator_,
  typename WarpTileIterator_,
  typename SharedLoadIterator_,
  typename OutputOp_,
  typename Padding_,
  int FragmentsPerPartition,
  int IterationsUnroll
>
class EpilogueWithBroadcast<
  Shape_,
  WarpMmaOperator_,
  PartitionsK,
  OutputTileIterator_,
  TensorTileIterator_,
  ElementVector_,
  AccumulatorFragmentIterator_,
  WarpTileIterator_,
  SharedLoadIterator_,
  OutputOp_,
  Padding_,
  FragmentsPerPartition,
  IterationsUnroll,
  true
> : 
  public EpilogueBase<
    Shape_, 
    typename WarpMmaOperator_::Shape, 
    PartitionsK, 
    AccumulatorFragmentIterator_, 
    WarpTileIterator_, 
    Padding_,
    FragmentsPerPartition> {

public:

  using Base = EpilogueBase<
    Shape_, 
    typename WarpMmaOperator_::Shape, 
    PartitionsK, 
    AccumulatorFragmentIterator_, 
    WarpTileIterator_, 
    Padding_,
    FragmentsPerPartition>;

  static bool const kIsSingleSource = true;
  using Shape = Shape_;
  using WarpMmaOperator = WarpMmaOperator_;
  static int const kPartitionsK = PartitionsK;
  using OutputTileIterator = OutputTileIterator_;
  using TensorTileIterator = TensorTileIterator_;
  using ElementVector = ElementVector_;
  using AccumulatorFragmentIterator = AccumulatorFragmentIterator_;
  using WarpTileIterator = WarpTileIterator_;
  using SharedLoadIterator = SharedLoadIterator_;
  using OutputOp = OutputOp_;
  using Padding = Padding_;

  using Layout = layout::RowMajor;
  using LongIndex = typename Layout::LongIndex;

   
  using AccumulatorTile = typename Base::AccumulatorTile;

   
  using ElementAccumulator = typename WarpTileIterator::Element;

   
  using ElementCompute = typename OutputOp::ElementCompute;

   
  using FragmentCompute = Array<ElementCompute, OutputTileIterator::Fragment::kElements>;

   
  using ThreadMap = typename OutputTileIterator::ThreadMap;

   
  using BroadcastFragment = Array<
    ElementCompute, 
    ThreadMap::Iterations::kColumn * ThreadMap::kElementsPerAccess>;

   
  using ElementOutput = typename OutputTileIterator::Element;

   
  using ElementTensor = typename TensorTileIterator::Element;

   
  static int const kElementsPerAccess = OutputTileIterator::kElementsPerAccess;

   
  using TensorRef = typename OutputTileIterator::TensorRef;

   
  using SyncTensorRef = typename cutlass::TensorRef<int, cutlass::layout::PackedVectorLayout>;

   
  using ConstTensorRef = typename OutputTileIterator::ConstTensorRef;

   
  using OutputAccessType = Array<
    typename OutputTileIterator::Element, OutputTileIterator::kElementsPerAccess>;

   
  using AccumulatorAccessType = Array<typename WarpTileIterator::Element, OutputTileIterator::kElementsPerAccess>; 

   
  using ComputeAccessType = Array<ElementCompute, OutputTileIterator::kElementsPerAccess>;

   
  using TensorAccessType = Array<ElementTensor, OutputTileIterator::kElementsPerAccess>;
  
   
  using WarpCount = typename Base::WarpCount;

   
  using BaseSharedStorage = typename Base::SharedStorage;

  static int constexpr kSmemTiles = Base::kFragmentsPerIteration > 1 ? Base::kFragmentsPerIteration : kPartitionsK;
  static int constexpr kSmemPointerOffset = Base::SharedStorage::StorageShape::kCount / kSmemTiles;

   
  struct BroadcastDetail {

     
    static int const kWarpSize = 32;

    static int const kElementsPerAccess = ThreadMap::kElementsPerAccess;

     
    static int const kColumnsPerThread = ThreadMap::Iterations::kColumn * ThreadMap::kElementsPerAccess;

     
    static int const kRowsPerThread = ThreadMap::Iterations::kCount / ThreadMap::Iterations::kColumn;

     
    static int const kThreadCount = kWarpSize * WarpCount::kCount;

     
    static int const kThreadsPerRow = (Shape::kN / kColumnsPerThread);

     
    static int const kThreadRows = kThreadCount / kThreadsPerRow;

     
    static int const kThreadAccessesPerRow = const_max(1, (Shape::kN + kThreadCount - 1) / kThreadCount);

     
    using StorageShape = MatrixShape<
      kThreadRows,
      Shape::kN
    >;

     
    CUTLASS_DEVICE
    static void print() {
#if 0
      printf("BroadcastDetail {\n");
      printf(
        "  kColumnsPerThread: %d\nkRowsPerThread: %d\n,kThreadCount: %d\nkThreadsPerRow: %d\n"
        "kThreadRows: %d\nThreadAccessesPerRow: %d\nStorageShape: %d x %d (count: %d)\n",
        kColumnsPerThread,
        kRowsPerThread,
        kThreadCount,
        kThreadsPerRow,
        kThreadRows,
        kThreadAccessesPerRow,
        StorageShape::kRow,
        StorageShape::kColumn,
        StorageShape::kCount
      );
      printf("};\n");
#endif
    }
  };

   
  struct SharedStorage {
    union {
      BaseSharedStorage base;
    };

    CUTLASS_HOST_DEVICE
    SharedStorage() { }
  };

public:


  static_assert(SharedLoadIterator::Fragment::kElements == OutputTileIterator::Fragment::kElements,
    "Mismatch between shared load iterator and output tile iterator.");

  static_assert(OutputTileIterator::kElementsPerAccess, "OutputTileIterator::kElementsPerAccess must not be zero.");

  static_assert(!(OutputTileIterator::Fragment::kElements % OutputTileIterator::kElementsPerAccess), 
    "Divisibility");

private:

   
  SharedLoadIterator shared_load_iterator_;

   
  int thread_idx_;

public:

   
  CUTLASS_DEVICE
  EpilogueWithBroadcast(
    SharedStorage &shared_storage,                     
    int thread_idx,                                    
    int warp_idx,                                      
    int lane_idx                                       
  ):
    Base(shared_storage.base, thread_idx, warp_idx, lane_idx),
    shared_load_iterator_(shared_storage.base.reference(), thread_idx),
    thread_idx_(thread_idx)
  {

  }

   
  CUTLASS_DEVICE
  void operator()(
    OutputOp const &output_op,                         
    ElementVector const * broadcast_ptr,               
    OutputTileIterator destination_iterator,           
    AccumulatorTile const &accumulators,               
    OutputTileIterator source_iterator,                
    TensorTileIterator tensor_iterator,                
    MatrixCoord const &problem_size =                  
        MatrixCoord(Shape::kM, Shape::kN),
    MatrixCoord const &threadblock_offset =            
        MatrixCoord()) {
    
    BroadcastFragment broadcast_fragment;

    load_broadcast_fragment_(broadcast_fragment, broadcast_ptr, problem_size, threadblock_offset);

    if (!output_op.is_source_needed()) {
      compute_source_not_needed_(
        output_op, 
        broadcast_fragment, 
        destination_iterator, 
        accumulators,
        tensor_iterator);
    }
    else {
      compute_source_needed_(
        output_op, 
        broadcast_fragment, 
        destination_iterator, 
        accumulators, 
        source_iterator,
        tensor_iterator);
    }
  }

private:

  CUTLASS_DEVICE
  void load_broadcast_fragment_(
    BroadcastFragment & broadcast_fragment,       
    ElementVector const * broadcast_ptr,          
    MatrixCoord const &problem_size,              
    MatrixCoord const &threadblock_offset         
    ) {

    broadcast_fragment.clear();
    
     
    if (!broadcast_ptr) {
      return;
    }

    int thread_initial_column = ThreadMap::initial_offset(thread_idx_).column();

    int thread_column_idx = threadblock_offset.column() + thread_initial_column;
    broadcast_ptr += thread_initial_column;

    NumericArrayConverter<ElementCompute, ElementVector, BroadcastDetail::kElementsPerAccess> converter;
    using AccessType = AlignedArray<ElementVector, BroadcastDetail::kElementsPerAccess>;
    using ComputeFragmentType = Array<ElementCompute, BroadcastDetail::kElementsPerAccess>;

    ComputeFragmentType *frag_ptr = reinterpret_cast<ComputeFragmentType *>(&broadcast_fragment);

    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < ThreadMap::Iterations::kColumn; ++j) {

      AccessType loaded;

      loaded.clear();

      if (thread_column_idx < problem_size.column()) {
        loaded = *reinterpret_cast<AccessType const *>(broadcast_ptr);
      }

      ComputeFragmentType cvt = converter(loaded);
      frag_ptr[j] = cvt;

      thread_column_idx += ThreadMap::Delta::kColumn;
      broadcast_ptr += ThreadMap::Delta::kColumn;
    }
  }

  template <class Seq>
  struct acc2smem_source_not_needed;

  template <size_t... Seq>
  struct acc2smem_source_not_needed<cutlass::index_sequence<Seq...>> {
    template <int Advance>
    CUTLASS_DEVICE static void helper(AccumulatorFragmentIterator accum_fragment_iterator,
                                      WarpTileIterator &warp_tile_iterator) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Advance; i++) {
        ++accum_fragment_iterator;
      }

      CUTLASS_PRAGMA_UNROLL
      for (int p = 0; p < Base::kFragmentsPerIteration; ++p) {
        typename AccumulatorFragmentIterator::Fragment accum_fragment;

        accum_fragment_iterator.load(accum_fragment);
        ++accum_fragment_iterator;

        warp_tile_iterator.store(accum_fragment);
        if (p < Base::kFragmentsPerIteration - 1) {
          warp_tile_iterator.add_pointer_offset(kSmemPointerOffset);
        }
      }

      if (Base::kFragmentsPerIteration > 1) {
        warp_tile_iterator.add_pointer_offset(kSmemPointerOffset *
                                              (1 - Base::kFragmentsPerIteration));
      }
    }

    CUTLASS_DEVICE
    static void push(size_t pos,
                     AccumulatorFragmentIterator const &iterator_begin,
                     WarpTileIterator &warp_tile_iterator) {
      int dummy[] = {
          (pos == (Seq * Base::kFragmentsPerIteration)) &&
          (helper<Seq * Base::kFragmentsPerIteration>(iterator_begin, warp_tile_iterator), 0)...};

      CUTLASS_UNUSED(dummy[0]);
    }
  };

   
  CUTLASS_DEVICE
  void compute_source_not_needed_(
    OutputOp const &output_op,                         
    BroadcastFragment const &broadcast_fragment,       
    OutputTileIterator destination_iterator,           
    AccumulatorTile const &accumulators,               
    TensorTileIterator tensor_iterator                 
    ) { 

     
     
     

    AccumulatorFragmentIterator accum_fragment_iterator(accumulators);

     
     
     

     
    #pragma unroll(IterationsUnroll ? OutputTileIterator::kIterations / Base::kFragmentsPerIteration : 1)
    for (int iter = 0; iter < OutputTileIterator::kIterations; iter += Base::kFragmentsPerIteration) {

       
       
       
      

      __syncthreads();

      acc2smem_source_not_needed<
          cutlass::make_index_sequence<OutputTileIterator::kIterations /
                                   Base::kFragmentsPerIteration>>::push(iter,
                                                                        accum_fragment_iterator,
                                                                        this->warp_tile_iterator_);

      __syncthreads();

       
       
       

      CUTLASS_PRAGMA_UNROLL
      for (int p = 0; p < Base::kFragmentsPerIteration; ++p) {


        typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];

        shared_load_iterator_.load(aligned_accum_fragment[0]);

        if (p < Base::kFragmentsPerIteration - 1) {
          shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
        }
        else if (kPartitionsK > 1) {

          plus <typename SharedLoadIterator::Fragment> add_fragments;

          CUTLASS_PRAGMA_UNROLL
          for ( int i = 1; i < kPartitionsK; ++i) {
            shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
            shared_load_iterator_.load(aligned_accum_fragment[i]);
            aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
          }

          shared_load_iterator_.add_pointer_offset((1 - kPartitionsK) * kSmemPointerOffset);
        }

         
         
         

        typename OutputTileIterator::Fragment frag_Z;
        typename TensorTileIterator::Fragment frag_T;

        apply_output_operator_source_not_needed_(
          frag_Z,
          frag_T,
          output_op,
          aligned_accum_fragment[0],
          broadcast_fragment);

         
         
         

        if (OutputOp::kStoreZ) {
          destination_iterator.store(frag_Z);
          ++destination_iterator;
        }

        if (OutputOp::kStoreT) {
          tensor_iterator.store(frag_T);
          ++tensor_iterator;
        }
      }

      if (Base::kFragmentsPerIteration > 1) {
        shared_load_iterator_.add_pointer_offset(kSmemPointerOffset * (1 - Base::kFragmentsPerIteration));
      }
    }
  }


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
  void compute_source_needed_(
    OutputOp const &output_op,                     
    BroadcastFragment const &broadcast_fragment,   
    OutputTileIterator destination_iterator,       
    AccumulatorTile const &accumulators,           
    OutputTileIterator source_iterator,            
    TensorTileIterator tensor_iterator             
    ) { 
    
    typename OutputTileIterator::Fragment source_fragment;
    source_fragment.clear();

     
     
     

    AccumulatorFragmentIterator accum_fragment_iterator(accumulators);

     
     
     

    #pragma unroll(IterationsUnroll ? OutputTileIterator::kIterations : 1)
    for (int iter = 0; iter < OutputTileIterator::kIterations; ++iter) {

       
       
       

      source_iterator.load(source_fragment);
      ++source_iterator;

       
       
       
      
      __syncthreads();

      acc2smem_source_needed<cutlass::make_index_sequence<OutputTileIterator::kIterations>>::push(
          iter, accum_fragment_iterator, this->warp_tile_iterator_);

      __syncthreads();

       
       
       

      typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];

      shared_load_iterator_.load(aligned_accum_fragment[0]);

       
      if (kPartitionsK > 1)
      {
        plus <typename SharedLoadIterator::Fragment> add_fragments;
        const int tile_row_offset = Base::SharedStorage::StorageShape::kRow / PartitionsK;

        CUTLASS_PRAGMA_UNROLL
        for ( int i = 1; i < kPartitionsK; ++i) {
          shared_load_iterator_.add_tile_offset({tile_row_offset , 0});
          shared_load_iterator_.load(aligned_accum_fragment[i]);
          aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
        }

        shared_load_iterator_.add_tile_offset({-1 * (kPartitionsK-1) * tile_row_offset, 0});
      }

       
       
       

      typename OutputTileIterator::Fragment frag_Z;
      typename TensorTileIterator::Fragment frag_T;

      apply_output_operator_(
        frag_Z,
        frag_T,
        output_op,
        aligned_accum_fragment[0],
        source_fragment,
        broadcast_fragment);

       
       
       

      if (OutputOp::kStoreZ) {
        destination_iterator.store(frag_Z);
        ++destination_iterator;
      }

      if (OutputOp::kStoreT) {
        tensor_iterator.store(frag_T);
        ++tensor_iterator;
      }
    }
  }

   
  CUTLASS_DEVICE
  void apply_output_operator_(
    typename OutputTileIterator::Fragment &frag_Z,
    typename TensorTileIterator::Fragment &frag_T,
    OutputOp const &output_op,
    typename SharedLoadIterator::Fragment const &frag_AB,
    typename OutputTileIterator::Fragment const &frag_C,
    BroadcastFragment const &frag_Broadcast) {

    using AccessTypeZ = Array<typename OutputTileIterator::Element, kElementsPerAccess>;
    using AccessTypeT = Array<typename TensorTileIterator::Element, kElementsPerAccess>;
    using AccessTypeBroadcast = Array<ElementCompute, kElementsPerAccess>;

    AccessTypeZ *frag_Z_ptr = reinterpret_cast<AccessTypeZ *>(&frag_Z);
    AccessTypeT *frag_T_ptr = reinterpret_cast<AccessTypeT *>(&frag_T);
    
    AccumulatorAccessType const *frag_AB_ptr = 
      reinterpret_cast<AccumulatorAccessType const *>(&frag_AB);

    OutputAccessType const *frag_C_ptr =
      reinterpret_cast<OutputAccessType const *>(&frag_C);

    AccessTypeBroadcast const *frag_Broadcast_ptr =
      reinterpret_cast<AccessTypeBroadcast const *>(&frag_Broadcast);

    int const kOutputOpIterations = 
      OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {
        output_op(
          frag_Z_ptr[i],
          frag_T_ptr[i],
          frag_AB_ptr[i],
          frag_C_ptr[i],
          frag_Broadcast_ptr[i % ThreadMap::Iterations::kColumn]);
    }
  }

   
  CUTLASS_DEVICE
  void apply_output_operator_source_not_needed_(
    typename OutputTileIterator::Fragment &frag_Z,
    typename TensorTileIterator::Fragment &frag_T,
    OutputOp const &output_op,
    typename SharedLoadIterator::Fragment const &frag_AB,
    BroadcastFragment const &frag_Broadcast) {

    using AccessTypeZ = Array<typename OutputTileIterator::Element, kElementsPerAccess>;
    using AccessTypeT = Array<typename TensorTileIterator::Element, kElementsPerAccess>;
    using AccessTypeBroadcast = Array<ElementCompute, kElementsPerAccess>;

    AccessTypeZ *frag_Z_ptr = reinterpret_cast<AccessTypeZ *>(&frag_Z);
    AccessTypeT *frag_T_ptr = reinterpret_cast<AccessTypeT *>(&frag_T);
    
    AccumulatorAccessType const *frag_AB_ptr = 
      reinterpret_cast<AccumulatorAccessType const *>(&frag_AB);

    AccessTypeBroadcast const *frag_Broadcast_ptr =
      reinterpret_cast<AccessTypeBroadcast const *>(&frag_Broadcast);

    int const kOutputOpIterations = 
      OutputTileIterator::Fragment::kElements / OutputTileIterator::kElementsPerAccess;

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kOutputOpIterations; ++i) {

      output_op(
        frag_Z_ptr[i], 
        frag_T_ptr[i], 
        frag_AB_ptr[i], 
        frag_Broadcast_ptr[i % ThreadMap::Iterations::kColumn]);
    }
  }


  public:
     
    CUTLASS_DEVICE
    void reduce(
        int reduce_fragment_idx,                         
        OutputOp const &output_op,                       
        ElementVector const * broadcast_ptr,             
        OutputTileIterator destination_iterator,         
        OutputTileIterator source_iterator,              
        TensorTileIterator tensor_iterator,              
        MatrixCoord const &problem_size =                
            MatrixCoord(Shape::kM, Shape::kN),
        MatrixCoord const &threadblock_offset =          
            MatrixCoord()) 
    {

      BroadcastFragment broadcast_fragment;
      load_broadcast_fragment_(broadcast_fragment, broadcast_ptr, problem_size, threadblock_offset);

       
      typename OutputTileIterator::Fragment source_fragment;
      source_fragment.clear();

      if (output_op.is_source_needed())
      {
        source_iterator += reduce_fragment_idx;
        source_iterator.load(source_fragment);
      }

       
      typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];
      shared_load_iterator_.load(aligned_accum_fragment[0]);

       
      if (kPartitionsK > 1)
      {
        plus <typename SharedLoadIterator::Fragment> add_fragments;

        CUTLASS_PRAGMA_UNROLL
        for ( int i = 1; i < kPartitionsK; ++i) {
          shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
          shared_load_iterator_.load(aligned_accum_fragment[i]);
          aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
        }
      }

       
       
       

      typename OutputTileIterator::Fragment frag_Z;
      typename TensorTileIterator::Fragment frag_T;

      if (!output_op.is_source_needed()) {
        apply_output_operator_source_not_needed_(
          frag_Z,
          frag_T,
          output_op,
          aligned_accum_fragment[0],
          broadcast_fragment);
      } else {
        apply_output_operator_(
          frag_Z,
          frag_T,
          output_op,
          aligned_accum_fragment[0],
          source_fragment,
          broadcast_fragment);
      }

       
       
       

      if (OutputOp::kStoreZ) {
        destination_iterator.store(frag_Z);
        ++destination_iterator;
      }

      if (OutputOp::kStoreT) {
        tensor_iterator.store(frag_T);
        ++tensor_iterator;
      }
    }
};

 

}  
}  
}  

 
