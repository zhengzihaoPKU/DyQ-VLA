 
  

#pragma once

 

#include "cutlass/epilogue/threadblock/epilogue_base.h"


 

namespace cutlass {
namespace epilogue {
namespace threadblock {
namespace detail {

struct EVT2xBase { };

template <class T>
static constexpr bool is_2x_evt_v = platform::is_base_of<EVT2xBase, T>::value;

}  

 

 
template <
  typename DefaultEpilogue,                  
  typename FusionCallbacks_,                 
  int Stages = 2,                            
  int IterationsUnroll = true                
>
class EpilogueWithVisitorCallbacks :
  public EpilogueBase<
    typename DefaultEpilogue::Shape,
    typename DefaultEpilogue::WarpMmaOperator::Shape,
    DefaultEpilogue::kPartitionsK,
    typename DefaultEpilogue::AccumulatorFragmentIterator,
    typename DefaultEpilogue::WarpTileIterator,
    typename DefaultEpilogue::Padding,
    DefaultEpilogue::kFragmentsPerIteration>,
  public EpilogueBaseStreamK<
    typename DefaultEpilogue::Shape,
    DefaultEpilogue::kPartitionsK,
    typename DefaultEpilogue::WarpMmaOperator,
    typename DefaultEpilogue::AccumulatorFragmentIterator>,
  public detail::EVT2xBase
   {

public:

  static_assert(Stages <= 2, "Sm80 EVT only support upto 2 Stages.");

   
  static bool constexpr Pipelined = Stages > 1;

  using FusionCallbacks = FusionCallbacks_;

  using OutputTileIterator = typename DefaultEpilogue::OutputTileIterator;
   
   
  static const int kIterations = OutputTileIterator::kIterations;

  using Base = EpilogueBase<
    typename DefaultEpilogue::Shape,
    typename DefaultEpilogue::WarpMmaOperator::Shape,
    DefaultEpilogue::kPartitionsK,
    typename DefaultEpilogue::AccumulatorFragmentIterator,
    typename DefaultEpilogue::WarpTileIterator,
    typename DefaultEpilogue::Padding,
    DefaultEpilogue::kFragmentsPerIteration>;
  
  using BaseStreamK = EpilogueBaseStreamK<
    typename DefaultEpilogue::Shape,
    DefaultEpilogue::kPartitionsK,
    typename DefaultEpilogue::WarpMmaOperator,
    typename DefaultEpilogue::AccumulatorFragmentIterator>;

  static int const kPartitionsK = DefaultEpilogue::kPartitionsK;

  using AccumulatorFragmentIterator = typename DefaultEpilogue::AccumulatorFragmentIterator;
  using WarpTileIterator = typename DefaultEpilogue::WarpTileIterator;
  using SharedLoadIterator = typename DefaultEpilogue::SharedLoadIterator;

   
  using AccumulatorTile = typename Base::AccumulatorTile;

   
  using ElementAccumulator = typename WarpTileIterator::Element;

  struct OutputOp{
    using ElementAccumulator = ElementAccumulator;
    using Params = typename FusionCallbacks::Arguments;
  };

   
  using AccumulatorFragment = typename AccumulatorFragmentIterator::Fragment;

   
  static int const kElementsPerAccess = DefaultEpilogue::kElementsPerAccess;

   
  using AccumulatorAccessType = Array<
    typename WarpTileIterator::Element, kElementsPerAccess>;

  static int constexpr kSmemTiles = Base::kFragmentsPerIteration > 1 ? Base::kFragmentsPerIteration : kPartitionsK;
  static int constexpr kSmemPointerOffset = Base::SharedStorage::StorageShape::kCount / kSmemTiles;

  using Params = typename FusionCallbacks::Params;

  static size_t constexpr kSmemStageOffset = sizeof(Base::SharedStorage) / sizeof(ElementAccumulator);
  static int constexpr kAccumulatorFragmentCount = AccumulatorTile::kElements / (kIterations * AccumulatorAccessType::kElements) / kPartitionsK;

  struct SharedStorage {
    typename Base::SharedStorage acc_smem[Stages];
    typename FusionCallbacks::SharedStorage callback_smem;
  };

private:

   
  SharedLoadIterator shared_load_iterator_;
  FusionCallbacks fusion_callbacks;

public:

   
  CUTLASS_DEVICE
  EpilogueWithVisitorCallbacks(
    const Params &params_callbacks,    
    SharedStorage &shared_storage,     
    int thread_idx,                    
    int warp_idx,                      
    int lane_idx                       
  ):
    Base(shared_storage.acc_smem[0], thread_idx, warp_idx, lane_idx),
    BaseStreamK(thread_idx),
    shared_load_iterator_(shared_storage.acc_smem[0].reference(), thread_idx),
    fusion_callbacks(params_callbacks, shared_storage.callback_smem)
  { }

   
   
  template <class ProblemShape>
  CUTLASS_DEVICE
  void reduce(
      int peer_idx_begin,
      int peer_idx_end,
      int reduce_fragment_idx,
      void *element_workspace,
      cutlass::gemm::GemmCoord threadblock_tile_offset,
      ProblemShape problem_shape,
      int thread_idx) 
  {
    auto callbacks = fusion_callbacks.get_callbacks(
      threadblock_tile_offset,
      thread_idx,
      problem_shape
    );

    callbacks.begin_epilogue();
     
    AccumulatorFragment accum_fragment;
    BaseStreamK::reduce(accum_fragment, peer_idx_begin, peer_idx_end, reduce_fragment_idx, element_workspace);

     
    this->warp_tile_iterator_.store(accum_fragment);

    __syncthreads();

    callbacks.begin_step(reduce_fragment_idx);

     
    typename SharedLoadIterator::Fragment aligned_accum_fragment;
    shared_load_iterator_.load(aligned_accum_fragment);

     
    if (kPartitionsK > 1)
    {
      plus <typename SharedLoadIterator::Fragment> add_fragments;

      CUTLASS_PRAGMA_UNROLL
      for ( int i = 1; i < kPartitionsK; ++i) {
        typename SharedLoadIterator::Fragment aligned_addend_fragment;
        shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
        shared_load_iterator_.load(aligned_addend_fragment);
        aligned_accum_fragment = add_fragments(aligned_accum_fragment, aligned_addend_fragment);
      }
    }

     
     
     

    AccumulatorAccessType const *accum_frag_ptr =
      reinterpret_cast<AccumulatorAccessType const*>(&aligned_accum_fragment);

    CUTLASS_PRAGMA_UNROLL
    for (int idx = 0; idx < kAccumulatorFragmentCount; ++idx) {
      int row_idx = idx / SharedLoadIterator::ThreadMap::Iterations::kColumn;
      int col_idx = idx % SharedLoadIterator::ThreadMap::Iterations::kColumn;

       
      if (!col_idx) {
        callbacks.begin_row(row_idx);
      }

      callbacks.visit(
        reduce_fragment_idx,
        row_idx,
        col_idx,
        idx,
        accum_frag_ptr[idx]
      );

       
      if (col_idx + 1 == SharedLoadIterator::ThreadMap::Iterations::kColumn) {
        callbacks.end_row(row_idx);
      }
    }

    callbacks.end_step(reduce_fragment_idx);
    callbacks.end_epilogue();
  }

   
  template <class ProblemShape>
  CUTLASS_DEVICE
  void operator()(
    AccumulatorTile const &accumulators,
    cutlass::gemm::GemmCoord threadblock_tile_offset,
    ProblemShape problem_shape,
    int thread_idx
    ) {          

    auto callbacks = fusion_callbacks.get_callbacks(
      threadblock_tile_offset,
      thread_idx,
      problem_shape
    );

    callbacks.begin_epilogue();

     
     
     

    AccumulatorFragmentIterator accum_fragment_iterator(accumulators);

     
     
     

    if constexpr(Pipelined){
      __syncthreads();

       
       
       
      size_t warp_iterator_offset = kSmemStageOffset;
      size_t smem_iterator_offset = kSmemStageOffset;
      callbacks.begin_step(0);
    
      acc2smem_source_needed<cutlass::make_index_sequence<kIterations>>::push(
            0, accum_fragment_iterator, this->warp_tile_iterator_);
      
      this->warp_tile_iterator_.add_pointer_offset(warp_iterator_offset);
      warp_iterator_offset = -warp_iterator_offset;

       
       
       

      #ifdef __clang__
      #pragma clang diagnostic push
      #pragma clang diagnostic ignored "-Wcuda-compat"
       
      #endif

      #pragma unroll(IterationsUnroll ? kIterations : 1)
      for (int iter_idx = 1; iter_idx < kIterations + 1; ++iter_idx) {

        __syncthreads();

         
        if (iter_idx < kIterations) {
          callbacks.begin_step(iter_idx);

          acc2smem_source_needed<cutlass::make_index_sequence<kIterations>>::push(
              iter_idx, accum_fragment_iterator, this->warp_tile_iterator_);

          this->warp_tile_iterator_.add_pointer_offset(warp_iterator_offset);
          warp_iterator_offset = -warp_iterator_offset;
        }
        
        typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];

        shared_load_iterator_.load(aligned_accum_fragment[0]);
         
        if (kPartitionsK > 1) {

          plus <typename SharedLoadIterator::Fragment> add_fragments;

          CUTLASS_PRAGMA_UNROLL
          for ( int i = 1; i < kPartitionsK; ++i) {
            shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
            shared_load_iterator_.load(aligned_accum_fragment[i]);
            aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
          }

          shared_load_iterator_.add_pointer_offset((1 - kPartitionsK) * kSmemPointerOffset);
        }
        shared_load_iterator_.add_pointer_offset(smem_iterator_offset);
        smem_iterator_offset = -smem_iterator_offset;
        
         
         
         

        AccumulatorAccessType const *accum_frag_ptr =
          reinterpret_cast<AccumulatorAccessType const *>(&aligned_accum_fragment);

        CUTLASS_PRAGMA_UNROLL
        for (int idx = 0; idx < kAccumulatorFragmentCount; ++idx) {

          int row_idx = idx / SharedLoadIterator::ThreadMap::Iterations::kColumn;
          int col_idx = idx % SharedLoadIterator::ThreadMap::Iterations::kColumn;

           
          if (!col_idx) {
            callbacks.begin_row(row_idx);
          }

          callbacks.visit(
            iter_idx-1,
            row_idx,
            col_idx,
            idx,
            accum_frag_ptr[idx]
          );

           
          if (col_idx + 1 == SharedLoadIterator::ThreadMap::Iterations::kColumn) {
            callbacks.end_row(row_idx);
          }
        }

         
         
         

        callbacks.end_step(iter_idx-1);
      }

      #ifdef __clang__
      #pragma clang diagnostic pop
      #endif

    } else {

      #ifdef __clang__
      #pragma clang diagnostic push
      #pragma clang diagnostic ignored "-Wcuda-compat"
       
      #endif

      #pragma unroll(IterationsUnroll ? kIterations : 1)
      for (int iter_idx = 0; iter_idx < kIterations; ++iter_idx) {

         
         
         

        callbacks.begin_step(iter_idx);

         
         
         

        __syncthreads();

        acc2smem_source_needed<cutlass::make_index_sequence<kIterations>>::push(
            iter_idx, accum_fragment_iterator, this->warp_tile_iterator_);

        __syncthreads();

         
         
         

        typename SharedLoadIterator::Fragment aligned_accum_fragment[kPartitionsK];

        shared_load_iterator_.load(aligned_accum_fragment[0]);
         
        if (kPartitionsK > 1) {

          plus <typename SharedLoadIterator::Fragment> add_fragments;

          CUTLASS_PRAGMA_UNROLL
          for ( int i = 1; i < kPartitionsK; ++i) {
            shared_load_iterator_.add_pointer_offset(kSmemPointerOffset);
            shared_load_iterator_.load(aligned_accum_fragment[i]);
            aligned_accum_fragment[0] = add_fragments(aligned_accum_fragment[0], aligned_accum_fragment[i]);
          }

          shared_load_iterator_.add_pointer_offset((1 - kPartitionsK) * kSmemPointerOffset);
        }

         
         
         

        AccumulatorAccessType const *accum_frag_ptr =
          reinterpret_cast<AccumulatorAccessType const *>(&aligned_accum_fragment[0]);

        CUTLASS_PRAGMA_UNROLL
        for (int idx = 0; idx < kAccumulatorFragmentCount; ++idx) {

          int row_idx = idx / SharedLoadIterator::ThreadMap::Iterations::kColumn;
          int col_idx = idx % SharedLoadIterator::ThreadMap::Iterations::kColumn;

           
          if (!col_idx) {
            callbacks.begin_row(row_idx);
          }

          callbacks.visit(
            iter_idx,
            row_idx,
            col_idx,
            idx,
            accum_frag_ptr[idx]
          );

           
          if (col_idx + 1 == SharedLoadIterator::ThreadMap::Iterations::kColumn) {
            callbacks.end_row(row_idx);
          }
        }

         
         
         

        callbacks.end_step(iter_idx);
      }

      #ifdef __clang__
      #pragma clang diagnostic pop
      #endif

    }

    callbacks.end_epilogue();
  }

private:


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
};

 

}  
}  
}  

 
