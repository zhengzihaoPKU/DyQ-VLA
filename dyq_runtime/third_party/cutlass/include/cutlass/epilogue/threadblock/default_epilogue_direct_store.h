 
 

#pragma once

 

#include "cutlass/epilogue/threadblock/epilogue_direct_store.h"
#include "cutlass/epilogue/threadblock/direct_store_epilogue_iterator.h"

 

namespace cutlass {
namespace epilogue {
namespace threadblock {

 

 
template <typename EpilogueTensorOp>
struct DefaultEpilogueDirectStore {

  using OutputTileIterator = DirectStoreEpilogueIterator<typename EpilogueTensorOp::OutputTileIterator::Element>;

  using Epilogue = EpilogueDirectStore<
    typename EpilogueTensorOp::Shape,
    typename EpilogueTensorOp::WarpMmaOperator,
    EpilogueTensorOp::kPartitionsK,
    OutputTileIterator,
    typename EpilogueTensorOp::AccumulatorFragmentIterator,
    typename EpilogueTensorOp::WarpTileIterator,
    typename EpilogueTensorOp::SharedLoadIterator,
    typename EpilogueTensorOp::OutputOp
  >;
};

 

}  
}  
}  

 
