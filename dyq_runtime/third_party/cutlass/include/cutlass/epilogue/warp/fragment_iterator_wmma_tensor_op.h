 
 

#pragma once

#include "cutlass/wmma_array.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/epilogue/warp/wmma_tensor_op_policy.h"

 

namespace cutlass {
namespace epilogue {
namespace warp {

 

 
template <
  typename WarpShape,          
  typename OperatorShape,      
  typename OperatorElementC,   
  typename OperatorFragmentC,  
  typename Layout              
>
class FragmentIteratorWmmaTensorOp;

 

 
template <
  typename WarpShape_,          
  typename OperatorShape_,      
  typename OperatorElementC_,   
  typename OperatorFragmentC_   
>
class FragmentIteratorWmmaTensorOp<WarpShape_, OperatorShape_, OperatorElementC_, OperatorFragmentC_, layout::RowMajor> {
public:

  using WarpShape = WarpShape_;
  using OperatorShape = OperatorShape_;
  using OperatorElementC = OperatorElementC_;
  using OperatorFragmentC = OperatorFragmentC_;
  using Layout = layout::RowMajor;

  using Policy = WmmaTensorOpPolicy<WarpShape, OperatorShape, Layout>;

   
  using Fragment = WmmaFragmentArray<OperatorFragmentC, Policy::OperatorCount::kColumn>;

   
  using AccumulatorTile = WmmaFragmentArray<OperatorFragmentC, Policy::OperatorCount::kCount>;

  using OutputAccumulatorTile = AccumulatorTile;

private:

   
  using AccessType = WmmaFragmentArray<OperatorFragmentC, Policy::kWmmaFragmentsPerAccess>;

private:

   
   
   

   
  AccessType const *accumulators_;

   
  int index_;

public:

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorWmmaTensorOp(AccumulatorTile const &accum): 
    accumulators_(reinterpret_cast<AccessType const *>(&accum)), 
    index_(0) { 
  }

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorWmmaTensorOp &operator++() {
    ++index_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorWmmaTensorOp &operator--() {
    --index_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  void load(Fragment &frag, int index_offset = 0) const {
    AccessType *frag_ptr = reinterpret_cast<AccessType *>(&frag);

    CUTLASS_PRAGMA_UNROLL
    for(int n=0; n < Policy::OperatorCount::kColumn; n++) {
      
      int accumulator_access_offset = index_ * Policy::OperatorCount::kColumn + n;

      frag_ptr[n] = accumulators_[accumulator_access_offset];
    }
  }
};


}  
}  
}  

 

