 
 

#pragma once

#include "cutlass/array.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/epilogue/warp/simt_policy.h"

 

namespace cutlass {
namespace epilogue {
namespace warp {

 

 
template <
  typename WarpShape,              
  typename Operator,               
  typename Layout,                 
  typename MmaSimtPolicy           
>
class FragmentIteratorSimt;

 

 
template <
  typename WarpShape_,      
  typename Operator_ ,      
  typename MmaSimtPolicy_   
>
class FragmentIteratorSimt<WarpShape_, Operator_, layout::RowMajor, MmaSimtPolicy_> {
public:

  using WarpShape = WarpShape_;
  using Operator = Operator_;
  using Layout = layout::RowMajor;

   
  using Policy = SimtPolicy<WarpShape, Operator, Layout, MmaSimtPolicy_>;

   
  using Fragment = Array<
    typename Operator::ElementC, 
    Policy::kElementsPerIteration>;

   
  using AccumulatorTile = Array<
    typename Operator::ElementC, 
    Policy::kAccumulatorElementCount>;

  using OutputAccumulatorTile = AccumulatorTile;

   
  static int const kIterations = Policy::kIterations;

private:

   
  using AccessType = Array<typename Operator::ElementC, Policy::kElementsPerAccess>;

private:

   
   
   

   
  AccessType const *accumulators_;

   
  int index_;

public:

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorSimt(AccumulatorTile const &accum): 
    accumulators_(reinterpret_cast<AccessType const *>(&accum)), 
    index_(0) {

  }

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorSimt &operator++() {
    ++index_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorSimt &operator--() {
    --index_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  void load(Fragment &frag, int index_offset = 0) const {

    AccessType *frag_ptr = reinterpret_cast<AccessType *>(&frag);

    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < Policy::kAccessesPerIteration; ++n) {

      int accumulator_access_offset = index_ * Policy::kAccessesPerIteration + n;

      frag_ptr[n] = accumulators_[accumulator_access_offset];
    }
  }
};

 

}  
}  
}  

 
