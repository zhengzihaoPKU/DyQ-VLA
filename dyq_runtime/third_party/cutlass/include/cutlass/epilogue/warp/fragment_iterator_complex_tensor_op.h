 
 

#pragma once

#include "cutlass/array.h"
#include "cutlass/layout/matrix.h"

#include "cutlass/epilogue/warp/tensor_op_policy.h"

 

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
class FragmentIteratorComplexTensorOp;

 


 
template <
  typename WarpShape_,          
  typename OperatorShape_,      
  typename OperatorElementC_,   
  typename OperatorFragmentC_   
>
class FragmentIteratorComplexTensorOp<WarpShape_, OperatorShape_, OperatorElementC_, OperatorFragmentC_, layout::RowMajor> {
public:

  using WarpShape = WarpShape_;
  using OperatorShape = OperatorShape_;
  using OperatorElementC = OperatorElementC_;
  using OperatorFragmentC = OperatorFragmentC_;
  using Layout = layout::RowMajor;

  using Policy = TensorOpPolicy<WarpShape, OperatorShape, Layout>;

   
  using Fragment = Array<
    complex<OperatorElementC>, 
    Policy::OperatorCount::kColumn * Policy::kElementsPerAccess>;

  static int const kRealIndex = 0;

   
  static int const kImaginaryIndex = 
    OperatorFragmentC::kElements * Policy::OperatorCount::kRow * Policy::OperatorCount::kColumn;

   
  using AccumulatorTile = Array<OperatorElementC, 2 * kImaginaryIndex>;

   
  using OutputAccumulatorTile = Array<complex<OperatorElementC>, kImaginaryIndex>;

   
  static int const kIterations = Policy::kIterations;

private:

   
  using AccessType = Array<OperatorElementC, Policy::kElementsPerAccess>;

  using FragmentAccessType = Array<complex<OperatorElementC>, Policy::kElementsPerAccess>;

private:

   
   
   

   
  AccessType const *accumulators_;

   
  int index_;

public:

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorComplexTensorOp(AccumulatorTile const &accum): 
    accumulators_(reinterpret_cast<AccessType const *>(&accum)), 
    index_(0) {

  }

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorComplexTensorOp &operator++() {
    ++index_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  FragmentIteratorComplexTensorOp &operator--() {
    --index_;
    return *this;
  }

   
  CUTLASS_HOST_DEVICE
  void load(Fragment &frag, int index_offset = 0) const {

    int index = index_ + index_offset;

    FragmentAccessType *frag_ptr = reinterpret_cast<FragmentAccessType *>(&frag);

    CUTLASS_PRAGMA_UNROLL
    for (int n = 0; n < Policy::OperatorCount::kColumn; ++n) {

      int accumulator_access_offset = 
        index + n * Policy::kAccumulatorColumnStride / Policy::kElementsPerAccess;

      auto const & real_accum_array = accumulators_[accumulator_access_offset + kRealIndex];
      auto const & imag_accum_array = accumulators_[accumulator_access_offset + kImaginaryIndex / Policy::kElementsPerAccess];

       
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < Policy::kElementsPerAccess; ++i) {

        frag_ptr[n][i].real() = real_accum_array[i];
        frag_ptr[n][i].imag() = imag_accum_array[i]; 
      }
    }
  }
};

 

}  
}  
}  

 
