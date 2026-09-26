 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
template <
  typename Element_,                              
  int Count                                       
>
class ReductionOpPlus {
public:

  using Element = Element_;
  static int const kCount = Count;

  using Fragment = Array<Element, kCount>;
  using Operator = plus<Fragment>;

   
  struct Params { };

private:

   
  Operator operator_;

public:

   
  CUTLASS_HOST_DEVICE
  ReductionOpPlus(Params const &params) {

  }

   
  CUTLASS_HOST_DEVICE
  Fragment operator()(
    Fragment const &lhs,
    Fragment const &rhs) const {

    return operator_(lhs, rhs);
  }
};

 

}  
}  
}  
