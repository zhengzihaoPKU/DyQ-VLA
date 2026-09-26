 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/array.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/scale_type.h"
#include "cutlass/epilogue/thread/linear_combination_params.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
 
template <
  typename ElementOutput_,                              
  int Count,                                            
                                                        
                                                        
  typename ElementAccumulator_ = ElementOutput_,        
  typename ElementCompute_ = ElementOutput_,            
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest
>
class LeftSiLUAndMul {
public:

  using ElementOutput = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;

  static int const kCount = Count;
  using FragmentOutput = Array<ElementOutput, kCount>;
  using FragmentAccumulator = Array<ElementAccumulator, kCount>;
  using ComputeFragment = Array<ElementCompute, kCount>;

  static FloatRoundStyle const kRound = Round;

  struct Params{};

private:

   
   
   

  ElementCompute alpha_;
  ElementCompute beta_;

public:

   
  CUTLASS_HOST_DEVICE
  LeftSiLUAndMul(Params const & ) {}

   
  CUTLASS_HOST_DEVICE
  bool is_source_needed() const {
    return true;
  }

   
  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition, int k_partition_count) {
    assert(false);
  }

   
  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(
    FragmentAccumulator const &lhs, 
    FragmentAccumulator const &rhs) const {

     
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_to_compute;

     
    NumericArrayConverter<ElementOutput, ElementCompute, kCount, Round> compute_to_output;

    ComputeFragment converted_lhs = accumulator_to_compute(lhs);
    ComputeFragment converted_rhs = accumulator_to_compute(rhs);

    cutlass::epilogue::thread::SiLu<ComputeFragment> silu;
    cutlass::multiplies<ComputeFragment> mul;
    auto silu_lhs = silu(converted_lhs);
    return compute_to_output(mul(silu_lhs, converted_rhs));
  }

  CUTLASS_HOST_DEVICE
  ElementOutput operator()(
      ElementAccumulator const& lhs,
      ElementAccumulator const& rhs
  ) const {
      ElementCompute convert_lhs(lhs); 
      ElementCompute convert_rhs(rhs); 
      cutlass::epilogue::thread::SiLu<ElementCompute> silu;
      cutlass::multiplies<ElementCompute> mul;
      auto silu_lhs = silu(convert_lhs);
      return ElementOutput(mul(silu_lhs, convert_rhs));
  }
};

 

}  
}  
}  

 
