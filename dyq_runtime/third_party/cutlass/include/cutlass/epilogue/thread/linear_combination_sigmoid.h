 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination_generic.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
 
template <
  typename ElementOutput_,                              
  int Count,                                            
                                                        
                                                        
  typename ElementAccumulator_ = ElementOutput_,        
  typename ElementCompute_ = ElementOutput_,            
  ScaleType::Kind Scale = ScaleType::Default,           
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest
>
using LinearCombinationSigmoid = LinearCombinationGeneric<Sigmoid, ElementOutput_, Count, ElementAccumulator_,
                                                          ElementCompute_, Scale, Round, true>;

 

}  
}  
}  
