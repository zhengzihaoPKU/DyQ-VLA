 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/complex.h"
#include "cutlass/array_planar_complex.h"
#include "cutlass/functional.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/epilogue/thread/scale_type.h"

 

namespace cutlass {
namespace epilogue {
namespace thread {

 

 
 
 
 
 
 
template <
  typename ElementOutput_,                              
  int Count,                                            
                                                        
                                                        
  typename ElementAccumulator_ = ElementOutput_,        
  typename ElementCompute_ = ElementOutput_,            
  FloatRoundStyle Round = FloatRoundStyle::round_to_nearest,
  ScaleType::Kind Scale = ScaleType::Default            
>
class LinearCombinationPlanarComplex {
public:

  using ElementOutput = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;
  using ElementScalar = complex<ElementCompute>;

  static int const kCount = Count;
  static const ScaleType::Kind kScale = Scale;

  using FragmentOutput = ArrayPlanarComplex<ElementOutput, kCount>;
  using FragmentAccumulator = ArrayPlanarComplex<ElementAccumulator, kCount>;
  using ComputeFragment = ArrayPlanarComplex<ElementCompute, kCount>;

  static FloatRoundStyle const kRound = Round;

   
  struct Params {

    ElementScalar alpha{ElementCompute(1)};          
    ElementScalar beta{ElementCompute(0)};           
    ElementScalar const* alpha_ptr{nullptr};         
    ElementScalar const* beta_ptr{nullptr};          

     
     
     

    Params() = default;

    CUTLASS_HOST_DEVICE
    Params(
      ElementScalar alpha,
      ElementScalar beta
    ): alpha(alpha), beta(beta)
    {}

    CUTLASS_HOST_DEVICE
    Params(
      ElementScalar const *alpha_ptr,
      ElementScalar const *beta_ptr
    ): alpha_ptr(alpha_ptr), beta_ptr(beta_ptr) 
    {}
  };

private:

   
   
   

  ElementScalar alpha_;
  ElementScalar beta_;

public:

   
  CUTLASS_HOST_DEVICE
  LinearCombinationPlanarComplex(Params const &params) {
    alpha_ = (params.alpha_ptr ? *params.alpha_ptr : params.alpha);
    beta_ = (params.beta_ptr ? *params.beta_ptr : params.beta);
  }

   
  CUTLASS_HOST_DEVICE
  bool is_source_needed() const {
    if (Scale == ScaleType::OnlyAlphaScaling) return false;

    return beta_.real() != ElementCompute(0) || beta_.imag() != ElementCompute(0);
  }

   
  CUTLASS_HOST_DEVICE
  void set_k_partition(int k_partition, int k_partition_count) {
    if (k_partition) {
      beta_ = ElementCompute(1);
    }
  }

   
  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(
    FragmentAccumulator const &accumulator, 
    FragmentOutput const &source) const {

     
    NumericArrayConverter<ElementCompute, ElementOutput, kCount, Round> source_converter;
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_converter;

    ComputeFragment converted_source{
      source_converter(source.real), 
      source_converter(source.imag)};

    ComputeFragment converted_accumulator{
      accumulator_converter(accumulator.real), 
      accumulator_converter(accumulator.imag)};

    multiplies<Array<ElementCompute, kCount> > mul_op;
    multiply_add<Array<ElementCompute, kCount> > mul_add_op;

     
  
     
    ComputeFragment intermediate {
      mul_op(beta_.real(), converted_source.real),
      mul_op(beta_.real(), converted_source.imag)
    };

    intermediate.real = mul_add_op(-beta_.imag(), converted_source.imag, intermediate.real);
    intermediate.imag = mul_add_op( beta_.imag(), converted_source.real, intermediate.imag);

     
    intermediate.real = mul_add_op(alpha_.real(), converted_accumulator.real, intermediate.real);
    intermediate.imag = mul_add_op(alpha_.real(), converted_accumulator.imag, intermediate.imag);

    intermediate.real = mul_add_op(-alpha_.imag(), converted_accumulator.imag, intermediate.real);
    intermediate.imag = mul_add_op( alpha_.imag(), converted_accumulator.real, intermediate.imag);

     
    NumericArrayConverter<ElementOutput, ElementCompute, kCount, Round> destination_converter;

    return FragmentOutput{
      destination_converter(intermediate.real), 
      destination_converter(intermediate.imag)};
  }

   
  CUTLASS_HOST_DEVICE
  FragmentOutput operator()(
    FragmentAccumulator const &accumulator) const {

     
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accumulator_converter;

    ComputeFragment converted_accumulator{
      accumulator_converter(accumulator.real), 
      accumulator_converter(accumulator.imag)};

     
    multiplies<Array<ElementCompute, kCount> > mul_op;
    multiply_add<Array<ElementCompute, kCount> > mul_add_op;

     
    ComputeFragment intermediate {
      mul_op(alpha_.real(), converted_accumulator.real),
      mul_op(alpha_.real(), converted_accumulator.imag)
    };

    intermediate.real = mul_add_op(-alpha_.imag(), converted_accumulator.imag, intermediate.real);
    intermediate.imag = mul_add_op( alpha_.imag(), converted_accumulator.real, intermediate.imag);

     
    NumericArrayConverter<ElementOutput, ElementCompute, kCount, Round> destination_converter;

    return FragmentOutput{
      destination_converter(intermediate.real), 
      destination_converter(intermediate.imag)};
  }
};

 

}  
}  
}  

 
