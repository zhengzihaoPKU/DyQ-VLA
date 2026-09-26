
 
#pragma once

#include "cutlass/conv/convnd_problem_shape.hpp"

 

namespace cutlass::conv::detail {

 

   
template <typename T, class ProblemShape>
auto get_problem_shape_MNKL_helper(ProblemShape const& problem_shape, cute::true_type) {
  return T::get_problem_shape_MNKL(problem_shape);
}

template <typename T, class ProblemShape>
ProblemShape get_problem_shape_MNKL_helper(ProblemShape const& problem_shape, cute::false_type) {
  return problem_shape;
}

 
 
 
 
 
 
 

template <class ProblemShape>
CUTLASS_HOST_DEVICE
constexpr auto
get_transformed_problem_shape_MNKL(ProblemShape const& problem_shape) {
  return problem_shape;
}


template <conv::Operator ConvOp, int SpatialDim>
CUTLASS_HOST_DEVICE
constexpr auto
get_transformed_problem_shape_MNKL(ConvProblemShape<ConvOp, SpatialDim> const& problem_shape) {
  using cute::insert;
  using cute::make_shape;
  using cute::reverse;
  using cute::take;

  constexpr int RankT = SpatialDim + 2;

  if constexpr (ConvOp == conv::Operator::kWgrad) {
    auto M_xformed = problem_shape.shape_C[0];
    auto N_xformed = reverse(take<1, RankT>(problem_shape.shape_C));
    auto K_xformed = reverse(take<0, RankT - 1>(problem_shape.shape_A));
    auto L_xformed = cute::Int<1>{};

    return make_shape(M_xformed, N_xformed, K_xformed, L_xformed);
  }
  else if constexpr (ConvOp == conv::Operator::kFprop){
    auto M_xformed = reverse(take<0, RankT - 1>(problem_shape.shape_C));
    auto N_xformed = problem_shape.shape_C[RankT - 1];
    auto K_xformed = reverse(take<1, RankT>(problem_shape.shape_B));
    auto L_xformed = cute::Int<1>{};

    return make_shape(M_xformed, N_xformed, K_xformed, L_xformed);
  }
  else if constexpr (ConvOp == conv::Operator::kDgrad) {
    auto L_xformed = reverse(problem_shape.traversal_stride);  
    auto M_xformed = ceil_div(reverse(take<0,RankT - 1>(problem_shape.shape_C)), L_xformed);
    auto N_xformed = problem_shape.shape_C[RankT - 1];
     
    auto K_xformed = insert<0>(
                (reverse(take<1,RankT - 1>(problem_shape.shape_B))),
                problem_shape.shape_B[0]);

    return make_shape(M_xformed, N_xformed, K_xformed, L_xformed);
  }
}

 
 
 
 
 
 
 
 
template <conv::Operator ConvOp, int SpatialDim>
CUTLASS_HOST_DEVICE
constexpr auto
get_linearized_problem_shape_MNKL(ConvProblemShape<ConvOp, SpatialDim> const& problem_shape) {

  auto [M, N, K, L] = get_transformed_problem_shape_MNKL(problem_shape);

  if constexpr (ConvOp == conv::Operator::kFprop || ConvOp == conv::Operator::kDgrad) {
    return cute::make_shape(cute::product(M), N, K, cute::product(L));
  }
  else if constexpr (ConvOp == conv::Operator::kWgrad) {
    return cute::make_shape(M, N, cute::product(K), L);
  }

}

 

}  

 
