 

 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/matrix_shape.h"

#include "cutlass/gemm/gemm.h"

 

namespace cutlass {
namespace gemm {
namespace threadblock {

 

 
template <
  class Core_  
>
class Gemv {
public:
  using Shape = typename Core_::Shape;

   
  using Operator = typename Core_::Operator;

   
  using IteratorA = typename Core_::IteratorA;

   
  using IteratorB = typename Core_::IteratorB;

   
  using IteratorC = typename Core_::IteratorC;

   
  using FragmentA = typename IteratorA::Fragment;

   
  using FragmentB = typename IteratorB::Fragment;

   
  using FragmentC = typename Operator::FragmentC;

   
  using ThreadShape = typename Core_::ThreadShape;

public:
  CUTLASS_DEVICE
  Gemv() { }

  CUTLASS_DEVICE
  void operator()(
    GemmCoord const &problem_size,     
    FragmentC &accum,                  
    IteratorA iterator_A,              
    IteratorB iterator_B,              
    FragmentC const &src_accum) {      

     
     
     

    FragmentA frag_A;
    FragmentB frag_B;
    frag_A.clear();
    frag_B.clear();

    iterator_A.load(frag_A);
    iterator_B.load(frag_B);
    ++iterator_A;
    ++iterator_B;

     
     
     
    Operator thread_mma;
    int gemm_k = problem_size.k();

    if (gemm_k < Shape::kK)
    {
      iterator_A.clear_mask();
      iterator_B.clear_mask();
    }

     
    CUTLASS_GEMM_LOOP
    for (; gemm_k > 0; gemm_k -= Shape::kK) {
      thread_mma(accum, frag_A, frag_B, accum);

      iterator_A.load(frag_A);
      iterator_B.load(frag_B);
      ++iterator_A;
      ++iterator_B;

      if (gemm_k < Shape::kK)
      {
        iterator_A.clear_mask();
        iterator_B.clear_mask();
      }
    }

  }
};

 

}  
}  
}  
