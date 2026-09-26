 

#pragma once

namespace cutlass::gemm::kernel::detail {

 

enum class RasterOrder {
  AlongM,
  AlongN
};

enum class RasterOrderOptions {
  Heuristic,
  AlongM,
  AlongN
};

 

 
enum class ReductionMode {
   
   
   
   
   
  Deterministic,

   
   
   
   
   
   
   
   
   
  Nondeterministic
};

 

 
enum class DecompositionMode {
   
  Heuristic,
   
  DataParallel,
   
  SplitK,
   
  StreamK
};

 

}  
