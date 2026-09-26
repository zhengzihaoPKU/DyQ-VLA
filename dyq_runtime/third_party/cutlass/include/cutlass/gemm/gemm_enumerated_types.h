 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/coord.h"
#include "cutlass/gemm_coord.h"
#include "cutlass/layout/matrix.h"

namespace cutlass {
namespace gemm {

 

 
enum class Operand {
  kA,  
  kB,  
  kC,  
  kD   
};

 

enum class GemmUniversalMode {
  kGemm,
  kGemmSplitKParallel,
  kBatched,
  kArray,
  kGrouped,
  kInvalid
};

 

 
enum class SharedMemoryClearOption {
  kNone,             
  kZfill,            
  kClearLastStage    
};

 

}  
}  

 
