 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/layout/tensor.h"
#include "cutlass/tensor_coord.h"
#include "cutlass/fast_math.h"
#include "cutlass/gemm/gemm_enumerated_types.h"
#include "cutlass/matrix_coord.h"

namespace cutlass {
namespace conv {

 

 
enum class Operator {
  kFprop,
  kDgrad,
  kWgrad,
  kDeconv
};

 
enum class Mode {
  kCrossCorrelation,
  kConvolution
};

 
enum class IteratorAlgorithm {
  kAnalytic,       
  kOptimized,      
  kFixedChannels,  
  kFewChannels,    
  kFixedStrideDilation  
};

 
 
enum class StrideSupport {
  kStrided,        
  kUnity,          
  kFixed           
};

 
enum class SplitKMode {
  kNone,
  kSerial,
  kParallel
};

 
enum class GroupMode {
  kNone,
  kSingleGroup,    
  kMultipleGroup,  
  kDepthwise       
};

 

 
template <
  int N = 1,
  int H = 1,
  int W = 1,
  int C = 1
>
struct TensorNHWCShape {
  static int const kN = N;
  static int const kH = H;
  static int const kW = W;
  static int const kC = C;

  static int const kHW = H * W;
  static int const kNHW = N * kHW;
  static int const kNHWC = N * H * W * C;

  static int const kCount = kNHWC;

   
   
   

   
  CUTLASS_HOST_DEVICE
  static Coord<4> toCoord() {
    return make_Coord(kN, kH, kW, kC);
  }
};

 

 
template <
   
  int u = 1,
   
  int v = 1
>
struct Stride2D {
  static int const kU = u;
  static int const kV = v;

   
   
   

   
  CUTLASS_HOST_DEVICE
  static Coord<2> toCoord() {
    return make_Coord(kU, kV);
  }
};

 

}  
}  

 
