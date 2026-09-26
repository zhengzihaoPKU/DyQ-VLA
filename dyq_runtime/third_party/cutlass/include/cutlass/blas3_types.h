 

#pragma once

 

namespace cutlass {

 

 
enum class BlasMode {
  kGemm,
  kSymmetric,
  kHermitian,
  kTriangular,
  kInvalid
};

 
enum class FillMode {
  kFull,               
  kLower,              
  kUpper,              
  kDiagonal,           
  kNone,               
  kInvalid
};

 
enum class DiagType {
  kNonUnit,
  kUnit,
  kZero,  
  kInvalid
}; 

 
enum class SideMode {
  kLeft,
  kRight,
  kInvalid
};

 

}  

 
