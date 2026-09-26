 
 
#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/coord.h"

namespace cutlass {

 

 
template <
  int Row_,      
  int Column_       
>
struct MatrixShape {
  static int const kRow = Row_;            
  static int const kColumn = Column_;            
  static int const kCount = Row_ * Column_;   

   
   
   

  CUTLASS_HOST_DEVICE
  static Coord<2> toCoord() {
    return make_Coord(kRow, kColumn);
  }
};

 

}  
