 
 

#pragma once

#include "cute/layout.hpp"
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"

#include "cutlass/experimental/distributed/schedules/dist_gemm_base_schedule.hpp"

 

namespace cutlass::distributed::schedules {

 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
template <class TP_>
struct ReduceScatter1D_TilingA_RotatingC: BaseSchedule<
    TP_,
      cute::Shape<_1, _1, TP_, _1>,
      cute::Shape<TP_, _1, _1, _1>,
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _m1>>,                             
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      _m1,
      false,
      false,
      true,
      0,
      0,
      0,
      TP_{} - 1> {};

 
 
template <class TP_>
struct ReduceScatter1D_TilingB_RotatingC: BaseSchedule<
    TP_,
      cute::Shape<_1, _1, TP_, _1>,
      cute::Shape<_1, TP_, _1, _1>,
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _m1>>,                             
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      _m1,
      false,
      false,
      true,
      0,
      0,
      0,
      TP_{} - 1> {};


 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
template <class TP_>
struct AllGather1D_TilingCD_RotatingA: BaseSchedule<
    TP_,
      cute::Shape<_1, TP_, _1, _1>,
      cute::Shape<TP_, _1, _1, _1>,
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _1>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _1>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      _0,
      true,
      false,
      false,
      TP_{} - 1,
      0,
      0,
      0>{};

 
 
 
template <class TP_>
struct AllGather1D_TilingCD_RotatingB: BaseSchedule<
    TP_,
      cute::Shape<TP_, _1, _1, _1>,
      cute::Shape<_1, TP_, _1, _1>,
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _1>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_1, _1>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      cute::Layout<cute::Shape<TP_, TP_>, cute::Stride<_0, _0>>,                              
      _0,
      false,
      true,
      false,
      0,
      TP_{} - 1,
      0,
      0>{};


}  

 

