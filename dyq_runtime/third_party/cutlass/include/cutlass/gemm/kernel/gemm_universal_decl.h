 
#pragma once

namespace cutlass::gemm::kernel {


 
template <
  class ProblemShapeOrThreadblockMma_,  
  class CollectiveMainloopOrEpilogue_,
  class CollectiveEpilogueOrThreadblockSwizzle_,
  class TileScheduler_ = void,
  class Enable = void
>
class GemmUniversal;


}  

