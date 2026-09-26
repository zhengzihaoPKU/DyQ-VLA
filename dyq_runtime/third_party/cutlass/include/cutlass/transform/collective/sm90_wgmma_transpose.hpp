 
 

#pragma once

#include "cute/arch/mma_sm90_gmma.hpp"
 

namespace cutlass {
namespace transform {
namespace collective {

 

namespace detail {
using namespace cute;

template <bool Transpose, class SmemLayoutAtom, class ElementType>
constexpr auto
gmma_smem_transpose_or_passthrough() {
  if constexpr (Transpose) {
    if constexpr (cute::is_same_v<GMMA::Layout_MN_SW128_Atom<ElementType>, SmemLayoutAtom>) {
      return GMMA::Layout_K_SW128_Atom<ElementType>{};
    }
    else if constexpr (cute::is_same_v<GMMA::Layout_MN_SW64_Atom<ElementType>, SmemLayoutAtom>) {
      return GMMA::Layout_K_SW64_Atom<ElementType>{};
    }
    else if constexpr (cute::is_same_v<GMMA::Layout_MN_SW32_Atom<ElementType>, SmemLayoutAtom>) {
      return GMMA::Layout_K_SW32_Atom<ElementType>{};
    }
    else if constexpr (cute::is_same_v<GMMA::Layout_MN_INTER_Atom<ElementType>, SmemLayoutAtom>) {
      return GMMA::Layout_K_INTER_Atom<ElementType>{};
    }
    else {
      static_assert(cutlass::detail::dependent_false<SmemLayoutAtom>, "Unsupported Layout_SW_Atom for B SMEM transposition");
    }
  }
  else {
    return SmemLayoutAtom{};
  }
}

template <class SmemCopyAtom, class ElementType>
constexpr auto
use_universal_transposition() {
  if constexpr (sizeof(ElementType) == 1) {
    return !cute::is_same_v<GMMA::Layout_MN_SW128_Atom<ElementType>, SmemCopyAtom>;
  }
  else if constexpr (sizeof(ElementType) == 4){
     
    if constexpr (cute::is_same_v<GMMA::Layout_MN_SW64_Atom<ElementType>, SmemCopyAtom> ||
                  cute::is_same_v<GMMA::Layout_MN_INTER_Atom<ElementType>, SmemCopyAtom>) {
      return true;
    }
    else {
      return false;
    }
  }
  else {
    static_assert(cutlass::detail::dependent_false<ElementType>, "Unsupported ElementType for B SMEM transposition");
  }
}

template<
  class TiledMma_,
  class SmemLayoutB_,
  class SmemLayoutAtomB_,
  class ElementB_>
class NoTranspositionOperandB {
public:
  using TiledMma = TiledMma_;
  using SmemLayoutB = SmemLayoutB_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using ElementB = ElementB_;

  constexpr CUTLASS_HOST_DEVICE
  NoTranspositionOperandB(
      int,
      int,
      TiledMma,
      SmemLayoutB,
      SmemLayoutAtomB,
      ElementB) { }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void operator()(
    TensorSmemB const&,
    TensorTransposedSmemB const&,
    int, int) { }

  CUTLASS_DEVICE void synchronize(int) { }

  CUTLASS_DEVICE void synchronize() { }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void transpose(
    TensorSmemB const&,
    TensorTransposedSmemB const&,
    int) { }
};

template<
  class TiledMma_,
  class SmemLayoutB_,
  class SmemLayoutAtomB_,
  class ElementB_>
class UniversalTranspositionOperandB {
public:
  using TiledMma = TiledMma_;
  using SmemLayoutB = SmemLayoutB_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using ElementB = ElementB_;
  
  constexpr CUTLASS_HOST_DEVICE 
  UniversalTranspositionOperandB(
      int warp_idx_,
      int warp_group_thread_idx_,
      TiledMma,
      SmemLayoutB,
      SmemLayoutAtomB,
      ElementB)
      : warp_idx(warp_idx_)
      , warp_group_thread_idx(warp_group_thread_idx_) { }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void operator()(
    TensorSmemB const& sB,
    TensorTransposedSmemB const& gmma_sB,
    int read_stage, int current_step) {
      if (current_step > 0) {
        return;
      }

      constexpr int NumMathWarpGroup = CUTE_STATIC_V(size(TiledMma{})) / NumThreadsPerWarpGroup;
      static_assert(NumMathWarpGroup == 1 ||
                    (!detail::use_universal_transposition<SmemLayoutAtomB, ElementB>() && NumMathWarpGroup == 2),
                    "Wrong math warp group number for TransposeB");
      constexpr int WarpgroupTileSize = size<1>(SmemLayoutB{});   

      constexpr int BytesPerSmemSwizzleUnit = 16;
      constexpr int WarpThreadShapeN = BytesPerSmemSwizzleUnit / sizeof(ElementB);
       
       
       
       
       
      static_assert((NumThreadsPerWarpGroup % WarpThreadShapeN == 0), "Unsupported warp thread layout.");
      constexpr auto WarpgroupThreadLayout = make_layout(make_shape(Int<WarpThreadShapeN>{}, Int<NumThreadsPerWarpGroup / WarpThreadShapeN>{}));

       
      auto sB_tiled_copy = make_tiled_copy(
        Copy_Atom<DefaultCopy, ElementB>{},
        WarpgroupThreadLayout,                            
        Layout<_1>{}                                      
      );
      static_assert(size(sB_tiled_copy) == size(TiledMma{}), "Wrong thread number in TiledCopy.");

      auto sB_thr_copy        = sB_tiled_copy.get_thread_slice(warp_group_thread_idx);
      Tensor tCsB             = sB_thr_copy.partition_S(     sB(_,_,read_stage));  
      Tensor tCsB_transposed  = sB_thr_copy.partition_D(gmma_sB(_,_,read_stage));  

       
      constexpr int  CopySteps      = size<0>(SmemLayoutB{}) / WarpgroupTileSize;
      constexpr auto CopyTileShape  = make_shape(size<0>(tCsB), Int< size<1>(tCsB) / CopySteps >{}, size<2>(tCsB));
      static_assert(size<1>(tCsB) % CopySteps == 0, "CopySteps must evenly divide rank 1 size of partitioned SMEM.");

      Tensor tCsB_copy_tile            = zipped_divide(tCsB, CopyTileShape);
      Tensor tCsB_copy_tile_transposed = zipped_divide(tCsB_transposed, CopyTileShape);
      auto   transpose_fragment        = make_fragment_like(tCsB_copy_tile(_,_0{}));

      CUTLASS_PRAGMA_NO_UNROLL
      for (int step = 0; step < CopySteps; ++step) {
        copy(sB_tiled_copy, tCsB_copy_tile(_,step), transpose_fragment);

         
        __syncthreads();

        copy(sB_tiled_copy, transpose_fragment, tCsB_copy_tile_transposed(_,step));
      }
  }

  CUTLASS_DEVICE void synchronize(int step) {
    if (step == 0) {
       
      cutlass::arch::fence_view_async_shared();
      cutlass::arch::NamedBarrier::sync(size(TiledMma{}), cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
    }
  }

  CUTLASS_DEVICE void synchronize() {
     
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier::sync(size(TiledMma{}), cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
  }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void transpose(
    TensorSmemB const& sB,
    TensorTransposedSmemB const& gmma_sB,
    int read_stage) {

    this->operator()(sB, gmma_sB, read_stage, 0);
    synchronize();

  }

private:
  const int warp_idx;
  const int warp_group_thread_idx;
};

template<
  class TiledMma_,
  class SmemLayoutB_,
  class SmemLayoutAtomB_,
  class ElementB_>
class AsyncTranspositionOperandB {
public:

  using TiledMma = TiledMma_;
  using SmemLayoutB = SmemLayoutB_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using ElementB = ElementB_;
  
  static constexpr int Steps             = 2;
  static constexpr int NumMathWarpGroup  = CUTE_STATIC_V(size(TiledMma{})) / NumThreadsPerWarpGroup;
  static constexpr int StepsPerWarpGroup = Steps / NumMathWarpGroup;
  static_assert(NumMathWarpGroup <= 2,
                    "Wrong math warp group number for TransposeB");
  static constexpr int WarpgroupTileSize = size<1>(SmemLayoutB{});   
  static constexpr int NumWarpsPerWarpGroup = NumThreadsPerWarpGroup / NumThreadsPerWarp;

  static constexpr int BytesPerSmemSwizzleUnit = 16;
  static constexpr int WarpThreadShapeN = BytesPerSmemSwizzleUnit / sizeof(ElementB);
  static constexpr int WarpThreadShapeK = NumThreadsPerWarp / WarpThreadShapeN;
  static constexpr int NumWarpTilePerWarpgroupTile = NumWarpsPerWarpGroup * (Steps == 8 ? 2 : 1);

  static constexpr int WarpTileSize                = WarpgroupTileSize / NumWarpTilePerWarpgroupTile;
  static_assert(WarpTileSize >= WarpThreadShapeN && WarpTileSize >= WarpThreadShapeK, "Invaild warp thread shape." );
  static constexpr int TilesPerWarp                = 2;                      
  static constexpr int64_t WarpTileNCoordLUT = 06723763275316420;
  static constexpr int64_t WarpTileKCoordLUT = 05410541064206420;
  static constexpr int NumStepsEncoded       = 4;                              
  static constexpr int MaskPerStep           = 07;                             
  static constexpr int NumBitsPerStep        = 3;
  static constexpr int MaskPerWarp           = 07777;                          
  static constexpr int NumBitsPerWarp        = 12;
   
  static_assert(size<0>(SmemLayoutB{}) % WarpgroupTileSize == 0,
    "Copy size must evenly divide SMEM tile.");
  static constexpr int WarpgroupTileNum = size<0>(SmemLayoutB{}) / WarpgroupTileSize;

  static_assert(size<2>(typename TiledMma::AtomShape_MNK{}) <= WarpThreadShapeK,
      "Need to be able to transpose first k-block in the first step");

  constexpr CUTLASS_HOST_DEVICE
  AsyncTranspositionOperandB(
      int warp_idx_,
      int warp_group_thread_idx_,
      TiledMma,
      SmemLayoutB,
      SmemLayoutAtomB,
      ElementB)
      : warp_idx(warp_idx_)
      , warp_group_thread_idx(warp_group_thread_idx_)
      , warp_idx_in_warp_group(warp_idx_ % NumWarpsPerWarpGroup)
      , current_warp_tile_n_coord_LUT((WarpTileNCoordLUT >> ((warp_idx_
            % NumWarpsPerWarpGroup) * NumBitsPerWarp)) & MaskPerWarp)
      , current_warp_tile_k_coord_LUT((WarpTileKCoordLUT >> ((warp_idx_
            % NumWarpsPerWarpGroup) * NumBitsPerWarp)) & MaskPerWarp) { }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void operator()(
      TensorSmemB const& sB,
      TensorTransposedSmemB const& gmma_sB,
      int read_stage, int current_step)
  {
      if (current_step >= StepsPerWarpGroup) {
        return;
      }

      static constexpr auto WarpThreadLayout           = make_layout(make_shape(Int<WarpThreadShapeN>{}, Int<WarpThreadShapeK>{}));
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       
       

       
      constexpr auto WarpTileShape = make_shape(Int<WarpTileSize>(), Int<WarpTileSize>());
      Tensor s_tile                = zipped_divide(     sB(_,_,read_stage), WarpTileShape);
      Tensor s_tile_transposed     = zipped_divide(gmma_sB(_,_,read_stage), WarpTileShape);

       
      auto sB_tiled_copy = make_tiled_copy(
        Copy_Atom<DefaultCopy, ElementB>{},
        WarpThreadLayout,      
        Layout<_1>{}           
      );

      static_assert(size(sB_tiled_copy) * NumWarpsPerWarpGroup == size(TiledMma{}) / NumMathWarpGroup, "Wrong thread number in TiledCopy.");
      auto sB_thr_copy = sB_tiled_copy.get_thread_slice(warp_group_thread_idx % NumThreadsPerWarp);   

       
      Tensor tmp_tCsB = sB_thr_copy.partition_S(flatten(s_tile(_, make_coord(_0{}, _0{}))));
      decltype(make_fragment_like(tmp_tCsB)) transpose_fragments[TilesPerWarp] = {
        make_fragment_like(tmp_tCsB),
        make_fragment_like(tmp_tCsB)
      };

      [[maybe_unused]] int step = current_step * NumMathWarpGroup;
      if constexpr (NumMathWarpGroup == 2) {
         
        step += warp_idx / (NumWarpsPerWarpGroup * 2);
      }

      int tmp_warp_tile_n_coord_LUT = current_warp_tile_n_coord_LUT >> (NumBitsPerStep * current_step);
      int tmp_warp_tile_k_coord_LUT = current_warp_tile_k_coord_LUT >> (NumBitsPerStep * current_step);

      if constexpr (NumMathWarpGroup == 2) {
        tmp_warp_tile_n_coord_LUT >>= NumBitsPerStep * (warp_idx / (NumWarpsPerWarpGroup * 2));
        tmp_warp_tile_k_coord_LUT >>= NumBitsPerStep * (warp_idx / (NumWarpsPerWarpGroup * 2));
      }

       
      int warp_tile0_n, warp_tile0_k;
      if constexpr (StepsPerWarpGroup <= NumStepsEncoded) {
        warp_tile0_n = tmp_warp_tile_n_coord_LUT & MaskPerStep;
        warp_tile0_k = tmp_warp_tile_k_coord_LUT & MaskPerStep;
      } else {
        warp_tile0_n = step < NumStepsEncoded ? (tmp_warp_tile_n_coord_LUT & MaskPerStep) : 4 + warp_idx_in_warp_group;
        warp_tile0_k = step < NumStepsEncoded ? (tmp_warp_tile_k_coord_LUT & MaskPerStep) : step - 4;
      }

      int warp_tile1_n = warp_tile0_n == warp_tile0_k ? warp_tile0_n + 1 : warp_tile0_k;
      int warp_tile1_k = warp_tile0_n == warp_tile0_k ? warp_tile0_k + 1 : warp_tile0_n;

      CUTLASS_PRAGMA_UNROLL
      for (int warp_group_tile = 0; warp_group_tile < WarpgroupTileNum; ++warp_group_tile) {

        static_assert(TilesPerWarp == 2);

         
        const int warp_tile_coord[TilesPerWarp][2] = {
           
          {warp_group_tile * NumWarpTilePerWarpgroupTile + warp_tile0_n, warp_tile0_k},  
          {warp_group_tile * NumWarpTilePerWarpgroupTile + warp_tile1_n, warp_tile1_k}   
        };

        CUTLASS_PRAGMA_UNROLL
        for (int warp_tile = 0; warp_tile < TilesPerWarp; ++warp_tile) {
          Tensor tCsB = sB_thr_copy.partition_S(
            flatten(s_tile(_, make_coord(warp_tile_coord[warp_tile][0], warp_tile_coord[warp_tile][1])))
          );  

          copy(sB_tiled_copy, tCsB, transpose_fragments[warp_tile]);
        }

         
        __syncwarp();

        CUTLASS_PRAGMA_UNROLL
        for (int warp_tile = 0; warp_tile < TilesPerWarp; ++warp_tile) {
          Tensor tCsB_transposed = sB_thr_copy.partition_D(
            flatten(s_tile_transposed(_, make_coord(warp_tile_coord[warp_tile][0], warp_tile_coord[warp_tile][1])))
          );  
          copy(sB_tiled_copy, transpose_fragments[warp_tile], tCsB_transposed);
        }

      }  
  }

  CUTLASS_DEVICE void synchronize(int step) {
    if (step < StepsPerWarpGroup) {
       
      cutlass::arch::fence_view_async_shared();
      cutlass::arch::NamedBarrier::sync(size(TiledMma{}), cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
    }
  }

  CUTLASS_DEVICE void synchronize() {
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier::sync(size(TiledMma{}), cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
  }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void transpose(
    TensorSmemB const& sB,
    TensorTransposedSmemB const& gmma_sB,
    int read_stage) {

    CUTLASS_PRAGMA_UNROLL
    for(int i = 0; i < StepsPerWarpGroup; ++i) {
      this->operator()(sB, gmma_sB, read_stage, i);
    }
    synchronize();

  }
private:
  const int warp_idx;
  const int warp_group_thread_idx;
  const int warp_idx_in_warp_group;
  const int current_warp_tile_n_coord_LUT;
  const int current_warp_tile_k_coord_LUT;
};

template<
  class TiledMma_,
  class SmemLayoutB_,
  class SmemLayoutAtomB_,
  class ElementB_>
class AsyncTranspositionOperandB_1BElementB {
public:

  static_assert(sizeof(ElementB_) == 1);

  using TiledMma = TiledMma_;
  using SmemLayoutB = SmemLayoutB_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using ElementB = ElementB_;

  static constexpr int Steps             = 8;
  static constexpr int NumMathWarpGroup  = CUTE_STATIC_V(size(TiledMma{})) / NumThreadsPerWarpGroup;
  static constexpr int StepsPerWarpGroup = Steps / NumMathWarpGroup;
  static_assert(NumMathWarpGroup <= 2,
                    "Wrong math warp group number for TransposeB");
  static constexpr int WarpgroupTileSize = size<1>(SmemLayoutB{});   
  static constexpr int NumWarpsPerWarpGroup = NumThreadsPerWarpGroup / NumThreadsPerWarp;

  static constexpr int BytesPerSmemSwizzleUnit = 16;
  static constexpr int WarpThreadShapeN = BytesPerSmemSwizzleUnit / sizeof(ElementB);
  static constexpr int WarpThreadShapeK = NumThreadsPerWarp / WarpThreadShapeN;
  static constexpr int NumWarpTilePerWarpgroupTile = NumWarpsPerWarpGroup * (Steps == 8 ? 2 : 1);

  static constexpr int WarpTileSize                = WarpgroupTileSize / NumWarpTilePerWarpgroupTile;
  static_assert(WarpTileSize >= WarpThreadShapeN && WarpTileSize >= WarpThreadShapeK, "Invaild warp thread shape." );
  static constexpr int TilesPerWarp                = 2;                      
  static constexpr int64_t WarpTileNCoordLUT = 06723763275316420;
  static constexpr int64_t WarpTileKCoordLUT = 05410541064206420;
  static constexpr int NumStepsEncoded       = 4;                              
  static constexpr int MaskPerStep           = 07;                             
  static constexpr int NumBitsPerStep        = 3;
  static constexpr int MaskPerWarp           = 07777;                          
  static constexpr int NumBitsPerWarp        = 12;
   
  static_assert(size<0>(SmemLayoutB{}) % WarpgroupTileSize == 0,
    "Copy size must evenly divide SMEM tile.");
  static constexpr int WarpgroupTileNum = size<0>(SmemLayoutB{}) / WarpgroupTileSize;

  constexpr CUTLASS_HOST_DEVICE
  AsyncTranspositionOperandB_1BElementB(
      int warp_idx_,
      int warp_group_thread_idx_,
      TiledMma,
      SmemLayoutB,
      SmemLayoutAtomB,
      ElementB)
      : warp_idx(warp_idx_)
      , warp_group_thread_idx(warp_group_thread_idx_)
      , warp_idx_in_warp_group(warp_idx_ % NumWarpsPerWarpGroup)
      , current_warp_tile_n_coord_LUT((WarpTileNCoordLUT >> ((warp_idx_
            % NumWarpsPerWarpGroup) * NumBitsPerWarp)) & MaskPerWarp)
      , current_warp_tile_k_coord_LUT((WarpTileKCoordLUT >> ((warp_idx_
            % NumWarpsPerWarpGroup) * NumBitsPerWarp)) & MaskPerWarp) { }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void operator()(
      TensorSmemB const& sB,
      TensorTransposedSmemB const& gmma_sB,
      int read_stage, int current_step)
  {
    if (current_step > 0) {
      return;
    }

    constexpr auto WarpThreadLayout           = make_layout(make_shape(Int<WarpThreadShapeN>{}, Int<WarpThreadShapeK>{}));
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     
     

     
    constexpr auto WarpTileShape = make_shape(Int<WarpTileSize>(), Int<WarpTileSize>());
    Tensor s_tile                = zipped_divide(     sB(_,_,read_stage), WarpTileShape);
    Tensor s_tile_transposed     = zipped_divide(gmma_sB(_,_,read_stage), WarpTileShape);

     
    auto sB_tiled_copy = make_tiled_copy(
      Copy_Atom<DefaultCopy, ElementB>{},
      WarpThreadLayout,      
      Layout<_1>{}           
    );
    static_assert(size(sB_tiled_copy) * NumWarpsPerWarpGroup == size(TiledMma{}) / NumMathWarpGroup, "Wrong thread number in TiledCopy.");
    auto sB_thr_copy = sB_tiled_copy.get_thread_slice(warp_group_thread_idx % NumThreadsPerWarp);   

     
    Tensor tmp_tCsB = sB_thr_copy.partition_S(flatten(s_tile(_, make_coord(_0{}, _0{}))));
    decltype(make_fragment_like(tmp_tCsB)) transpose_fragments[TilesPerWarp] = {
      make_fragment_like(tmp_tCsB),
      make_fragment_like(tmp_tCsB)
    };

    CUTLASS_PRAGMA_NO_UNROLL
    for (int warp_group_tile = 0; warp_group_tile < WarpgroupTileNum; ++warp_group_tile) {
      int tmp_warp_tile_n_coord_LUT = current_warp_tile_n_coord_LUT;
      int tmp_warp_tile_k_coord_LUT = current_warp_tile_k_coord_LUT;
      constexpr int StepsPerWarpGroup = Steps / NumMathWarpGroup;

      if constexpr (NumMathWarpGroup == 2) {
        tmp_warp_tile_n_coord_LUT >>= NumBitsPerStep * (warp_idx / (NumWarpsPerWarpGroup * 2));
        tmp_warp_tile_k_coord_LUT >>= NumBitsPerStep * (warp_idx / (NumWarpsPerWarpGroup * 2));
      }

      CUTLASS_PRAGMA_NO_UNROLL
      for (int step_per_warp_group = 0; step_per_warp_group < StepsPerWarpGroup; ++step_per_warp_group) {
         
        int step = step_per_warp_group * NumMathWarpGroup + warp_idx / (NumWarpsPerWarpGroup * 2);
         
        int warp_tile0_n = step < NumStepsEncoded ? (tmp_warp_tile_n_coord_LUT & MaskPerStep) : 4 + warp_idx_in_warp_group;
        int warp_tile0_k = step < NumStepsEncoded ? (tmp_warp_tile_k_coord_LUT & MaskPerStep) : step - 4;
        int warp_tile1_n = warp_tile0_n == warp_tile0_k ? warp_tile0_n + 1 : warp_tile0_k;
        int warp_tile1_k = warp_tile0_n == warp_tile0_k ? warp_tile0_k + 1 : warp_tile0_n;

        tmp_warp_tile_n_coord_LUT >>= NumBitsPerStep;
        tmp_warp_tile_k_coord_LUT >>= NumBitsPerStep;

        static_assert(TilesPerWarp == 2);

         
        const int warp_tile_coord[TilesPerWarp][2] = {
           
          {warp_group_tile * NumWarpTilePerWarpgroupTile + warp_tile0_n, warp_tile0_k},  
          {warp_group_tile * NumWarpTilePerWarpgroupTile + warp_tile1_n, warp_tile1_k}   
        };

        CUTLASS_PRAGMA_UNROLL
        for (int warp_tile = 0; warp_tile < TilesPerWarp; ++warp_tile) {
          Tensor tCsB = sB_thr_copy.partition_S(
            flatten(s_tile(_, make_coord(warp_tile_coord[warp_tile][0], warp_tile_coord[warp_tile][1])))
          );  

          copy(sB_tiled_copy, tCsB, transpose_fragments[warp_tile]);
        }

         
        __syncwarp();

        CUTLASS_PRAGMA_UNROLL
        for (int warp_tile = 0; warp_tile < TilesPerWarp; ++warp_tile) {
          Tensor tCsB_transposed = sB_thr_copy.partition_D(
            flatten(s_tile_transposed(_, make_coord(warp_tile_coord[warp_tile][0], warp_tile_coord[warp_tile][1])))
          );  
          copy(sB_tiled_copy, transpose_fragments[warp_tile], tCsB_transposed);
        }
      }  
    }  
  }

  CUTLASS_DEVICE void synchronize(int step) {
    if (step == 0) {
       
      cutlass::arch::fence_view_async_shared();
      cutlass::arch::NamedBarrier::sync(size(TiledMma{}), cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
    }
  }

  CUTLASS_DEVICE void synchronize() {
    cutlass::arch::fence_view_async_shared();
    cutlass::arch::NamedBarrier::sync(size(TiledMma{}), cutlass::arch::ReservedNamedBarriers::TransposeBarrier);
  }

  template <
    class TensorSmemB,
    class TensorTransposedSmemB>
  CUTLASS_DEVICE void transpose(
    TensorSmemB const& sB,
    TensorTransposedSmemB const& gmma_sB,
    int read_stage) {
    this->operator()(sB, gmma_sB, read_stage, 0);
    synchronize();
  }

private:
  const int warp_idx;
  const int warp_group_thread_idx;
  const int warp_idx_in_warp_group;
  const int current_warp_tile_n_coord_LUT;
  const int current_warp_tile_k_coord_LUT;
};


template<
  class TiledMma,
  class SmemLayoutB,
  class SmemLayoutAtomB,
  class ElementB,
  bool TransposeB
>
constexpr CUTLASS_HOST_DEVICE
auto
make_transpose_operand_b(
    int warp_idx,
    int warp_group_thread_idx,
    TiledMma,
    SmemLayoutB,
    SmemLayoutAtomB,
    ElementB,
    cute::bool_constant<TransposeB>)
{
  if constexpr (!TransposeB) {
    return NoTranspositionOperandB(
        warp_idx, warp_group_thread_idx, TiledMma{},
        SmemLayoutB{}, SmemLayoutAtomB{}, ElementB{});
  }
  else if constexpr (use_universal_transposition<SmemLayoutAtomB, ElementB>()) {
    return UniversalTranspositionOperandB(
        warp_idx, warp_group_thread_idx, TiledMma{},
        SmemLayoutB{}, SmemLayoutAtomB{}, ElementB{});
  }
  else if constexpr (sizeof(ElementB) == 1) {
    return AsyncTranspositionOperandB_1BElementB(
        warp_idx, warp_group_thread_idx, TiledMma{},
        SmemLayoutB{}, SmemLayoutAtomB{}, ElementB{});
  }
  else {
    return AsyncTranspositionOperandB(
        warp_idx, warp_group_thread_idx, TiledMma{},
        SmemLayoutB{}, SmemLayoutAtomB{}, ElementB{});
  }
}

};  

 

}  
}  
}  

 
