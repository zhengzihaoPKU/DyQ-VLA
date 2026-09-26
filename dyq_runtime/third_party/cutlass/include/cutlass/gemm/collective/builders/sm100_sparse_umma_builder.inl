 
#pragma once

#include "cutlass/gemm/collective/builders/sm100_common.inl"
#include "cutlass/gemm/collective/builders/sm100_pipeline_carveout.inl"
#include "cutlass/gemm/collective/builders/sm1xx_sparse_config.inl"

 

namespace cutlass::gemm::collective {

 

namespace detail {

 
template <
  class ElementAMma,
  class ElementB,
  class ElementEMma,
  class TileShapeMNK,
  class ClusterShapeMNK,
  uint32_t AccumulatorPipelineStageCount,
  uint32_t SchedulerPipelineStageCount,
  int stages
>
constexpr int
sm100_compute_stage_count_or_override_sparse(StageCount<stages> stage_count) {
  return stages;
}

 
template <
  class ElementAMma,
  class ElementB,
  class ElementEMma,
  class TileShapeMNK,
  class ClusterShapeMNK,
  uint32_t AccumulatorPipelineStageCount,
  uint32_t SchedulerPipelineStageCount,
  int carveout_bytes
>
constexpr int
sm100_compute_stage_count_or_override_sparse(StageCountAutoCarveout<carveout_bytes> stage_count) {
   
   

  constexpr uint32_t KernelSmemCarveout = detail::Sm100SparseGemmTmaUmmaCarveout<
                                            ClusterShapeMNK,
                                            AccumulatorPipelineStageCount,
                                            SchedulerPipelineStageCount,
                                            detail::CLCResponseSize>::KernelSmemCarveout;

   
  constexpr bool is_hmma_two_kphase = (cutlass::bits_to_bytes(cute::sizeof_bits_v<typename ElementAMma::raw_type> * size<2>(TileShapeMNK{})) == 128) && 
                                      (cute::sizeof_bits_v<typename ElementAMma::raw_type> == 16 ||
                                       cute::sizeof_bits_v<typename ElementAMma::raw_type> == 32);

   
   
   
  constexpr auto MainloopPipelineStorage_per_Stage_aligned = static_cast<int>(cutlass::round_up(sizeof(cutlass::arch::ClusterBarrier) * 2, 16));

   
   
  constexpr auto a_bits = cute::sizeof_bits_v<ElementAMma>;
  constexpr auto b_bits = cute::sizeof_bits_v<ElementB>;
  constexpr auto e_bits = cute::sizeof_bits_v<ElementEMma>;
  constexpr int MainloopTensorStorage_per_Stage =
    cutlass::round_up(
      cutlass::bits_to_bytes(a_bits * size<0>(TileShapeMNK{}) * size<2>(TileShapeMNK{})) +
      cutlass::bits_to_bytes(b_bits * size<1>(TileShapeMNK{}) * size<2>(TileShapeMNK{})) +
      cutlass::bits_to_bytes(e_bits * size<0>(TileShapeMNK{}) * size<2>(TileShapeMNK{}) * (is_hmma_two_kphase ? 2 : 1)),
    128);

  constexpr auto EpilogueSharedStorage = carveout_bytes;

  constexpr auto Stages = (cutlass::gemm::collective::detail::sm100_smem_capacity_bytes - KernelSmemCarveout - EpilogueSharedStorage) / 
    (MainloopTensorStorage_per_Stage + MainloopPipelineStorage_per_Stage_aligned);

  return Stages;
}

template<
  class ElementAMmaRaw,
  class ElementBMma,
  class ElementAccumulator,
  class TileShape_MNK,  
  class ClusterShape_MNK,
  UMMA::Major UmmaMajorA,
  UMMA::Major UmmaMajorB
>
constexpr auto
sm100_make_sparse_1sm_trivial_tiled_mma() {

  constexpr int M = cute::size<0>(TileShape_MNK{});
  static_assert(M == 64 || M == 128, "Invalid TileShape_M.");

   
  constexpr int N = cute::size<1>(TileShape_MNK{});
  static_assert(N % 8 == 0 && N <= 256, "Invalid TileShape_N.");

  if constexpr    (cute::is_same_v<ElementAMmaRaw, cutlass::tfloat32_t>) {
    static_assert(cute::is_same_v<ElementAMmaRaw, ElementBMma>, "ElementA and ElementBMma must match.");
    return make_tiled_mma(cute::SM100_MMA_TF32_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                     M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else if constexpr (cute::is_same_v<ElementAMmaRaw,     cutlass::half_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::bfloat16_t>) {
    static_assert(cute::is_same_v<ElementAMmaRaw, ElementBMma>, "ElementA and ElementBMma must match.");
    return make_tiled_mma(cute::SM100_MMA_F16BF16_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                     M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else if constexpr (cute::is_same_v<ElementAMmaRaw,  int8_t> ||
                     cute::is_same_v<ElementAMmaRaw, uint8_t>) {
    return make_tiled_mma(cute::SM100_MMA_S8_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                     M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else if constexpr (cute::is_same_v<ElementAMmaRaw, cutlass::float_e4m3_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::float_e5m2_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::type_erased_dynamic_float8_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::float_e2m3_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::float_e3m2_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::type_erased_dynamic_float6_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::float_e2m1_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::type_erased_dynamic_float4_unpacksmem_t>) {
    return make_tiled_mma(cute::SM100_MMA_F8F6F4_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                     M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else {
    static_assert(cutlass::detail::dependent_false<ElementAMmaRaw>,
        "Unsupported configuration for SM100 collective builder.");
  }
}

template<
  class ElementAMmaRaw,
  class ElementBMma,
  class ElementAccumulator,
  class TileShape_MNK,  
  class ClusterShape_MNK,
  UMMA::Major UmmaMajorA,
  UMMA::Major UmmaMajorB
>
constexpr auto
sm100_make_sparse_2sm_trivial_tiled_mma() {

  constexpr int M = cute::size<0>(TileShape_MNK{});
  static_assert(M == 128 || M == 256, "Invalid TileShape_M.");

   
  constexpr int N = cute::size<1>(TileShape_MNK{});
  static_assert(N % 8 == 0 && N <= 256, "Invalid TileShape_N.");

  if constexpr     (cute::is_same_v<ElementAMmaRaw, cutlass::tfloat32_t>) {
    static_assert(cute::is_same_v<ElementAMmaRaw, ElementBMma>, "ElementA and ElementBMma must match.");
    return make_tiled_mma(cute::SM100_MMA_TF32_2x1SM_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                           M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else if constexpr (cute::is_same_v<ElementAMmaRaw,     cutlass::half_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::bfloat16_t>) {
    static_assert(cute::is_same_v<ElementAMmaRaw, ElementBMma>, "ElementA and ElementBMma must match.");
    return make_tiled_mma(cute::SM100_MMA_F16BF16_2x1SM_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                           M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else if constexpr (cute::is_same_v<ElementAMmaRaw, int8_t> ||
                     cute::is_same_v<ElementAMmaRaw, uint8_t>) {
    return make_tiled_mma(cute::SM100_MMA_S8_2x1SM_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                           M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else if constexpr (cute::is_same_v<ElementAMmaRaw, cutlass::float_e4m3_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::float_e5m2_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::type_erased_dynamic_float8_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::float_e2m3_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::float_e3m2_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::type_erased_dynamic_float6_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::float_e2m1_unpacksmem_t> ||
                     cute::is_same_v<ElementAMmaRaw, cutlass::detail::type_erased_dynamic_float4_unpacksmem_t> ) {
    return make_tiled_mma(cute::SM100_MMA_F8F6F4_2x1SM_SS_SPARSE<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                           M, N, UmmaMajorA, UmmaMajorB>{});
  }
  else {
    static_assert(cutlass::detail::dependent_false<ElementAMmaRaw>,
        "Unsupported configuration for SM100 collective builder.");
  }
}

 
 
 
 
template<
  class ElementAMmaRaw,
  class ElementBMma,
  class ElementAccumulator,
  class TileShape_MNK,  
  class ClusterShape_MNK,
  UMMA::Major UmmaMajorA,
  UMMA::Major UmmaMajorB,
  class BuilderScheduleTag
>
constexpr auto
sm100_make_trivial_tiled_mma_sparse() {
   
  if constexpr (cute::is_base_of_v<KernelSchedule2Sm, BuilderScheduleTag>) {
    return sm100_make_sparse_2sm_trivial_tiled_mma<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                    TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
  }
   
  else if constexpr (cute::is_base_of_v<KernelSchedule1Sm, BuilderScheduleTag>) {
    return sm100_make_sparse_1sm_trivial_tiled_mma<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                   TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
  }
   
  else if constexpr (cute::is_same_v<BuilderScheduleTag, KernelScheduleAuto>) {
     
    if constexpr (cute::is_static_v<ClusterShape_MNK>) {
       
       
      if constexpr (cute::get<0>(ClusterShape_MNK{}) % 2 == 0 &&
                    cute::get<0>(TileShape_MNK{}) % 128 == 0) {
        return sm100_make_sparse_2sm_trivial_tiled_mma<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                       TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
      }
      else {
        return sm100_make_sparse_1sm_trivial_tiled_mma<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                       TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
      }
     
    }
    else {
        return sm100_make_sparse_1sm_trivial_tiled_mma<ElementAMmaRaw, ElementBMma, ElementAccumulator,
                                                       TileShape_MNK, ClusterShape_MNK, UmmaMajorA, UmmaMajorB>();
    }
  }
}

}  

 

template <
  class ElementA,
  class GmemLayoutATag,
  int AlignmentA,
  class ElementB,
  class GmemLayoutBTag,
  int AlignmentB,
  class ElementAccumulator,
  class TileShape_MNK,
  class ClusterShape_MNK,
  class StageCountType,
  class BuilderScheduleTag
>
struct CollectiveBuilder<
    arch::Sm100,
    arch::OpClassSparseTensorOp,
    ElementA,
    GmemLayoutATag,
    AlignmentA,
    ElementB,
    GmemLayoutBTag,
    AlignmentB,
    ElementAccumulator,
    TileShape_MNK,     
    ClusterShape_MNK,  
    StageCountType,
    BuilderScheduleTag,
    cute::enable_if_t<
      (not cute::is_tuple_v<ElementA>   && not cute::is_tuple_v<ElementB> &&
       not cute::is_complex_v<ElementA> && not cute::is_complex_v<ElementB> &&
       not cute::is_sparse_v<ElementA>) &&
       
      (cute::is_base_of_v<KernelScheduleSparseGemmSm100, BuilderScheduleTag> ||
       cute::is_same_v<KernelScheduleAuto, BuilderScheduleTag>) &&
       
      detail::sm1xx_sparse_gemm_is_aligned<ElementA, AlignmentA, GmemLayoutATag, ElementB, AlignmentB, BuilderScheduleTag>()>>
{
  static_assert(cute::is_static_v<TileShape_MNK>, "TileShape has to be static");

  static constexpr cute::UMMA::Major UmmaMajorA = cutlass::gemm::collective::detail::tag_to_umma_major_A<GmemLayoutATag>();
  static constexpr cute::UMMA::Major UmmaMajorB = cutlass::gemm::collective::detail::tag_to_umma_major_B<GmemLayoutBTag>();

   
  using ElementAMmaRaw = decltype(cutlass::gemm::collective::detail::sm1xx_kernel_input_element_to_mma_input_element<ElementA>());
  using ElementBMma = decltype(cutlass::gemm::collective::detail::sm1xx_kernel_input_element_to_mma_input_element<ElementB>());

  static constexpr bool is_2sm = cute::is_base_of_v<KernelSchedule2Sm, BuilderScheduleTag> ||
                        (not cute::is_base_of_v<KernelSchedule1Sm, BuilderScheduleTag> &&
                          not cute::is_base_of_v<KernelSchedule2Sm, BuilderScheduleTag> &&
                          cute::is_static_v<ClusterShape_MNK> &&
                          cute::get<0>(ClusterShape_MNK{}) % 2 == 0 );

  static_assert(detail::sm1xx_gemm_check_for_f8f6f4_mix8bit_requirement<ElementAMmaRaw, ElementBMma,
                                                                        TileShape_MNK, ClusterShape_MNK,
                                                                        GmemLayoutATag, GmemLayoutBTag, true  , is_2sm>(),
                "TileSize and MNK Major does not met with MMA Mix 8-bit TMA load requirement" );

  using TiledMma = decltype(cutlass::gemm::collective::detail::sm100_make_trivial_tiled_mma_sparse<
                              ElementAMmaRaw, ElementBMma, ElementAccumulator,
                              TileShape_MNK, ClusterShape_MNK,
                              UmmaMajorA, UmmaMajorB, BuilderScheduleTag>());

  using ElementAMma = typename TiledMma::ValTypeA;
  using ElementAMmaSparsity = Int<ElementAMma::sparsity>;
  using ElementEMma = typename TiledMma::ValTypeE;
  using AtomThrID = typename TiledMma::AtomThrID;
  using Sm1xxSparseConfig = cutlass::Sm1xxGemmSparseConfig<ElementAMma, GmemLayoutATag, ElementEMma>;

  using ElementAMmaRaw_SmemAllocType = cute::conditional_t<cute::sizeof_bits_v<ElementAMmaRaw> < 8, uint8_t, ElementAMmaRaw>;
  using ElementAMma_SmemAllocType = cute::sparse_elem<ElementAMmaSparsity{}, ElementAMmaRaw_SmemAllocType>;
  using ElementBMma_SmemAllocType = cute::conditional_t<cute::sizeof_bits_v<ElementBMma> < 8, uint8_t, ElementBMma>;

  using LayoutA = decltype(Sm1xxSparseConfig::deduce_layoutA());
  using LayoutE = decltype(Sm1xxSparseConfig::deduce_layoutE());
  using LayoutPairAE = decltype(cute::make_tuple(LayoutA{}, LayoutE{}));

   
  using MmaShapeA_MK = decltype(partition_shape_A(TiledMma{}, make_shape(cute::size<0>(TileShape_MNK{}),
                                                                         cute::size<2>(TileShape_MNK{}))));
   
  using MmaShapeB_NK = decltype(partition_shape_B(TiledMma{}, make_shape(cute::size<1>(TileShape_MNK{}),
                                                                         cute::size<2>(TileShape_MNK{}))));

  using GmemTiledCopyA = decltype(cutlass::gemm::collective::detail::sm100_cluster_shape_to_tma_atom_A(
      ClusterShape_MNK{}, AtomThrID{}));

  using BlockTileA_M = decltype(cute::size<0,0>(MmaShapeA_MK{}) * cute::size<1>(MmaShapeA_MK{}));
  using BlockTileA_K = decltype(cute::size<0,1>(MmaShapeA_MK{}) * cute::size<2>(MmaShapeA_MK{}));
  using SmemLayoutAtomA = decltype(cutlass::gemm::collective::detail::sm100_smem_selector_sparse<
      UmmaMajorA, ElementAMmaRaw_SmemAllocType, BlockTileA_M, BlockTileA_K, ElementAMmaSparsity>());

  using GmemTiledCopyB = decltype(cutlass::gemm::collective::detail::sm100_cluster_shape_to_tma_atom_B(
      ClusterShape_MNK{}, AtomThrID{}));

  using BlockTileB_N = decltype(cute::size<0,0>(MmaShapeB_NK{}) * cute::size<1>(MmaShapeB_NK{}));
  using BlockTileB_K = decltype(cute::size<0,1>(MmaShapeB_NK{}) * cute::size<2>(MmaShapeB_NK{}));
  using SmemLayoutAtomB = decltype(cutlass::gemm::collective::detail::sm100_smem_selector<
      UmmaMajorB, ElementBMma_SmemAllocType, BlockTileB_N, BlockTileB_K>());


   
  static constexpr uint32_t AccumulatorNPerCta = cute::size<1>(TileShape_MNK{});
  static constexpr uint32_t AccumulatorPipelineStageCount = AccumulatorNPerCta > 224 ? 1 : 2;
  static constexpr uint32_t SchedulerPipelineStageCount = 1;

  using SmemTileShape = cute::Shape<BlockTileA_M, BlockTileB_N, BlockTileA_K>;

  static constexpr int PipelineStages = cutlass::gemm::collective::detail::sm100_compute_stage_count_or_override_sparse<
      ElementAMma_SmemAllocType,
      ElementBMma_SmemAllocType,
      ElementEMma,
      SmemTileShape,
      ClusterShape_MNK,
      AccumulatorPipelineStageCount,
      SchedulerPipelineStageCount>(StageCountType{});

  using CollectiveOp = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopSm100TmaUmmaWarpSpecializedSparse<
        PipelineStages,
        SchedulerPipelineStageCount,
        AccumulatorPipelineStageCount,
        ClusterShape_MNK>,
      TileShape_MNK,
      ElementA,
      LayoutPairAE,
      ElementB,
      cutlass::gemm::TagToStrideB_t<GmemLayoutBTag>,
      TiledMma,
      GmemTiledCopyA,
      SmemLayoutAtomA,
      void,
      cute::identity,
      GmemTiledCopyB,
      SmemLayoutAtomB,
      void,
      cute::identity
    >;
};

 

}  

 
