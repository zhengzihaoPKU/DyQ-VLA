 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/numeric_types.h"
#include "cutlass/arch/arch.h"
#include "cutlass/device_kernel.h"

#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/gemm/kernel/gemm_array.h"

#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/gemm/device/default_gemm_configuration.h"

 

namespace cutlass {
namespace gemm {
namespace device {

 

 
template <
     
    typename ElementA_,
     
    typename LayoutA_,
     
    typename ElementB_,
     
    typename LayoutB_,
     
    typename ElementC_,
     
    typename LayoutC_,
     
    typename ElementAccumulator_ = ElementC_,
     
    typename OperatorClass_ = arch::OpClassSimt,
     
    typename ArchTag_ = arch::Sm70,
     
    typename ThreadblockShape_ = typename DefaultGemmConfiguration<
        OperatorClass_, ArchTag_, ElementA_, ElementB_, ElementC_,
        ElementAccumulator_>::ThreadblockShape,
     
    typename WarpShape_ = typename DefaultGemmConfiguration<
        OperatorClass_, ArchTag_, ElementA_, ElementB_, ElementC_,
        ElementAccumulator_>::WarpShape,
     
    typename InstructionShape_ = typename DefaultGemmConfiguration<
        OperatorClass_, ArchTag_, ElementA_, ElementB_, ElementC_,
        ElementAccumulator_>::InstructionShape,
     
    typename EpilogueOutputOp_ = typename DefaultGemmConfiguration<
        OperatorClass_, ArchTag_, ElementA_, ElementB_, ElementC_,
        ElementAccumulator_>::EpilogueOutputOp,
     
    typename ThreadblockSwizzle_ = threadblock::GemmBatchedIdentityThreadblockSwizzle,
     
    int Stages =
        DefaultGemmConfiguration<OperatorClass_, ArchTag_, ElementA_, ElementB_,
                                 ElementC_, ElementAccumulator_>::kStages,
     
    int AlignmentA =
        DefaultGemmConfiguration<OperatorClass_, ArchTag_, ElementA_, ElementB_,
                                 ElementC_, ElementAccumulator_>::kAlignmentA,
     
    int AlignmentB =
        DefaultGemmConfiguration<OperatorClass_, ArchTag_, ElementA_, ElementB_,
                                 ElementC_, ElementAccumulator_>::kAlignmentB,
     
    typename Operator_ = typename DefaultGemmConfiguration<
        OperatorClass_, ArchTag_, ElementA_, ElementB_, ElementC_,
        ElementAccumulator_>::Operator
>
class GemmArray {
 public:

  using ElementA = ElementA_;
  using LayoutA = LayoutA_;
  using TensorRefA = TensorRef<ElementA const, LayoutA>;
  using ElementB = ElementB_;
  using LayoutB = LayoutB_;
  using TensorRefB = TensorRef<ElementB const, LayoutB>;
  using ElementC = ElementC_;
  using LayoutC = LayoutC_;
  using TensorRefC = TensorRef<ElementC const, LayoutC>;
  using TensorRefD = TensorRef<ElementC, LayoutC>;
  using ElementAccumulator = ElementAccumulator_;
  using OperatorClass = OperatorClass_;
  using ArchTag = ArchTag_;
  using ThreadblockShape = ThreadblockShape_;
  using WarpShape = WarpShape_;
  using InstructionShape = InstructionShape_;
  using EpilogueOutputOp = EpilogueOutputOp_;
  using ThreadblockSwizzle = ThreadblockSwizzle_;
  static int const kStages = Stages;
  static int const kAlignmentA = AlignmentA;
  static int const kAlignmentB = AlignmentB;
  static int const kAlignmentC = EpilogueOutputOp::kCount;
  using Operator = Operator_;

   
  using DefaultGemmKernel = typename kernel::DefaultGemm<
    ElementA,
    LayoutA,
    kAlignmentA,
    ElementB,
    LayoutB,
    kAlignmentB,
    ElementC,
    LayoutC,
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    kStages,
    false,
    Operator
  >::GemmKernel;

  using GemmKernel = kernel::GemmArray<typename DefaultGemmKernel::Mma, typename DefaultGemmKernel::Epilogue, ThreadblockSwizzle>;

   
  struct Arguments {

     
     
     

    GemmCoord problem_size;

    ElementA const * const *ptr_A;
    LayoutA layout_A;

    ElementB const * const *ptr_B;
    LayoutB layout_B;

    ElementC const * const *ptr_C;
    LayoutC layout_C;

    ElementC * const * ptr_D;
    LayoutC layout_D;
    
    typename EpilogueOutputOp::Params epilogue;
    int batch_count;

     
     
     

     
    CUTLASS_HOST_DEVICE
    Arguments() { }

     
    CUTLASS_HOST_DEVICE
    Arguments(
      GemmCoord problem_size_,
      ElementA const * const *ptr_A_,
      LayoutA layout_A_,
      ElementB const * const *ptr_B_,
      LayoutB layout_B_,
      ElementC const * const *ptr_C_,
      LayoutC layout_C_,
      ElementC * const * ptr_D_,
      LayoutC layout_D_,
      typename EpilogueOutputOp::Params epilogue_,
      int batch_count_
    ):
      problem_size(problem_size_),
      ptr_A(ptr_A_),
      layout_A(layout_A_),
      ptr_B(ptr_B_),
      layout_B(layout_B_),
      ptr_C(ptr_C_),
      layout_C(layout_C_),
      ptr_D(ptr_D_),
      layout_D(layout_D_),
      epilogue(epilogue_),
      batch_count(batch_count_) { }
  };

private:

   
  typename GemmKernel::Params params_;

public:

   
  GemmArray() { }

   
  static Status can_implement(Arguments const &args) {

    if (args.layout_A.stride(0) % kAlignmentA) {
      return Status::kErrorMisalignedOperand;
    }

    if (args.layout_B.stride(0) % kAlignmentB) {
      return Status::kErrorMisalignedOperand;
    }

    if (args.layout_C.stride(0) % kAlignmentC) {
      return Status::kErrorMisalignedOperand;
    }

    if (args.layout_D.stride(0) % kAlignmentC) {
      return Status::kErrorMisalignedOperand;
    }

    return Status::kSuccess;
  }

   
  static size_t get_workspace_size(Arguments const &args) {
    return 0;
  }

   
  Status initialize(Arguments const &args, void *workspace = nullptr, cudaStream_t stream = nullptr) {

     
    ThreadblockSwizzle threadblock_swizzle;

    cutlass::gemm::GemmCoord grid_shape = threadblock_swizzle.get_tiled_shape(
      args.problem_size,
      {ThreadblockShape::kM, ThreadblockShape::kN, ThreadblockShape::kK},
      args.batch_count);

     
    params_ = typename GemmKernel::Params{
      args.problem_size,
      grid_shape,
      args.ptr_A,
      args.layout_A,
      args.ptr_B,
      args.layout_B,
      args.ptr_C,
      args.layout_C,
      args.ptr_D,
      args.layout_D,
      args.epilogue,
      args.batch_count
    };

    return Status::kSuccess;
  }

   
  Status update(Arguments const &args, void *workspace = nullptr) {
     
    ThreadblockSwizzle threadblock_swizzle;

    cutlass::gemm::GemmCoord grid_shape = threadblock_swizzle.get_tiled_shape(
      args.problem_size,
      args.batch_count,
      {ThreadblockShape::kM, ThreadblockShape::kN, ThreadblockShape::kK});

    params_ = typename GemmKernel::Params{
      args.problem_size,
      grid_shape,
      args.ptr_A,
      args.layout_A,
      args.ptr_B,
      args.layout_B,
      args.ptr_C,
      args.layout_C,
      args.ptr_D,
      args.layout_D,
      args.epilogue,
      args.batch_count
    };

    return Status::kSuccess;
  }

   
  Status run(cudaStream_t stream = nullptr) {

    ThreadblockSwizzle threadblock_swizzle;

    dim3 grid = threadblock_swizzle.get_grid_shape(params_.grid_tiled_shape);
    dim3 block(GemmKernel::kThreadCount, 1, 1);

    cudaError_t result;

    int smem_size = int(sizeof(typename GemmKernel::SharedStorage));
    if (smem_size >= (48 << 10)) {
      result = cudaFuncSetAttribute(Kernel<GemmKernel>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    smem_size);

      if (result != cudaSuccess) {
        return Status::kErrorInternal;
      }
    }

    cutlass::arch::synclog_setup();
    cutlass::Kernel<GemmKernel><<<grid, block, smem_size, stream>>>(params_);

    result = cudaGetLastError();

    return result == cudaSuccess ? Status::kSuccess : Status::kErrorInternal;
  }

   
  Status operator()(cudaStream_t stream = nullptr) {
    return run(stream);
  }

   
  Status operator()(
    Arguments const &args, 
    void *workspace = nullptr, 
    cudaStream_t stream = nullptr) {
    
    Status status = initialize(args, workspace);
    
    if (status == Status::kSuccess) {
      status = run(stream);
    }

    return status;
  }
};

 

 
template <
   
  typename ElementA_,
   
  typename LayoutA_,
   
  typename ElementB_,
   
  typename LayoutB_,
   
  typename ElementC_,
   
  typename ElementAccumulator_,
   
  typename OperatorClass_,
   
  typename ArchTag_,
   
  typename ThreadblockShape_,
   
  typename WarpShape_,
   
  typename InstructionShape_,
   
  typename EpilogueOutputOp_,
   
  typename ThreadblockSwizzle_,
   
  int Stages,
   
  int AlignmentA,
   
  int AlignmentB,
  typename Operator_
>
class GemmArray<
  ElementA_,
  LayoutA_,
  ElementB_,
  LayoutB_,
  ElementC_,
  layout::ColumnMajor,
  ElementAccumulator_,
  OperatorClass_,
  ArchTag_,
  ThreadblockShape_,
  WarpShape_,
  InstructionShape_,
  EpilogueOutputOp_,
  ThreadblockSwizzle_,
  Stages,
  AlignmentA,
  AlignmentB,
  Operator_
> {
public:

  using ElementA = ElementA_;
  using LayoutA = LayoutA_;
  using TensorRefA = TensorRef<ElementA const, LayoutA>;
  using ElementB = ElementB_;
  using LayoutB = LayoutB_;
  using TensorRefB = TensorRef<ElementB const, LayoutB>;
  using ElementC = ElementC_;
  using LayoutC = layout::ColumnMajor;
  using TensorRefC = TensorRef<ElementC const, LayoutC>;
  using TensorRefD = TensorRef<ElementC, LayoutC>;
  using ElementAccumulator = ElementAccumulator_;
  using OperatorClass = OperatorClass_;
  using ArchTag = ArchTag_;
  using ThreadblockShape = ThreadblockShape_;
  using WarpShape = WarpShape_;
  using InstructionShape = InstructionShape_;
  using EpilogueOutputOp = EpilogueOutputOp_;
  using ThreadblockSwizzle = ThreadblockSwizzle_;
  static int const kStages = Stages;

  static int const kAlignmentA = AlignmentA;
  static int const kAlignmentB = AlignmentB;
  static int const kAlignmentC = EpilogueOutputOp::kCount;
  static bool const kSplitKSerial = false;

   
  using UnderlyingOperator = GemmArray< 
    ElementB,
    typename layout::LayoutTranspose<LayoutB>::type,
    ElementA,
    typename layout::LayoutTranspose<LayoutA>::type,
    ElementC,
    layout::RowMajor,    
    ElementAccumulator,
    OperatorClass,
    ArchTag,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOutputOp,
    ThreadblockSwizzle,
    Stages,
    kAlignmentB,
    kAlignmentA
  >;

  using UnderlyingArguments = typename UnderlyingOperator::Arguments;
  using GemmKernel = typename UnderlyingOperator::GemmKernel;

   
  struct Arguments {

     
     
     

    GemmCoord problem_size;

    ElementA const * const *ptr_A;
    LayoutA layout_A;

    ElementB const * const *ptr_B;
    LayoutB layout_B;

    ElementC const * const *ptr_C;
    LayoutC layout_C;

    ElementC * const * ptr_D;
    LayoutC layout_D;
    
    typename EpilogueOutputOp::Params epilogue;
    int batch_count;

     
     
     

     
    CUTLASS_HOST_DEVICE
    Arguments() { }

     
    CUTLASS_HOST_DEVICE
    Arguments(
      GemmCoord problem_size_,
      ElementA const * const *ptr_A_,
      LayoutA layout_A_,
      ElementB const * const *ptr_B_,
      LayoutB layout_B_,
      ElementC const * const *ptr_C_,
      LayoutC layout_C_,
      ElementC * const * ptr_D_,
      LayoutC layout_D_,
      typename EpilogueOutputOp::Params epilogue_,
      int batch_count_
    ):
      problem_size(problem_size_),
      ptr_A(ptr_A_),
      layout_A(layout_A_),
      ptr_B(ptr_B_),
      layout_B(layout_B_),
      ptr_C(ptr_C_),
      layout_C(layout_C_),
      ptr_D(ptr_D_),
      layout_D(layout_D_),
      epilogue(epilogue_),
      batch_count(batch_count_) { }
  };

private:

  UnderlyingOperator underlying_operator_;

public:

   
  GemmArray() { }

   
  static UnderlyingArguments to_underlying_arguments(Arguments const &args) {

    GemmCoord problem_size{
      args.problem_size.n(), 
      args.problem_size.m(), 
      args.problem_size.k()
    };

    return UnderlyingArguments(
      problem_size,
      args.ptr_B,
      args.layout_B.stride(),
      args.ptr_A,
      args.layout_A.stride(),
      args.ptr_C,
      args.layout_C.stride(),
      args.ptr_D,
      args.layout_D.stride(),
      args.epilogue,
      args.batch_count
    );
  }

   
  static Status can_implement(Arguments const &args) {

    return UnderlyingOperator::can_implement(to_underlying_arguments(args));
  }

   
  static size_t get_workspace_size(Arguments const &args) {
    
    return UnderlyingOperator::get_workspace_size(to_underlying_arguments(args));
  }

   
  Status initialize(Arguments const &args, void *workspace = nullptr, cudaStream_t stream = nullptr) {

    return underlying_operator_.initialize(to_underlying_arguments(args), workspace);
  }

   
  Status update(Arguments const &args, void *workspace = nullptr) {

    return underlying_operator_.update(to_underlying_arguments(args), workspace);
  }

   
  Status run(cudaStream_t stream = nullptr) {

    return underlying_operator_.run(stream);
  }

   
  Status operator()(cudaStream_t stream = nullptr) {
    return run(stream);
  }

   
  Status operator()(
    Arguments const &args, 
    void *workspace = nullptr, 
    cudaStream_t stream = nullptr) {
    
    Status status = initialize(args, workspace, stream);
    
    if (status == Status::kSuccess) {
      status = run(stream);
    }

    return status;
  }

};

 

}  
}  
}  

 
