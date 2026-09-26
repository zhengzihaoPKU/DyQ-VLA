 
 

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/arch/grid_dependency_control.h"
#include "cutlass/gemm/gemm.h"

#include "cutlass/experimental/distributed/kernel/detail.hpp"

 

namespace cutlass::distributed::kernel {

namespace detail {

 
template <typename GemmKernel_>
struct SupportsDistributedGemm: cutlass::gemm::detail::IsCutlass3GemmKernel<GemmKernel_> {};

}  

 

template <class GemmKernel_, class DistSchedule_, class Enable = void>
struct DistributedGemmKernelWrapper;

template <class GemmKernel_, class DistSchedule_>
struct DistributedGemmKernelWrapper<
  GemmKernel_,
  DistSchedule_,
  cute::enable_if_t<detail::SupportsDistributedGemm<GemmKernel_>::value>
  >: GemmKernel_
{
  using DistSchedule = DistSchedule_;
  using TP = typename DistSchedule::TP;

  static constexpr bool KernelWritesArrivalFlag = DistSchedule::KernelWritesArrivalFlag;

  using BaseKernel = GemmKernel_;
  using BaseArguments = typename BaseKernel::Arguments;
  using BaseParams = typename BaseKernel::Params;

   
  static_assert(not cute::is_same_v<typename BaseKernel::ElementC, void>, "DistributedGEMM epilogues must have a source.");

  using ElementFlag = uint32_t;

   
  struct DistributedArguments {
    int device_idx = 0;
    int iteration = 0;

    void* self_flag_ptr{nullptr};
    void* peer_flag_ptr{nullptr};
  };

  struct PackedArguments {
    BaseArguments base{};
    DistributedArguments distributed{};
  };

  struct DistributedParams {
    int device_idx = 0;
    int iteration = 0;

    ElementFlag* self_flag_ptr_{nullptr};
    ElementFlag* peer_flag_ptr_{nullptr};
  };

   
  struct PackedParams {
    BaseParams base{};
    DistributedParams distributed{};
  };

  using Params = PackedParams;

   
  static
  PackedParams
  to_underlying_arguments(PackedArguments const& args, void* workspace) {
    CUTLASS_TRACE_HOST("distributed::to_underlying_arguments():");

    auto kernel_params = BaseKernel::to_underlying_arguments(args.base, workspace);

    DistributedParams dist_params = {
        args.distributed.device_idx,
        args.distributed.iteration,
        reinterpret_cast<ElementFlag*>(args.distributed.self_flag_ptr),
        reinterpret_cast<ElementFlag*>(args.distributed.peer_flag_ptr)
    };

    return {kernel_params, dist_params};
  }

  static bool
  can_implement(BaseArguments const& args) {
    return BaseKernel::can_implement(args);
  }

  static bool
  can_implement(PackedArguments const& args) {
    return BaseKernel::can_implement(args.base);
  }

  static size_t
  get_workspace_size(BaseArguments const& args) {
    return BaseKernel::get_workspace_size(args);
  }

  static size_t
  get_workspace_size(PackedArguments const& args) {
    return BaseKernel::get_workspace_size(args.base);
  }

  static cutlass::Status
  initialize_workspace(BaseArguments const& args, void* workspace = nullptr, cudaStream_t stream = nullptr,
    CudaHostAdapter* cuda_adapter = nullptr) {
    return BaseKernel::initialize_workspace(args, workspace, stream, cuda_adapter);
  }

  static cutlass::Status
  initialize_workspace(PackedArguments const& args, void* workspace = nullptr, cudaStream_t stream = nullptr,
    CudaHostAdapter* cuda_adapter = nullptr) {
    return BaseKernel::initialize_workspace(args.base, workspace, stream, cuda_adapter);
  }

   
  static dim3
  get_grid_shape(PackedParams const& params) {
    return BaseKernel::get_grid_shape(params.base);
  }
  
  static dim3
  get_grid_shape(BaseParams const& params) {
    return BaseKernel::get_grid_shape(params);
  }

  CUTLASS_DEVICE
  void
  barrier_buffer(PackedParams const& params) {
    if (params.distributed.iteration > 0) {

      ElementFlag comm_iter = 0;
      detail::ld_without_cache(comm_iter, params.distributed.self_flag_ptr_);
      while (comm_iter == 0) {
        detail::ld_without_cache(comm_iter, params.distributed.self_flag_ptr_);
        __nanosleep(40);
      }

    }
  }

  CUTLASS_DEVICE
  void
  maybe_signal_arrival(PackedParams const& params) {
    if constexpr (KernelWritesArrivalFlag) {
      if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 &&
          threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0 &&
          params.distributed.iteration > 0) {
        *reinterpret_cast<ElementFlag*>(params.distributed.peer_flag_ptr_) = 1;
      }
    }
  }

  CUTLASS_DEVICE
  void
  operator()(PackedParams const& params, char* smem_buf) {
     
    arch::launch_dependent_grids();

     
    arch::wait_on_dependent_grids();

     
    maybe_signal_arrival(params);

     
     
     
    barrier_buffer(params);

     
    BaseKernel gemm;
    gemm(params.base, smem_buf);
  }

};

}  

 

