 
 

#pragma once

#include "cute/layout.hpp"
#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"


 

namespace cutlass::distributed::schedules {

 
template <
  class TP_,                       
  class ProcessorTiler_,           
  class IterationTiler_,           
  class PeerDeviceMapping_,        
  class IterationMappingM_,        
  class IterationMappingN_,        
  class IterationMappingK_,        
  class IterationMappingL_,        
  class ProcessorOffset_,          
  bool MemcpyA_,                   
  bool MemcpyB_,                   
  bool KernelWritesArrivalFlag_,   
  int NumBuffersA_,                
  int NumBuffersB_,                
  int NumBuffersC_,                
  int NumBuffersD_>                
struct BaseSchedule {

  using TP = TP_;

  static_assert(
      cute::is_static<TP>::value && cute::is_integral<TP>::value && cute::rank(TP{}) == 1 && cute::depth(TP{}) == 0,
      "Only integers allowed for TP at this time.");

  static_assert(cute::rank(ProcessorTiler_{}) == 4, "Expected rank-4 processor tiler.");
  static_assert(cute::rank(IterationTiler_{}) == 4, "Expected rank-4 iteration tiler.");

  static_assert(cute::rank(PeerDeviceMapping_{}) == 2, 
      "PeerDeviceMapping must be rank-2 (device_idx, iter)");

  static_assert(cute::rank(IterationMappingM_{}) == 2, 
      "IterationMappingM must be rank-2 (device_idx, iter).");
  static_assert(cute::rank(IterationMappingN_{}) == 2, 
      "IterationMappingN must be rank-2 (device_idx, iter).");
  static_assert(cute::rank(IterationMappingK_{}) == 2, 
      "IterationMappingK must be rank-2 (device_idx, iter).");
  static_assert(cute::rank(IterationMappingL_{}) == 2, 
      "IterationMappingL must be rank-2 (device_idx, iter).");

  using ProcessorTiler = ProcessorTiler_;
  using IterationTiler = IterationTiler_;

  using PeerDeviceMapping = PeerDeviceMapping_;
  using IterationMappingM = IterationMappingM_;
  using IterationMappingN = IterationMappingN_;
  using IterationMappingK = IterationMappingK_;
  using IterationMappingL = IterationMappingL_;

  using ProcessorOffset = ProcessorOffset_;

  static constexpr bool KernelWritesArrivalFlag = KernelWritesArrivalFlag_;
  static constexpr bool MemcpyA = MemcpyA_;
  static constexpr bool MemcpyB = MemcpyB_;
  static constexpr bool HasMemcpy = MemcpyA || MemcpyB;

  static constexpr int NumBuffersA = NumBuffersA_;
  static constexpr int NumBuffersB = NumBuffersB_;
  static constexpr int NumBuffersC = NumBuffersC_;
  static constexpr int NumBuffersD = NumBuffersD_;

  static_assert(
      NumBuffersA > 0 ^ 
      NumBuffersB > 0 ^ 
      NumBuffersC > 0 ^ 
      NumBuffersD > 0,
      "Only one of the ABCD tensors can be buffered!");

  static constexpr bool BufferedOutput = NumBuffersC > 0 || NumBuffersD > 0;
  static constexpr bool RemoteC = NumBuffersC == 0 && NumBuffersD > 0;
  static constexpr bool RemoteD = NumBuffersD == 0 && NumBuffersC > 0;

  static_assert(not RemoteD, "Remote D is not supported yet.");

   
  template <typename ProblemShape>
  static bool
  can_implement_global(ProblemShape const& global_problem_shape) {
    auto [M, N, K, L] = append<4>(global_problem_shape, 1);

    auto [ptileM, ptileN, ptileK, ptileL] = ProcessorTiler{};
    auto [itileM, itileN, itileK, itileL] = IterationTiler{};

    auto tileM = ptileM * itileM;
    auto tileN = ptileN * itileN;
    auto tileK = ptileK * itileK;
    auto tileL = ptileL * itileL;

    return M % tileM == 0 && N % tileN == 0 && K % tileK == 0 && L % tileL == 0;
  }

  template <typename ProblemShape>
  CUTLASS_HOST_DEVICE
  static auto
  get_local_gemm_shape(ProblemShape const& global_problem_shape) {
    auto problem_shape_MNKL = append<4>(global_problem_shape, 1);

    return shape_div(
        shape_div(
          problem_shape_MNKL,
          ProcessorTiler{}),
        IterationTiler{});
  }

   
  static auto
  get_peers_for_device(int device_idx) {
    auto left_peer_id = device_idx > 0 ? device_idx - 1 : TP{} - 1;
    auto right_peer_id = device_idx < TP{} - 1 ? device_idx + 1 : 0;

    return cute::make_tuple(left_peer_id, right_peer_id);
  }

   
  static int
  get_remote_peer_id(int device_idx, int iteration) {
    auto device_iter_to_peer_idx = PeerDeviceMapping{};
    auto peer_idx = (
      device_iter_to_peer_idx(device_idx + ProcessorOffset{}, iteration) + TP{}
    ) % TP{};
    return peer_idx;
  }

   
  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_processor_tiler_a(Tensor tensor) {
    if constexpr (NumBuffersA > 0) {
      return shape_div(tensor.shape(), select<0,2,3>(IterationTiler{}));
    } else {
      return shape_div(tensor.shape(), select<0,2,3>(ProcessorTiler{}));
    }
  }

  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_processor_tiler_b(Tensor tensor) {
    if constexpr (NumBuffersB > 0) {
      return shape_div(tensor.shape(), select<1,2,3>(IterationTiler{}));
    } else {
      return shape_div(tensor.shape(), select<1,2,3>(ProcessorTiler{}));
    }
  }

  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_processor_tiler_c(Tensor tensor) {
    if constexpr (BufferedOutput) {
      return shape_div(tensor.shape(), select<0,1,3>(IterationTiler{}));
    } else {
      return shape_div(tensor.shape(), select<0,1,3>(ProcessorTiler{}));
    }
  }

  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_processor_tiler_d(Tensor tensor) {
    return get_processor_tiler_c(tensor);
  }

   
  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_device_tiler_a(Tensor tensor) {
    static_assert(NumBuffersA == 0, "Buffered tensors don't have device tilers!");
    return shape_div(tensor.shape(), select<0,2,3>(IterationTiler{}));
  }

  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_device_tiler_b(Tensor tensor) {
    static_assert(NumBuffersB == 0, "Buffered tensors don't have device tilers!");
    return shape_div(tensor.shape(), select<1,2,3>(IterationTiler{}));
  }

  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_device_tiler_c(Tensor tensor) {
    static_assert(NumBuffersC == 0 && NumBuffersD == 0, "Buffered tensors don't have device tilers!");
    return shape_div(tensor.shape(), select<0,1,3>(IterationTiler{}));
  }

  template <typename Tensor>
  CUTLASS_HOST_DEVICE
  static auto
  get_device_tiler_d(Tensor tensor) {
    static_assert(NumBuffersC == 0 && NumBuffersD == 0, "Buffered tensors don't have device tilers!");
    return shape_div(tensor.shape(), select<0,1,3>(IterationTiler{}));
  }

   
   
  CUTLASS_HOST_DEVICE
  static auto
  get_device_tile_idx_a(int device_idx, int iteration) {
    auto mapping_m = IterationMappingM{};
    auto mapping_k = IterationMappingK{};
    auto mapping_l = IterationMappingL{};
    auto crd_m = (mapping_m(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_k = (mapping_k(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_l = (mapping_l(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    return make_coord(crd_m, crd_k, crd_l);
  }

  CUTLASS_HOST_DEVICE
  static auto
  get_device_tile_idx_b(int device_idx, int iteration) {
    auto mapping_n = IterationMappingN{};
    auto mapping_k = IterationMappingK{};
    auto mapping_l = IterationMappingL{};
    auto crd_n = (mapping_n(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_k = (mapping_k(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_l = (mapping_l(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    return make_coord(crd_n, crd_k, crd_l);
  }

  CUTLASS_HOST_DEVICE
  static auto
  get_device_tile_idx_c(int device_idx, int iteration) {
    auto mapping_m = IterationMappingM{};
    auto mapping_n = IterationMappingN{};
    auto mapping_l = IterationMappingL{};
    auto crd_m = (mapping_m(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_n = (mapping_n(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_l = (mapping_l(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    return make_coord(crd_m, crd_n, crd_l);
  }

  CUTLASS_HOST_DEVICE
  static auto
  get_device_tile_idx_d(int device_idx, int iteration) {
    auto mapping_m = IterationMappingM{};
    auto mapping_n = IterationMappingN{};
    auto mapping_l = IterationMappingL{};
    auto crd_m = (mapping_m(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_n = (mapping_n(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    auto crd_l = (mapping_l(device_idx + ProcessorOffset{}, iteration) + TP{}) % TP{};
    return make_coord(crd_m, crd_n, crd_l);
  }

   
   
   
  template <typename Tensor>
  static auto
  get_tensor_A(Tensor original_tensor, void * tensor_buffer_ptr, int device_idx, int iteration) {
    static_assert(rank(original_tensor) == 3);

    using Element = typename Tensor::value_type;
     
    Element* ptr = const_cast<Element*>(original_tensor.data());
    auto shape = original_tensor.shape();
    auto layout = original_tensor.layout();
    auto tensor = make_tensor(ptr, layout);

    if constexpr (NumBuffersA  == 0) {
      auto tiler = get_device_tiler_a(tensor);
      auto idx = get_device_tile_idx_a(device_idx, iteration);
      return inner_partition(tensor, tiler, idx);
    } else {
      Element* ptr_buffer = reinterpret_cast<Element*>(tensor_buffer_ptr);
      if (iteration == 0) {
        return tensor;
      }
      ptr_buffer += size(shape) * (iteration - 1);

      return make_tensor(ptr_buffer, layout);
    }
  }

  template <typename Tensor>
  static auto
  get_tensor_B(Tensor original_tensor, void * tensor_buffer_ptr, int device_idx, int iteration) {
    static_assert(rank(original_tensor) == 3);

    using Element = typename Tensor::value_type;
     
    Element * ptr = const_cast<Element *>(original_tensor.data());
    auto shape = original_tensor.shape();
    auto layout = original_tensor.layout();
    auto tensor = make_tensor(ptr, layout);

    if constexpr (NumBuffersB  == 0) {
      auto tiler = get_device_tiler_b(tensor);
      auto idx = get_device_tile_idx_b(device_idx, iteration);
      return inner_partition(tensor, tiler, idx);
    } else {
      Element * ptr_buffer = reinterpret_cast<Element *>(tensor_buffer_ptr);
      if (iteration == 0) {
        return tensor;
      }
      ptr_buffer += size(shape) * (iteration - 1);

      return make_tensor(ptr_buffer, layout);
    }
  }

  template <typename Tensor>
  static auto
  get_tensor_C(Tensor original_tensor, void * tensor_buffer_ptr, int device_idx, int iteration) {
    static_assert(rank(original_tensor) == 3);

    using Element = typename Tensor::value_type;
     
    Element * ptr = const_cast<Element *>(original_tensor.data());
    auto shape = original_tensor.shape();
    auto layout = original_tensor.layout();
    auto tensor = make_tensor(ptr, layout);

    if constexpr (not BufferedOutput) {
      auto tiler = get_device_tiler_c(tensor);
      auto idx = get_device_tile_idx_c(device_idx, iteration);
      return inner_partition(tensor, tiler, idx);
    } else {
       
      static_assert(RemoteC, "");

      Element * ptr_buffer = reinterpret_cast<Element *>(tensor_buffer_ptr);
      if (iteration == 0) {
        return tensor;
      }
      ptr_buffer += size(shape) * (iteration - 1);

      return make_tensor(ptr_buffer, layout);
    }
  }

  template <typename Tensor>
  static auto
  get_tensor_D(Tensor original_tensor, void * tensor_buffer_ptr, int device_idx, int iteration) {
    static_assert(rank(original_tensor) == 3);

    using Element = typename Tensor::value_type;
     
    Element * ptr = const_cast<Element *>(original_tensor.data());
    auto shape = original_tensor.shape();
    auto layout = original_tensor.layout();
    auto tensor = make_tensor(ptr, layout);

    if constexpr (not BufferedOutput) {
      auto tiler = get_device_tiler_d(tensor);
      auto idx = get_device_tile_idx_d(device_idx, iteration);
      return inner_partition(tensor, tiler, idx);
    } else {
       
      static_assert(RemoteC, "");

      Element * ptr_buffer = reinterpret_cast<Element *>(tensor_buffer_ptr);
       
      if (iteration == TP{} - 1) {
        return tensor;
      }
      ptr_buffer += size(shape) * iteration;  

      return make_tensor(ptr_buffer, layout);
    }
  }

  template <typename ProblemShape>
  CUTLASS_HOST_DEVICE
  static auto
  get_local_a_shape(ProblemShape problem_shape) {
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    if constexpr (NumBuffersA == 0) {
      return shape_div(
            select<0,2,3>(problem_shape_MNKL),
            select<0,2,3>(ProcessorTiler{}));
    } else {
      return shape_div(
          shape_div(
            select<0,2,3>(problem_shape_MNKL),
            select<0,2,3>(ProcessorTiler{})),
          select<0,2,3>(IterationTiler{}));
    }
  }

  template <typename ProblemShape>
  CUTLASS_HOST_DEVICE
  static auto
  get_local_b_shape(ProblemShape problem_shape) {
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    if constexpr (NumBuffersB == 0) {
      return shape_div(
            select<1,2,3>(problem_shape_MNKL),
            select<1,2,3>(ProcessorTiler{}));
    } else {
      return shape_div(
          shape_div(
            select<1,2,3>(problem_shape_MNKL),
            select<1,2,3>(ProcessorTiler{})),
          select<1,2,3>(IterationTiler{}));
    }
  }

  template <typename ProblemShape>
  CUTLASS_HOST_DEVICE
  static auto
  get_local_c_shape(ProblemShape problem_shape) {
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    if constexpr (not BufferedOutput) {
      return shape_div(
            select<0,1,3>(problem_shape_MNKL),
            select<0,1,3>(ProcessorTiler{}));
    } else {
      return shape_div(
          shape_div(
            select<0,1,3>(problem_shape_MNKL),
            select<0,1,3>(ProcessorTiler{})),
          select<0,1,3>(IterationTiler{}));
    }
  }

  template <typename ProblemShape>
  CUTLASS_HOST_DEVICE
  static auto
  get_local_d_shape(ProblemShape problem_shape) {
    auto problem_shape_MNKL = append<4>(problem_shape, 1);
    if constexpr (not BufferedOutput) {
      return shape_div(
            select<0,1,3>(problem_shape_MNKL),
            select<0,1,3>(ProcessorTiler{}));
    } else {
      return shape_div(
          shape_div(
            select<0,1,3>(problem_shape_MNKL),
            select<0,1,3>(ProcessorTiler{})),
          select<0,1,3>(IterationTiler{}));
    }
  }

   
   
   
   
  template <typename Tensor>
  static auto
  get_device_slice_A(Tensor tensor, int device_idx) {
    auto tiler = get_processor_tiler_a(tensor);
    return inner_partition(tensor, tiler, device_idx);
  }

  template <typename Tensor>
  static auto
  get_device_slice_B(Tensor tensor, int device_idx) {
    auto tiler = get_processor_tiler_b(tensor);
    return inner_partition(tensor, tiler, device_idx);
  }

  template <typename Tensor>
  static auto
  get_device_slice_C(Tensor tensor, int device_idx) {
    auto tiler = get_processor_tiler_c(tensor);
    return inner_partition(tensor, tiler, device_idx);
  }

  template <typename Tensor>
  static auto
  get_device_slice_D(Tensor tensor, int device_idx) {
    auto tiler = get_processor_tiler_d(tensor);
    return inner_partition(tensor, tiler, device_idx);
  }
};



}  

 

