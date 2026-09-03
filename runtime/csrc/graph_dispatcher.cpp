#include "dyq/graph_dispatcher.h"

#include <cuda_runtime_api.h>

#include <stdexcept>
#include <utility>
#include <vector>

namespace dyq {
namespace {

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

std::size_t align_up(std::size_t value, std::size_t alignment) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
    throw std::invalid_argument("workspace alignment must be a nonzero power of two");
  }
  return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace

void RecurrentCUDAGraph::capture_begin_shared(std::uint64_t first,
                                              std::uint64_t second) {
  capture_begin({first, second}, cudaStreamCaptureModeGlobal);
}

void RecurrentCUDAGraph::replay_n(std::size_t count) {
  if (count == 0) throw std::invalid_argument("replay count must be positive");
  for (std::size_t index = 0; index < count; ++index) replay();
}

StaticWorkspace::StaticWorkspace(std::size_t capacity_bytes)
    : capacity_bytes_(capacity_bytes) {
  if (capacity_bytes_ == 0) {
    throw std::invalid_argument("workspace capacity must be positive");
  }
  check_cuda(cudaMalloc(&base_, capacity_bytes_), "cudaMalloc static workspace");
}

StaticWorkspace::~StaticWorkspace() {
  if (base_ != nullptr) cudaFree(base_);
}

void* StaticWorkspace::reserve(const std::string& name, std::size_t bytes,
                               std::size_t alignment) {
  if (sealed_) throw std::logic_error("workspace is sealed");
  if (name.empty()) throw std::invalid_argument("workspace slice name is empty");
  if (bytes == 0) throw std::invalid_argument("workspace slice must be nonempty");
  if (slices_.count(name)) throw std::invalid_argument("duplicate workspace slice: " + name);
  const std::size_t offset = align_up(used_bytes_, alignment);
  if (offset > capacity_bytes_ || bytes > capacity_bytes_ - offset) {
    throw std::bad_alloc();
  }
  void* address = static_cast<void*>(static_cast<std::byte*>(base_) + offset);
  slices_.emplace(name, address);
  used_bytes_ = offset + bytes;
  return address;
}

void StaticWorkspace::seal() { sealed_ = true; }

GraphDispatcher::~GraphDispatcher() {
  for (auto& stage : slots_) {
    for (auto& slot : stage) {
      if (slot.executable != nullptr) cudaGraphExecDestroy(slot.executable);
      if (slot.graph != nullptr) cudaGraphDestroy(slot.graph);
    }
  }
}

std::size_t GraphDispatcher::stage_index(Stage stage) {
  switch (stage) {
    case Stage::Prefix: return 0;
    case Stage::Flow: return 1;
  }
  throw std::invalid_argument("unknown graph stage");
}

std::size_t GraphDispatcher::bit_index(ActBits bits) {
  switch (bits) {
    case ActBits::A2: return 0;
    case ActBits::A4: return 1;
    case ActBits::A8: return 2;
    case ActBits::A16: return 3;
  }
  throw std::invalid_argument("activation bits must be A2, A4, A8, or A16");
}

void GraphDispatcher::install(Stage stage, ActBits bits, cudaGraph_t graph) {
  if (sealed_) throw std::logic_error("graph dispatcher is sealed");
  if (graph == nullptr) throw std::invalid_argument("cannot install a null graph");
  Slot& slot = slots_[stage_index(stage)][bit_index(bits)];
  if (slot.graph != nullptr || slot.executable != nullptr) {
    throw std::logic_error("graph slot is immutable and already installed");
  }
  check_cuda(cudaGraphClone(&slot.graph, graph), "cudaGraphClone");
  const cudaError_t status = cudaGraphInstantiate(&slot.executable, slot.graph, 0);
  if (status != cudaSuccess) {
    cudaGraphDestroy(slot.graph);
    slot.graph = nullptr;
    check_cuda(status, "cudaGraphInstantiate");
  }
}

void GraphDispatcher::seal() {
  if (sealed_) return;
  for (const auto& stage : slots_) {
    for (const auto& slot : stage) {
      if (slot.graph == nullptr || slot.executable == nullptr) {
        throw std::logic_error("all three prefix and flow graph slots are required");
      }
    }
  }
  sealed_ = true;
}

void GraphDispatcher::launch(const PrecisionPlan& plan, cudaStream_t stream) const {
  if (!sealed_) throw std::logic_error("graph dispatcher is not sealed");
  const Slot& prefix = slots_[stage_index(Stage::Prefix)][bit_index(plan.prefix_bits)];
  const Slot& flow = slots_[stage_index(Stage::Flow)][bit_index(plan.flow_bits)];
  check_cuda(cudaGraphLaunch(prefix.executable, stream), "cudaGraphLaunch prefix");
  check_cuda(cudaGraphLaunch(flow.executable, stream), "cudaGraphLaunch flow");
}

}  // namespace dyq

namespace dyq {

std::vector<int> graph_dispatcher_self_test_cuda(int prefix_bits, int flow_bits) {
  auto parse_bits = [](int bits) {
    switch (bits) {
      case 2: return dyq::ActBits::A2;
      case 4: return dyq::ActBits::A4;
      case 8: return dyq::ActBits::A8;
      case 16: return dyq::ActBits::A16;
      default: throw std::invalid_argument("activation bits must be 2, 4, 8, or 16");
    }
  };
  std::uint8_t* prefix_output = nullptr;
  std::uint8_t* flow_output = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&prefix_output), 1),
             "cudaMalloc prefix self-test output");
  try {
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&flow_output), 1),
               "cudaMalloc flow self-test output");
  } catch (...) {
    cudaFree(prefix_output);
    throw;
  }
  try {
    GraphDispatcher dispatcher;
    for (Stage stage : {Stage::Prefix, Stage::Flow}) {
      for (ActBits bits : {ActBits::A2, ActBits::A4, ActBits::A8, ActBits::A16}) {
        cudaGraph_t graph = nullptr;
        check_cuda(cudaGraphCreate(&graph, 0), "cudaGraphCreate self-test");
        cudaMemsetParams params{};
        params.dst = stage == Stage::Prefix ? prefix_output : flow_output;
        params.value = static_cast<unsigned int>(bits);
        params.pitch = 0;
        params.elementSize = 1;
        params.width = 1;
        params.height = 1;
        cudaGraphNode_t node = nullptr;
        const cudaError_t node_status = cudaGraphAddMemsetNode(&node, graph, nullptr, 0, &params);
        if (node_status != cudaSuccess) {
          cudaGraphDestroy(graph);
          check_cuda(node_status, "cudaGraphAddMemsetNode self-test");
        }
        dispatcher.install(stage, bits, graph);
        check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy source self-test graph");
      }
    }
    dispatcher.seal();
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate self-test");
    dispatcher.launch({parse_bits(prefix_bits), parse_bits(flow_bits)}, stream);
    std::uint8_t host_prefix = 0;
    std::uint8_t host_flow = 0;
    check_cuda(cudaMemcpyAsync(&host_prefix, prefix_output, 1, cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync prefix self-test");
    check_cuda(cudaMemcpyAsync(&host_flow, flow_output, 1, cudaMemcpyDeviceToHost, stream),
               "cudaMemcpyAsync flow self-test");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize self-test");
    check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy self-test");
    cudaFree(prefix_output);
    cudaFree(flow_output);
    return {static_cast<int>(host_prefix), static_cast<int>(host_flow)};
  } catch (...) {
    cudaFree(prefix_output);
    cudaFree(flow_output);
    throw;
  }
}

std::vector<int> graph_dispatcher_sequence_test_cuda(
    const std::vector<int>& prefix_bits, const std::vector<int>& flow_bits) {
  if (prefix_bits.empty() || prefix_bits.size() != flow_bits.size()) {
    throw std::invalid_argument("prefix/flow precision sequences must have equal nonzero length");
  }
  auto parse_bits = [](int bits) {
    switch (bits) {
      case 2: return dyq::ActBits::A2;
      case 4: return dyq::ActBits::A4;
      case 8: return dyq::ActBits::A8;
      case 16: return dyq::ActBits::A16;
      default: throw std::invalid_argument("activation bits must be 2, 4, 8, or 16");
    }
  };
  std::uint8_t* prefix_output = nullptr;
  std::uint8_t* flow_output = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&prefix_output), 1),
             "cudaMalloc prefix sequence output");
  try {
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&flow_output), 1),
               "cudaMalloc flow sequence output");
  } catch (...) {
    cudaFree(prefix_output);
    throw;
  }
  cudaStream_t stream = nullptr;
  try {
    GraphDispatcher dispatcher;
    for (Stage stage : {Stage::Prefix, Stage::Flow}) {
      for (ActBits bits : {ActBits::A2, ActBits::A4, ActBits::A8, ActBits::A16}) {
        cudaGraph_t graph = nullptr;
        check_cuda(cudaGraphCreate(&graph, 0), "cudaGraphCreate sequence test");
        cudaMemsetParams params{};
        params.dst = stage == Stage::Prefix ? prefix_output : flow_output;
        params.value = static_cast<unsigned int>(bits);
        params.elementSize = 1;
        params.width = 1;
        params.height = 1;
        cudaGraphNode_t node = nullptr;
        const cudaError_t node_status = cudaGraphAddMemsetNode(
            &node, graph, nullptr, 0, &params);
        if (node_status != cudaSuccess) {
          cudaGraphDestroy(graph);
          check_cuda(node_status, "cudaGraphAddMemsetNode sequence test");
        }
        dispatcher.install(stage, bits, graph);
        check_cuda(cudaGraphDestroy(graph), "cudaGraphDestroy sequence source");
      }
    }
    dispatcher.seal();
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
               "cudaStreamCreate sequence test");
    std::vector<std::uint8_t> host_prefix(prefix_bits.size());
    std::vector<std::uint8_t> host_flow(flow_bits.size());
    for (std::size_t index = 0; index < prefix_bits.size(); ++index) {
      dispatcher.launch(
          {parse_bits(prefix_bits[index]), parse_bits(flow_bits[index])}, stream);
      // Copies are ordered after both graph launches and before the next pair,
      // preserving every selection rather than observing only the last one.
      check_cuda(cudaMemcpyAsync(&host_prefix[index], prefix_output, 1,
                                 cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync prefix sequence");
      check_cuda(cudaMemcpyAsync(&host_flow[index], flow_output, 1,
                                 cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync flow sequence");
    }
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize sequence test");
    check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy sequence test");
    stream = nullptr;
    std::vector<int> result;
    result.reserve(prefix_bits.size() * 2);
    for (std::size_t index = 0; index < prefix_bits.size(); ++index) {
      result.push_back(static_cast<int>(host_prefix[index]));
      result.push_back(static_cast<int>(host_flow[index]));
    }
    cudaFree(prefix_output);
    cudaFree(flow_output);
    return result;
  } catch (...) {
    if (stream != nullptr) cudaStreamDestroy(stream);
    cudaFree(prefix_output);
    cudaFree(flow_output);
    throw;
  }
}

}  // namespace dyq
