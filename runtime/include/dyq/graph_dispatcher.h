#pragma once

#include "dyq/runtime.h"

#include <ATen/cuda/CUDAGraph.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

namespace dyq {

enum class Stage : std::uint8_t { Prefix = 0, Flow = 1 };

class RecurrentCUDAGraph final : public at::cuda::CUDAGraph {
 public:
  RecurrentCUDAGraph() = default;

  void capture_begin_shared(std::uint64_t first, std::uint64_t second);
  void replay_n(std::size_t count);
};

class StaticWorkspace {
 public:
  explicit StaticWorkspace(std::size_t capacity_bytes);
  ~StaticWorkspace();
  StaticWorkspace(const StaticWorkspace&) = delete;
  StaticWorkspace& operator=(const StaticWorkspace&) = delete;
  StaticWorkspace(StaticWorkspace&&) = delete;
  StaticWorkspace& operator=(StaticWorkspace&&) = delete;

  void* reserve(const std::string& name, std::size_t bytes,
                std::size_t alignment = 256);
  void seal();
  void* base() const noexcept { return base_; }
  std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
  std::size_t used_bytes() const noexcept { return used_bytes_; }
  bool sealed() const noexcept { return sealed_; }

 private:
  void* base_{nullptr};
  std::size_t capacity_bytes_{0};
  std::size_t used_bytes_{0};
  bool sealed_{false};
  std::unordered_map<std::string, void*> slices_;
};

class GraphDispatcher {
 public:
  GraphDispatcher() = default;
  ~GraphDispatcher();
  GraphDispatcher(const GraphDispatcher&) = delete;
  GraphDispatcher& operator=(const GraphDispatcher&) = delete;
  GraphDispatcher(GraphDispatcher&&) = delete;
  GraphDispatcher& operator=(GraphDispatcher&&) = delete;

  // Clones and instantiates a graph during initialization.  A slot is immutable
  // after installation and all eight slots must exist before seal().
  void install(Stage stage, ActBits bits, cudaGraph_t graph);
  void seal();
  void launch(const PrecisionPlan& plan, cudaStream_t stream) const;
  bool sealed() const noexcept { return sealed_; }

 private:
  struct Slot {
    cudaGraph_t graph{nullptr};
    cudaGraphExec_t executable{nullptr};
  };

  static std::size_t stage_index(Stage stage);
  static std::size_t bit_index(ActBits bits);
  std::array<std::array<Slot, 4>, 2> slots_{};
  bool sealed_{false};
};

}  // namespace dyq
