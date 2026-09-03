#pragma once

#include <cstdint>
#include <memory>

#include <cuda_runtime_api.h>

namespace dyq {

enum class ActBits : std::uint8_t { A2 = 2, A4 = 4, A8 = 8, A16 = 16 };

struct PrecisionPlan {
  ActBits prefix_bits{ActBits::A16};
  ActBits flow_bits{ActBits::A16};
};

struct InputView {
  const void* images{nullptr};
  const void* state{nullptr};
  const void* prompt_tokens{nullptr};
};

struct OutputView {
  void* actions{nullptr};
};

// The implementation owns one packed W4 allocation and all static workspaces.
// infer() performs no allocation, repacking, or JIT compilation.
class Runtime {
 public:
  virtual ~Runtime() = default;
  virtual void infer(const InputView& input, const PrecisionPlan& plan,
                     OutputView output, cudaStream_t stream) = 0;
};

}  // namespace dyq
