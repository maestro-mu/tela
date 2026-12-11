#pragma once

#include "gpu/capability.h"
#include "models/h3/dit.h"
#include "models/common/graph.h"
#include "nn/f32/linear.h"
#include "kernels/norm/f32.h"

namespace tela::model::dense {

struct Shape {
  int rows = 0, hidden = model::hidden, heads = model::heads, ffn = model::ffn;
  int chunk_rows = 4096;
  std::size_t workspace_bytes = linear::compat::workspace_bytes;
  bool operator==(const Shape&) const = default;
};

struct Input {
  float* hidden = nullptr;
  const float* modulation = nullptr;
  norm::f32::Rows map;
  const __nv_bfloat16* rope = nullptr;
  std::uint64_t source = 0, version = 0, generation = 0;
};

struct Status {
  unsigned linear = 0, attention = 0, epilogue = 0, warnings = 0;
  bool ok() const noexcept { return linear == 0 && attention == 0 && epilogue == 0; }
  bool operator==(const Status&) const = default;
};

struct Trace {
  struct Output { float* data = nullptr; std::size_t bytes = 0; };
  cudaEvent_t normalized = nullptr, qkv = nullptr, attention = nullptr, out = nullptr, mlp = nullptr;
  std::array<Output, 5> values{};
  std::span<int> scales;
};

std::size_t scratch_bytes(Shape shape, kernels::numeric::Policy policy);

class Workspace {
 public:
  Workspace(Shape shape, kernels::numeric::Policy policy, int device, cudaStream_t stream,
            std::size_t budget_bytes = 0);
  ~Workspace();
  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  void reset();
  Status finish();
  std::size_t allocated_bytes() const noexcept;
  nn::Ctx context() const;
  unsigned* status() const noexcept;

 private:
  friend class Block;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class Block {
 public:
  Block(Shape shape, const model::Block& weights, gpu::BlockPolicy backend,
        kernels::numeric::Policy policy, Input input, int device, cudaStream_t stream,
        std::size_t budget_bytes = 0);
  Block(Shape shape, const model::Block& weights, gpu::BlockPolicy backend,
        kernels::numeric::Policy policy, Input input, int device, cudaStream_t stream,
        std::shared_ptr<Workspace> workspace);
  ~Block();
  Block(Block&&) noexcept;
  Block& operator=(Block&&) noexcept;
  Block(const Block&) = delete;
  Block& operator=(const Block&) = delete;

  void reset();
  GraphReplay run(std::uint64_t source, std::uint64_t version, std::uint64_t generation,
                   bool graph = false, Trace trace = {});
  Status finish();
  std::size_t allocated_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
