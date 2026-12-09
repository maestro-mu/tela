#pragma once

#include "core/bump.h"
#include "kernels/linear/compat.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace h3::linear::compat {

inline constexpr std::size_t workspace_bytes = 32 * 1024 * 1024;
inline constexpr int k_chunk = 1024;

inline void validate(Shape s) {
  if (s.m <= 0 || s.n <= 0 || s.k <= 0 || s.chunk_rows <= 0)
    throw std::runtime_error("compat GEMM: dimensions and chunk_rows must be positive");
  for (const auto count : {std::size_t(s.m) * s.k, std::size_t(s.n) * s.k, std::size_t(s.m) * s.n})
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t))
      throw std::runtime_error("compat GEMM: size overflow");
}

template <class T>
struct Scratch {
  T* w;
  T* x;
  float* product;
  std::int64_t* sum;
  void* workspace;
};

template <class T>
Scratch<T> carve(Bump& bump, Shape s) {
  validate(s);
  const int rows = std::min(s.m, s.chunk_rows);
  T* w = bump.alloc<T>(std::size_t(s.n) * s.k);
  T* x = bump.alloc<T>(std::size_t(rows) * s.k);
  float* product = bump.alloc<float>(std::size_t(rows) * s.n);
  std::int64_t* sum = nullptr;
  if constexpr (std::is_same_v<T, __half>) sum = bump.alloc<std::int64_t>(std::size_t(rows) * s.n);
  void* workspace = bump.alloc(workspace_bytes);
  return {w, x, product, sum, workspace};
}

}
