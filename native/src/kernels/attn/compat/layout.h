#pragma once

#include "core/bump.h"
#include "kernels/attn/compat.h"

#include <limits>

namespace h3::attn::compat {

inline void validate(Shape s) {
  if (s.kv_heads != s.heads || s.dim != 128 || s.value_dim != 128)
    throw std::runtime_error("Dense full D128: unsupported GQA or dimensions");
  if (s.queries <= 0 || s.keys <= 0 || s.heads <= 0 || s.batches <= 0 ||
      std::int64_t(s.heads) * s.batches > 65535)
    throw std::runtime_error("Dense full D128: invalid shape");
  const auto limit = std::numeric_limits<std::int32_t>::max();
  if (s.heads > limit / 128 || s.queries > limit / 128 || s.keys > limit / 128)
    throw std::runtime_error("Dense full D128: kernel index overflow");
}

struct Scratch {
  __half* q;
  __half* k;
  __half* v;
  float* out;
};

inline Scratch carve(Bump& bump, Shape s, bool inputs = true, bool output = true) {
  validate(s);
  const auto query = std::size_t(s.batches) * s.queries * s.heads * 128;
  const auto key = std::size_t(s.batches) * s.keys * s.heads * 128;
  return {inputs ? bump.alloc<__half>(query) : nullptr, inputs ? bump.alloc<__half>(key) : nullptr,
          inputs ? bump.alloc<__half>(key) : nullptr, output ? bump.alloc<float>(query) : nullptr};
}

template<class T>
std::size_t span(View<T> view, int rows, Shape s) {
  if (rows == 0) return 0;
  if (!view.data || std::uintptr_t(view.data) % alignof(T))
    throw std::runtime_error("Dense full D128: null or misaligned view");
  const auto limit = std::numeric_limits<std::int64_t>::max() / std::int64_t(sizeof(T));
  const auto extent = [limit](std::int64_t stride, int count) {
    if (stride <= 0 || stride > limit / count)
      throw std::runtime_error("Dense full D128: stride overflow");
    return stride * (count - 1);
  };
  const auto row = extent(view.row_stride, rows), head = extent(view.head_stride, s.heads);
  const auto batch = extent(view.batch_stride, s.batches);
  if (row > limit - head - s.dim || batch > limit - row - head - s.dim)
    throw std::runtime_error("Dense full D128: span overflow");
  const bool by_row = view.head_stride >= s.dim && view.row_stride >= head + s.dim;
  const bool by_head = view.row_stride >= s.dim && view.head_stride >= row + s.dim;
  if ((!by_row && !by_head) || view.batch_stride < row + head + s.dim)
    throw std::runtime_error("Dense full D128: overlapping or unsupported strides");
  const auto bytes = std::size_t(batch + row + head + s.dim) * sizeof(T);
  if (std::uintptr_t(view.data) > std::numeric_limits<std::uintptr_t>::max() - bytes)
    throw std::runtime_error("Dense full D128: pointer span overflow");
  return bytes;
}

template<class T>
bool contiguous(View<T> view, int rows, Shape s) {
  return std::uintptr_t(view.data) % 16 == 0 && view.head_stride == 128 && view.row_stride == std::int64_t(s.heads) * 128 &&
         view.batch_stride == std::int64_t(rows) * s.heads * 128;
}

}
