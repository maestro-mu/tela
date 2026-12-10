#pragma once

#include "core/math.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace h3::linear::compat {

struct Region {
  const void* pointer;
  std::size_t bytes;
};

inline std::uintptr_t end(Region r) {
  const auto begin = reinterpret_cast<std::uintptr_t>(r.pointer);
  if (!r.pointer || r.bytes > std::numeric_limits<std::uintptr_t>::max() - begin)
    throw std::runtime_error("compat: null pointer or address overflow");
  return begin + r.bytes;
}

inline void disjoint(Region a, Region b) {
  end(a);
  end(b);
  if (overlaps(a.pointer, a.bytes, b.pointer, b.bytes))
    throw std::runtime_error("compat: overlapping output, input or scratch");
}

inline void aligned(const void* pointer, std::size_t alignment) {
  if (reinterpret_cast<std::uintptr_t>(pointer) % alignment)
    throw std::runtime_error("compat: misaligned pointer");
}

inline void buffers(Region output, Region scratch, std::initializer_list<Region> inputs,
                    std::size_t alignment = 2) {
  end(output);
  end(scratch);
  aligned(scratch.pointer, 256);
  aligned(output.pointer, alignment);
  disjoint(output, scratch);
  for (Region input : inputs) {
    if (!input.bytes) continue;
    end(input);
    disjoint(output, input);
    disjoint(scratch, input);
  }
}

}
