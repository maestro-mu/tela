#include "kernels/linear/compat/layout.h"

namespace h3::linear::compat {

std::size_t bf16_bytes(Shape shape) {
  auto bump = Bump::measure();
  carve<float>(bump, shape);
  return bump.bytes();
}

std::size_t int8_bytes(Shape shape) {
  auto bump = Bump::measure();
  carve<__half>(bump, shape);
  return bump.bytes();
}

}
