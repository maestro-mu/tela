#include "kernels/attn/compat/layout.h"

namespace h3::attn::compat {

std::size_t bytes(Shape shape) {
  auto bump = Bump::measure();
  carve(bump, shape);
  return bump.bytes();
}

}
