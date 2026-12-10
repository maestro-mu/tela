#pragma once

#include "kernels/attn/compat/component.h"

namespace h3::attn::compat {

__device__ inline void quality(Execution e, Admission code) {
  if (e.policy == NumericPolicy::strict) atomicOr(e.admission, unsigned(code));
  else if (e.policy == NumericPolicy::diagnostic) atomicOr(e.warnings, unsigned(code));
}

}
