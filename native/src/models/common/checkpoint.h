#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

namespace h3::checkpoint {
linear::Format linear_format(const Safetensors& file, const std::string& stem, int rows, int cols);
}
