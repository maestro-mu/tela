#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

namespace h3::model::checkpoint {
linear::Format check_linear(const Safetensors& file, const std::string& stem, int rows, int cols);
std::vector<float> adaln_bias(const Safetensors& file, const std::string& key, std::int64_t count);
}
