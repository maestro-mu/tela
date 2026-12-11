#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

namespace tela::model::checkpoint {
std::vector<float> adaln_bias(const Safetensors& file, const std::string& key, std::int64_t count);
}
