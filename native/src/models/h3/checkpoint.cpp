#include "models/h3/checkpoint.h"

#include <stdexcept>

namespace tela::model::checkpoint {


std::vector<float> adaln_bias(const Safetensors& file, const std::string& key, std::int64_t count) {
  expect_float(file, key, {count});
  auto values = read_as<float>(file, key);
  for (auto& value : values) value = __bfloat162float(__float2bfloat16_rn(value));
  return values;
}

}
