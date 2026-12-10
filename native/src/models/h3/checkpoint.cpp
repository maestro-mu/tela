#include "models/h3/checkpoint.h"

#include <stdexcept>

namespace h3::model::checkpoint {

linear::Format check_linear(const Safetensors& file, const std::string& stem, int rows, int cols) {
  const auto& tensor = file.at(stem + ".weight");
  if (is_float_dtype(tensor.dtype)) {
    expect_float(file, stem + ".weight", {rows, cols});
    return linear::Format::bf16;
  }
  expect_tensor(file, stem + ".weight", Dtype::i8, {rows, cols});
  expect_tensor(file, stem + ".weight_scale", Dtype::f32, {rows, 1});
  const auto& quant = file.at(stem + ".comfy_quant");
  constexpr std::string_view schema = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
  if (std::string_view(reinterpret_cast<const char*>(quant.data), quant.bytes) != schema)
    throw std::runtime_error("unsupported H3 quantization metadata: " + stem);
  return linear::Format::int8;
}

std::vector<float> adaln_bias(const Safetensors& file, const std::string& key, std::int64_t count) {
  expect_float(file, key, {count});
  auto values = read_as<float>(file, key);
  for (auto& value : values) value = __bfloat162float(__float2bfloat16_rn(value));
  return values;
}

}
