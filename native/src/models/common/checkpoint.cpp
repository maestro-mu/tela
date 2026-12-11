#include "models/common/checkpoint.h"

#include <stdexcept>

namespace tela::checkpoint {

linear::Format linear_format(const Safetensors& file, const std::string& stem, int rows, int cols) {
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

}
