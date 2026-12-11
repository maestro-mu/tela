#pragma once

#include "check.h"
#include "kernels/attn/compat/component.h"

#include <algorithm>
#include <numeric>

namespace component_test {

namespace dense = tela::attn::compat;

struct Metrics {
  double absolute = 0, near_zero = 0, squared = 0, reference = 0, lse = 0;
  std::vector<double> errors, heads, rows;

  void add(double got, double want, int head, int row) {
    check::require(std::isfinite(got), "finite output");
    const double error = std::abs(got - want);
    absolute = std::max(absolute, error);
    if (std::abs(want) < .001) near_zero = std::max(near_zero, error);
    squared += error * error;
    reference += want * want;
    errors.push_back(error);
    heads[head] = std::max(heads[head], error);
    rows[row] = std::max(rows[row], error);
  }

  double relative() const { return reference ? std::sqrt(squared / reference) : std::sqrt(squared); }
  double p99() {
    if (errors.empty()) return 0;
    std::sort(errors.begin(), errors.end());
    return errors[std::min(errors.size() - 1, errors.size() * 99 / 100)];
  }
};

template<class T>
std::size_t at(dense::View<T> v, int b, int row, int head, int d) {
  return b * v.batch_stride + row * v.row_stride + head * v.head_stride + d;
}

template<class T>
dense::View<T> layout(T* data, int rows, int heads, int dim, int batches, int kind) {
  const auto stride = std::int64_t(std::max(rows, 1)) * heads * dim;
  if (kind == 1) return {data, dim, std::int64_t(std::max(rows, 1)) * dim, stride};
  if (kind == 2) return {data, std::int64_t(3) * heads * dim, dim, 3 * stride};
  if (kind == 3) return {data, std::int64_t(3) * heads * dim, 3 * dim, 3 * stride};
  (void)batches;
  return {data, heads * dim, dim, stride};
}

inline std::vector<double> transform(std::vector<double> x, const dense::Transform& t, int batch, int row) {
  if (t.norm.epsilon > 0) {
    double sum = 0;
    for (double value : x) sum += value * value;
    const double denominator = std::sqrt(sum / x.size() + double(t.norm.epsilon));
    for (std::size_t d = 0; d < x.size(); ++d)
      x[d] = x[d] / denominator * (t.norm.weight ? check::scalar_f64(t.norm.weight[d]) : 1.);
  }
  std::visit([&](auto rope) {
    using T = decltype(rope);
    if constexpr (!std::is_same_v<T, std::monostate>) {
      for (int d = 0; d < rope.pairs; ++d) {
        const double a = x[d], b = x[rope.pairs + d];
        if constexpr (std::is_same_v<T, dense::SplitRope>) {
          const auto r = rope.data[batch * rope.batch_stride + row * rope.row_stride + d];
          x[d] = double(r.x) * a - double(r.y) * b;
          x[rope.pairs + d] = double(r.y) * a + double(r.x) * b;
        } else {
          const auto* r = rope.data + batch * rope.batch_stride + row * rope.row_stride + 4 * d;
          x[d] = check::scalar_f64(r[0]) * a + check::scalar_f64(r[1]) * b;
          x[rope.pairs + d] = check::scalar_f64(r[2]) * a + check::scalar_f64(r[3]) * b;
        }
      }
    }
  }, t.rope);
  return x;
}

struct Reference {
  dense::Shape shape;
  dense::Request request;
  std::vector<dense::Segment> segments;
  std::vector<dense::Prefix> prefixes;
  std::vector<int> prefix_offsets;
  std::vector<double> q, k, v;
  int keys = 0;

  Reference(dense::Shape s, dense::Request a) : shape(s), request(a), segments(a.segments.begin(), a.segments.end()),
      prefixes(a.prefixes.begin(), a.prefixes.end()), keys(s.keys) {
    if (segments.empty()) segments.push_back({0, s.queries, 0, s.keys});
    for (const auto& p : prefixes) { prefix_offsets.push_back(keys); keys += p.rows; }
    q.resize(std::size_t(s.batches) * s.queries * s.heads * s.dim);
    k.resize(std::size_t(s.batches) * keys * s.kv_heads * s.dim);
    v.resize(std::size_t(s.batches) * keys * s.kv_heads * s.value_dim);
    std::visit([&](const auto& input) {
      dense::Transform qt{}, kt{};
      if constexpr (!std::is_same_v<std::decay_t<decltype(input)>, dense::Prepared>) { qt = input.query; kt = input.key; }
      read(input.q, q, s.queries, s.heads, s.dim, s.queries, 0, qt);
      read(input.k, k, s.keys, s.kv_heads, s.dim, keys, 0, kt);
      read(input.v, v, s.keys, s.kv_heads, s.value_dim, keys, 0, {});
    }, a.input);
    for (std::size_t i = 0; i < prefixes.size(); ++i) {
      read(prefixes[i].k, k, prefixes[i].rows, s.kv_heads, s.dim, keys, prefix_offsets[i], {});
      read(prefixes[i].v, v, prefixes[i].rows, s.kv_heads, s.value_dim, keys, prefix_offsets[i], {});
    }
  }

  template<class T>
  void read(dense::View<T> source, std::vector<double>& result, int rows, int heads, int dim, int total, int begin,
            dense::Transform t) {
    for (int b = 0; b < shape.batches; ++b) for (int row = 0; row < rows; ++row)
      for (int h = 0; h < heads; ++h) {
        std::vector<double> x(dim);
        for (int d = 0; d < dim; ++d) x[d] = check::scalar_f64(source.data[at(source, b, row, h, d)]);
        x = transform(x, t, b, row);
        std::copy(x.begin(), x.end(), result.begin() + ((std::size_t(b) * total + begin + row) * heads + h) * dim);
      }
  }

  bool visible(int b, int row, int key) const {
    if (request.query_lengths && row >= request.query_lengths[b]) return false;
    const auto s = *std::find_if(segments.begin(), segments.end(), [&](auto segment) {
      return row >= segment.query_begin && row < segment.query_end;
    });
    if (key < shape.keys) {
      return key >= s.key_begin && key < s.key_end && (!request.key_lengths || key < request.key_lengths[b]) &&
          (!request.causal || std::int64_t(key - s.key_begin) <= std::int64_t(row - s.query_begin) + s.causal_offset);
    }
    if (s.prefix_slot < 0) return false;
    const auto& prefix = prefixes[s.prefix_slot];
    const int local = key - prefix_offsets[s.prefix_slot];
    return local >= 0 && local < prefix.rows && (!prefix.lengths || local < prefix.lengths[b]);
  }

  double weight(int b, int key) const {
    if (key < shape.keys) return request.weights ? request.weights[std::size_t(b) * shape.keys + key] : 1.;
    for (std::size_t i = 0; i < prefixes.size(); ++i)
      if (key >= prefix_offsets[i] && key < prefix_offsets[i] + prefixes[i].rows)
        return prefixes[i].weights ? prefixes[i].weights[std::size_t(b) * prefixes[i].rows + key - prefix_offsets[i]] : 1.;
    throw std::runtime_error("oracle prefix index");
  }

  template<class T>
  Metrics compare(const std::vector<T>& output, dense::View<T> layout, const std::vector<float>& lse,
                  const std::vector<int>& queries, bool prepared) const {
    const auto s = shape;
    Metrics m;
    m.heads.resize(s.heads); m.rows.resize(s.queries);
    double peak_v = 0;
    for (int b = 0; b < s.batches; ++b) for (int h = 0; h < s.heads; ++h) for (int row : queries) {
      double row_error = 0, row_reference = 0, row_absolute = 0;
      const int kv = h / (s.heads / s.kv_heads);
      std::vector<double> probability(keys, 0);
      double peak = -INFINITY;
      for (int key = 0; key < keys; ++key) if (visible(b, row, key) && weight(b, key) > 0) {
        for (int d = 0; d < s.value_dim; ++d)
          peak_v = std::max(peak_v, std::abs(v[((std::size_t(b) * keys + key) * s.kv_heads + kv) * s.value_dim + d]));
        double score = 0;
        for (int d = 0; d < s.dim; ++d)
          score += q[((std::size_t(b) * s.queries + row) * s.heads + h) * s.dim + d] *
                   k[((std::size_t(b) * keys + key) * s.kv_heads + kv) * s.dim + d];
        probability[key] = score * double(request.scale) + std::log(weight(b, key));
        peak = std::max(peak, probability[key]);
      } else probability[key] = -INFINITY;
      double sum = 0;
      if (peak != -INFINITY) for (auto& p : probability) { p = std::exp(p - peak); sum += p; }
      const auto li = (std::size_t(b) * s.heads + h) * s.queries + row;
      if (sum == 0) check::require(lse[li] == -INFINITY, "all-masked LSE=-Inf");
      else {
        const double wanted = peak + std::log(sum), error = std::abs(lse[li] - wanted);
        check::require(std::isfinite(lse[li]), "finite nonempty LSE");
        m.lse = std::max(m.lse, error);
        check::require(error <= (prepared ? .0001 + 0x1p-20 * std::abs(wanted) : .005 + .002 * std::abs(wanted)), "LSE oracle bar");
      }
      for (int d = 0; d < s.value_dim; ++d) {
        double expected = 0;
        if (sum) for (int key = 0; key < keys; ++key)
          if (probability[key]) expected += probability[key] * v[((std::size_t(b) * keys + key) * s.kv_heads + kv) * s.value_dim + d] / sum;
        if constexpr (std::is_same_v<T, __nv_bfloat16>) expected = check::scalar_f64(__float2bfloat16_rn(float(expected)));
        const double got = check::scalar_f64(output[at(layout, b, row, h, d)]);
        if (!sum) check::require(got == 0, "all-masked output=0");
        m.add(got, expected, h, row);
        row_error += (got - expected) * (got - expected);
        row_reference += expected * expected;
        row_absolute = std::max(row_absolute, std::abs(got - expected));
      }
      check::require((row_reference && std::sqrt(row_error / row_reference) <= .004) || row_absolute <= 1e-6,
          "per-head per-row relative/near-zero FP64 bar");
    }
    check::require(m.absolute <= (prepared ? .002 : .004) * std::max(1., peak_v), "absolute FP64 output bar");
    check::require(m.relative() <= .004 || m.absolute <= 1e-6, "relative L2 FP64 output bar");
    return m;
  }
};

}
