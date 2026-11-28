#pragma once

#include "graph_autodiff.h"
#include <cmath>
#include <vector>

namespace AD {

// -------------------------------------------------------------------------------
//                            Activation Functions
// -------------------------------------------------------------------------------

inline Value relu(const Value &a) {
  bool temp = a.scalar->data > 0;

  double x = (temp) ? a.scalar->data : 0.0;
  return make_Op(x, a.scalar, (temp) ? 1.0 : 0.0);
}

inline Value leaky_relu(const Value &a, double alpha = 0.01) {
  bool temp = a.scalar->data > 0;

  double x = (temp) ? a.scalar->data : alpha * a.scalar->data;
  return make_Op(x, a.scalar, (temp) ? 1.0 : alpha);
}

inline Value sigmoid(const Value &a) {
  double x = 1 + std::exp(-a.scalar->data);
  double y = 1 / x;
  return make_Op(y, a.scalar, y * (1 - y));
}

inline std::vector<Value> softmax(const std::vector<Value> &a) {
  const size_t n = a.size();
  if (n == 0)
    return {};

  double m = a[0].scalar->data;
  for (const auto &v : a)
    m = m < v.scalar->data ? v.scalar->data : m;

  std::vector<double> e(n);
  for (size_t i = 0; i < n; i++)
    e[i] = std::exp(a[i].scalar->data - m);

  Value S = make_Op(e[0], a[0].scalar, e[0]);
  for (size_t i = 1; i < n; i++)
    S = make_Op(S.scalar->data + e[i], S.scalar, a[i].scalar, 1.0, e[i]);

  const double s = S.scalar->data;
  std::vector<Value> out;
  out.reserve(n);
  for (size_t i = 0; i < n; i++) {
    double y = e[i] / s;
    out.push_back(make_Op(y, a[i].scalar, S.scalar, y, -y / s));
  }

  return out;
}

inline std::vector<Value> log_softmax(const std::vector<Value> &a) {
  const size_t n = a.size();
  if (n == 0)
    return {};

  double m = a[0].scalar->data;
  for (const auto &v : a)
    m = m < v.scalar->data ? v.scalar->data : m;

  std::vector<double> e(n);
  for (size_t i = 0; i < n; i++)
    e[i] = std::exp(a[i].scalar->data - m);

  Value S = make_Op(e[0], a[0].scalar, e[0]);
  for (size_t i = 1; i < n; i++)
    S = make_Op(S.scalar->data + e[i], S.scalar, a[i].scalar, 1.0, e[i]);

  const double s = S.scalar->data;
  const double l_sm = m + std::log(s);
  std::vector<Value> out;
  out.reserve(n);
  for (size_t i = 0; i < n; i++) {
    out.push_back(make_Op(a[i].scalar->data - l_sm, a[i].scalar, S.scalar, 1.0,
                          -1.0 / s));
  }

  return out;
}

// -------------------------------------------------------------------------------
//                            Loss Functions
// -------------------------------------------------------------------------------

inline Value cross_entropy_loss(const std::vector<Value> &a, size_t index) {
  const size_t n = a.size();

  double m = a[0].scalar->data;
  for (const auto &v : a)
    m = m < v.scalar->data ? v.scalar->data : m;

  double e0 = std::exp(a[0].scalar->data - m);
  Value S = make_Op(e0, a[0].scalar, e0);
  for (size_t i = 1; i < n; i++) {
    double ei = std::exp(a[i].scalar->data - m);
    S = make_Op(S.scalar->data + ei, S.scalar, a[i].scalar, 1.0, ei);
  }

  const double s = S.scalar->data;

  return make_Op(m + std::log(s) - a[index].scalar->data, a[index].scalar,
                 S.scalar, -1.0, 1.0 / s);
}

// -------------------------------------------------------------------------------
//                            Convolution
// -------------------------------------------------------------------------------

inline std::vector<Value> conv2d(const std::vector<Value> &in, size_t channel,
                                 size_t height, size_t width,
                                 const std::vector<Value> &w,
                                 const std::vector<Value> &b,size_t OC,
                                 size_t K) {
  
}

} // namespace AD
