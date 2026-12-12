// Author: "Keitaro Yamashita, Garib N. Murshudov"
// MRC Laboratory of Molecular Biology

#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/complex.h>
#include <gemmi/bessel.hpp>
#include <gemmi/math.hpp>
#include "math.hpp"
#include "array.h"
namespace nb = nanobind;
using namespace servalcat;

// for MLI
double f1_orig2(double x, double z, double to, double tf, double sig1, int c, bool l=false) {
  // z = 2k+1
  const double x2 = x * x;
  double ret = 0.5 * x2 * x2 - to * x2 - z * std::log(x);
  if (tf == 0.) return ret;
  const double X = x * tf / sig1;
  const double log_ic0 = c == 1 ? gemmi::log_bessel_i0(2*X) : gemmi::log_cosh(X);
  ret -= log_ic0;
  if (!l) return ret;
  return ret - std::log(fom_safe(X, c));
}
double f1_orig2_der1(double x, double z, double to, double tf, double sig1, int c, bool l=false) {
  const double ret = 2 * x*x*x - 2 * to * x - z / x;
  if (tf == 0.) return ret;
  const double X_der = tf / sig1;
  const double X = x * X_der;
  if (l) {
    double m_der;
    const double m = fom_safe(X, c, &m_der);
    return ret - ((3-c) * m + m_der / m) * X_der;
  } else {
    const double m = fom_safe(X, c);
    return ret - (3-c) * m * X_der;
  }
}
double f1_orig2_der2(double x, double z, double to, double tf, double sig1, int c, bool l=false) {
  const double x2 = x * x;
  const double ret = 6 * x2 - 2 * to + z / x2;
  if (tf == 0.) return ret;
  const double X_der = tf / sig1;
  const double X = x * X_der;
  double m_der;
  if (l) {
    double m_der2;
    const double m = fom_safe(X, c, &m_der, &m_der2);
    return ret - X_der * X_der * ((3 - c) * m_der + m_der2 / m - sq(m_der / m));
  }
  fom_safe(X, c, &m_der);
  return ret - (3-c) * X_der * X_der * m_der;
}
double f1_exp2(double y, double z, double to, double tf, double sig1, int c, bool l=false) {
  // z = 2k+2
  const double e_y = std::exp(-y);
  const double exp2 = std::exp(2 * (y - e_y));
  double ret = 0.5 * exp2*exp2 - to * exp2 - z * (y - e_y) - std::log(1 + e_y);
  if (tf == 0.) return ret;
  const double X = std::exp(y - e_y) * tf / sig1;
  const double log_ic0 = c == 1 ? gemmi::log_bessel_i0(2*X) : gemmi::log_cosh(X);
  ret -= log_ic0;
  if (!l) return ret;
  return ret - std::log(fom_safe(X, c));
}
double f1_exp2_der1(double y, double z, double to, double tf, double sig1, int c, bool l=false) {
  const double e_y = std::exp(-y);
  const double exp1 = std::exp(y - e_y);
  const double exp2 = exp1 * exp1;
  const double ret = (1 + e_y) * (2 * exp2*exp2 - 2 * to * exp2 - z) + e_y / (1 + e_y);
  if (tf == 0.) return ret;
  const double X_der = tf / sig1;
  const double X = exp1 * X_der;
  if (l) {
    double m_der;
    const double m = fom_safe(X, c, &m_der);
    return ret - (1 + e_y) * X * ((3-c) * m + m_der / m);
  } else {
    const double m = fom_safe(X, c);
    return ret - (1 + e_y) * X * (3-c) * m;
  }
}
double f1_exp2_der2(double y, double z, double to, double tf, double sig1, int c, bool l=false) {
  const double e_y = std::exp(-y);
  const double exp1 = std::exp(y - e_y);
  const double exp2 = exp1 * exp1;
  double ret = -e_y * (2 * exp2*exp2 - 2 * to * exp2 - z) + sq(1 + e_y) * (8 * sq(exp2) - 4 * to * exp2) - e_y / sq(1 + e_y);
  if (tf == 0.) return ret;
  const double X_der = tf / sig1;
  const double X = exp1 * X_der;
  double m_der;
  if (l) {
    double m_der2;
    const double m = fom_safe(X, c, &m_der, &m_der2);
    ret += e_y * (3-c) * X * m - sq(1 + e_y) * ((3-c) * X * m + (3-c) * sq(X) * m_der);
    return ret - (m_der2 / m - sq(m_der / m)) * sq((1 + e_y) * X) - m_der / m * X * (-e_y + sq(1 + e_y));
  } else {
    const double m = fom_safe(X, c, &m_der);
    return ret + e_y * (3-c) * X * m - sq(1 + e_y) * ((3-c) * X * m + (3-c) * sq(X) * m_der);
  }
}
double find_root(double k, double to, double tf, double sig1, int c, double det, bool l, bool use_exp2) {
  if (tf == 0.) {
    if (use_exp2)
      return solve_y_minus_exp_minus_y(0.5 * std::log(0.5 * x_plus_sqrt_xsq_plus_y(to, 4 * k + 4)), 1e-4); // XXX may not be exact
    return det;
  }

  const auto func = [&](double x) {return use_exp2
      ? f1_exp2_der1(x, 2 * k + 2, to, tf, sig1, c, l)
      : f1_orig2_der1(x, 2 * k + 1, to, tf, sig1, c, l);
  };
  double x0, x1;
  constexpr double xmin = 1e-30; // for orig2
  if (!use_exp2) { // orig2
    x0 = std::max(xmin, det);
    const double A = std::max(to, std::max((3-c) * tf / 4.0 / sig1, k + 0.5));
    const double sqrt_A = std::sqrt(A);
    x1 = 0.5 * (sqrt_A + std::sqrt(A + 4.0 * sqrt_A));
  } else {
    const double X1 = tf * 0.5 / sig1 * std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 4.0 * k + 3.5));
    const double m1 = fom_safe(X1, c);
    const double log_arg = 0.5 * x_plus_sqrt_xsq_plus_y(to, 4.0 * k + 4.0 * (3 - c) * X1 * m1 + 3.5);
    x0 = solve_y_minus_exp_minus_y(0.5 * std::log(log_arg), 1e-4);
    if (std::isnan(x0))
      printf("ERROR: x0= %e, use_exp2, X1=%e, m1=%e in_log=%e tf=%e sig1=%e to=%e k=%f\n", x0, X1, m1, log_arg, tf, sig1, to, k);
    const double A = std::max(to, std::max((3-c) * tf / 4.0 / sig1, k + 1.0));
    const double sqrt_A = std::sqrt(A);
    x1 = solve_y_minus_exp_minus_y(std::log(0.5 * (sqrt_A + std::sqrt(A + 4.0 * sqrt_A))), 1e-4);
  }

  double f0 = func(x0), f1 = func(x1);
  if (f0 == 0.0) return x0;
  if (f1 == 0.0) return x1;
  RootfindResult ret;
  if ((f0 > 0.0) != (f1 > 0.0))
    ret = brent(func, std::min(x0, x1), std::max(x0, x1));

  // printf("initial brent. ok=%d iter=%d", ret.success, ret.iter);
  // if (ret.success) printf("\n");
  // else printf(" why= %s det= %e f0= %e f1= %e \n", ret.reason.c_str(), det, f0, f1);

  if (ret.success)
    return ret.x;

  double x_curr = (f0 > 0.0) ? std::min(x0, x1) : std::max(x0, x1);
  double f_curr = (x_curr == x0) ? f0 : f1;
  if (!use_exp2) {
    // Geometric search in log-space around initial estimate
    const double factor = (f_curr > 0.0) ? (1.0 / 1.5) : 1.5;

    // Step left towards xmin, or right until sign flip / floating-point overflow
    while (factor < 1.0 ? (x_curr > xmin) : std::isfinite(x_curr)) {
      const double x_next = (factor < 1.0) ? std::max(xmin, x_curr * factor) : x_curr * factor;
      const double f_next = func(x_next);

      if ((f_curr > 0.0) != (f_next > 0.0)) {
        ret = brent(func, std::min(x_curr, x_next), std::max(x_curr, x_next));
        // printf("second brent. ok=%d iter=%d\n", ret.success, ret.iter);
        return ret.x;
      }

      if (x_next == x_curr) break; // Reached xmin lower bound cap
      x_curr = x_next;
      f_curr = f_next;
    }
  } else { // exp2
    // Both initial points are on the same side of the root.
    // Select the outer boundary and step outward directionally.
    const double dir = (f_curr > 0.0) ? -1.0 : 1.0;
    double step = 1.0;

    for (int i = 0; i < 20; ++i) {
      const double x_next = x_curr + dir * step;
      const double f_next = func(x_next);

      if ((f_curr > 0.0) != (f_next > 0.0)) {
        ret = brent(func, std::min(x_curr, x_next), std::max(x_curr, x_next));
        // printf("second brent. ok=%d iter=%d\n", ret.success, ret.iter);
        return ret.x;
      }

      x_curr = x_next;
      f_curr = f_next;
      step *= 1.5;
    }
  }
  return (std::abs(f0) < std::abs(f_curr)) ? x0 : x_curr;
}

// factor of (sig/k_ani^2)^(k+1) is needed, which should be done outside.
double integ_j(double k, double to, double tf, double sig1, int c, bool l, bool return_log,
               double exp2_threshold=2., double h=0.5, int N=200, double ewmax=20.) {
  if (std::isnan(to) || sig1 <= 0) return NAN; // perhaps sig1<0 should not return nan.. they considered 0 in sum
  const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k + 1)));
  const bool use_exp2 = det < exp2_threshold;
  const double z = use_exp2 ? 2 * k + 2 : 2 * k + 1;
  auto f = use_exp2 ? f1_exp2 : f1_orig2;
  auto fder2 = use_exp2 ? f1_exp2_der2 : f1_orig2_der2;
  const double root = find_root(k, to, tf, sig1, c, det, l, use_exp2);
  const double f1val = f(root, z, to, tf, sig1, c, l);
  const double f2der = fder2(root, z, to, tf, sig1, c, l);
  if (f2der <= 0)
    printf("integ_j bad f2der %f exp2=%d root=%f z=%f; to=%f; tf=%f; sig1=%f; c=%d;\n", f2der, use_exp2, root, z, to, tf, sig1, c);
  // Laplace approximation, <0.2% rel err
  if (!use_exp2 && f2der * f1val * f1val > 1e7) {
    const double lap = -f1val - 0.5 * std::log(f2der) + 0.5 * std::log(gemmi::pi() * 2.0);
    if (std::isinf(lap))
      printf("log integ_j (Laplace) inf f1val %f f2der %f exp2=%d root=%f z=%f; to=%f; tf=%f; sig1=%f; c=%d;\n", f1val, f2der, use_exp2, root, z, to, tf, sig1, c);
    return return_log ? lap : std::exp(lap);
  }
  const double delta = h * std::sqrt(2 / f2der);
  double s = 1; // for i = 0
  for (int sign : {-1, 1}) {
    for (int i = 1; i < N; ++i) {
      const double xx = sign * delta * i + root;
      if (!use_exp2 && xx <= 0) continue; //break?
      const double ff = f(xx, z, to, tf, sig1, c, l) - f1val;
      s += std::exp(-ff);
      if (ff > ewmax) break;
    }
  }
  const double laplace_correct = s * h;
  const double expon = -f1val + 0.5 * (std::log(2.) - std::log(f2der));
  if (std::isinf(expon + std::log(laplace_correct)))
    printf("log integ_j inf f1val %f laplace_correct %f f2der %f exp2=%d root=%f z=%f; to=%f; tf=%f; sig1=%f; c=%d;\n", f1val, laplace_correct, f2der, use_exp2, root, z, to, tf, sig1, c);
  return return_log ? expon + std::log(laplace_correct) : std::exp(expon) * laplace_correct;
}

double integ_j_ratio(double k_num, double k_den, bool l, double to, double tf, double sig1, int c, double root_den,
                     bool use_exp2, double h=0.5, int N=200, double ewmax=20., bool use_shortcut=false) {
  // factor of sig^{k_num - k_den} is needed, which should be done outside.
  if (std::isnan(to) || sig1 <= 0) return NAN;
  const double z = use_exp2 ? 2 * k_den + 2 : 2 * k_den + 1;
  const double deltaz = 2 * (k_num - k_den);
  auto f = use_exp2 ? f1_exp2 : f1_orig2;
  auto fder2 = use_exp2 ? f1_exp2_der2 : f1_orig2_der2;
  const double f1val = f(root_den, z, to, tf, sig1, c, false);
  const double f2der = fder2(root_den, z, to, tf, sig1, c, false);
  if (f2der <= 0)
    printf("integ_j_ratio bad f2der %f exp2=%d root=%f z=%f; to=%f; tf=%f; sig1=%f; c=%d;\n", f2der, use_exp2, root_den, z, to, tf, sig1, c);

  auto calc_fom = [&](double xx) { return fom_safe((use_exp2 ? std::exp(xx - std::exp(-xx)) : xx) * tf / sig1, c); };
  const double tmp = use_exp2 ? root_den - std::exp(-root_den) : std::log(root_den);
  double sd = 1, sn = std::exp(deltaz * tmp);
  if (l) sn *= calc_fom(root_den);

  // Skip loop when the Laplace approximation is sufficiently accurate.
  // Note: use_shortcut should be false when (Fc^2 + j_ratio_1 - 2*Fc*j_ratio_2) is formed for S,
  // because cancellation of the leading g(x_0) terms requires the posterior variance term ~ 1/f''(x_0).
  if (use_shortcut && (use_exp2 ? (f2der * f1val * f1val > 1e9) : (f2der * f1val * f1val > 1e6)))
    return sn;

  const double delta = h * std::sqrt(2 / f2der);
  for (int sign : {-1, 1}) {
    for (int i = 1; i < N; ++i) {
      const double xx = sign * delta * i + root_den;
      if (!use_exp2 && xx <= 0) continue; //break?
      const double ff = f(xx, z, to, tf, sig1, c, false) - f1val;
      const double tmp = std::exp(-ff);
      double num = std::exp(deltaz * (use_exp2 ? xx - std::exp(-xx) : std::log(xx)) - ff);
      if (l) num *= calc_fom(xx);
      sd += tmp;
      sn += num;
      if (ff > ewmax) break;
    }
  }
  return sn / sd;
}

// d/dDj -log(Io; Fc)
// note Re(Fcj Fc*) needs to be multiplied
double ll_int_der1_D(double S, double Fc, int c, double eps, double j_ratio_2) {
  return (3 - c) * (1. - j_ratio_2 / Fc) / (S * eps);
}
// d/dS -log(Io; Fc)
double ll_int_der1_S(double S, double Fc, int c, double eps, double j_ratio_1, double j_ratio_2) {
  const double invepsS2 = 1. / (S * S * eps);
  return 1. / (c * S) - ((sq(Fc) + j_ratio_1) / c - (3-c) * Fc * j_ratio_2) * invepsS2;
}

struct IntensityIntegrator {
  double h = 0.5;
  int N = 200;
  double ewmax = 20.;
  double exp2_threshold = 2.;

  // ML intensity target; -log(Io; Fc) without constants
  double ll_int(double Io, double sigIo, double k_ani, double S, double Fc, int c) const {
    if (std::isnan(Io) || S <= 0) return NAN;
    const double k = c == 1 ? 0 : -0.5;
    const double to = Io / sigIo - sigIo / c / sq(k_ani) / S;
    const double Ic = sq(Fc);
    const double tf = k_ani * Fc / std::sqrt(sigIo);
    const double sig1 = sq(k_ani) * S / sigIo;
    if (sig1 < 0)
      printf("ERROR: negative sig1= %f k_ani= %f S= %f sigIo= %f\n", sig1, k_ani, S, sigIo);
    const double logj = integ_j(k, to, tf, sig1, c, false, true, exp2_threshold, h, N, ewmax);
    const double ret = (3-c) * std::log(k_ani) + (std::log(S) + Ic / S) / c - logj;
    if (std::isinf(ret))
      printf("-LL Inf S=%f; logj=%f; to=%f; tf=%f; sig1=%f; k=%f; c=%d\n", S, logj, to, tf, sig1, k, c);
    return ret;
  }

  template<bool for_DS>
  nb::ndarray<nb::numpy, double>
  ll_int_der1_params_py(np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                        double S, np_array<const std::complex<double>, 2> Fcs, std::vector<double> Ds,
                        np_array<const int> c, np_array<const int> eps, np_array<const double> w) const {
    auto Io_ = Io.view();
    auto sigIo_ = sigIo.view();
    auto k_ani_ = k_ani.view();
    auto Fcs_ = Fcs.view();
    auto c_ = c.view();
    auto eps_ = eps.view();
    auto w_ = w.view();
    const size_t n_models = Fcs_.shape(1);
    const size_t n_ref = Fcs_.shape(0);
    const size_t n_cols = for_DS ? n_models + 1 : 1;
    if (Ds.size() != n_models) throw std::runtime_error("ll_int_der1_params: Fc and D shape mismatch");
    if (n_ref != Io_.shape(0) || n_ref != sigIo_.shape(0) || n_ref != k_ani_.shape(0) || n_ref != c_.shape(0) || n_ref != eps_.shape(0)
        || n_ref != w_.shape(0))
      throw std::runtime_error("ll_int_der_fc: shape mismatch");

    // der1 wrt D1, D2, .., S, or k_ani
    auto ret = make_numpy_array<double>({n_ref, n_cols});
    double* ptr = ret.data();
    auto sum_Fc = [&](int i) {
      std::complex<double> s = Fcs_(i, 0) * Ds[0];
      for (size_t j = 1; j < n_models; ++j)
        s += Fcs_(i, j) * Ds[j];
      return s;
    };
    for (size_t i = 0; i < n_ref; ++i) {
      if (S <= 0 || std::isnan(Io_(i))) {
        for (size_t j = 0; j < n_cols; ++j)
          ptr[i * n_cols + j] = NAN;
        continue;
      }
      const std::complex<double> Fc_total_conj = std::conj(sum_Fc(i));
      const double Fc_abs = std::abs(Fc_total_conj);
      const double to = Io_(i) / sigIo_(i) - sigIo_(i) / c_(i) / sq(k_ani_(i)) / S / eps_(i);
      const double sqrt_sigIo = std::sqrt(sigIo_(i));
      const double tf = k_ani_(i) * Fc_abs / sqrt_sigIo;
      const double sig1 = sq(k_ani_(i)) * S * eps_(i) / sigIo_(i);
      if (sig1 < 0)
        printf("ERROR2: negative sig1= %f k_ani= %f S= %f eps= %d sigIo= %f\n", sig1, k_ani_(i), S, eps_(i), sigIo_(i));
      const double k_den = c_(i) == 1 ? 0. : -0.5;
      const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
      const bool use_exp2 = det < exp2_threshold;
      const double root_den = find_root(k_den, to, tf, sig1, c_(i), det, false, use_exp2);
      double j_ratio_1 = integ_j_ratio(k_den + 1.0, k_den, false, to, tf, sig1, c_(i), root_den, use_exp2, h, N, ewmax);
      const double j_ratio_2 = integ_j_ratio(k_den + 0.5, k_den, true, to, tf, sig1, c_(i), root_den, use_exp2, h, N, ewmax) * sqrt_sigIo / k_ani_(i);
      if (for_DS) {
        j_ratio_1 *= sigIo_(i) / sq(k_ani_(i));
        const double tmp = ll_int_der1_D(S, Fc_abs, c_(i), eps_(i), j_ratio_2);
        for (size_t j = 0; j < n_models; ++j) {
          const double r_fcj_fc = (Fcs_(i, j) * Fc_total_conj).real();
          ptr[i*n_cols + j] = w_(i) * tmp * r_fcj_fc;
        }
        ptr[i*n_cols + n_models] = w_(i) * ll_int_der1_S(S, Fc_abs, c_(i), eps_(i), j_ratio_1, j_ratio_2);
      }
      else {
        // k_aniso * d/dk_aniso -log p(Io; Fc)
        // note k_aniso is multiplied to the derivative
        const double j_ratio_3 = integ_j_ratio(k_den + 2.0, k_den, false, to, tf, sig1, c_(i), root_den, use_exp2, h, N, ewmax); // * sq(sigIo_(i)) / sq(sq(k_ani_(i)));
        ptr[i] = w_(i) * (2 * j_ratio_3 - 2 * Io_(i) / sigIo_(i) * j_ratio_1);
      }
    }
    return ret;
  }

  // an attempt to fast update of Sigma, but it does look good.
  double find_ll_int_S_from_current_estimates_py(np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                                                 double S, np_array<const std::complex<double>, 2> Fcs, std::vector<double> Ds,
                                                 np_array<const int> c, np_array<const int> eps, np_array<const double> w) const {
    auto Io_ = Io.view();
    auto sigIo_ = sigIo.view();
    auto k_ani_ = k_ani.view();
    auto Fcs_ = Fcs.view();
    auto c_ = c.view();
    auto eps_ = eps.view();
    auto w_ = w.view();
    const size_t n_models = Fcs_.shape(1);
    const size_t n_ref = Fcs_.shape(0);
    if (Ds.size() != (size_t)Fcs.shape(1)) throw std::runtime_error("Fc and D shape mismatch");
    if (n_ref != Io_.shape(0) || n_ref != sigIo_.shape(0) || n_ref != k_ani_.shape(0) || n_ref != c_.shape(0) || n_ref != eps_.shape(0)
        || n_ref != w_.shape(0))
      throw std::runtime_error("find_ll_int_S_from_current_estimates: shape mismatch");

    auto sum_Fc = [&](int i) {
      std::complex<double> s = Fcs_(i, 0) * Ds[0];
      for (size_t j = 1; j < n_models; ++j)
        s += Fcs_(i, j) * Ds[j];
      return s;
    };
    double count = 0;
    double ret = 0;
    for (size_t i = 0; i < n_ref; ++i) {
      if (S <= 0 || std::isnan(Io_(i)) || std::isnan(w_(i)))
        continue;
      const std::complex<double> Fc_total_conj = std::conj(sum_Fc(i));
      const double Fc_abs = std::abs(Fc_total_conj);
      const double to = Io_(i) / sigIo_(i) - sigIo_(i) / c_(i) / sq(k_ani_(i)) / S / eps_(i);
      const double sqrt_sigIo = std::sqrt(sigIo_(i));
      const double tf = k_ani_(i) * Fc_abs / sqrt_sigIo;
      const double sig1 = sq(k_ani_(i)) * S * eps_(i) / sigIo_(i);
      if (sig1 < 0)
        printf("ERROR2: negative sig1= %f k_ani= %f S= %f eps= %d sigIo= %f\n", sig1, k_ani_(i), S, eps_(i), sigIo_(i));
      const double k_den = c_(i) == 1 ? 0. : -0.5;
      const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
      const bool use_exp2 = det < exp2_threshold;
      const double root_den = find_root(k_den, to, tf, sig1, c_(i), det, false, use_exp2);
      const double j_ratio_1 = integ_j_ratio(k_den + 1.0, k_den, false, to, tf, sig1, c_(i),
                                             root_den, use_exp2, h, N, ewmax) * sigIo_(i) / sq(k_ani_(i));
      const double j_ratio_2 = integ_j_ratio(k_den + 0.5, k_den, true, to, tf, sig1, c_(i),
                                             root_den, use_exp2, h, N, ewmax) * sqrt_sigIo / k_ani_(i);
      const double tmp = ll_int_der1_D(S, Fc_abs, c_(i), eps_(i), j_ratio_2);
      if (c_(i) == 1) // acentrics
        ret += w_(i) * (sq(Fc_abs) + j_ratio_1 / c_(i) - (3-c_(i)) * Fc_abs * j_ratio_2) / eps_(i);
      else
        ret += w_(i) * (sq(Fc_abs) + 2 * (j_ratio_1 / c_(i) - (3-c_(i)) * Fc_abs * j_ratio_2)) / eps_(i);
      count += w_(i);
    }
    if (count == 0) return NAN;
    return ret / count;
  }

  nb::ndarray<nb::numpy, double>
  ll_int_der_fc_py(np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                   np_array<const double> S, np_array<const double> Fc_abs,
                   np_array<const int> c, np_array<const int> eps) const {
    auto Io_ = Io.view();
    auto sigIo_ = sigIo.view();
    auto k_ani_ = k_ani.view();
    auto S_ = S.view();
    auto Fc_abs_ = Fc_abs.view();
    auto c_ = c.view();
    auto eps_ = eps.view();
    const size_t len = Io_.shape(0);
    if (len != sigIo_.shape(0) || len != k_ani_.shape(0) || len != S_.shape(0) || len != Fc_abs_.shape(0) || len != c_.shape(0)
        || len != eps_.shape(0))
      throw std::runtime_error("ll_int_der_fc: shape mismatch");

    auto ret = make_numpy_array<double>({len});
    double* ptr = ret.data();
    for (size_t i = 0; i < len; ++i) {
      if (std::isnan(Io_(i))) {
        ptr[i] = NAN;
        continue;
      }
      const double to = Io_(i) / sigIo_(i) - sigIo_(i) / c_(i) / sq(k_ani_(i)) / S_(i) / eps_(i);
      const double sqrt_sigIo = std::sqrt(sigIo_(i));
      const double tf = k_ani_(i) * Fc_abs_(i) / sqrt_sigIo;
      const double sig1 = sq(k_ani_(i)) * S_(i) * eps_(i) / sigIo_(i);
      if (sig1 < 0)
        printf("ERROR2: negative sig1= %f k_ani= %f S= %f eps= %d sigIo= %f\n", sig1, k_ani_(i), S_(i), eps_(i), sigIo_(i));
      const double k_den = c_(i) == 1 ? 0. : -0.5;
      const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
      const bool use_exp2 = det < exp2_threshold;
      const double root_den = find_root(k_den, to, tf, sig1, c_(i), det, false, use_exp2);
      const double j_ratio = integ_j_ratio(k_den + 0.5, k_den, true, to, tf, sig1, c_(i), root_den, use_exp2, h, N, ewmax) * sqrt_sigIo / k_ani_(i);
      ptr[i] = (3 - c_(i)) * (Fc_abs_(i) - j_ratio) / eps_(i) / S_(i);
    }
    return ret;
  }

  static double ll_expected_der2_fc_pade(double Fc_abs, double Seps, double k_ani, double sigIo, int c) {
    if (!(Fc_abs > 0.0) || !(Seps > 0.0) || !(k_ani > 0.0))
      return 0.0;
    double base = 0.0;
    double tau = 0.0;
    if (k_ani >= 1.0) {
      const double sig_iso = sigIo / sq(k_ani);
      const double denom = c * Seps * (2.0 * sq(Fc_abs) + Seps) + sq(sig_iso);
      if (denom > 0.0)
        base = 4.0 * sq(Fc_abs) / denom;
      if (!std::isfinite(base))
        base = 2.0 / (c * Seps);
      tau = sig_iso / Seps;
    } else {
      const double kani2 = sq(k_ani);
      const double fc_k = k_ani * Fc_abs;
      const double seps_k2 = kani2 * Seps;
      const double denom = c * seps_k2 * (2.0 * sq(fc_k) + seps_k2) + sq(sigIo);
      if (denom > 0.0)
        base = 4.0 * sq(kani2 * Fc_abs) / denom;
      tau = seps_k2 > 0.0 ? (sigIo / seps_k2) : INFINITY;
    }
    if (base <= 0.0)
      return 0.0;

    const double x = sq(Fc_abs) / Seps;
    double corr = 0.0;
    if (x < 1e8 && tau < 1e4) {
      const double s = sq(tau);
      const double t3 = s * tau;
      const double t5 = s * t3;
      if (c == 1) {
        constexpr double b1 = 0.022924, b2 = 0.322610, a1 = 0.25 * b2;
        constexpr double d1 = 0.382795, d2 = 0.138398, a2 = 2.0 * d2;
        constexpr double e1 = 8.633879;
        corr = (a1 * x + a2 * t3) / (1.0 + b1 * x + b2 * sq(x) + d1 * t3 + d2 * t5 + e1 * x * s);
      } else {
        constexpr double b2 = 0.242666, a1 = 0.50 * b2;
        constexpr double d1 = 0.080784, d2 = 0.015995, a2 = 8.0 * d2;
        constexpr double e1 = 2.984594;
        corr = (a1 * x + a2 * t3) / (1.0 + b2 * sq(x) + d1 * t3 + d2 * t5 + e1 * x * s);
      }
    }
    return base * (1.0 + corr);
  }

  nb::tuple
  ll_int_der12_fc_py(np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                     np_array<const double> S, np_array<const double> Fc_abs,
                     np_array<const int> c, np_array<const int> eps) const {
    auto Io_ = Io.view();
    auto sigIo_ = sigIo.view();
    auto k_ani_ = k_ani.view();
    auto S_ = S.view();
    auto Fc_abs_ = Fc_abs.view();
    auto c_ = c.view();
    auto eps_ = eps.view();
    const size_t len = Io_.shape(0);
    if (len != sigIo_.shape(0) || len != k_ani_.shape(0) || len != S_.shape(0) || len != Fc_abs_.shape(0) || len != c_.shape(0)
        || len != eps_.shape(0))
      throw std::runtime_error("ll_int_der12_fc: shape mismatch");

    auto ret1 = make_numpy_array<double>({len});
    auto ret2 = make_numpy_array<double>({len});
    double* ptr1 = ret1.data();
    double* ptr2 = ret2.data();
    for (size_t i = 0; i < len; ++i) {
      if (std::isnan(Io_(i)) || S_(i) <= 0) {
        ptr1[i] = NAN;
        ptr2[i] = NAN;
        continue;
      }
      const double Seps = S_(i) * eps_(i);
      const double k_ani_i = k_ani_(i);
      const double sigIo_i = sigIo_(i);
      const double Fc_i = Fc_abs_(i);
      const int c_i = c_(i);
      const double to = Io_(i) / sigIo_i - sigIo_i / c_i / sq(k_ani_i) / Seps;
      const double sqrt_sigIo = std::sqrt(sigIo_i);
      const double tf = k_ani_i * Fc_i / sqrt_sigIo;
      const double sig1 = sq(k_ani_i) * Seps / sigIo_i;
      if (sig1 < 0)
        printf("ERROR2: negative sig1= %f k_ani= %f S= %f eps= %d sigIo= %f\n", sig1, k_ani_i, S_(i), eps_(i), sigIo_i);
      const double k_den = c_i == 1 ? 0. : -0.5;
      const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
      const bool use_exp2 = det < exp2_threshold;
      const double root_den = find_root(k_den, to, tf, sig1, c_i, det, false, use_exp2);
      const double j_ratio_2 = integ_j_ratio(k_den + 0.5, k_den, true, to, tf, sig1, c_i, root_den, use_exp2, h, N, ewmax) * sqrt_sigIo / k_ani_i;
      ptr1[i] = (3 - c_i) * (Fc_i - j_ratio_2) / Seps;
      ptr2[i] = ll_expected_der2_fc_pade(Fc_i, Seps, k_ani_i, sigIo_i, c_i);
    }
    return nb::make_tuple(ret1, ret2);
  }

// For French-Wilson
  template<bool for_S>
  nb::ndarray<nb::numpy, double>
  ll_int_fw_der1_params_py(np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                           double S, np_array<const int> c, np_array<const int> eps, np_array<const double> w) const {
    auto Io_ = Io.view();
    auto sigIo_ = sigIo.view();
    auto k_ani_ = k_ani.view();
    auto c_ = c.view();
    auto eps_ = eps.view();
    auto w_ = w.view();
    size_t n_ref = Io.shape(0);
    if (n_ref != sigIo_.shape(0) || n_ref != k_ani_.shape(0) || n_ref != c_.shape(0) || n_ref != eps_.shape(0)
        || n_ref != w_.shape(0))
      throw std::runtime_error("ll_int_fw_der1_params: shape mismatch");

    // der1 wrt S or k_ani
    auto ret = make_numpy_array<double>({n_ref});
    double* ptr = ret.data();
    for (size_t i = 0; i < n_ref; ++i) {
      if (std::isnan(Io_(i))) {
        ptr[i] = NAN;
        continue;
      }
      const double to = Io_(i) / sigIo_(i) - sigIo_(i) / c_(i) / sq(k_ani_(i)) / S / eps_(i);
      const double k_den = c_(i) == 1 ? 0. : -0.5;
      const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
      const bool use_exp2 = det < exp2_threshold;
      const double root_den = find_root(k_den, to, 0., 1., c_(i), det, false, use_exp2);
      double j_ratio_1 = integ_j_ratio(k_den + 1, k_den, false, to, 0., 1., c_(i), root_den, use_exp2, h, N, ewmax);
      if (for_S) {
        j_ratio_1 *= sigIo_(i) / sq(k_ani_(i));
        ptr[i] = w_(i) * ll_int_der1_S(S, 0., c_(i), eps_(i), j_ratio_1, 0.);
      }
      else {
        // note k_aniso is multiplied to the derivative
        const double j_ratio_3 = integ_j_ratio(k_den + 2.0, k_den, false, to, 0., 1., c_(i), root_den, use_exp2, h, N, ewmax);
        ptr[i] = w_(i) * (2 * j_ratio_3 - 2 * Io_(i) / sigIo_(i) * j_ratio_1);
      }
    }
    return ret;
  }

  nb::ndarray<nb::numpy, double>
  ll_refine_D_S_py(np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                   np_array<const double> S, np_array<const std::complex<double>, 2> Fc, np_array<const double, 2> D,
                   np_array<const int> c, np_array<const int> eps, np_array<const double> w, np_array<const int> bin,
                   int max_cyc, bool single_D, const std::vector<double>& s2_bin = {}) const {
    auto Io_ = Io.view();
    auto sigIo_ = sigIo.view();
    auto k_ani_ = k_ani.view();
    auto S_ = S.view();
    auto Fc_ = Fc.view();
    auto D_ = D.view();
    auto c_ = c.view();
    auto eps_ = eps.view();
    auto w_ = w.view();
    auto bin_ = bin.view();
    const size_t n_models = Fc_.shape(1);
    const size_t n_ref = Fc_.shape(0);
    const size_t n_bins = *std::max_element(bin.data(), bin.data() + bin.size()) + 1;
    if (D_.shape(1) != n_models) throw std::runtime_error("Fc and D shape mismatch");
    if (D_.shape(0) != n_bins) throw std::runtime_error("D and n_bins mismatch");
    if (S_.shape(0) != n_bins) throw std::runtime_error("S and n_bins mismatch");
    if (n_ref != Io_.shape(0) || n_ref != sigIo_.shape(0) || n_ref != k_ani_.shape(0) || n_ref != c_.shape(0) ||
        n_ref != eps_.shape(0) || n_ref != bin_.shape(0) || n_ref != w_.shape(0))
      throw std::runtime_error("ll_refine_D_S: shape mismatch");

    auto ret = make_numpy_array<double>({n_bins, n_models + 1}); // [D0, D1, .., S]
    auto DS = ret.view<double, nb::ndim<2>>();
    for (size_t b = 0; b < n_bins; ++b) {
      for (size_t j = 0; j < n_models; ++j)
        DS(b, j) = D_(b, j);
      DS(b, n_models) = S_(b);
    }

    // 1. Group valid reflections by bin, estimate reference scale S_ref[b], and detect active secondary models
    const size_t n_del = (single_D || n_models <= 1) ? 0 : (n_models - 1);
    std::vector<std::vector<size_t>> bin_refs(n_bins);
    std::vector<double> bin_fc2_sum(n_bins, 0.0), bin_fc2_cnt(n_bins, 0.0), max_fc_del(n_del, 0.0);
    for (size_t i = 0; i < n_ref; ++i) {
      for (size_t d = 0; d < n_del; ++d) {
        const double af = std::abs(Fc_(i, 1 + d));
        if (std::isfinite(af) && af > max_fc_del[d])
          max_fc_del[d] = af;
      }
      const int b = bin_(i);
      if (b >= 0 && static_cast<size_t>(b) < n_bins && eps_(i) > 0) {
        std::complex<double> fc_sum = Fc_(i, 0);
        for (size_t j = 1; j < n_models; ++j)
          fc_sum += Fc_(i, j);
        const double fc2_eps = std::norm(fc_sum) / eps_(i);
        if (std::isfinite(fc2_eps)) {
          bin_fc2_sum[b] += fc2_eps;
          bin_fc2_cnt[b] += 1.0;
        }
        if (!std::isnan(Io_(i)) && !std::isnan(sigIo_(i)) && sigIo_(i) > 0 && w_(i) > 0)
          bin_refs[b].push_back(i);
      }
    }

    std::vector<bool> active_del(n_del, false);
    for (size_t d = 0; d < n_del; ++d)
      active_del[d] = max_fc_del[d] > 1e-9;

    std::vector<size_t> active_bins;
    active_bins.reserve(n_bins);
    for (size_t b = 0; b < n_bins; ++b)
      if (!bin_refs[b].empty())
        active_bins.push_back(b);
    if (active_bins.empty())
      return ret;

    // 2. Pack active-bin log parameters into a flat vector x: per bin [u_0, delta_1..delta_{n_del}, u_S]
    //    where D_0 = exp(u_0), D_{1+d} = exp(u_0 + delta_d), S = exp(u_S).
    //    Also compute sigma(I)-free directional reference power u_S_ref and effective reflection count n_eff_sigfree.
    const size_t n_act = active_bins.size();
    const size_t n_par_bin = 1 + n_del + 1;
    const size_t s_loc = n_par_bin - 1;
    const size_t dim = n_act * n_par_bin;

    auto pct_sorted = [](const std::vector<double>& v, double p) {
      if (v.empty()) return 0.0;
      const double pos = p * static_cast<double>(v.size() - 1);
      const size_t lo = static_cast<size_t>(std::floor(pos));
      const size_t hi = std::min(v.size() - 1, lo + 1);
      const double frac = pos - static_cast<double>(lo);
      return v[lo] * (1.0 - frac) + v[hi] * frac;
    };

    Eigen::VectorXd x(dim), x_min(dim), x_max(dim);
    std::vector<double> u_S_ref(n_act, 0.0), mu_delta(n_act, 0.0), n_eff_sigfree(n_act, 0.0);
    for (size_t a = 0; a < n_act; ++a) {
      const size_t b = active_bins[a];
      const size_t off = a * n_par_bin;
      if (s2_bin.size() == n_bins)
        mu_delta[a] = -0.25 * 45.0 * std::max(0.0, s2_bin[b] - 0.09);

      double k2_max_b = 1e-30;
      for (size_t i : bin_refs[b])
        k2_max_b = std::max(k2_max_b, sq(k_ani_(i)));

      double wk2_sum = 0.0, wk4_sum = 0.0, fc2_w_sum = 0.0, fc2_w_cnt = 0.0;
      double s0_num = 0.0, s0_den = 0.0, n_cen_b = 0.0;
      for (size_t i : bin_refs[b]) {
        const double k2_i = sq(k_ani_(i));
        const double w_i = w_(i);
        const double w_dir_i = w_i * sq(k2_i / k2_max_b);
        wk2_sum += w_i * k2_i;
        wk4_sum += w_i * sq(k2_i);
        std::complex<double> fc_sum = Fc_(i, 0);
        for (size_t j = 1; j < n_models; ++j)
          fc_sum += Fc_(i, j);
        const double fc2_eps = std::norm(fc_sum) / eps_(i);
        if (std::isfinite(fc2_eps)) {
          fc2_w_sum += w_dir_i * fc2_eps;
          fc2_w_cnt += w_dir_i;
        }
        const double a_i = eps_(i) * k2_i;
        s0_num += w_i * a_i * Io_(i);
        s0_den += w_i * sq(a_i);
        if (c_(i) == 2) n_cen_b += 1.0;
      }
      const double n_dir_a = wk4_sum > 1e-30 ? (sq(wk2_sum) / wk4_sum) : 0.0;
      const double s0_emp = s0_den > 1e-30 ? std::max(0.0, s0_num / s0_den) : 0.0;
      double n_info_a = 0.0;
      if (s0_emp > 0.0) {
        double v_noise_b = 0.0;
        if (bin_refs[b].size() >= 6) {
          std::vector<double> io_vals, mu_vals;
          io_vals.reserve(bin_refs[b].size());
          mu_vals.reserve(bin_refs[b].size());
          for (size_t i : bin_refs[b]) {
            io_vals.push_back(Io_(i));
            mu_vals.push_back(eps_(i) * sq(k_ani_(i)) * s0_emp);
          }
          std::sort(io_vals.begin(), io_vals.end());
          std::sort(mu_vals.begin(), mu_vals.end());
          // 0.158655 = Phi(-1) (-1 sigma of N(0,1), unit prefactor for Gaussian q50 - q16);
          // noiseless Wilson q50 - q16 is 0.5204*mu (acentric) and 0.4149*mu (centric)
          const double q16 = pct_sorted(io_vals, 0.158655);
          const double q50 = pct_sorted(io_vals, 0.50);
          const double med_mu = pct_sorted(mu_vals, 0.50);
          const double fcen = n_cen_b / static_cast<double>(bin_refs[b].size());
          const double wilson_fac = (1.0 - fcen) * 0.5204 + fcen * 0.4149;
          const double obs_low = std::max(0.0, q50 - q16);
          v_noise_b = std::max(0.0, sq(obs_low) - sq(wilson_fac * med_mu)) + (q50 < 0.0 ? sq(q50) : 0.0);
        }
        for (size_t i : bin_refs[b]) {
          const double mu_i = eps_(i) * sq(k_ani_(i)) * s0_emp;
          const double vsig_i = c_(i) * sq(mu_i);
          n_info_a += w_(i) * vsig_i / std::max(vsig_i + v_noise_b, 1e-30);
        }
      }
      n_eff_sigfree[a] = std::min(n_dir_a, n_info_a);

      const double s_init = (std::isfinite(S_(b)) && S_(b) > 0) ? S_(b) : 1.0;
      const double s_fc = fc2_w_cnt > 1e-12 ? (fc2_w_sum / fc2_w_cnt)
                        : (bin_fc2_cnt[b] > 0 ? (bin_fc2_sum[b] / bin_fc2_cnt[b]) : s_init);
      const double s_ref = std::max(1e-12, s_fc > 1e-12 ? s_fc : s_init);
      const double s_min_b = std::max(1e-12, 1e-6 * s_ref);
      u_S_ref[a] = std::log(s_ref);

      const double d0_init = (std::isfinite(D_(b, 0)) && D_(b, 0) > 0) ? D_(b, 0) : 0.9;
      x(off) = std::log(std::clamp(d0_init, 1e-4, 10.0));
      x_min(off) = -9.0;
      x_max(off) = std::log(10.0);

      for (size_t d = 0; d < n_del; ++d) {
        if (active_del[d]) {
          const double dj_init = (std::isfinite(D_(b, 1 + d)) && D_(b, 1 + d) > 0) ? D_(b, 1 + d) : d0_init;
          x(off + 1 + d) = std::clamp(std::log(dj_init / d0_init), -4.0, 2.0);
          x_min(off + 1 + d) = -6.0;
          x_max(off + 1 + d) = 2.0;
        } else {
          x(off + 1 + d) = x_min(off + 1 + d) = x_max(off + 1 + d) = 0.0;
        }
      }

      x(off + s_loc) = std::log(std::max(s_min_b, s_init));
      x_min(off + s_loc) = std::log(s_min_b);
      x_max(off + s_loc) = std::log(std::max(1e4, 1e4 * s_ref));
    }
    const Eigen::VectorXd x_init = x;

    auto make_D_row = [&](const Eigen::Ref<const Eigen::VectorXd>& seg) {
      Eigen::RowVectorXd D_row(n_models);
      const double d0 = std::exp(seg(0));
      if (single_D || n_models == 1) {
        D_row.setConstant(d0);
      } else {
        D_row(0) = d0;
        for (size_t d = 0; d < n_del; ++d)
          D_row(1 + d) = active_del[d] ? (d0 * std::exp(seg(1 + d))) : 1.0;
      }
      return D_row;
    };

    // 3. Per-bin negative log-likelihood, score, and noise-aware Expected Fisher block
    auto eval_bin = [&](size_t a, const Eigen::Ref<const Eigen::VectorXd>& seg,
                        Eigen::VectorXd* g_out, Eigen::MatrixXd* H_out, double* n_eff_out) {
      const size_t b = active_bins[a];
      const Eigen::RowVectorXd D_row = make_D_row(seg);
      const double S_curr = std::exp(seg(s_loc));
      double ll_sum = 0.0;

      if (!g_out) {
        for (size_t i : bin_refs[b]) {
          std::complex<double> Fc_tot = Fc_(i, 0) * D_row(0);
          for (size_t j = 1; j < n_models; ++j)
            Fc_tot += Fc_(i, j) * D_row(j);
          const double val = ll_int(Io_(i), sigIo_(i), k_ani_(i), S_curr * eps_(i), std::abs(Fc_tot), c_(i));
          if (std::isfinite(val))
            ll_sum += w_(i) * val;
        }
        return ll_sum;
      }

      g_out->setZero(n_par_bin);
      H_out->setZero(n_par_bin, n_par_bin);
      double n_eff_b = 0.0;
      Eigen::VectorXd v_h(1 + n_del), v_g(1 + n_del);

      for (size_t i : bin_refs[b]) {
        const double w_i = w_(i), eps_i = eps_(i), k_ani_i = k_ani_(i), sigIo_i = sigIo_(i);
        const int c_i = c_(i);
        const double Seps = S_curr * eps_i;
        const double sig1 = sq(k_ani_i) * Seps / sigIo_i;
        if (!(sig1 > 0)) continue;

        std::complex<double> Fc_tot = Fc_(i, 0) * D_row(0);
        for (size_t j = 1; j < n_models; ++j)
          Fc_tot += Fc_(i, j) * D_row(j);
        const std::complex<double> Fc_conj = std::conj(Fc_tot);
        const double Fc_abs = std::abs(Fc_conj);

        const double sqrt_sigIo = std::sqrt(sigIo_i);
        const double to = Io_(i) / sigIo_i - sigIo_i / c_i / sq(k_ani_i) / Seps;
        const double tf = k_ani_i * Fc_abs / sqrt_sigIo;
        const double k_den = c_i == 1 ? 0.0 : -0.5;
        const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
        const bool use_exp2 = det < exp2_threshold;
        const double root_den = find_root(k_den, to, tf, sig1, c_i, det, false, use_exp2);

        const double logj = integ_j(k_den, to, tf, sig1, c_i, false, true, exp2_threshold, h, N, ewmax);
        const double ll_i = (3 - c_i) * std::log(k_ani_i) + (std::log(Seps) + sq(Fc_abs) / Seps) / c_i - logj;
        if (std::isfinite(ll_i))
          ll_sum += w_i * ll_i;

        const double j_ratio_1 = integ_j_ratio(k_den + 1.0, k_den, false, to, tf, sig1, c_i,
                                               root_den, use_exp2, h, N, ewmax) * sigIo_i / sq(k_ani_i);
        const double j_ratio_2 = integ_j_ratio(k_den + 0.5, k_den, true, to, tf, sig1, c_i,
                                               root_den, use_exp2, h, N, ewmax) * sqrt_sigIo / k_ani_i;

        v_h.setZero();
        v_h(0) = Fc_abs;
        if (Fc_abs > 1e-12) {
          v_g.setZero();
          double g0_proj = (Fc_(i, 0) * Fc_conj).real() / Fc_abs * D_row(0);
          for (size_t j = 1; j < n_models; ++j) {
            const double proj = (Fc_(i, j) * Fc_conj).real() / Fc_abs * D_row(j);
            if (single_D) {
              g0_proj += proj;
            } else if (active_del[j - 1]) {
              g0_proj += proj;
              v_g(j) = v_h(j) = proj;
            }
          }
          v_g(0) = g0_proj;
          const double g_Fc = (3 - c_i) * (Fc_abs - j_ratio_2) / Seps;
          g_out->head(1 + n_del) += (w_i * g_Fc) * v_g;
        }
        (*g_out)(s_loc) += w_i * S_curr * ll_int_der1_S(S_curr, Fc_abs, c_i, eps_i, j_ratio_1, j_ratio_2);

        const double sigI_iso2 = sq(sigIo_i / sq(k_ani_i));
        const double sig_var = c_i * (2.0 * sq(Fc_abs) * Seps + sq(Seps));
        const double V = std::max(1e-30, sig_var + sigI_iso2);
        n_eff_b += w_i * (sig_var / V);

        const double W_Fc = 4.0 * sq(Fc_abs) / V;
        const double H_Fc_uS = 2.0 * Fc_abs * Seps / V;
        const double H_uS_uS = sq(Seps) / V + sq(c_i * Fc_abs * Seps) * (2.0 * sq(Fc_abs) + Seps) / sq(V);

        H_out->topLeftCorner(1 + n_del, 1 + n_del).noalias() += (w_i * W_Fc) * (v_h * v_h.transpose());
        H_out->col(s_loc).head(1 + n_del) += (w_i * H_Fc_uS) * v_h;
        H_out->row(s_loc).head(1 + n_del) += (w_i * H_Fc_uS) * v_h.transpose();
        (*H_out)(s_loc, s_loc) += w_i * H_uS_uS;
      }
      *n_eff_out = n_eff_b;
      return ll_sum;
    };

    // 4. Joint damped Fisher-scoring optimization across active bins
    //    Regularize in terms of physical logit(sigma_A^2) = tau_a = 2*u_{0,a} + u_{S,ref,a} - u_{S,a}
    //    and normalized error scale u_{S,a} - u_{S,ref,a}, weighted purely by sigma(I)-free n_eff_sigfree.
    // Baseline lam_pair_tau = 1.0 keeps smooth cross-bin coupling on tau = logit(sigma_A^2),
    // preventing S -> 0 (tau -> +inf, where d(-LL)/d(ln S) = O(S) -> 0) when sigIo is overestimated.
    constexpr double del_pair_w = 10.0, del_anc_w = 0.5, base_lam_pair_tau = 1.0;
    std::vector<double> lam_pair_tau(n_act > 1 ? n_act - 1 : 0, base_lam_pair_tau);
    std::vector<double> lam_pair_S(n_act > 1 ? n_act - 1 : 0, 0.0);
    std::vector<double> lam_mono_tau(n_act > 1 ? n_act - 1 : 0, 0.0);
    for (size_t a = 0; a + 1 < n_act; ++a) {
      const double np = std::min(n_eff_sigfree[a], n_eff_sigfree[a + 1]);
      const size_t b_next = active_bins[a + 1];
      const double s2_next = (s2_bin.size() == n_bins) ? s2_bin[b_next] : 0.0;
      const double tau_thresh = (s2_next > 0.06) ? 25.0 : 12.0;
      if (np < tau_thresh)
        lam_pair_tau[a] = base_lam_pair_tau + 4.0 * sq(1.0 - np / tau_thresh);
      if (np < 12.0)
        lam_pair_S[a] = 4.0 * sq(1.0 - np / 12.0);
      if (s2_next > 0.06 && np < 28.0)
        lam_mono_tau[a] = 16.0 * sq(1.0 - np / 28.0);
    }
    std::vector<double> lam_anc_tau(n_act, 0.0), lam_anc_S(n_act, 0.0);
    for (size_t a = 0; a < n_act; ++a) {
      if (n_eff_sigfree[a] < 12.0) {
        const double f = sq(1.0 - n_eff_sigfree[a] / 12.0);
        lam_anc_tau[a] = 6.0 * f;
        lam_anc_S[a] = 3.0 * f;
      }
    }

    auto eval_reg = [&](const Eigen::VectorXd& xv, Eigen::VectorXd* g_acc, Eigen::MatrixXd* H_acc) {
      double reg = 0.0;
      auto add_anchor = [&](size_t idx, double w_reg, double target) {
        if (!(w_reg > 0.0)) return;
        const double d = xv(idx) - target;
        reg += 0.5 * w_reg * sq(d);
        if (g_acc) {
          (*g_acc)(idx) += w_reg * d;
          (*H_acc)(idx, idx) += w_reg;
        }
      };
      auto add_tau_anchor = [&](size_t a, double w_reg) {
        if (!(w_reg > 0.0)) return;
        const size_t i0 = a * n_par_bin, iS = i0 + s_loc;
        const double tau_cur = 2.0 * xv(i0) - xv(iS);
        const double tau_ini = 2.0 * x_init(i0) - x_init(iS);
        const double d = tau_cur - tau_ini;
        reg += 0.5 * w_reg * sq(d);
        if (g_acc) {
          (*g_acc)(i0) += 2.0 * w_reg * d;
          (*g_acc)(iS) -= w_reg * d;
          (*H_acc)(i0, i0) += 4.0 * w_reg;
          (*H_acc)(iS, iS) += w_reg;
          (*H_acc)(i0, iS) -= 2.0 * w_reg;
          (*H_acc)(iS, i0) -= 2.0 * w_reg;
        }
      };
      auto add_pair = [&](size_t i1, size_t i2, double w_reg, double m1, double m2) {
        if (!(w_reg > 0.0)) return;
        const double d = (xv(i2) - m2) - (xv(i1) - m1);
        reg += 0.5 * w_reg * sq(d);
        if (g_acc) {
          (*g_acc)(i1) -= w_reg * d;
          (*g_acc)(i2) += w_reg * d;
          (*H_acc)(i1, i1) += w_reg;
          (*H_acc)(i2, i2) += w_reg;
          (*H_acc)(i1, i2) -= w_reg;
          (*H_acc)(i2, i1) -= w_reg;
        }
      };
      auto add_tau_pair = [&](size_t a, double w_reg, bool only_if_increasing) {
        if (!(w_reg > 0.0)) return;
        const size_t o1 = a * n_par_bin, o2 = (a + 1) * n_par_bin;
        const double tau1 = 2.0 * xv(o1) + u_S_ref[a] - xv(o1 + s_loc);
        const double tau2 = 2.0 * xv(o2) + u_S_ref[a + 1] - xv(o2 + s_loc);
        const double d = tau2 - tau1;
        if (only_if_increasing && d <= 0.0) return;
        reg += 0.5 * w_reg * sq(d);
        if (g_acc) {
          const size_t idx[4] = {o1, o1 + s_loc, o2, o2 + s_loc};
          const double coef[4] = {-2.0, 1.0, 2.0, -1.0};
          for (int k = 0; k < 4; ++k) {
            (*g_acc)(idx[k]) += w_reg * d * coef[k];
            for (int m = 0; m < 4; ++m)
              (*H_acc)(idx[k], idx[m]) += w_reg * coef[k] * coef[m];
          }
        }
      };

      for (size_t a = 0; a < n_act; ++a) {
        const size_t off = a * n_par_bin;
        add_tau_anchor(a, lam_anc_tau[a]);
        add_anchor(off + s_loc, lam_anc_S[a], x_init(off + s_loc));
        for (size_t d = 0; d < n_del; ++d) {
          if (active_del[d])
            add_anchor(off + 1 + d, del_anc_w, (d == n_del - 1) ? mu_delta[a] : 0.0);
          else if (H_acc)
            (*H_acc)(off + 1 + d, off + 1 + d) += 1.0;
        }
      }
      for (size_t a = 0; a + 1 < n_act; ++a) {
        const size_t o1 = a * n_par_bin, o2 = (a + 1) * n_par_bin;
        add_tau_pair(a, lam_pair_tau[a], false);
        add_tau_pair(a, lam_mono_tau[a], true);
        add_pair(o1 + s_loc, o2 + s_loc, lam_pair_S[a], u_S_ref[a], u_S_ref[a + 1]);
        for (size_t d = 0; d < n_del; ++d) {
          if (!active_del[d]) continue;
          const double m1 = (d == n_del - 1) ? mu_delta[a] : 0.0;
          const double m2 = (d == n_del - 1) ? mu_delta[a + 1] : 0.0;
          add_pair(o1 + 1 + d, o2 + 1 + d, del_pair_w, m1, m2);
        }
      }
      return reg;
    };

    for (int cyc = 0; cyc < max_cyc; ++cyc) {
      Eigen::VectorXd G = Eigen::VectorXd::Zero(dim);
      Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dim, dim);
      std::vector<double> n_eff(n_act, 0.0);
      double base_ll = 0.0;

      for (size_t a = 0; a < n_act; ++a) {
        const size_t off = a * n_par_bin;
        Eigen::VectorXd g_b;
        Eigen::MatrixXd H_b;
        base_ll += eval_bin(a, x.segment(off, n_par_bin), &g_b, &H_b, &n_eff[a]);
        G.segment(off, n_par_bin) = g_b;
        H.block(off, off, n_par_bin, n_par_bin) = H_b;
      }
      H.diagonal().array() += 1e-5;

      const double f0 = base_ll + eval_reg(x, &G, &H);

      Eigen::VectorXd step = -H.ldlt().solve(G);
      if (G.dot(step) >= 0.0)
        step = -G.cwiseQuotient(H.diagonal().cwiseMax(1e-3));
      const double max_raw = step.cwiseAbs().maxCoeff();
      if (!std::isfinite(max_raw) || max_raw < 1e-4)
        break;
      if (max_raw > 1.5)
        step *= 1.5 / max_raw;

      bool accepted = false;
      double used_alpha = 0.0;
      for (double alpha : {1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125}) {
        const Eigen::VectorXd x_try = (x + alpha * step).cwiseMax(x_min).cwiseMin(x_max);
        double ll_try = 0.0;
        for (size_t a = 0; a < n_act; ++a)
          ll_try += eval_bin(a, x_try.segment(a * n_par_bin, n_par_bin), nullptr, nullptr, nullptr);
        const double f_try = ll_try + eval_reg(x_try, nullptr, nullptr);
        if (std::isfinite(f_try) && f_try <= f0 + 1e-9 * (std::abs(f0) + 1.0)) {
          x = x_try;
          accepted = true;
          used_alpha = alpha;
          if (std::abs(f0 - f_try) <= 1e-6 * std::max(1.0, std::abs(f0)) && used_alpha * max_raw < 1e-3)
            cyc = max_cyc;
          break;
        }
      }
      if (!accepted || used_alpha * max_raw < 1e-4)
        break;
    }

    for (size_t a = 0; a < n_act; ++a) {
      const size_t b = active_bins[a];
      const auto seg = x.segment(a * n_par_bin, n_par_bin);
      const Eigen::RowVectorXd D_row = make_D_row(seg);
      for (size_t j = 0; j < n_models; ++j)
        DS(b, j) = D_row(j);
      DS(b, n_models) = std::exp(seg(s_loc));
    }
    return ret;
  }
};

void add_intensity(nb::module_& m) {
  m.def("integ_J", [](double k, np_array<const double> to, np_array<const double> tf, np_array<const double> sig1, int c, bool l, bool return_log,
                      double exp2_threshold, double h, int N, double ewmax) {
    auto to_ = to.view();
    auto tf_ = tf.view();
    auto sig1_ = sig1.view();
    size_t len = to_.shape(0);
    if (len != tf_.shape(0) || len != sig1_.shape(0))
      throw std::runtime_error("integ_j: shape mismatch");
    auto ret = make_numpy_array<double>({len});
    double* retp = ret.data();
    for (size_t i = 0; i < len; ++i)
      retp[i] = integ_j(k, to_(i), tf_(i), sig1_(i), c, l, return_log, exp2_threshold, h, N, ewmax);
    return ret;
  },
        nb::arg("k"), nb::arg("to"), nb::arg("tf"), nb::arg("sig1"), nb::arg("c"), nb::arg("l"), nb::arg("return_log"),
        nb::arg("exp2_threshold")=10, nb::arg("h")=0.5, nb::arg("N")=200, nb::arg("ewmax")=20.);
  m.def("integ_J_ratio", [](np_array<const double> k_num, np_array<const double> k_den, bool l, np_array<const double> to, np_array<const double> tf,
                            np_array<const double> sig1, np_array<const int> c, np_array<const double> root_den, np_array<const bool> use_exp2,
                            double h, int N, double ewmax, bool use_shortcut) {
    auto k_num_ = k_num.view();
    auto k_den_ = k_den.view();
    auto to_ = to.view();
    auto tf_ = tf.view();
    auto sig1_ = sig1.view();
    auto c_ = c.view();
    auto root_ = root_den.view();
    auto use_exp2_ = use_exp2.view();
    size_t len = to_.shape(0);
    if (len != k_num_.shape(0) || len != k_den_.shape(0) || len != tf_.shape(0) ||
        len != sig1_.shape(0) || len != c_.shape(0) || len != root_.shape(0) || len != use_exp2_.shape(0))
      throw std::runtime_error("integ_j_ratio: shape mismatch");
    auto ret = make_numpy_array<double>({len});
    double* retp = ret.data();
    for (size_t i = 0; i < len; ++i)
      retp[i] = integ_j_ratio(k_num_(i), k_den_(i), l, to_(i), tf_(i), sig1_(i), c_(i), root_(i), use_exp2_(i), h, N, ewmax, use_shortcut);
    return ret;
  },
        nb::arg("k_num"), nb::arg("k_den"), nb::arg("l"), nb::arg("to"), nb::arg("tf"),
        nb::arg("sig1"), nb::arg("c"), nb::arg("root_den"), nb::arg("use_exp2"),
        nb::arg("h")=0.5, nb::arg("N")=200, nb::arg("ewmax")=20., nb::arg("use_shortcut")=false);
  nb::class_<IntensityIntegrator>(m, "IntensityIntegrator")
    .def(nb::init<>())
    .def_rw("h", &IntensityIntegrator::h)
    .def_rw("N", &IntensityIntegrator::N)
    .def_rw("ewmax", &IntensityIntegrator::ewmax)
    .def_rw("exp2_threshold", &IntensityIntegrator::exp2_threshold)
    .def("ll_int", [](const IntensityIntegrator& self, np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                      np_array<const double> S, np_array<const double> Fc, np_array<const int> c, np_array<const double> w) {
      auto Io_ = Io.view();
      auto sigIo_ = sigIo.view();
      auto k_ani_ = k_ani.view();
      auto S_ = S.view();
      auto Fc_ = Fc.view();
      auto c_ = c.view();
      auto w_ = w.view();
      size_t len = Io_.shape(0);
      if (len != sigIo_.shape(0) || len != k_ani_.shape(0) || len != S_.shape(0) || len != Fc_.shape(0) || len != c_.shape(0)
          || len != w_.shape(0))
        throw std::runtime_error("ll_int: shape mismatch");
      auto ret = make_numpy_array<double>({len});
      double* retp = ret.data();
      for (size_t i = 0; i < len; ++i)
        retp[i] = w_(i) * self.ll_int(Io_(i), sigIo_(i), k_ani_(i), S_(i), Fc_(i), c_(i));
      return ret;
    },
         nb::arg("Io"), nb::arg("sigIo"), nb::arg("k_ani"), nb::arg("S"), nb::arg("Fc"), nb::arg("c"), nb::arg("w"))
    .def("expected_F", [](const IntensityIntegrator& self, np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                          np_array<const double> S, np_array<const double> Fc, np_array<const int> c) {
      auto Io_ = Io.view();
      auto sigIo_ = sigIo.view();
      auto k_ani_ = k_ani.view();
      auto S_ = S.view(); // including epsilon
      auto Fc_ = Fc.view();
      auto c_ = c.view();
      size_t len = Io_.shape(0);
      if (len != sigIo_.shape(0) || len != k_ani_.shape(0) || len != S_.shape(0) || len != Fc_.shape(0) || len != c_.shape(0))
        throw std::runtime_error("expected_F: shape mismatch");
      auto ret_f = make_numpy_array<double>({len}); // <F>
      auto ret_m = make_numpy_array<double>({len}); // FOM proxy
      double *retp1 = ret_f.data(), *retp2 = ret_m.data();
      for (size_t i = 0; i < len; ++i) {
        if (std::isnan(Io_(i))) {
          retp1[i] = retp2[i] = NAN;
          continue;
        }
        const double k_den = c_(i) == 1 ? 0. : -0.5;
        const double to = Io_(i) / sigIo_(i) - sigIo_(i) / c_(i) / sq(k_ani_(i)) / S_(i);
        const double sqrt_sigIo = std::sqrt(sigIo_(i));
        const double tf = k_ani_(i) * Fc_(i) / sqrt_sigIo;
        const double sig1 = sq(k_ani_(i)) * S_(i) / sigIo_(i);
        const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
        const bool use_exp2 = det < self.exp2_threshold;
        const double root_den = find_root(k_den, to, tf, sig1, c_(i), det, false, use_exp2);

        const double r_1 = integ_j_ratio(k_den + 0.5, k_den, true, to, tf, sig1, c_(i), root_den, use_exp2, self.h, self.N, self.ewmax);
        const double r_2 = integ_j_ratio(k_den + 0.5, k_den, false, to, tf, sig1, c_(i), root_den, use_exp2, self.h, self.N, self.ewmax);
        retp1[i] = r_1 * std::sqrt(sigIo_(i)) / k_ani_(i);
        retp2[i] = r_1 / r_2; // should we calculate J(k_den+0.5, 1) / J(k_den+0.5, 0) directly?
      }
      return nb::make_tuple(ret_f, ret_m);
    },
         nb::arg("Io"), nb::arg("sigIo"), nb::arg("k_ani"), nb::arg("S"), nb::arg("Fc"), nb::arg("c"))
    .def("fw", [](const IntensityIntegrator& self, np_array<const double> Io, np_array<const double> sigIo, np_array<const double> k_ani,
                  np_array<const double> S0, np_array<const int> c) {
      auto Io_ = Io.view();
      auto sigIo_ = sigIo.view();
      auto k_ani_ = k_ani.view();
      auto S0_ = S0.view(); // should include epsilon
      auto c_ = c.view();
      size_t len = Io_.shape(0);
      if (len != sigIo_.shape(0) || len != k_ani_.shape(0) || len != S0_.shape(0) || len != c_.shape(0))
        throw std::runtime_error("fw: shape mismatch");
      auto ret_f = make_numpy_array<double>({len}); // <|F|>
      auto ret_f2 = make_numpy_array<double>({len}); // <|F|^2>
      double *retp1 = ret_f.data(), *retp2 = ret_f2.data();
      for (size_t i = 0; i < len; ++i) {
        if (std::isnan(Io_(i))) {
          retp1[i] = retp2[i] = NAN;
          continue;
        }
        const double k_den = c_(i) == 1 ? 0. : -0.5;
        const double to = Io_(i) / sigIo_(i) - sigIo_(i) / c_(i) / sq(k_ani_(i)) / S0_(i);
        const double sqrt_sigIo = std::sqrt(sigIo_(i));
        const double det = std::sqrt(0.5 * x_plus_sqrt_xsq_plus_y(to, 2 * (2 * k_den + 1)));
        const bool use_exp2 = det < self.exp2_threshold;
        // tf == 0 and sig1 doesn't matter
        const double root_den = find_root(k_den, to, 0.0, 1.0, c_(i), det, false, use_exp2);

        retp1[i] = integ_j_ratio(k_den + 0.5, k_den, false, to, 0.0, 1.0, c_(i), root_den, use_exp2, self.h, self.N, self.ewmax);
        retp1[i] *= std::sqrt(sigIo_(i));
        retp2[i] = integ_j_ratio(k_den + 1.0, k_den, false, to, 0.0, 1.0, c_(i), root_den, use_exp2, self.h, self.N, self.ewmax);
        retp2[i] *= sigIo_(i);
      }
      return nb::make_tuple(ret_f, ret_f2);
    })
    .def("ll_int_der1_DS", &IntensityIntegrator::ll_int_der1_params_py<true>)
    .def("ll_int_der1_ani", &IntensityIntegrator::ll_int_der1_params_py<false>)
    .def("find_ll_int_S_from_current_estimates", &IntensityIntegrator::find_ll_int_S_from_current_estimates_py)
    .def("ll_int_der_fc", &IntensityIntegrator::ll_int_der_fc_py)
    .def("ll_int_der12_fc", &IntensityIntegrator::ll_int_der12_fc_py)
    .def("ll_int_fw_der1_S", &IntensityIntegrator::ll_int_fw_der1_params_py<true>)
    .def("ll_int_fw_der1_ani", &IntensityIntegrator::ll_int_fw_der1_params_py<false>)
    .def("ll_refine_D_S", &IntensityIntegrator::ll_refine_D_S_py,
         nb::arg("Io"), nb::arg("sigIo"), nb::arg("k_ani"), nb::arg("S"), nb::arg("Fc"), nb::arg("D"),
         nb::arg("c"), nb::arg("eps"), nb::arg("w"), nb::arg("bin"), nb::arg("max_cyc"), nb::arg("single_D"),
         nb::arg("s2_bin") = std::vector<double>{})
    ;
  m.def("lambertw", &lambertw::lambertw);
  m.def("find_root", &find_root);
  m.def("f1_orig2", &f1_orig2);
  m.def("f1_orig2_der1", &f1_orig2_der1);
  m.def("f1_orig2_der2", &f1_orig2_der2);
  m.def("f1_exp2", &f1_exp2);
  m.def("f1_exp2_der1", &f1_exp2_der1);
  m.def("f1_exp2_der2", &f1_exp2_der2);
}
