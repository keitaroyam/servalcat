// Author: "Keitaro Yamashita, Garib N. Murshudov"
// MRC Laboratory of Molecular Biology

#ifndef SERVALCAT_REFINE_LL_HPP_
#define SERVALCAT_REFINE_LL_HPP_

#include "../math.hpp"
#include "params.hpp"
#include "geom.hpp"
#include <memory>
#include <vector>
#include <gemmi/grid.hpp>
#include <gemmi/it92.hpp>
#include <gemmi/neutron92.hpp>
#include <gemmi/c4322.hpp> // CustomCoef
#include <gemmi/dencalc.hpp>
#include <gemmi/addends.hpp>
#include <Eigen/Sparse>

namespace servalcat {

// from Refmac subroutine SMOOTH_GAUSS_D in extra_eigen.f
std::pair<double, std::vector<double>> smooth_gauss_d(double kernel_width,
                                                      const std::vector<double> &x_points,
                                                      const std::vector<double> &y_points,
                                                      double x_current) {
  assert(x_points.size() == y_points.size());
  const int n_points = x_points.size();
  if (n_points == 1)
    return std::make_pair(y_points[0], std::vector<double>(1, 1.));

  const double kernel_width2 = kernel_width * kernel_width * 2.0;

  // return values
  double y_current = 0;
  std::vector<double> y_derivs(n_points);

  if (x_current <= x_points.back() && x_current >= x_points.front()) {
    double an = 0.0;
    double fn = 0.0;
    double dx = 0, dx0 = 1.0, dx1 = 0;
    for (int i = 0; i < n_points; ++i) {
      dx = sq(x_current - x_points[i]) / kernel_width2;
      dx0 = std::min(std::abs(dx), dx0);
    }
    for (int i = 0; i < n_points; ++i) {
      dx = sq(x_current - x_points[i]) / kernel_width2;
      dx1 = dx - dx0;
      if (dx1 <= 120.0) {
        const double expdx = std::exp(-dx1);
        an += expdx;
        fn += y_points[i] * expdx;
        y_derivs[i] = expdx;
      }
    }
    if (an <= 0.0)
      gemmi::fail("===> Error in smooth gauss. Width might be too small: 1",
                  std::to_string(n_points), " ", std::to_string(kernel_width), " ",
                  std::to_string(dx), " ", std::to_string(dx0), " ", std::to_string(dx1));

    y_current = fn / an;

    // calculate derivatives
    for (int i = 0; i < n_points; ++i) {
      const double dx = sq(x_current - x_points[i]) / kernel_width2;
      const double dx1 = dx - dx0;
      if (dx1 <= 120.0)
        y_derivs[i] /= an;
      else
        y_derivs[i] = 0.0;
    }
  } else if (x_current > x_points.back()) {
    const double dx1 = sq(x_current - x_points.back()) / kernel_width2;
    double an = 1.0;
    double fn = y_points.back();
    double dx;
    y_derivs.back() = 1.0;
    for (int i = 0; i < n_points-1; ++i) {
      dx = sq(x_current - x_points[i]) / kernel_width2 - dx1;
      if (dx <= 120.0) {
        const double expdx = std::exp(-dx);
        an += expdx;
        fn += y_points[i] * expdx;
        y_derivs[i] = expdx;
      }
    }
    if (an <= 0.0)
      gemmi::fail("===> Error in smooth gauss. Width might be too small: 2 ",
                  std::to_string(n_points), " ", std::to_string(kernel_width), " ",
                  std::to_string(dx));

    y_current = fn / an;

    // calculate derivatives
    for (int i = 0; i < n_points; ++i) {
      const double dx = sq(x_current - x_points[i]) / kernel_width2 - dx1;
      if (dx <= 120.0)
        y_derivs[i] /= an;
      else
        y_derivs[i] = 0.0;
    }
  } else if (x_current < x_points.front()) {
    const double dx1 = sq(x_current-x_points.front()) / kernel_width2;
    double an = 1.0;
    double fn = y_points.front();
    double dx = 0;
    y_derivs[0] = 1.0;
    for (int i = 1; i < n_points; ++i) {
      dx = sq(x_current - x_points[i]) / kernel_width2 - dx1;
      if (dx <= 120.0) {
        const double expdx = std::exp(-dx);
        an += expdx;
        fn += y_points[i]*expdx;
        y_derivs[i] = expdx;
      }
    }
    if (an <= 0.0)
      gemmi::fail("===> Error in smooth gauss. Width might be too small: 3 ",
                  std::to_string(n_points), " ", std::to_string(kernel_width), " ",
                  std::to_string(dx));

    y_current = fn/an;

    // calculate derivatives
    for (int i = 0; i < n_points; ++i) {
      const double dx = sq(x_current - x_points[i]) / kernel_width2 - dx1;
      if (dx <= 120.0)
        y_derivs[i] /= an;
      else
        y_derivs[i] = 0.0;
    }
  }
  return std::make_pair(y_current, y_derivs);
}

struct TableS3 {
  double s_min, s_max;
  double delta_s3;
  int n_points;
  std::vector<double> s3_values;
  std::vector<double> y_values;
  int maxbin = 500;
  TableS3(double d_min, double d_max) {
    s_min = 1. / d_max;
    s_max = 1. / d_min;
    const double smax3 = s_max*s_max*s_max, smin3 = s_min*s_min*s_min;
    delta_s3 = 0.0005;
    n_points = (int) ((smax3 - smin3) / delta_s3);
    n_points = std::max(20, std::min(2000, n_points));
    delta_s3 = (smax3 - smin3) / n_points;
    s3_values.reserve(n_points+1);
    y_values.reserve(n_points+1);
    for (int i = 0; i <= n_points; ++i)
      s3_values.push_back(smin3 + i * delta_s3);
  }

  // From Refmac SUBROUTINE D2DA_RADIAL_BIN in hkon_secder_tch.f
  void make_table(const std::vector<double> &svals, const std::vector<double> &yvals) {
    assert(svals.size() == yvals.size());

    // define bin
    const double smax_ml = *std::max_element(svals.begin(), svals.end()) * 1.0001;
    const double smin_ml = *std::min_element(svals.begin(), svals.end()) * 0.9999;
    const double smin_ml3 = smin_ml * smin_ml * smin_ml;
    const double smax_ml3 = smax_ml * smax_ml * smax_ml;

    // from Refmac SUBROUTINE DEFINE_BINS_FOR_ML in oppro_allocate.f
    const double binsize_ml = 0.0005;
    int nbin_ml =  std::max(1, std::min(maxbin,
                                        (int)((smax_ml*smax_ml - smin_ml*smin_ml)/binsize_ml)+1
                                        ));
    int nbin_rad = nbin_ml;
    const double ds3 = (smax_ml3 - smin_ml3) / nbin_rad;

    std::vector<double> smeanb_rad(nbin_rad+1);
    for (int i = 0; i <= nbin_rad; ++i)
      smeanb_rad[i] = smin_ml3 + i * ds3;

    std::vector<double> sec_der_bin(nbin_rad+1);
    std::vector<int> nref_sec_bin(nbin_rad+1);
    for (size_t i = 0; i < svals.size(); ++i) {
      const double s = svals[i];
      const int ibin = std::upper_bound(smeanb_rad.begin(), smeanb_rad.end(), s*s*s) - smeanb_rad.begin() - 1;
      // int ibin;
      // for (int j = 0; j < nbin_rad; ++j)
      //   if (s3 > smeanb_rad[j] && s3 <= smeanb_rad[j+1]) {
      //     ibin = j;
      //     int ibin2 = std::upper_bound(smeanb_rad.begin(), smeanb_rad.end(), s*s*s) - smeanb_rad.begin();
      //     std::cout << "ibin= " << j << " diff= " << ibin2-j << "\n";
      //     break;
      //   }

      sec_der_bin[ibin] += yvals[i];
      nref_sec_bin[ibin] += 1;
    }

    for (int i = 0; i < nbin_rad; ++i)
      if (sec_der_bin[i] > 0 && nref_sec_bin[i] > 0)
        sec_der_bin[i] = std::log(sec_der_bin[i] / nref_sec_bin[i]);
      else
        nref_sec_bin[i] = 0;

    // sort out bins with no (usable) reflections
    for (int i = 1; i < nbin_rad; ++i)
      if (nref_sec_bin[i] <= 0 && nref_sec_bin[i-1] > 0)
        sec_der_bin[i] = sec_der_bin[i-1];
    for (int i = nbin_rad-2; i >= 0; --i)
      if (nref_sec_bin[i] <= 0 && nref_sec_bin[i+1] > 0)
        sec_der_bin[i] = sec_der_bin[i+1];

    // Start refining parameters of smoothining function
    double tmp1 = sec_der_bin[0];
    sec_der_bin[nbin_rad] = sec_der_bin[nbin_rad-1];
    for (int i = 1; i < nbin_rad; ++i) {
      double tmp2 = sec_der_bin[i];
      sec_der_bin[i] = (tmp1 + tmp2)/2.0;
      tmp1 = tmp2;
    }

    // TODO smooth curve here?

    const double kernel_g_rad = (smeanb_rad[1] - smeanb_rad[0]) / 2.0;
    for (int i = 0; i <= n_points; ++i) {
      const double yval = smooth_gauss_d(kernel_g_rad, smeanb_rad, sec_der_bin, s3_values[i]).first;
      y_values.push_back(std::exp(yval));
    }
  }

  double get_value(double s) const {
    const double s3 = s*s*s;
    const int i =  std::max(0, std::min(n_points,
                                        (int)std::round((s3 - s3_values.front()) / delta_s3)));
    return y_values[i];
  }
};

// Regularized spherical Bessel functions j_l(y) / y^l for l = 0..4.
// Uses a 10-term Horner series in y^2 for |y| < 1 (error < 5e-15) and
// stable upward recurrence for |y| >= 1.
inline std::array<double, 5> regularized_j_bessel(double y) {
  constexpr auto coeffs = []() {
    std::array<std::array<double, 10>, 5> c{};
    constexpr double dfac[5] = {1., 3., 15., 105., 945.};
    for (int l = 0; l < 5; ++l) {
      c[l][0] = 1. / dfac[l];
      for (int n = 1; n < 10; ++n)
        c[l][n] = -c[l][n - 1] / (2. * n * (2 * l + 2 * n + 1));
    }
    return c;
  }();
  std::array<double, 5> out{};
  if (std::abs(y) < 1.) {
    const double y2 = y * y;
    for (int l = 0; l < 5; ++l) {
      double val = 0.;
      for (int n = 9; n >= 0; --n)
        val = val * y2 + coeffs[l][n];
      out[l] = val;
    }
  } else {
    const double inv_y = 1. / y;
    const double inv_y2 = inv_y * inv_y;
    const double j0 = std::sin(y) * inv_y;
    const double jt1 = (j0 - std::cos(y)) * inv_y2;
    const double jt2 = (3. * jt1 - j0) * inv_y2;
    const double jt3 = (5. * jt2 - jt1) * inv_y2;
    const double jt4 = (7. * jt3 - jt2) * inv_y2;
    out = {j0, jt1, jt2, jt3, jt4};
  }
  return out;
}

struct LL{
  const gemmi::Model *model_ptr = nullptr;
  gemmi::UnitCell cell;
  const gemmi::SpaceGroup *sg;
  std::vector<gemmi::Transform> ncs;
  bool mott_bethe;
  std::shared_ptr<RefineParams> params;
  gemmi::Addends addends;
  // table (distances x b values)
  std::vector<double> table_bs;
  std::vector<std::vector<double>> pp1; // for x-x diagonal
  std::vector<std::vector<double>> bb;  // for B-B diagonal
  std::vector<std::vector<double>> aa; // for B-B diagonal, aniso
  std::vector<std::vector<double>> qq; // for q-q diagonal
  std::vector<std::vector<double>> qb; // for q-B
  std::vector<double> vn; // first derivatives
  std::vector<double> am; // second derivative sparse matrix

  struct NonDiagTables {
    int n_d = 0;
    int n_b = 0;
    double d_step = 0.;
    double b_min = 0.;
    double b_step = 0.;
    double d_max_active = 0.;
    // Flat row-major (n_d x n_b) master radial tables T_{l,p}(D, B)
    std::vector<double> T00, T02, T04, T12, T14, T24, T36, T48;
    // Per-(B_iso1 + B_iso2) distance cutoffs indexed by floor((B1+B2)/b_cut_step)
    double b_cut_step = 2.;
    std::vector<double> d_cut_xx, d_cut_bb, d_cut_qq, d_cut_max;
    void clear() { *this = NonDiagTables{}; }
  } nd_tables;
  Eigen::SparseMatrix<double> nondiag_spmat;

  LL(const gemmi::Structure &st, std::shared_ptr<RefineParams> params, bool mott_bethe, const gemmi::Addends *addends_)
    : model_ptr(&st.first_model()), cell(st.cell), sg(st.find_spacegroup()), params(params), mott_bethe(mott_bethe) {
    set_ncs({});
    if (addends_ != nullptr)
      addends = *addends_;
  }
  void set_ncs(const std::vector<gemmi::Transform> &trs) {
    ncs.clear();
    ncs.push_back(gemmi::Transform()); // make sure first is the identity op
    for (const auto &tr : trs)
      if (!tr.is_identity())
        ncs.push_back(tr);
  }
  // FFT-based gradient calculation: Murshudov et al. (1997) 10.1107/S0907444996012255
  // if cryo-EM SPA, den is the Fourier transform of (dLL/dAc-i dLL/dBc)*mott_bethe_factor/s^2
  // When b_add is given, den must have been sharpened
  template <typename Table, bool is_neutron=false>
  void calc_grad(gemmi::Grid<float> &den, double b_add) { // needs <double>?
    const size_t n_atoms = params->atoms.size();
    using CoefType = typename Table::Coef;
    if (params->is_refined(RefineParams::Type::D) && !is_neutron)
      gemmi::fail("Deuterium fraction refinement only works for neutron data.");
    const double d_minus_h = [&]() {
      if constexpr (is_neutron)
        return Table::get_(gemmi::El::D) - Table::get_(gemmi::El::H);
      return 1.; // never used
    }();
    vn.assign(params->n_params(), 0.);
    for (size_t i = 0; i < n_atoms; ++i) {
      const gemmi::Atom &atom = *params->atoms[i];
      if (!params->is_atom_refined(i)) continue;
      if (params->is_atom_excluded_ll(i)) continue;
      const gemmi::Element &el = atom.element;
      const double neutron_h_f_correction = [&](){
        if constexpr (is_neutron)
          if (atom.is_hydrogen())
            return (atom.fraction * Table::get_(gemmi::El::D) + (1 - atom.fraction) * Table::get_(gemmi::El::H)) / d_minus_h;
        return 1.;
      }();
      const auto coef = [&](){
        if constexpr (is_neutron)
          if (atom.is_hydrogen())
            return CoefType{{d_minus_h}}; // corrected later
        return Table::get(el, atom.charge, atom.serial);
      }();
      using precal_aniso_t = decltype(coef.precalculate_density_aniso_b(gemmi::SMat33<double>()));
      const int pos_x = params->get_pos_vec_ll(i, RefineParams::Type::X);
      const int pos_b = params->get_pos_vec_ll(i, RefineParams::Type::B);
      const int pos_q = params->get_pos_vec_ll(i, RefineParams::Type::Q);
      const int pos_d = params->get_pos_vec_ll(i, RefineParams::Type::D);
      const bool has_aniso = atom.aniso.nonzero();
      const int adp_mode = pos_b >= 0 ? (params->aniso ? 2 : 1) : 0;
      if (adp_mode == 1 && has_aniso) gemmi::fail("bad adp_mode");
      for (const gemmi::Transform &tr : ncs) { //TODO to use cell images?
        const gemmi::Fractional fpos = cell.fractionalize(gemmi::Position(tr.apply(atom.pos)));
        const gemmi::SMat33<double> b_aniso = atom.aniso.scaled(gemmi::u_to_b()).added_kI(b_add).transformed_by(tr.mat);
        double b_max = atom.b_iso + b_add;
        if (has_aniso) {
          const auto eig = b_aniso.calculate_eigenvalues();
          b_max = std::max(std::max(eig[0], eig[1]), eig[2]);
        }
        const auto precal = coef.precalculate_density_iso(b_max,
                                                          mott_bethe ? -el.atomic_number() : addends.get(el));
        const precal_aniso_t precal_aniso = has_aniso ? coef.precalculate_density_aniso_b(b_aniso,
                                                                                          mott_bethe ? -el.atomic_number() : addends.get(el))
          : precal_aniso_t();

        // DensityCalculator::estimate_radius() in gemmi/dencalc.hpp
        const double radius = is_neutron ? std::sqrt(std::log(1e-7 / std::abs(precal.a[0])) / precal.b[0])
                                         : gemmi::determine_cutoff_radius(gemmi::it92_radius_approx(b_max),
                                                                          precal, 1e-7); // TODO cutoff?
        const int N = sizeof(precal.a) / sizeof(precal.a[0]);
        const int du = (int) std::ceil(radius / den.spacing[0]);
        const int dv = (int) std::ceil(radius / den.spacing[1]);
        const int dw = (int) std::ceil(radius / den.spacing[2]);
        gemmi::Position gx;
        double gb = 0.;
        double gb_aniso[6] = {0,0,0,0,0,0};
        double gq = 0.;
        den.template use_points_in_box<true>(fpos, du, dv, dw,
                                             [&](float& point, double r2, const gemmi::Position& delta, int, int, int) {
                                               if (point == 0) return;
                                               if (!has_aniso) { // isotropic
                                                 double for_x = 0., for_b = 0., for_q = 0.;
                                                 for (int j = 0; j < N; ++j) {
                                                   double tmp = precal.a[j] * std::exp(precal.b[j] * r2);
                                                   if (pos_q >= 0 || pos_d >= 0) for_q += tmp;
                                                   tmp *= precal.b[j];
                                                   for_x += tmp;
                                                   if (adp_mode == 1) for_b += tmp * (1.5 + r2 * precal.b[j]);
                                                 }
                                                 gx += for_x * 2 * delta * point;
                                                 if (adp_mode == 1) gb += for_b * point;
                                                 if (pos_q >= 0 || pos_d >= 0) gq += for_q * point;
                                               } else { // anisotropic
                                                 for (int j = 0; j < N; ++j) {
                                                   const double tmp = precal_aniso.a[j] * std::exp(precal_aniso.b[j].r_u_r(delta));
                                                   const auto tmp2 = precal_aniso.b[j].multiply(delta); // -4pi^2 * (B+b)^-1 . delta
                                                   gx += 2 * tmp * gemmi::Position(tmp2) * point;
                                                   if (adp_mode == 2) {
                                                     // d/dp |B| = |B| B^-T
                                                     const auto tmp3 = precal_aniso.b[j].scaled(0.5 * tmp * point).elements_pdb();
                                                     // d/dp r^T B^-1 r = ..
                                                     gb_aniso[0] += tmp3[0] + tmp2.x * tmp2.x * tmp * point;
                                                     gb_aniso[1] += tmp3[1] + tmp2.y * tmp2.y * tmp * point;
                                                     gb_aniso[2] += tmp3[2] + tmp2.z * tmp2.z * tmp * point;
                                                     gb_aniso[3] += 2 * tmp3[3] + 2 * tmp2.x * tmp2.y * tmp * point;
                                                     gb_aniso[4] += 2 * tmp3[4] + 2 * tmp2.x * tmp2.z * tmp * point;
                                                     gb_aniso[5] += 2 * tmp3[5] + 2 * tmp2.y * tmp2.z * tmp * point;
                                                   }
                                                   if (pos_q >= 0 || pos_d >= 0)
                                                     gq += tmp * point;
                                                 }
                                               }
                                             }, false /* fail_on_too_large_radius */,
                                             radius);
        gx *= atom.occ * neutron_h_f_correction;
        if (adp_mode == 1)
          gb *= atom.occ * 0.25 / sq(gemmi::pi()) * neutron_h_f_correction;
        else if (adp_mode == 2)
          for (int i = 0; i < 6; ++i)
            gb_aniso[i] *= atom.occ * 0.25 / sq(gemmi::pi()) * neutron_h_f_correction;

        if (pos_x >= 0) {
          const auto gx2 = tr.mat.transpose().multiply(gx);
          vn[pos_x  ] += gx2.x;
          vn[pos_x+1] += gx2.y;
          vn[pos_x+2] += gx2.z;
        }
        if (adp_mode == 1)
          vn[pos_b] += gb;
        else if (adp_mode == 2) { // added as B (not U)
          for (int j = 0; j < 6; ++j) {
            const auto m = gemmi::SMat33<double>({double(j==0), double(j==1), double(j==2), double(j==3), double(j==4), double(j==5)}).transformed_by(tr.mat);
            vn[pos_b + j] += (gb_aniso[0] * m.u11 + gb_aniso[1] * m.u22 + gb_aniso[2] * m.u33 +
                              gb_aniso[3] * m.u12 + gb_aniso[4] * m.u13 + gb_aniso[5] * m.u23);
          }
        }
        if (pos_q >= 0)
          vn[pos_q] += gq * neutron_h_f_correction;
        if (pos_d >= 0)
          vn[pos_d] += gq * atom.occ;
      }
    }
    for (auto &v : vn) // to match scale of hessian
      v *= (mott_bethe ? -1 : 1) / (double) ncs.size();
  }

  /*
  void add_fisher_diagonal_naive(const Vec3 &svec, double d2ll) {
    // TODO symmetry
    // TODO aniso
    const double s2 = svec.length_sq();
    for (size_t i = 0; i < atoms.size(); ++i) {
      const gemmi::Atom &atom = *atoms[i];
      const auto coef = IT92<double>::get(atom.element); // as Table::?
      const double f = (atom.element.atomic_number() - coef.calculate_sf(s2/4))/s2; // only for mott_bethe
      const double w = atom.occ*atom.occ*f*f*std::exp(-atom.b_iso*s2/2)*d2ll * 4 * gemmi::pi()*gemmi::pi();
      const int ipos = i*6;
      for (int sign = 0; sign < 2; ++sign) { // Friedel pair
        const Vec3 s = sign ? -svec : svec;
        am[ipos]   += w * s.x * s.x;
        am[ipos+1] += w * s.y * s.y;
        am[ipos+2] += w * s.z * s.z;
        am[ipos+3] += w * s.y * s.x;
        am[ipos+4] += w * s.z * s.x;
        am[ipos+5] += w * s.z * s.y;
      }
    }
  }
  */

  template <typename Table>
  double b_sf_max() const {
    double ret = 0.;
    for (auto atom : params->atoms) {
      const auto &coef = Table::get(atom->element, atom->charge, atom->serial);
      for (int i = 0; i < Table::Coef::ncoeffs; ++i)
        if (coef.b(i) > ret)
          ret = coef.b(i);
    }
    return ret;
  }
  static std::pair<double, double> atom_min_max_b(const gemmi::Atom &atom) {
    if (atom.aniso.nonzero()) {
      const auto eig = atom.aniso.calculate_eigenvalues();
      return {gemmi::u_to_b() * std::min({eig[0], eig[1], eig[2]}),
              gemmi::u_to_b() * std::max({eig[0], eig[1], eig[2]})};
    }
    return {atom.b_iso, atom.b_iso};
  }
  std::pair<double, double> b_min_max() const {
    double b_min = INFINITY, b_max = 0;
    for (const auto atom : params->atoms) {
      const auto [b1, b2] = atom_min_max_b(*atom);
      if (b1 < b_min) b_min = b1;
      if (b2 > b_max) b_max = b2;
    }
    return std::make_pair(b_min, b_max);
  }
  // preparation for fisher_diag_from_table()
  // Steiner et al. (2003) doi: 10.1107/S0907444903018675
  template <typename Table>
  void make_fisher_table_diag_fast(const TableS3 &d2dfw_table, double b_step=0.0) {
    const double s_min = d2dfw_table.s_min, s_max = d2dfw_table.s_max;
    if (b_step <= 0.) {
      const double d_min_eff = (s_max > 0.) ? (1. / s_max) : 2.0;
      b_step = std::clamp(1.5 * sq(d_min_eff), 0.02, 5.0);
    }
    auto [b_min_mod, b_max_mod] = b_min_max();
    if (!std::isfinite(b_min_mod)) {
      b_min_mod = 0.;
      b_max_mod = 0.;
    }
    const auto [b_sf_min, b_sf_max_v] = b_sf_min_max<Table>();
    const double b_min = std::min(b_min_mod, 2.0 * (b_min_mod + b_sf_min));
    const double b_max = 2.0 * (b_max_mod + b_sf_max_v);

    const int s_dim = 120; // actually +1 is allocated
    const double s_step = (s_max - s_min) / s_dim;
    int b_dim = std::max(2, static_cast<int>(std::ceil((b_max - b_min) / b_step)) + 2);
    if (b_dim % 2 == 0) ++b_dim;
    pp1.assign(1, std::vector<double>(b_dim));
    bb.assign(1, std::vector<double>(b_dim));
    aa.assign(1, std::vector<double>(b_dim));
    qq.assign(1, std::vector<double>(b_dim));
    qb.assign(1, std::vector<double>(b_dim));

    table_bs.clear();
    table_bs.reserve(b_dim);
    for (int ib = 0; ib < b_dim; ++ib)
      table_bs.push_back(b_min + b_step * ib);

    // Simpson's rule weights along s, accumulated via multiplicative exp(-b_step * s^2 / 4) recurrence
    for (int i = 0; i <= s_dim; ++i) {
      const double s = s_min + s_step * i;
      const double s2 = s * s;
      const double w_simp = ((i == 0 || i == s_dim) ? 1. : ((i % 2 == 1) ? 4. : 2.)) * (s_step / 3.);
      const double w_c = w_simp * d2dfw_table.get_value(s);
      if (!std::isfinite(w_c) || w_c == 0.) continue;
      double c_pp = 16. * gemmi::pi() * gemmi::pi() * gemmi::pi() / 3.; // (2pi)^2 * 4pi/3
      double c_bb = gemmi::pi() / 4. * s2; // 1/16 * 4pi
      double c_aa = gemmi::pi() / 20. * s2; // 1/16 * 4pi/5 (later *1, *1/3, *4/3)
      double c_qq = gemmi::pi() * 4.; // 4pi
      double c_qb = -gemmi::pi(); // -pi
      if (mott_bethe) {
        c_qq /= s2;
      } else {
        const double s4 = s2 * s2;
        c_pp *= s4;
        c_bb *= s4;
        c_aa *= s4;
        c_qq *= s2;
        c_qb *= s4;
      }
      double e = w_c * std::exp(-0.25 * b_min * s2);
      const double r = std::exp(-0.25 * b_step * s2);
      const double thr = 1e-17 * std::abs(w_c);
      for (int ib = 0; ib < b_dim; ++ib) {
        pp1[0][ib] += c_pp * e;
        bb[0][ib]  += c_bb * e;
        aa[0][ib]  += c_aa * e;
        qq[0][ib]  += c_qq * e;
        qb[0][ib]  += c_qb * e;
        e *= r;
        if (std::abs(e) < thr) break;
      }
    }
  }

  template <typename Table>
  void make_fisher_table_diag_direct(const std::vector<double> &svals, const std::vector<double> &yvals,
                                     double b_step=0.0) {
    assert(svals.size() == yvals.size());
    double s_max = 0.;
    for (size_t i = 0; i < svals.size(); ++i)
      if (std::isfinite(yvals[i]) && yvals[i] != 0. && svals[i] > s_max)
        s_max = svals[i];
    if (b_step <= 0.) {
      const double d_min_eff = (s_max > 0.) ? (1. / s_max) : 2.0;
      b_step = std::clamp(1.5 * sq(d_min_eff), 0.02, 5.0);
    }

    auto [b_min_mod, b_max_mod] = b_min_max();
    if (!std::isfinite(b_min_mod)) {
      b_min_mod = 0.;
      b_max_mod = 0.;
    }
    const auto [b_sf_min, b_sf_max_v] = b_sf_min_max<Table>();
    const double b_min = std::min(b_min_mod, 2.0 * (b_min_mod + b_sf_min));
    const double b_max = 2.0 * (b_max_mod + b_sf_max_v);

    int b_dim = std::max(2, static_cast<int>(std::ceil((b_max - b_min) / b_step)) + 2);
    if (b_dim % 2 == 0) ++b_dim;
    pp1.assign(1, std::vector<double>(b_dim, 0.));
    bb.assign(1, std::vector<double>(b_dim, 0.));
    aa.assign(1, std::vector<double>(b_dim, 0.));
    qq.assign(1, std::vector<double>(b_dim, 0.));
    qb.assign(1, std::vector<double>(b_dim, 0.));
    table_bs.clear();
    table_bs.reserve(b_dim);
    for (int ib = 0; ib < b_dim; ++ib)
      table_bs.push_back(b_min + b_step * ib);

    // assumes data cover asu
    const double fac = sg->operations().order() * 2;
    const double k_pp = 4. * gemmi::pi() * gemmi::pi() / 3.; // (2pi)^2 / 3
    for (size_t i = 0; i < svals.size(); ++i) {
      const double s = svals[i], w_c = yvals[i];
      if (!std::isfinite(w_c) || w_c == 0. || !(s > 0.)) continue;
      const double s2 = s * s;
      const double s4 = s2 * s2;
      double c_pp = k_pp;
      double c_bb = 1. / 16.;
      double c_aa = 1. / 80.;
      double c_qq = 1.;
      double c_qb = -0.25;
      if (mott_bethe) {
        c_pp /= s2;
        c_qq /= s4;
        c_qb /= s2;
      } else {
        c_pp *= s2;
        c_bb *= s4;
        c_aa *= s4;
        c_qb *= s2;
      }
      double e = (fac * w_c) * std::exp(-0.25 * b_min * s2);
      const double r = std::exp(-0.25 * b_step * s2);
      const double thr = 1e-17 * std::abs(fac * w_c);
      for (int ib = 0; ib < b_dim; ++ib) {
        pp1[0][ib] += c_pp * e;
        bb[0][ib]  += c_bb * e;
        aa[0][ib]  += c_aa * e;
        qq[0][ib]  += c_qq * e;
        qb[0][ib]  += c_qb * e;
        e *= r;
        if (std::abs(e) < thr) break;
      }
    }
  }

  // no need to be a member of this class
  double interp_1d(const std::vector<double> &x_points,
                   const std::vector<double> &y_points,
                   double x) const {
    assert(x_points.size() == y_points.size());
    assert(!x_points.empty());
    if (x < x_points.front() || x > x_points.back()) gemmi::fail("bad x: " + std::to_string(x));

    if (x_points.size() == 1)
      return y_points.front();

    const int k1 = std::min((size_t) (std::lower_bound(x_points.begin(), x_points.end(), x) - x_points.begin()),
                            x_points.size()-1);
    if (k1 == 0)
      return y_points.front();
    const double a = (y_points[k1] - y_points[k1-1]) / (x_points[k1] - x_points[k1-1]);
    const double dx = x - x_points[k1-1];
    return a * dx + y_points[k1-1];
  }

  template <typename Table, bool is_neutron=false>
  void fisher_diag_from_table() {
    using CoefType = typename Table::Coef;
    if (params->is_refined(RefineParams::Type::D) && !is_neutron)
      gemmi::fail("Deuterium fraction refinement only works for neutron data.");
    const double d_minus_h = [&]() {
      if constexpr (is_neutron)
        return Table::get_(gemmi::El::D) - Table::get_(gemmi::El::H);
      return 1.; // never used
    }();

    // 25-point hemisphere Lebedev quadrature (50-point degree-11 rule on S^2).
    // Integrates polynomials on S^2 up to degree 11 to machine precision.
    struct QuadPoint { gemmi::Vec3 v; double w; };
    static const std::array<QuadPoint, 25> hemi_quad = []() {
      const double s2 = std::sqrt(0.5);
      const double s3 = std::sqrt(1. / 3.);
      const double l  = std::sqrt(1. / 11.);
      const double m  = std::sqrt(9. / 11.);
      const double w1 = 2. * 4. / 315.;       // 3 antipodal pairs
      const double w2 = 2. * 64. / 2835.;     // 6 antipodal pairs
      const double w3 = 2. * 27. / 1280.;     // 4 antipodal pairs
      const double w4 = 2. * 14641. / 725760.;// 12 antipodal pairs
      return std::array<QuadPoint, 25>{{
          // A1 (3)
          {{1, 0, 0}, w1}, {{0, 1, 0}, w1}, {{0, 0, 1}, w1},
          // A2 (6)
          {{s2,  s2, 0}, w2}, {{s2, -s2, 0}, w2},
          {{s2, 0,  s2}, w2}, {{s2, 0, -s2}, w2},
          {{0,  s2,  s2}, w2}, {{0,  s2, -s2}, w2},
          // A3 (4)
          {{s3,  s3,  s3}, w3}, {{s3,  s3, -s3}, w3},
          {{s3, -s3,  s3}, w3}, {{s3, -s3, -s3}, w3},
          // B (12)
          {{l,  l,  m}, w4}, {{l,  l, -m}, w4}, {{l, -l,  m}, w4}, {{l, -l, -m}, w4},
          {{l,  m,  l}, w4}, {{l,  m, -l}, w4}, {{l, -m,  l}, w4}, {{l, -m, -l}, w4},
          {{m,  l,  l}, w4}, {{m,  l, -l}, w4}, {{m, -l,  l}, w4}, {{m, -l, -l}, w4},
        }};
    }();

    const size_t n_atoms = params->atoms.size();
    const size_t n_a = params->n_fisher_ll();
    const int N = Table::Coef::ncoeffs;
    am.assign(n_a, 0.);
    const int n_b_tab = static_cast<int>(table_bs.size());
    if (n_b_tab == 0)
      return;
    const double b_tab0 = table_bs.front();
    const double inv_b_step = (n_b_tab > 1) ? (1. / (table_bs[1] - table_bs[0])) : 0.;
    auto get_pos = [&](size_t idx, RefineParams::Type t) {
      if (params->is_excluded_ll(idx, t))
        return -1;
      return params->get_pos_mat_ll(idx, t);
    };
    for (size_t i = 0; i < n_atoms; ++i) {
      const gemmi::Atom &atom = *params->atoms[i];
      if (!params->is_atom_refined(i)) continue;
      if (params->is_atom_excluded_ll(i)) continue;
      const double neutron_h_f_correction = [&](){
        if constexpr (is_neutron)
          if (atom.is_hydrogen())
            return (atom.fraction * Table::get_(gemmi::El::D) + (1 - atom.fraction) * Table::get_(gemmi::El::H)) / d_minus_h;
        return 1.; // never used
      }();
      const int pos_x = get_pos(i, RefineParams::Type::X);
      const int pos_b = get_pos(i, RefineParams::Type::B);
      const int pos_q = get_pos(i, RefineParams::Type::Q);
      const int pos_d = get_pos(i, RefineParams::Type::D);
      const int adp_mode = pos_b >= 0 ? (params->aniso ? 2 : 1) : 0;
      const auto coef = [&](){
        if constexpr (is_neutron)
          if (atom.is_hydrogen())
            return CoefType{{d_minus_h}}; // corrected later
        return Table::get(atom.element, atom.charge, atom.serial);
      }();
      const double w = atom.occ * atom.occ;
      const double c = coef.c() + (mott_bethe ? -atom.element.atomic_number(): addends.get(atom.element));
      const double corr2 = sq(neutron_h_f_correction);

      auto eval_radial = [&](double b_dir, double &fx, double &fb, double &fa, double &fq, double &fqb) {
        fx = fb = fa = fq = fqb = 0.;
        // TODO can be reduced for the same elements
        for (int j = 0; j < N + 1; ++j)
          for (int k = j; k < N + 1; ++k) {
            // * -1 is needed for mott_bethe case, but we only need aj * ak so they cancel.
            const double aj = j < N ? coef.a(j) : c;
            const double ak = k < N ? coef.a(k) : c;
            if (aj == 0 || ak == 0)
              continue;
            const double b = 2 * b_dir + (j < N ? coef.b(j) : 0) + (k < N ? coef.b(k) : 0);
            const double ajak = j == k ? sq(aj) : 2 * aj * ak;
            if (n_b_tab == 1) {
              fx  += ajak * pp1[0][0];
              fb  += ajak * bb[0][0];
              fa  += ajak * aa[0][0];
              fq  += ajak * qq[0][0];
              fqb += ajak * qb[0][0];
            } else {
              const double fb_idx = std::clamp((b - b_tab0) * inv_b_step, 0., static_cast<double>(n_b_tab - 1));
              const int ib0 = std::min(static_cast<int>(fb_idx), n_b_tab - 2);
              const double tb = fb_idx - ib0;
              const double om_tb = 1. - tb;
              fx  += ajak * (om_tb * pp1[0][ib0] + tb * pp1[0][ib0 + 1]);
              fb  += ajak * (om_tb * bb[0][ib0]  + tb * bb[0][ib0 + 1]);
              fa  += ajak * (om_tb * aa[0][ib0]  + tb * aa[0][ib0 + 1]);
              fq  += ajak * (om_tb * qq[0][ib0]  + tb * qq[0][ib0 + 1]);
              fqb += ajak * (om_tb * qb[0][ib0]  + tb * qb[0][ib0 + 1]);
            }
          }
      };

      std::array<double, 6> fac_x{}, fac_qb{};
      std::array<double, 21> fac_a{};
      double fac_b = 0., fac_q = 0.;
      if (!atom.aniso.nonzero()) {
        double fx, fa, fqb;
        eval_radial(atom.b_iso, fx, fac_b, fa, fac_q, fqb);
        for (int j = 0; j < 3; ++j) {
          fac_x[j] = fx;
          fac_a[j] = fa;
          fac_a[j + 3] = fa * 4 / 3;
          fac_qb[j] = fqb / 3;
        }
        for (int j : {6, 7, 11})
          fac_a[j] = fa / 3;
      } else {
        double B_eig[3] = {};
        const gemmi::Mat33 V = gemmi::eigen_decomposition(atom.aniso.scaled(gemmi::u_to_b()), B_eig);
        for (const auto &qp : hemi_quad) {
          const double b_dir = B_eig[0] * sq(qp.v.x) + B_eig[1] * sq(qp.v.y) + B_eig[2] * sq(qp.v.z);
          const gemmi::Vec3 u = V.multiply(qp.v);
          double fx, fb, fa, fq, fqb;
          eval_radial(b_dir, fx, fb, fa, fq, fqb);
          const double m[6] = {
            sq(u.x), sq(u.y), sq(u.z),
            2 * u.x * u.y, 2 * u.x * u.z, 2 * u.y * u.z
          };
          for (int j = 0; j < 6; ++j) {
            fac_x[j] += qp.w * 3 * fx * (j < 3 ? m[j] : 0.5 * m[j]);
            fac_a[j] += qp.w * 5 * fa * sq(m[j]);
            fac_qb[j] += qp.w * fqb * m[j];
          }
          for (int j = 0, idx = 6; j < 6; ++j)
            for (int k = j + 1; k < 6; ++k, ++idx)
              fac_a[idx] += qp.w * 5 * fa * m[j] * m[k];
          fac_b += qp.w * fb;
          fac_q += qp.w * fq;
        }
      }
      const double fac_qb_iso = fac_qb[0] + fac_qb[1] + fac_qb[2];
      if (pos_x >= 0)
        for (int j = 0; j < 6; ++j)
          am[pos_x + j] += w * corr2 * fac_x[j];
      if (adp_mode == 1)
        am[pos_b] += w * corr2 * fac_b;
      else if (adp_mode == 2)
        for (int j = 0; j < 21; ++j)
          am[pos_b + j] += w * corr2 * fac_a[j];
      if (pos_q >= 0) {
        am[pos_q] += corr2 * fac_q; // w = q^2 not needed
        const int pos_qb = params->get_pos_mat_mixed_ll(i, RefineParams::Type::B, RefineParams::Type::Q);
        if (pos_qb >= 0) {
          if (adp_mode == 1)
            am[pos_qb] += atom.occ * corr2 * fac_qb_iso;
          else if (adp_mode == 2)
            for (int j = 0; j < 6; ++j)
              am[pos_qb + j] += atom.occ * corr2 * fac_qb[j];
        }
      }
      if (pos_d >= 0) {
        am[pos_d] += w * fac_q;
        const int pos_bd = params->get_pos_mat_mixed_ll(i, RefineParams::Type::B, RefineParams::Type::D);
        const int pos_qd = params->get_pos_mat_mixed_ll(i, RefineParams::Type::Q, RefineParams::Type::D);
        if (pos_bd >= 0) {
          if (adp_mode == 1)
            am[pos_bd] += w * neutron_h_f_correction * fac_qb_iso;
          else if (adp_mode == 2)
            for (int j = 0; j < 6; ++j)
              am[pos_bd + j] += w * neutron_h_f_correction * fac_qb[j];
        }
        if (pos_qd >= 0)
          am[pos_qd] += atom.occ * neutron_h_f_correction * fac_q;
      }
    }
  }

  Eigen::SparseMatrix<double> make_spmat() const {
    const size_t n_atoms = params->atoms.size();
    const size_t n_a = params->n_fisher_ll();
    const size_t n_v = params->n_params();
    Eigen::SparseMatrix<double> spmat(n_v, n_v);
    std::vector<Eigen::Triplet<double>> data;
    std::vector<bool> am_flag(am.size());
    auto add_data = [&](size_t i, size_t j, size_t apos) {
      if (am_flag[apos]) return; // avoid overwriting
      am_flag[apos] = true;
      const double v = am[apos];
      if (i != j && v == 0) return; // we need all diagonals
      data.emplace_back(i, j, v);
      if (i != j)
        data.emplace_back(j, i, v);
    };
    for (int j : params->param_to_atom(RefineParams::Type::X)) {
      const int pos = params->get_pos_vec(j, RefineParams::Type::X);
      const int apos = params->get_pos_mat_ll(j, RefineParams::Type::X);
      if (pos >= 0 && apos >= 0) { // should be always ok
        add_data(pos,   pos,   apos);
        add_data(pos+1, pos+1, apos+1);
        add_data(pos+2, pos+2, apos+2);
        add_data(pos,   pos+1, apos+3);
        add_data(pos,   pos+2, apos+4);
        add_data(pos+1, pos+2, apos+5);
      }
    }
    for (int j : params->param_to_atom(RefineParams::Type::B)) {
      const int pos = params->get_pos_vec(j, RefineParams::Type::B);
      int apos = params->get_pos_mat_ll(j, RefineParams::Type::B);
      if (pos >= 0 && apos >= 0) { // should be always ok
        if (params->aniso) {
          for (size_t k = 0; k < 6; ++k)
            add_data(pos + k, pos + k, apos++);
          for (size_t k = 0; k < 6; ++k)
            for (size_t l = k + 1; l < 6; ++l)
              add_data(pos + k, pos + l, apos++);
        } else
          add_data(pos, pos, apos);
      }
    }
    for (int j : params->param_to_atom(RefineParams::Type::Q)) {
      const int pos = params->get_pos_vec(j, RefineParams::Type::Q);
      const int apos = params->get_pos_mat_ll(j, RefineParams::Type::Q);
      if (pos >= 0 && apos >= 0) // should be always ok
        add_data(pos, pos, apos);
    }
    for (int j : params->param_to_atom(RefineParams::Type::D)) {
      const int pos = params->get_pos_vec(j, RefineParams::Type::D);
      const int apos = params->get_pos_mat_ll(j, RefineParams::Type::D);
      if (pos >= 0 && apos >= 0) // should be always ok
        add_data(pos, pos, apos);
    }
    const std::vector<std::tuple<RefineParams::Type, RefineParams::Type, const std::vector<int> &>> mixvecs = {
      {RefineParams::Type::B, RefineParams::Type::Q, params->bq_mix_atoms},
      {RefineParams::Type::B, RefineParams::Type::D, params->bd_mix_atoms},
      {RefineParams::Type::Q, RefineParams::Type::D, params->qd_mix_atoms}};
    for (const auto &ttvec : mixvecs)
      for (size_t j : std::get<2>(ttvec)) {
        const int pos1 = params->get_pos_vec(j, std::get<0>(ttvec));
        const int pos2 = params->get_pos_vec(j, std::get<1>(ttvec));
        const int apos = params->get_pos_mat_mixed_ll(j, std::get<0>(ttvec), std::get<1>(ttvec));
        if (pos1 < 0 || pos2 < 0 || apos < 0) continue; // should not happen
        if (std::get<0>(ttvec) == RefineParams::Type::B && params->aniso)
          for (size_t k = 0; k < 6; ++k)
            add_data(pos1 + k, pos2, apos + k);
        else
          add_data(pos1, pos2, apos);
      }
    spmat.setFromTriplets(data.begin(), data.end());
    if (nondiag_spmat.rows() == spmat.rows() && nondiag_spmat.nonZeros() > 0)
      spmat += nondiag_spmat;
    return spmat;
  }

  template <typename Table>
  std::pair<double, double> b_sf_min_max() const {
    double b_min_sf = 0., b_max_sf = 0.;
    for (auto atom : params->atoms) {
      const auto &coef = Table::get(atom->element, atom->charge, atom->serial);
      for (int i = 0; i < Table::Coef::ncoeffs; ++i) {
        if (coef.b(i) < b_min_sf) b_min_sf = coef.b(i);
        if (coef.b(i) > b_max_sf) b_max_sf = coef.b(i);
      }
    }
    return {b_min_sf, b_max_sf};
  }

  // Completeness-aware coordinate-free master radial tables T_{l,p}(D, B)
  // for distance-dependent non-diagonal Fisher matrix elements
  template <typename Table, bool is_neutron=false>
  void make_fisher_table_nondiag(const std::vector<double> &svals,
                                 const std::vector<double> &yvals,
                                 double b_step=0.0,
                                 bool include_x_b_q=false,
                                 double d_max=0.0,
                                 double d_tol=-1.0,
                                 int n_s=160,
                                 bool taper=true) {
    assert(svals.size() == yvals.size());
    if (d_tol < 0.)
      d_tol = taper ? 0.005 : 0.02;
    nd_tables.clear();
    nondiag_spmat.resize(params->n_params(), params->n_params());
    nondiag_spmat.setZero();
    if (!params->is_refined_any() || params->atoms.empty() || svals.empty())
      return;

    double s_min = INFINITY, s_max = 0.;
    size_t n_valid = 0;
    for (size_t i = 0; i < svals.size(); ++i) {
      const double y = yvals[i], s = svals[i];
      if (!std::isfinite(y) || y == 0. || !(s > 0.)) continue;
      if (s < s_min) s_min = s;
      if (s > s_max) s_max = s;
      ++n_valid;
    }
    if (n_valid == 0)
      return;

    const double d_min_eff = 1. / s_max;
    if (b_step <= 0.)
      b_step = std::clamp(1.5 * sq(d_min_eff), 0.02, 2.0);
    const double d_max_cap = (d_max > 0.) ? d_max
      : (taper ? std::clamp(2.1 * d_min_eff, 5.0, 6.2) : std::clamp(1.8 * d_min_eff, 4.0, 6.0));
    // to guarantee >= 8 quadrature nodes per Bessel oscillation period 1/Dmax at ultra-high resolution
    const int n_s_nyq = static_cast<int>(std::ceil(8.0 * d_max_cap * (s_max - s_min))) + 1;

    const double fac = (sg ? sg->operations().order() : 1) * 2.0;
    const int M = (s_max > s_min) ? std::max({16, n_s, n_s_nyq}) : 1;
    std::vector<double> s_grid(M), W_s(M, 0.);
    if (M == 1) {
      s_grid[0] = s_min;
      for (size_t i = 0; i < svals.size(); ++i)
        if (std::isfinite(yvals[i]) && yvals[i] != 0. && svals[i] > 0.)
          W_s[0] += fac * yvals[i];
    } else {
      const double ds = (s_max - s_min) / (M - 1);
      const double inv_ds = 1. / ds;
      for (int m = 0; m < M; ++m)
        s_grid[m] = s_min + m * ds;
      for (size_t i = 0; i < svals.size(); ++i) {
        const double y = yvals[i], s = svals[i];
        if (!std::isfinite(y) || y == 0. || !(s > 0.)) continue;
        const double pos = std::clamp((s - s_min) * inv_ds, 0., static_cast<double>(M - 1));
        const int m0 = std::min(static_cast<int>(pos), M - 2);
        const double frac = pos - m0;
        const double w = fac * y;
        W_s[m0]     += w * (1. - frac);
        W_s[m0 + 1] += w * frac;
      }
    }

    const int n_d = std::max(2, static_cast<int>(std::ceil(d_max_cap / 0.02)) + 1);
    const double d_step = d_max_cap / (n_d - 1);

    auto [b_min_mod, b_max_mod] = b_min_max();
    if (!std::isfinite(b_min_mod)) b_min_mod = 0.;
    const auto [b_sf_min, b_sf_max_v] = is_neutron ? std::make_pair(0., 0.) : b_sf_min_max<Table>();
    const double b_tab_min = std::max(-5.0, 2.0 * (b_min_mod + b_sf_min) - 0.5);
    const double b_tab_max = 2.0 * (b_max_mod + b_sf_max_v) + 2.0;
    const int n_b = std::max(2, static_cast<int>(std::ceil((b_tab_max - b_tab_min) / b_step)) + 2);

    nd_tables.n_d = n_d;
    nd_tables.n_b = n_b;
    nd_tables.d_step = d_step;
    nd_tables.b_min = b_tab_min;
    nd_tables.b_step = b_step;

    const bool ref_x = params->is_refined(RefineParams::Type::X);
    const bool ref_b = params->is_refined(RefineParams::Type::B);
    const bool ref_qd = params->is_refined(RefineParams::Type::Q) || params->is_refined(RefineParams::Type::D);
    const bool aniso = params->aniso;
    const bool inc_bq = params->use_q_b_mixed_derivatives && ref_b && ref_qd;
    const bool inc_xb = include_x_b_q && ref_x && ref_b;
    const bool inc_xq = include_x_b_q && ref_x && ref_qd;

    const bool need_00 = ref_qd;
    const bool need_02 = inc_bq && !aniso;
    const bool need_04 = ref_b;
    const bool need_12 = ref_x || inc_xq || (inc_bq && aniso);
    const bool need_14 = inc_xb && !aniso;
    const bool need_24 = ref_x || (ref_b && aniso) || (inc_bq && aniso) || (inc_xb && aniso);
    const bool need_36 = aniso && (ref_b || inc_xb);
    const bool need_48 = aniso && ref_b;

    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    RowMat E0(M, n_b);
    Eigen::VectorXd s2_vec(M);
    for (int m = 0; m < M; ++m) {
      const double s2 = sq(s_grid[m]);
      s2_vec(m) = s2;
      const double w_m = mott_bethe ? (W_s[m] / sq(s2)) : W_s[m];
      for (int ib = 0; ib < n_b; ++ib) {
        const double b = b_tab_min + ib * b_step;
        E0(m, ib) = w_m * std::exp(-0.25 * b * s2);
      }
    }

    const bool need_j0 = need_00 || need_02 || need_04;
    const bool need_j1 = need_12 || need_14;
    const bool need_j2 = need_24;
    const bool need_j3 = need_36;
    const bool need_j4 = need_48;
    RowMat J0, J1, J2, J3, J4;
    if (need_j0) J0.resize(n_d, M);
    if (need_j1) J1.resize(n_d, M);
    if (need_j2) J2.resize(n_d, M);
    if (need_j3) J3.resize(n_d, M);
    if (need_j4) J4.resize(n_d, M);

    const double twopi = 2. * gemmi::pi();
    for (int id = 0; id < n_d; ++id) {
      const double D = id * d_step;
      double w_taper = 1.0;
      if (taper && d_max_cap > 0.) {
        // Wendland C^2 compactly supported PD radial function on R^3 (Wendland 1995, doi: 10.1007/BF02123482)
        // for PSD-preserving sparse kernel tapering
        const double u = std::min(1.0, D / d_max_cap);
        const double om = 1.0 - u;
        w_taper = sq(sq(om)) * (4.0 * u + 1.0);
      }
      for (int m = 0; m < M; ++m) {
        const auto jt = regularized_j_bessel(twopi * D * s_grid[m]);
        if (need_j0) J0(id, m) = w_taper * jt[0];
        if (need_j1) J1(id, m) = w_taper * jt[1];
        if (need_j2) J2(id, m) = w_taper * jt[2];
        if (need_j3) J3(id, m) = w_taper * jt[3];
        if (need_j4) J4(id, m) = w_taper * jt[4];
      }
    }

    auto store_prod = [&](std::vector<double> &dst, const RowMat &J, const RowMat &E) {
      RowMat prod = J * E;
      dst.assign(prod.data(), prod.data() + prod.size());
    };

    if (need_00) store_prod(nd_tables.T00, J0, E0);
    if (need_02 || need_12) {
      RowMat E2 = s2_vec.asDiagonal() * E0;
      if (need_02) store_prod(nd_tables.T02, J0, E2);
      if (need_12) store_prod(nd_tables.T12, J1, E2);
    }
    if (need_04 || need_14 || need_24) {
      Eigen::VectorXd s4_vec = s2_vec.array().square().matrix();
      RowMat E4 = s4_vec.asDiagonal() * E0;
      if (need_04) store_prod(nd_tables.T04, J0, E4);
      if (need_14) store_prod(nd_tables.T14, J1, E4);
      if (need_24) store_prod(nd_tables.T24, J2, E4);
    }
    if (need_36) {
      Eigen::VectorXd s6_vec = (s2_vec.array().square() * s2_vec.array()).matrix();
      RowMat E6 = s6_vec.asDiagonal() * E0;
      store_prod(nd_tables.T36, J3, E6);
    }
    if (need_48) {
      Eigen::VectorXd s8_vec = s2_vec.array().square().square().matrix();
      RowMat E8 = s8_vec.asDiagonal() * E0;
      store_prod(nd_tables.T48, J4, E8);
    }

    // Build table-driven per-(B_iso1 + B_iso2) distance cutoffs
    constexpr int N = Table::Coef::ncoeffs;
    constexpr int K_ref = is_neutron ? 1 : (N + 1);
    std::array<double, K_ref> ga_ref{}, gb_ref{};
    if constexpr (is_neutron) {
      ga_ref[0] = 1.;
      gb_ref[0] = 0.;
    } else {
      const gemmi::Atom *ref_atom = params->atoms.front();
      bool found_c = false;
      for (const auto *a : params->atoms) {
        if (a->element == gemmi::El::C && a->charge == 0) {
          ref_atom = a;
          found_c = true;
          break;
        }
      }
      if (!found_c) {
        for (const auto *a : params->atoms) {
          if (!a->is_hydrogen() && a->charge == 0) {
            ref_atom = a;
            break;
          }
        }
      }
      const auto coef_ref = Table::get(ref_atom->element, ref_atom->charge, ref_atom->serial);
      const double c_ref = coef_ref.c() + (mott_bethe ? -ref_atom->element.atomic_number() : addends.get(ref_atom->element));
      const double sgn = mott_bethe ? -1. : 1.;
      for (int k = 0; k < N; ++k) {
        ga_ref[k] = sgn * coef_ref.a(k);
        gb_ref[k] = coef_ref.b(k);
      }
      ga_ref[N] = sgn * c_ref;
      gb_ref[N] = 0.;
    }

    const double b_cut_step = std::max(1.0, b_step);
    nd_tables.b_cut_step = b_cut_step;
    const int n_b_cut = std::max(2, static_cast<int>(std::ceil(2.0 * b_max_mod / b_cut_step)) + 2);
    nd_tables.d_cut_xx.assign(n_b_cut, 0.);
    nd_tables.d_cut_bb.assign(n_b_cut, 0.);
    nd_tables.d_cut_qq.assign(n_b_cut, 0.);
    nd_tables.d_cut_max.assign(n_b_cut, 0.);

    const double twopi2 = sq(twopi);
    auto eval_1d_b = [&](const std::vector<double> &T, int id, double b_val) {
      const double fb = std::clamp((b_val - b_tab_min) / b_step, 0., static_cast<double>(n_b - 1));
      const int ib0 = std::min(static_cast<int>(fb), n_b - 2);
      const double tb = fb - ib0;
      const size_t row = static_cast<size_t>(id) * n_b + ib0;
      return (1. - tb) * T[row] + tb * T[row + 1];
    };

    for (int ic = 0; ic < n_b_cut; ++ic) {
      const double b_asum = ic * b_cut_step;
      double t12_0 = 0., t04_0 = 0., t00_0 = 0.;
      for (int k = 0; k < K_ref; ++k) {
        if (ga_ref[k] == 0.) continue;
        for (int l = k; l < K_ref; ++l) {
          if (ga_ref[l] == 0.) continue;
          const double w_kl = (k == l) ? sq(ga_ref[k]) : (2. * ga_ref[k] * ga_ref[l]);
          const double b_tot = b_asum + gb_ref[k] + gb_ref[l];
          if (ref_x)  t12_0 += w_kl * eval_1d_b(nd_tables.T12, 0, b_tot);
          if (ref_b)  t04_0 += w_kl * eval_1d_b(nd_tables.T04, 0, b_tot);
          if (ref_qd) t00_0 += w_kl * eval_1d_b(nd_tables.T00, 0, b_tot);
        }
      }
      double cut_xx = ref_x  ? 1.65 : 0.;
      double cut_bb = ref_b  ? 1.65 : 0.;
      double cut_qq = ref_qd ? 1.65 : 0.;
      for (int id = 1; id < n_d; ++id) {
        const double D = id * d_step;
        double t12_d = 0., t24_d = 0., t04_d = 0., t00_d = 0.;
        for (int k = 0; k < K_ref; ++k) {
          if (ga_ref[k] == 0.) continue;
          for (int l = k; l < K_ref; ++l) {
            if (ga_ref[l] == 0.) continue;
            const double w_kl = (k == l) ? sq(ga_ref[k]) : (2. * ga_ref[k] * ga_ref[l]);
            const double b_tot = b_asum + gb_ref[k] + gb_ref[l];
            if (ref_x) {
              t12_d += w_kl * eval_1d_b(nd_tables.T12, id, b_tot);
              t24_d += w_kl * eval_1d_b(nd_tables.T24, id, b_tot);
            }
            if (ref_b)  t04_d += w_kl * eval_1d_b(nd_tables.T04, id, b_tot);
            if (ref_qd) t00_d += w_kl * eval_1d_b(nd_tables.T00, id, b_tot);
          }
        }
        if (ref_x && std::abs(t12_0) > 1e-30) {
          const double env_xx = std::max(std::abs(t12_d), std::abs(t12_d - twopi2 * sq(D) * t24_d)) / std::abs(t12_0);
          if (env_xx > d_tol) cut_xx = D;
        }
        if (ref_b && std::abs(t04_0) > 1e-30) {
          if (std::abs(t04_d) / std::abs(t04_0) > d_tol) cut_bb = D;
        }
        if (ref_qd && std::abs(t00_0) > 1e-30) {
          if (std::abs(t00_d) / std::abs(t00_0) > d_tol) cut_qq = D;
        }
      }
      nd_tables.d_cut_xx[ic] = std::min(d_max_cap, cut_xx);
      nd_tables.d_cut_bb[ic] = std::min(d_max_cap, cut_bb);
      nd_tables.d_cut_qq[ic] = std::min(d_max_cap, cut_qq);
      nd_tables.d_cut_max[ic] = std::max({nd_tables.d_cut_xx[ic], nd_tables.d_cut_bb[ic], nd_tables.d_cut_qq[ic]});
    }

    double max_active = 0.;
    for (double dc : nd_tables.d_cut_max)
      if (dc > max_active) max_active = dc;
    nd_tables.d_max_active = std::min(d_max_cap, max_active);
  }

  template <typename Table, bool is_neutron=false>
  void fisher_nondiag_from_table(bool include_x_b_q=false,
                                 gemmi::NeighborSearch *ns_ext=nullptr) {
    if (params->is_refined(RefineParams::Type::D) && !is_neutron)
      gemmi::fail("Deuterium fraction refinement only works for neutron data.");
    const size_t n_v = params->n_params();
    nondiag_spmat.resize(n_v, n_v);
    nondiag_spmat.setZero();
    if (nd_tables.n_d < 2 || nd_tables.d_max_active <= 0. || model_ptr == nullptr)
      return;
    if (ns_ext && ns_ext->model != model_ptr)
      gemmi::fail("NeighborSearch model mismatch in fisher_nondiag_from_table");

    const size_t n_atoms = params->atoms.size();
    constexpr int N = Table::Coef::ncoeffs;
    constexpr int K_sf = is_neutron ? 1 : (N + 1);
    const double d_minus_h = [&]() {
      if constexpr (is_neutron)
        return Table::get_(gemmi::El::D) - Table::get_(gemmi::El::H);
      return 0.;
    }();
    const double b_H = [&]() {
      if constexpr (is_neutron)
        return Table::get_(gemmi::El::H);
      return 0.;
    }();
    const double b_D = [&]() {
      if constexpr (is_neutron)
        return Table::get_(gemmi::El::D);
      return 0.;
    }();

    const bool ref_x = params->is_refined(RefineParams::Type::X);
    const bool ref_b = params->is_refined(RefineParams::Type::B);
    const bool ref_q = params->is_refined(RefineParams::Type::Q);
    const bool ref_d = params->is_refined(RefineParams::Type::D);
    const bool aniso = params->aniso;
    const bool inc_bq = params->use_q_b_mixed_derivatives && ref_b && (ref_q || ref_d);
    const bool inc_xb = include_x_b_q && ref_x && ref_b;
    const bool inc_xq = include_x_b_q && ref_x && (ref_q || ref_d);

    struct AtomND {
      int px = -1, pb = -1, pq = -1, pd = -1;
      bool active = false;
      int sf_key = -1;
      double b_iso = 0.;
      double q = 0.;
      double b_eff = 0.;   // neutron only
      double d_deriv = 0.; // neutron only: q * (b_D - b_H)
      std::array<double, K_sf> a{}, b{};
    };

    std::vector<AtomND> ainfo(n_atoms);
    double max_b_iso = 0.;
    bool has_active_h = false;
    for (size_t i = 0; i < n_atoms; ++i) {
      const gemmi::Atom &atom = *params->atoms[i];
      auto &ai = ainfo[i];
      if (!params->is_atom_refined(i) || params->is_atom_excluded_ll(i))
        continue;
      ai.px = ref_x ? params->get_pos_vec_ll(i, RefineParams::Type::X) : -1;
      ai.pb = ref_b ? params->get_pos_vec_ll(i, RefineParams::Type::B) : -1;
      ai.pq = ref_q ? params->get_pos_vec_ll(i, RefineParams::Type::Q) : -1;
      ai.pd = ref_d ? params->get_pos_vec_ll(i, RefineParams::Type::D) : -1;
      ai.active = (ai.px >= 0 || ai.pb >= 0 || ai.pq >= 0 || ai.pd >= 0);
      if (!ai.active) continue;
      if (atom.is_hydrogen()) has_active_h = true;
      // Use B_max (= B_iso for isotropic atoms, max eigenvalue for anisotropic atoms) so that
      // H_diag^true - H_diag^iso(B_max) >= 0 in Loewner order, guaranteeing H_diag^true + H_nondiag(B_max) >= 0.
      ai.b_iso = atom_min_max_b(atom).second;
      if (ai.b_iso > max_b_iso) max_b_iso = ai.b_iso;
      ai.q = atom.occ;
      if constexpr (is_neutron) {
        if (atom.is_hydrogen()) {
          ai.b_eff = atom.fraction * b_D + (1. - atom.fraction) * b_H;
          ai.d_deriv = atom.occ * d_minus_h;
        } else {
          ai.b_eff = Table::get_(atom.element);
          ai.d_deriv = 0.;
        }
      } else {
        const auto coef = Table::get(atom.element, atom.charge, atom.serial);
        const double c = coef.c() + (mott_bethe ? -atom.element.atomic_number() : addends.get(atom.element));
        const double sgn = mott_bethe ? -1. : 1.;
        for (int k = 0; k < N; ++k) {
          ai.a[k] = sgn * coef.a(k);
          ai.b[k] = coef.b(k);
        }
        ai.a[N] = sgn * c;
        ai.b[N] = 0.;
        if constexpr (!std::is_same_v<Table, gemmi::CustomCoef<double>>)
          ai.sf_key = (atom.element.ordinal() << 8) | static_cast<unsigned char>(atom.charge);
      }
    }

    if (ns_ext && has_active_h && !ns_ext->include_h)
      gemmi::fail("NeighborSearch must include hydrogens in fisher_nondiag_from_table");
    std::optional<gemmi::NeighborSearch> ns_local;
    if (!ns_ext) {
      ns_local.emplace(*const_cast<gemmi::Model*>(model_ptr), cell, std::max(3.0, nd_tables.d_max_active));
      ns_local->populate(has_active_h);
    }
    gemmi::NeighborSearch &ns = ns_ext ? *ns_ext : *ns_local;

    const auto &gcell = ns.grid.unit_cell;
    const size_t n_im = gcell.images.size() + 1;
    std::vector<Eigen::Matrix3d> R_mats(n_im, Eigen::Matrix3d::Identity());
    std::vector<Eigen::Matrix<double, 6, 6>> M_R_mats;
    if (aniso) M_R_mats.assign(n_im, Eigen::Matrix<double, 6, 6>::Identity());
    for (size_t im = 1; im < n_im; ++im) {
      const gemmi::Transform tr = gcell.orth.combine(gcell.images[im - 1]).combine(gcell.frac);
      R_mats[im] = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(&tr.mat.a[0][0]);
      if (aniso) M_R_mats[im] = mat33_as66(R_mats[im]);
    }

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(n_atoms * 48);
    auto add_entry = [&](int r, int c, double v, bool sym_pair) {
      if (v == 0.) return;
      triplets.emplace_back(r, c, v);
      if (sym_pair && r != c)
        triplets.emplace_back(c, r, v);
    };
    auto add_block = [&](int r0, int c0, const auto &mat, bool sym_pair) {
      for (int a = 0; a < mat.rows(); ++a)
        for (int b = 0; b < mat.cols(); ++b) {
          const double v = mat(a, b);
          if (v == 0.) continue;
          const int ri = r0 + a, ci = c0 + b;
          triplets.emplace_back(ri, ci, v);
          if (sym_pair && ri != ci)
            triplets.emplace_back(ci, ri, v);
        }
    };

    const int n_d = nd_tables.n_d;
    const int n_b = nd_tables.n_b;
    const double inv_d_step = 1. / nd_tables.d_step;
    const double b_tab_min = nd_tables.b_min;
    const double inv_b_step = 1. / nd_tables.b_step;
    const double b_cut_step = nd_tables.b_cut_step;
    const int max_ic = static_cast<int>(nd_tables.d_cut_max.size()) - 1;
    const double twopi = 2. * gemmi::pi();
    const double twopi2 = sq(twopi);
    const double twopi4 = sq(twopi2);
    constexpr double special_self_cutoff_sq = sq(0.4); // matches find_special_positions (0.2 * 2)
    constexpr int voigt_i[6] = {0, 1, 2, 0, 0, 1};
    constexpr int voigt_j[6] = {0, 1, 2, 1, 2, 2};
    constexpr double voigt_m[6] = {1., 1., 1., 2., 2., 2.};

    for (size_t i1 = 0; i1 < n_atoms; ++i1) {
      const auto &ai1 = ainfo[i1];
      if (!ai1.active) continue;
      const gemmi::Atom &a1 = *params->atoms[i1];
      const int ic1_max = std::clamp(static_cast<int>((ai1.b_iso + max_b_iso) / b_cut_step) + 1, 0, max_ic);
      const double r_search1 = std::min(nd_tables.d_max_active, nd_tables.d_cut_max[ic1_max]);
      if (r_search1 <= 0.) continue;
      const double r_search1_sq = sq(r_search1);

      ns.for_each_cell(a1.pos, [&](std::vector<gemmi::NeighborSearch::Mark> &marks, const gemmi::Fractional &fr) {
        const gemmi::Position p = ns.use_pbc ? gcell.orthogonalize(fr) : a1.pos;
        for (const gemmi::NeighborSearch::Mark &m : marks) {
          const double dist_sq = m.pos.dist_sq(p);
          if (dist_sq > r_search1_sq) continue;
          const gemmi::CRA cra2 = m.to_cra(*ns.model);
          const size_t i2 = static_cast<size_t>(cra2.atom->serial - 1);
          if (i2 < i1) continue;
          const bool is_self = (i1 == i2);
          if (is_self && (m.image_idx == 0 || dist_sq < special_self_cutoff_sq)) continue;
          const auto &ai2 = ainfo[i2];
          if (!ai2.active) continue;

          const double D = std::sqrt(dist_sq);
          const double b_asum = ai1.b_iso + ai2.b_iso;
          const int ic = std::clamp(static_cast<int>(b_asum / b_cut_step), 0, max_ic);
          if (D > nd_tables.d_cut_max[ic]) continue;

          const bool do_xx = (ai1.px >= 0 && ai2.px >= 0 && D <= nd_tables.d_cut_xx[ic]);
          const bool do_bb = (ai1.pb >= 0 && ai2.pb >= 0 && D <= nd_tables.d_cut_bb[ic]);
          const bool do_qq = (ai1.pq >= 0 && ai2.pq >= 0 && D <= nd_tables.d_cut_qq[ic]);
          const bool do_dd = (is_neutron && ai1.pd >= 0 && ai2.pd >= 0 && D <= nd_tables.d_cut_qq[ic]);
          const bool do_qd = (is_neutron && ((ai1.pq >= 0 && ai2.pd >= 0) || (ai1.pd >= 0 && ai2.pq >= 0))
                              && D <= nd_tables.d_cut_qq[ic]);
          const double cut_bq = std::max(nd_tables.d_cut_bb[ic], nd_tables.d_cut_qq[ic]);
          const bool do_bq = (inc_bq && D <= cut_bq &&
                              ((ai1.pb >= 0 && (ai2.pq >= 0 || ai2.pd >= 0)) ||
                               (ai2.pb >= 0 && (ai1.pq >= 0 || ai1.pd >= 0))));
          const double cut_xb = std::max(nd_tables.d_cut_xx[ic], nd_tables.d_cut_bb[ic]);
          const bool do_xb = (inc_xb && D <= cut_xb &&
                              ((ai1.px >= 0 && ai2.pb >= 0) || (ai1.pb >= 0 && ai2.px >= 0)));
          const double cut_xq = std::max(nd_tables.d_cut_xx[ic], nd_tables.d_cut_qq[ic]);
          const bool do_xq = (inc_xq && D <= cut_xq &&
                              ((ai1.px >= 0 && (ai2.pq >= 0 || ai2.pd >= 0)) ||
                               (ai2.px >= 0 && (ai1.pq >= 0 || ai1.pd >= 0))));
          if (!(do_xx || do_bb || do_qq || do_dd || do_qd || do_bq || do_xb || do_xq))
            continue;

          const bool u00 = do_qq || do_dd || do_qd;
          const bool u02 = do_bq && !aniso;
          const bool u04 = do_bb && !aniso;
          const bool u12 = do_xx || do_xq || (do_bq && aniso);
          const bool u14 = do_xb && !aniso;
          const bool u24 = do_xx || (aniso && (do_bb || do_bq || do_xb));
          const bool u36 = aniso && (do_bb || do_xb);
          const bool u48 = aniso && do_bb;

          const double fd = std::clamp(D * inv_d_step, 0., static_cast<double>(n_d - 1));
          const int id0 = std::min(static_cast<int>(fd), n_d - 2);
          const double td = fd - id0;
          const size_t r_id0 = static_cast<size_t>(id0) * n_b;
          const size_t r_id1 = static_cast<size_t>(id0 + 1) * n_b;

          double t00 = 0., t02 = 0., t04 = 0., t12 = 0., t14 = 0., t24 = 0., t36 = 0., t48 = 0.;
          auto accum_interp = [&](double w_kl, double b_tot) {
            const double fb = std::clamp((b_tot - b_tab_min) * inv_b_step, 0., static_cast<double>(n_b - 1));
            const int ib0 = std::min(static_cast<int>(fb), n_b - 2);
            const double tb = fb - ib0;
            const double w00 = w_kl * (1. - td) * (1. - tb);
            const double w10 = w_kl * td * (1. - tb);
            const double w01 = w_kl * (1. - td) * tb;
            const double w11 = w_kl * td * tb;
            const size_t idx00 = r_id0 + ib0;
            const size_t idx10 = r_id1 + ib0;
            auto bilerp = [&](const std::vector<double> &T) {
              return w00 * T[idx00] + w10 * T[idx10] + w01 * T[idx00 + 1] + w11 * T[idx10 + 1];
            };
            if (u00) t00 += bilerp(nd_tables.T00);
            if (u02) t02 += bilerp(nd_tables.T02);
            if (u04) t04 += bilerp(nd_tables.T04);
            if (u12) t12 += bilerp(nd_tables.T12);
            if (u14) t14 += bilerp(nd_tables.T14);
            if (u24) t24 += bilerp(nd_tables.T24);
            if (u36) t36 += bilerp(nd_tables.T36);
            if (u48) t48 += bilerp(nd_tables.T48);
          };

          if constexpr (is_neutron) {
            accum_interp(1.0, b_asum);
          } else {
            const bool same_sf = (ai1.sf_key >= 0 && ai1.sf_key == ai2.sf_key);
            if (same_sf) {
              for (int k = 0; k < K_sf; ++k) {
                if (ai1.a[k] == 0.) continue;
                for (int l = k; l < K_sf; ++l) {
                  if (ai2.a[l] == 0.) continue;
                  const double w_kl = (k == l) ? sq(ai1.a[k]) : (2. * ai1.a[k] * ai2.a[l]);
                  accum_interp(w_kl, b_asum + ai1.b[k] + ai2.b[l]);
                }
              }
            } else {
              for (int k = 0; k < K_sf; ++k) {
                if (ai1.a[k] == 0.) continue;
                for (int l = 0; l < K_sf; ++l) {
                  if (ai2.a[l] == 0.) continue;
                  accum_interp(ai1.a[k] * ai2.a[l], b_asum + ai1.b[k] + ai2.b[l]);
                }
              }
            }
          }

          // Effective scalar weights (for non-neutron, scattering factors are already inside t_lp;
          // for neutron, t_lp is raw unit-scattering so multiply by b_eff / d_deriv).
          const double sf1 = is_neutron ? ai1.b_eff : 1.0;
          const double sf2 = is_neutron ? ai2.b_eff : 1.0;
          const double wx1 = ai1.q * sf1, wx2 = ai2.q * sf2;
          const double wq1 = sf1,         wq2 = sf2;
          const double wd1 = ai1.d_deriv, wd2 = ai2.d_deriv;

          const gemmi::Position delta = p - m.pos; // exact x1 - x2_tilde
          const Eigen::Vector3d r_vec(delta.x, delta.y, delta.z);
          const size_t im_idx = static_cast<size_t>(m.image_idx);
          const Eigen::Matrix3d &R_mat = R_mats[im_idx];

          // 1) X - X (3x3)
          if (do_xx) {
            const Eigen::Matrix3d H_xx = (wx1 * wx2) * (twopi2 * t12 * Eigen::Matrix3d::Identity()
                                                        - twopi4 * t24 * (r_vec * r_vec.transpose())) * R_mat;
            if (is_self)
              add_block(ai1.px, ai1.px, (0.5 * (H_xx + H_xx.transpose())).eval(), false);
            else
              add_block(ai1.px, ai2.px, H_xx, true);
          }

          // 2) B - B (1x1 iso or 6x6 aniso)
          if (do_bb) {
            if (!aniso) {
              const double val_bb = (wx1 * wx2) * (t04 / 16.);
              if (is_self)
                add_entry(ai1.pb, ai1.pb, val_bb, false);
              else
                add_entry(ai1.pb, ai2.pb, val_bb, true);
            } else {
              Eigen::Matrix<double, 6, 6> H_bb0;
              for (int a = 0; a < 6; ++a) {
                const int i = voigt_i[a], j = voigt_j[a];
                for (int b = a; b < 6; ++b) {
                  const int k = voigt_i[b], l = voigt_j[b];
                  const double d_ij = (i == j) ? 1. : 0.;
                  const double d_kl = (k == l) ? 1. : 0.;
                  const double d_ik = (i == k) ? 1. : 0.;
                  const double d_jl = (j == l) ? 1. : 0.;
                  const double d_il = (i == l) ? 1. : 0.;
                  const double d_jk = (j == k) ? 1. : 0.;
                  const double s0 = d_ij * d_kl + d_ik * d_jl + d_il * d_jk;
                  const double s2 = d_ij * r_vec(k) * r_vec(l) + d_kl * r_vec(i) * r_vec(j)
                                  + d_ik * r_vec(j) * r_vec(l) + d_il * r_vec(j) * r_vec(k)
                                  + d_jk * r_vec(i) * r_vec(l) + d_jl * r_vec(i) * r_vec(k);
                  const double s4 = r_vec(i) * r_vec(j) * r_vec(k) * r_vec(l);
                  const double v = (wx1 * wx2) * (voigt_m[a] * voigt_m[b] / 16.) *
                                   (t24 * s0 - twopi2 * t36 * s2 + twopi4 * t48 * s4);
                  H_bb0(a, b) = v;
                  H_bb0(b, a) = v;
                }
              }
              const Eigen::Matrix<double, 6, 6> H_bb = H_bb0 * M_R_mats[im_idx];
              if (is_self)
                add_block(ai1.pb, ai1.pb, (0.5 * (H_bb + H_bb.transpose())).eval(), false);
              else
                add_block(ai1.pb, ai2.pb, H_bb, true);
            }
          }

          // 3) Scalar {Q, D} blocks (Q-Q, D-D, Q-D)
          if (do_qq) {
            const double val_qq = wq1 * wq2 * t00;
            if (is_self)
              add_entry(ai1.pq, ai1.pq, val_qq, false);
            else if (ai1.pq == ai2.pq)
              add_entry(ai1.pq, ai1.pq, 2. * val_qq, false);
            else
              add_entry(ai1.pq, ai2.pq, val_qq, true);
          }
          if constexpr (is_neutron) {
            if (do_dd) {
              const double val_dd = wd1 * wd2 * t00;
              if (is_self)
                add_entry(ai1.pd, ai1.pd, val_dd, false);
              else
                add_entry(ai1.pd, ai2.pd, val_dd, true);
            }
            if (do_qd) {
              if (is_self) {
                if (ai1.pq >= 0 && ai1.pd >= 0)
                  add_entry(ai1.pq, ai1.pd, wq1 * wd1 * t00, true);
              } else {
                if (ai1.pq >= 0 && ai2.pd >= 0)
                  add_entry(ai1.pq, ai2.pd, wq1 * wd2 * t00, true);
                if (ai1.pd >= 0 && ai2.pq >= 0)
                  add_entry(ai1.pd, ai2.pq, wd1 * wq2 * t00, true);
              }
            }
          }

          // 4) B - {Q, D} (1x1 iso or 6x1 aniso)
          if (do_bq) {
            auto add_b_scalar = [&](int pb1, double wb1, int ps2, double ws2,
                                    int ps1, double ws1, int pb2, double wb2) {
              if (!aniso) {
                if (is_self) {
                  if (pb1 >= 0 && ps2 >= 0)
                    add_entry(pb1, ps2, wb1 * ws2 * (-0.25 * t02), true);
                } else {
                  if (pb1 >= 0 && ps2 >= 0)
                    add_entry(pb1, ps2, wb1 * ws2 * (-0.25 * t02), true);
                  if (ps1 >= 0 && pb2 >= 0)
                    add_entry(ps1, pb2, ws1 * wb2 * (-0.25 * t02), true);
                }
              } else {
                Eigen::Matrix<double, 6, 1> base_vec;
                for (int a = 0; a < 6; ++a) {
                  const int i = voigt_i[a], j = voigt_j[a];
                  const double d_ij = (i == j) ? 1. : 0.;
                  base_vec(a) = (-0.25 * voigt_m[a]) * (t12 * d_ij - twopi2 * t24 * r_vec(i) * r_vec(j));
                }
                if (is_self) {
                  if (pb1 >= 0 && ps2 >= 0) {
                    const Eigen::Matrix<double, 6, 1> v = 0.5 * (wb1 * ws2) * (base_vec + M_R_mats[im_idx].transpose() * base_vec);
                    add_block(pb1, ps2, v, true);
                  }
                } else {
                  if (pb1 >= 0 && ps2 >= 0)
                    add_block(pb1, ps2, (wb1 * ws2 * base_vec).eval(), true);
                  if (ps1 >= 0 && pb2 >= 0) {
                    const Eigen::Matrix<double, 1, 6> v = (ws1 * wb2) * (base_vec.transpose() * M_R_mats[im_idx]);
                    add_block(ps1, pb2, v, true);
                  }
                }
              }
            };
            add_b_scalar(ai1.pb, wx1, ai2.pq, wq2, ai1.pq, wq1, ai2.pb, wx2);
            if constexpr (is_neutron)
              add_b_scalar(ai1.pb, wx1, ai2.pd, wd2, ai1.pd, wd1, ai2.pb, wx2);
          }

          // 5) Optional odd-parity X - B and X - {Q, D}
          if (do_xb) {
            if (!aniso) {
              const Eigen::Vector3d v_x1b2 = (wx1 * wx2 * 0.25 * twopi2 * t14) * r_vec;
              const Eigen::RowVector3d v_b1x2 = -(wx1 * wx2 * 0.25 * twopi2 * t14) * (r_vec.transpose() * R_mat);
              if (is_self) {
                if (ai1.px >= 0 && ai1.pb >= 0)
                  add_block(ai1.px, ai1.pb, (0.5 * (v_x1b2 + v_b1x2.transpose())).eval(), true);
              } else {
                if (ai1.px >= 0 && ai2.pb >= 0)
                  add_block(ai1.px, ai2.pb, v_x1b2, true);
                if (ai1.pb >= 0 && ai2.px >= 0)
                  add_block(ai1.pb, ai2.px, v_b1x2, true);
              }
            } else {
              Eigen::Matrix<double, 3, 6> G;
              for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 6; ++b) {
                  const int ib = voigt_i[b], jb = voigt_j[b];
                  const double d_bc = (ib == jb) ? 1. : 0.;
                  const double d_ab = (a == ib) ? 1. : 0.;
                  const double d_ac = (a == jb) ? 1. : 0.;
                  G(a, b) = (wx1 * wx2 * 0.25 * voigt_m[b] * twopi2) *
                            (t24 * (d_bc * r_vec(a) + d_ab * r_vec(jb) + d_ac * r_vec(ib))
                             - twopi2 * t36 * r_vec(a) * r_vec(ib) * r_vec(jb));
                }
              }
              const Eigen::Matrix<double, 3, 6> H_x1b2 = G * M_R_mats[im_idx];
              const Eigen::Matrix<double, 6, 3> H_b1x2 = -G.transpose() * R_mat;
              if (is_self) {
                if (ai1.px >= 0 && ai1.pb >= 0)
                  add_block(ai1.px, ai1.pb, (0.5 * (H_x1b2 + H_b1x2.transpose())).eval(), true);
              } else {
                if (ai1.px >= 0 && ai2.pb >= 0)
                  add_block(ai1.px, ai2.pb, H_x1b2, true);
                if (ai1.pb >= 0 && ai2.px >= 0)
                  add_block(ai1.pb, ai2.px, H_b1x2, true);
              }
            }
          }

          if (do_xq) {
            auto add_x_scalar = [&](int px1, double wx_1, int ps2, double ws_2,
                                    int ps1, double ws_1, int px2, double wx_2) {
              if (is_self) {
                if (px1 >= 0 && ps2 >= 0) {
                  const Eigen::Vector3d v = 0.5 * (wx_1 * ws_2 * twopi2 * t12) * (-r_vec + R_mat.transpose() * r_vec);
                  add_block(px1, ps2, v, true);
                }
              } else {
                if (px1 >= 0 && ps2 >= 0) {
                  const Eigen::Vector3d v = -(wx_1 * ws_2 * twopi2 * t12) * r_vec;
                  add_block(px1, ps2, v, true);
                }
                if (ps1 >= 0 && px2 >= 0) {
                  const Eigen::RowVector3d v = +(ws_1 * wx_2 * twopi2 * t12) * (r_vec.transpose() * R_mat);
                  add_block(ps1, px2, v, true);
                }
              }
            };
            add_x_scalar(ai1.px, wx1, ai2.pq, wq2, ai1.pq, wq1, ai2.px, wx2);
            if constexpr (is_neutron)
              add_x_scalar(ai1.px, wx1, ai2.pd, wd2, ai1.pd, wd1, ai2.px, wx2);
          }
        }
      }, ns.sufficient_k(r_search1));
    }

    nondiag_spmat.setFromTriplets(triplets.begin(), triplets.end());
  }

  void spec_correction(const std::vector<Geometry::Special> &specials, double alpha=1e-3, bool use_rr=true) {
    if (specials.empty()) return;
    const size_t n_v = params->n_params();
    const bool has_nd = (nondiag_spmat.rows() == static_cast<int>(n_v) && nondiag_spmat.nonZeros() > 0);
    std::vector<bool> is_spec_dof;
    std::vector<Eigen::Triplet<double>> p_trips;
    if (has_nd) {
      is_spec_dof.assign(n_v, false);
      p_trips.reserve(n_v + specials.size() * 40);
    }

    for (const auto &spec : specials) {
      // TODO inefficient?
      const auto it = std::find(params->atoms.begin(), params->atoms.end(), spec.atom);
      if (it == params->atoms.end()) continue;
      const int j = std::distance(params->atoms.begin(), it);
      if (params->is_refined(RefineParams::Type::X)) {
        const int idx = params->get_pos_vec(j, RefineParams::Type::X);
        if (idx >= 0) {
          if (has_nd) {
            for (int a = 0; a < 3; ++a) is_spec_dof[idx + a] = true;
            for (int a = 0; a < 3; ++a)
              for (int b = 0; b < 3; ++b)
                if (spec.Rspec_pos(a, b) != 0.)
                  p_trips.emplace_back(idx + a, idx + b, spec.Rspec_pos(a, b));
          }
          // correct gradient
          Eigen::Map<Eigen::Vector3d> v(&vn[idx], 3);
          v = (spec.Rspec_pos.transpose() * v).eval();
          // correct diagonal block
          double* a = am.data() + params->get_pos_mat_ll(j, RefineParams::Type::X);
          Eigen::Matrix3d m {{a[0], a[3], a[4]},
                             {a[3], a[1], a[5]},
                             {a[4], a[5], a[2]}};
          const double hmax = m.maxCoeff() * spec.n_mult;
          m = (spec.Rspec_pos.transpose() * m * spec.Rspec_pos * spec.n_mult).eval();
          if (use_rr)
            m += (hmax * alpha * (Eigen::Matrix3d::Identity()
                                  - spec.Rspec_pos * spec.Rspec_pos)).eval();
          else
            m += (hmax * alpha * Eigen::Matrix3d::Identity()).eval();
          a[0] = m(0,0);
          a[1] = m(1,1);
          a[2] = m(2,2);
          a[3] = m(0,1);
          a[4] = m(0,2);
          a[5] = m(1,2);
        }
      }
      if (params->is_refined(RefineParams::Type::B)) {
        const int idx = params->get_pos_vec(j, RefineParams::Type::B);
        const int pos = params->get_pos_mat_ll(j, RefineParams::Type::B);
        if (idx >= 0) {
          if (!params->aniso)
            am[pos] *= spec.n_mult;
          else {
            if (has_nd) {
              for (int a = 0; a < 6; ++a) is_spec_dof[idx + a] = true;
              for (int a = 0; a < 6; ++a)
                for (int b = 0; b < 6; ++b)
                  if (spec.Rspec_aniso(a, b) != 0.)
                    p_trips.emplace_back(idx + a, idx + b, spec.Rspec_aniso(a, b));
            }
            // correct gradient
            Eigen::Map<Eigen::VectorXd> v(&vn[idx], 6);
            v = (spec.Rspec_aniso.transpose() * v).eval();
            // correct diagonal block
            double* a = am.data() + pos;
            Eigen::MatrixXd m {{ a[0],  a[6],  a[7],  a[8],  a[9], a[10]},
                               { a[6],  a[1], a[11], a[12], a[13], a[14]},
                               { a[7], a[11],  a[2], a[15], a[16], a[17]},
                               { a[8], a[12], a[15],  a[3], a[18], a[19]},
                               { a[9], a[13], a[16], a[18],  a[4], a[20]},
                               {a[10], a[14], a[17], a[19], a[20],  a[5]}};
            const double hmax = m.maxCoeff() * spec.n_mult;
            m = (spec.Rspec_aniso.transpose() * m * spec.Rspec_aniso * spec.n_mult).eval();
            if (use_rr)
              m += (hmax * alpha * (Eigen::Matrix<double,6,6>::Identity()
                                    - spec.Rspec_aniso * spec.Rspec_aniso)).eval();
            else
              m += (hmax * alpha * Eigen::Matrix<double,6,6>::Identity()).eval();
            for (int i = 0; i < 6; ++i)
              a[i] = m(i, i);
            for (int j2 = 0, i = 6; j2 < 6; ++j2)
              for (int k = j2 + 1; k < 6; ++k, ++i)
                a[i] = m(j2, k);
            for (auto t2 : {RefineParams::Type::Q, RefineParams::Type::D}) {
              const int pos_mix = params->get_pos_mat_mixed_ll(j, RefineParams::Type::B, t2);
              if (pos_mix >= 0) {
                Eigen::Map<Eigen::Matrix<double, 6, 1>> vm(&am[pos_mix]);
                vm = (spec.Rspec_aniso.transpose() * vm).eval();
              }
            }
          }
        }
      }
    }
    if (has_nd) {
      for (size_t i = 0; i < n_v; ++i)
        if (!is_spec_dof[i])
          p_trips.emplace_back(static_cast<int>(i), static_cast<int>(i), 1.0);
      Eigen::SparseMatrix<double> P_spec(n_v, n_v);
      P_spec.setFromTriplets(p_trips.begin(), p_trips.end());
      nondiag_spmat = (P_spec.transpose() * nondiag_spmat * P_spec).eval();
    }
  }
};



} // namespace servalcat
#endif
