// Author: "Keitaro Yamashita, Garib N. Murshudov"
// MRC Laboratory of Molecular Biology

#ifndef SERVALCAT_REFINE_CGSOLVE_HPP_
#define SERVALCAT_REFINE_CGSOLVE_HPP_

#include "ll.hpp"
#include "geom.hpp"
#include <ostream>
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>
#include <gemmi/logger.hpp> // for gemmi::Logger
#include <Eigen/Sparse>
#include <Eigen/IterativeLinearSolvers>

namespace servalcat {

inline Eigen::VectorXd
diagonal_preconditioner_inplace(Eigen::SparseMatrix<double> &mat) {
  const int n = static_cast<int>(mat.cols());
  Eigen::VectorXd p_diag(n);
  for (int j = 0; j < mat.outerSize(); ++j) {
    double d = 0.;
    for (Eigen::SparseMatrix<double>::InnerIterator it(mat, j); it; ++it) {
      if (it.index() == j) {
        d = it.value();
        break;
      }
    }
    p_diag[j] = (d > 0.) ? (1.0 / std::sqrt(d)) : 1.0;
  }
  for (int j = 0; j < mat.outerSize(); ++j) {
    const double pj = p_diag[j];
    for (Eigen::SparseMatrix<double>::InnerIterator it(mat, j); it; ++it) {
      const int i = static_cast<int>(it.index());
      if (i == j) {
        if (it.value() > 0. || it.value() == 0.)
          it.valueRef() = 1.0; // exact unit diagonal after symmetric scaling
        else
          it.valueRef() *= pj * pj;
      } else {
        it.valueRef() *= p_diag[i] * pj;
      }
    }
  }
  return p_diag;
}

// Keep legacy helper returning a diagonal SparseMatrix if called externally
inline Eigen::SparseMatrix<double>
diagonal_preconditioner(Eigen::SparseMatrix<double> &mat) {
  Eigen::VectorXd p_diag = diagonal_preconditioner_inplace(mat);
  const int n = static_cast<int>(p_diag.size());
  Eigen::SparseMatrix<double> pmat(n, n);
  pmat.reserve(Eigen::VectorXi::Constant(n, 1));
  for (int j = 0; j < n; ++j)
    pmat.insert(j, j) = p_diag[j];
  pmat.makeCompressed();
  return pmat;
}

struct CgSolve {
  struct Stats {
    double gamma_in = 0.;
    double gamma_out = 0.;
    int n_gamma_cycles = 0;
    int n_iter_total = 0;
    int n_iter_last = 0;
    double n_iter_equiv = 0.;
    int n_blocks = 1;
    std::vector<int> block_iters;
    std::vector<std::string> block_names;
    int n_neg_curv = 0;
    int n_diverge = 0;
    bool converged = false;
    int n_params = 0;
    long long nnz_geom = 0;
    long long nnz_ll = 0;
    long long nnz_ll_nondiag = 0;
    long long nnz_all = 0;
  };

  // Compact strictly-lower-triangular CSR representation of a symmetric diagonal block
  // A_block = diag(diag_a) + L + L^T, enabling both cache-friendly symmetric SpMV
  // and zero-setup SSOR preconditioning via Eisenstat's trick
  // (Eisenstat 1981 doi: 10.1137/0902001).
  struct SymBlockCSR {
    int m = 0;
    bool unit_diag = true;
    long long nnz_block = 0;
    std::vector<double> diag_a;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<double> val;

    void build(const Eigen::SparseMatrix<double> &am, int b0, int b1) {
      m = b1 - b0;
      unit_diag = true;
      diag_a.assign(m, 1.0);
      std::vector<int> row_deg(m, 0);
      long long n_off = 0;
      for (int j = 0; j < m; ++j) {
        bool found_diag = false;
        for (Eigen::SparseMatrix<double>::InnerIterator it(am, b0 + j); it; ++it) {
          const int i = static_cast<int>(it.index()) - b0;
          if (i < 0 || i >= m) continue;
          if (i == j) {
            diag_a[j] = it.value();
            found_diag = true;
            if (std::abs(it.value() - 1.0) > 1e-12)
              unit_diag = false;
          } else if (i > j && it.value() != 0.) {
            ++row_deg[i];
            ++n_off;
          }
        }
        if (!found_diag)
          diag_a[j] = 1.0;
      }
      nnz_block = m + 2 * n_off;
      row_ptr.resize(m + 1);
      row_ptr[0] = 0;
      for (int i = 0; i < m; ++i)
        row_ptr[i + 1] = row_ptr[i] + row_deg[i];
      col_idx.resize(row_ptr[m]);
      val.resize(row_ptr[m]);
      std::vector<int> wpos = row_ptr;
      // Iterating columns j = 0..m-1 inserts column indices in strictly ascending order per row i
      for (int j = 0; j < m; ++j) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(am, b0 + j); it; ++it) {
          const int i = static_cast<int>(it.index()) - b0;
          if (i > j && i < m && it.value() != 0.) {
            const int p = wpos[i]++;
            col_idx[p] = j;
            val[p] = it.value();
          }
        }
      }
    }

    double min_shifted_diag(double gam) const {
      if (unit_diag)
        return 1.0 + gam;
      double mn = std::numeric_limits<double>::infinity();
      for (double d : diag_a)
        if (d + gam < mn) mn = d + gam;
      return mn;
    }

    // y = (A_block + gam * I) * x
    void spmv(const Eigen::VectorXd &x, double gam, Eigen::VectorXd &y) const {
      const double *xp = x.data();
      double *yp = y.data();
      if (unit_diag) {
        const double dg = 1.0 + gam;
        for (int i = 0; i < m; ++i)
          yp[i] = dg * xp[i];
      } else {
        for (int i = 0; i < m; ++i)
          yp[i] = (diag_a[i] + gam) * xp[i];
      }
      for (int i = 0; i < m; ++i) {
        double acc = 0.;
        const double xi = xp[i];
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
          const int j = col_idx[k];
          const double v = val[k];
          acc += v * xp[j];
          yp[j] += v * xi;
        }
        yp[i] += acc;
      }
    }

    // Forward solve (c * I + L) * s = u
    void solve_L(double inv_c, const Eigen::VectorXd &u, Eigen::VectorXd &s) const {
      const double *up = u.data();
      double *sp = s.data();
      for (int i = 0; i < m; ++i) {
        double acc = up[i];
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
          acc -= val[k] * sp[col_idx[k]];
        sp[i] = acc * inv_c;
      }
    }

    // Backward solve (c * I + L^T) * t = p
    void solve_Lt(double inv_c, const Eigen::VectorXd &p, Eigen::VectorXd &t) const {
      t = p;
      double *tp = t.data();
      for (int i = m - 1; i >= 0; --i) {
        const double ti = (tp[i] *= inv_c);
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
          tp[col_idx[k]] -= val[k] * ti;
      }
    }

    // Multiply y = (c * I + L^T) * x
    void mul_Lt(double c, const Eigen::VectorXd &x, Eigen::VectorXd &y) const {
      const double *xp = x.data();
      double *yp = y.data();
      for (int i = 0; i < m; ++i)
        yp[i] = c * xp[i];
      for (int i = 0; i < m; ++i) {
        const double xi = xp[i];
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
          yp[col_idx[k]] += val[k] * xi;
      }
    }

    // Exact unpreconditioned squared residual ||(c * I + L) * hat_r||_2^2 without temporary allocation
    double exact_rnorm2(double c, const Eigen::VectorXd &hat_r) const {
      const double *hp = hat_r.data();
      double sum2 = 0.;
      for (int i = 0; i < m; ++i) {
        double ri = c * hp[i];
        for (int k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
          ri += val[k] * hp[col_idx[k]];
        sum2 += ri * ri;
      }
      return sum2;
    }
  };

  const GeomTarget *geom;
  const LL *ll;
  double gamma = 0.;
  double toler = 1.e-4;
  int ncycle = 2000;
  int max_gamma_cyc = 500;
  bool split_blocks = true;
  bool use_ssor = true;
  double ssor_omega = 1.0;
  Stats stats;
  CgSolve(const GeomTarget *geom, const LL *ll)
    : geom(geom), ll(ll) {}

private:
  // Solve (A_block + gamma * I) * dv_b = b_sub on a single decoupled block
  void solve_subblock(const SymBlockCSR &blk,
                      const Eigen::VectorXd &b_sub,
                      double total_vnorm2,
                      double &gamma_io,
                      Eigen::VectorXd &dv_b,
                      int &out_iter_total,
                      int &out_iter_last,
                      int &out_gamma_cycs,
                      int &out_neg_curv,
                      int &out_diverge,
                      bool &out_converged,
                      const std::string &blk_tag,
                      const gemmi::Logger &logger) const {
    const int m = blk.m;
    dv_b.resize(m);
    dv_b.setZero();
    out_iter_total = 0;
    out_iter_last = 0;
    out_gamma_cycs = 0;
    out_neg_curv = 0;
    out_diverge = 0;
    out_converged = false;
    if (m == 0) {
      out_converged = true;
      return;
    }

    const double bnorm2 = b_sub.squaredNorm();
    const double test_lim = std::max({toler * toler * bnorm2,
                                      1e-4 * toler * toler * total_vnorm2,
                                      std::numeric_limits<double>::min()});
    if (bnorm2 < test_lim) {
      out_converged = true;
      return;
    }

    const double omega = std::clamp(ssor_omega, 0.1, 1.95);
    const std::string prefix = blk_tag.empty() ? "" : ("[" + blk_tag + "] ");
    double gamma_save = 0.;
    bool gamma_flag = false;
    bool conver_flag = false;
    Eigen::VectorXd dv_save = Eigen::VectorXd::Zero(m);
    double step = 0.05;

    Eigen::VectorXd r(m), p(m), tmp(m), t_vec, u_vec, s_vec, hat_x, hat_r;
    if (use_ssor) {
      t_vec.resize(m);
      u_vec.resize(m);
      s_vec.resize(m);
      hat_x.resize(m);
      hat_r.resize(m);
    }

    for (int gamma_cyc = 0; gamma_cyc < max_gamma_cyc; ++gamma_cyc, gamma_io += step) {
      if (blk_tag.empty() || gamma_cyc > 0 || gamma_io != 0.)
        logger.mesg(prefix, "Trying gamma equal ", std::to_string(gamma_io));

      if (blk.min_shifted_diag(gamma_io) <= 0.) {
        ++out_neg_curv;
        logger.mesg(prefix, "Non-positive curvature with gamma equal ", std::to_string(gamma_io));
        step *= 1.05;
      } else {
        const bool dv_is_zero = (!conver_flag && !gamma_flag) || dv_b.squaredNorm() == 0.;
        double r_init = bnorm2;
        if (dv_is_zero) {
          r = b_sub;
        } else {
          blk.spmv(dv_b, gamma_io, tmp);
          r.noalias() = b_sub - tmp;
          r_init = r.squaredNorm();
        }
        if (r_init < test_lim) {
          out_converged = true;
          break;
        }

        const bool ssor_active = use_ssor && blk.unit_diag;
        double c = 1.0, inv_c = 1.0, mu = 1.0;
        double rho0 = 0.;
        if (ssor_active) {
          const double d_gam = 1.0 + gamma_io;
          c = d_gam / omega;
          inv_c = 1.0 / c;
          mu = 2.0 * c - d_gam;
          if (dv_is_zero)
            hat_x.setZero();
          else
            blk.mul_Lt(c, dv_b, hat_x);
          blk.solve_L(inv_c, r, hat_r);
          p = hat_r;
          rho0 = hat_r.squaredNorm();
        } else {
          p = r;
          rho0 = r_init;
        }

        const double rho_init = rho0;
        double hat_direct_lim = test_lim * (rho_init / std::max(r_init, 1e-300));

        bool exit_flag = false;
        out_iter_last = 0;
        for (int itr = 0; itr < ncycle; ++itr) {
          if (ssor_active) {
            blk.solve_Lt(inv_c, p, t_vec);
            u_vec.noalias() = p - mu * t_vec;
            blk.solve_L(inv_c, u_vec, s_vec);
            tmp.noalias() = t_vec + s_vec;
          } else {
            blk.spmv(p, gamma_io, tmp);
          }

          const double ptmp = p.dot(tmp);
          if (ptmp <= 0.) {
            ++out_neg_curv;
            logger.mesg(prefix, "Non-positive curvature with gamma equal ", std::to_string(gamma_io));
            step *= 1.05;
            break;
          }

          ++out_iter_total;
          out_iter_last = itr + 1;
          const double alpha = rho0 / ptmp;
          const double rho1 = rho0;
          bool reached_tol = false;

          if (ssor_active) {
            hat_x.noalias() += alpha * p;
            hat_r.noalias() -= alpha * tmp;
            rho0 = hat_r.squaredNorm();
            if (rho0 <= hat_direct_lim || (itr & 7) == 7 || itr + 1 == ncycle) {
              const double rn2 = blk.exact_rnorm2(c, hat_r);
              if (rn2 < test_lim) {
                blk.solve_Lt(inv_c, hat_x, dv_b);
                reached_tol = true;
              } else if (rho0 <= hat_direct_lim) {
                hat_direct_lim = rho0 * (0.5 * test_lim / rn2);
              }
            }
          } else {
            dv_b.noalias() += alpha * p;
            r.noalias() -= alpha * tmp;
            rho0 = r.squaredNorm();
            reached_tol = (rho0 < test_lim);
          }

          if (reached_tol) {
            out_converged = true;
            if (!gamma_flag) {
              if (blk_tag.empty())
                logger.mesg("Convergence reached after ", std::to_string(itr + 1), " iterations with no gamma cycles");
              exit_flag = true;
              break;
            } else if (conver_flag) {
              logger.mesg(prefix, "Convergence reached with gamma equal ", std::to_string(gamma_io));
              step *= 1.01;
              exit_flag = true;
              break;
            } else {
              conver_flag = true;
              gamma_save = gamma_io;
              dv_save = dv_b;
              gamma_io = std::max(0., gamma_io - step / 5.);
              step = std::max(step / 1.1, 0.0001);
              logger.mesg(prefix, "Gamma decreased to ", std::to_string(gamma_io));
              exit_flag = true;
              break;
            }
          }

          if (!std::isfinite(rho0) || !std::isfinite(alpha)) {
            ++out_diverge;
            logger.mesg(prefix, "Not converging with gamma equal ", std::to_string(gamma_io));
            step *= 1.05;
            break;
          }
          const double beta = rho0 / rho1;
          if (ssor_active)
            p = hat_r + beta * p;
          else
            p = r + beta * p;
        }
        if (ssor_active && !out_converged)
          blk.solve_Lt(inv_c, hat_x, dv_b);
        if (exit_flag) break;
      }

      if (max_gamma_cyc == 1) break; // test
      ++out_gamma_cycs;
      gamma_flag = true;
      if (!conver_flag)
        dv_b.setZero();
      else {
        dv_b = dv_save;
        gamma_io = gamma_save;
        logger.mesg(prefix, "Back to gamma equal ", std::to_string(gamma_io));
      }
    }
  }

public:
  template<typename Preconditioner = Eigen::IdentityPreconditioner>
  Eigen::VectorXd solve(double weight, const gemmi::Logger& logger){
    stats = Stats{};
    stats.gamma_in = gamma;
    Eigen::VectorXd vn = Eigen::VectorXd::Map(geom->vn.data(), geom->vn.size());
    Eigen::SparseMatrix<double> am = geom->make_spmat();
    stats.n_params = static_cast<int>(am.cols());
    stats.nnz_geom = am.nonZeros();
    logger.mesg("diag(geom) min= ", std::to_string(am.diagonal().minCoeff()),
                " max= ", std::to_string(am.diagonal().maxCoeff()));
    if (ll != nullptr) {
      auto ll_mat = ll->make_spmat();
      stats.nnz_ll = ll_mat.nonZeros();
      stats.nnz_ll_nondiag = ll->nondiag_spmat.nonZeros();
      logger.mesg("diag(data) min= ", std::to_string(ll_mat.diagonal().minCoeff()),
                  " max= ", std::to_string(ll_mat.diagonal().maxCoeff()));
      vn += Eigen::VectorXd::Map(ll->vn.data(), ll->vn.size()) * weight;
      am += ll_mat * weight;
    }
    stats.nnz_all = am.nonZeros();
    logger.mesg("diag(all) min= ", std::to_string(am.diagonal().minCoeff()),
                " max= ", std::to_string(am.diagonal().maxCoeff()));
    const int n = static_cast<int>(am.cols());
    if (n == 0) {
      stats.converged = true;
      return Eigen::VectorXd();
    }

    // In-place symmetric Jacobi scaling
    Eigen::VectorXd p_diag = diagonal_preconditioner_inplace(am);
    vn.array() *= p_diag.array();

    // Non-Identity template Preconditioner (e.g. IncompleteCholesky when use_ic=true)
    if constexpr (!std::is_same_v<Preconditioner, Eigen::IdentityPreconditioner>) {
      if (gamma == 0 && max_gamma_cyc == 1) {
        Eigen::ConjugateGradient<Eigen::SparseMatrix<double>, Eigen::Lower|Eigen::Upper,
                                 Preconditioner> cg;
        Eigen::VectorXd dv(n);
        cg.setMaxIterations(ncycle);
        cg.setTolerance(toler);
        cg.compute(am);
        dv = cg.solve(vn);
        stats.n_iter_total = static_cast<int>(cg.iterations());
        stats.n_iter_last = stats.n_iter_total;
        stats.n_iter_equiv = static_cast<double>(stats.n_iter_total);
        stats.block_iters = {stats.n_iter_total};
        stats.block_names = {"all"};
        stats.converged = (cg.info() == Eigen::Success);
        stats.gamma_out = gamma;
        logger.mesg("#iterations:     ", std::to_string(cg.iterations()), "\n",
                    "estimated error: ", std::to_string(cg.error()));
        return (p_diag.array() * dv.array()).matrix();
      }
    }

    // Detect strictly decoupled contiguous parameter-type blocks (e.g. X vs B/Q/D)
    std::vector<std::pair<int, std::string>> cand_ends;
    if (split_blocks && geom != nullptr && geom->params != nullptr) {
      int cum = 0;
      for (auto t : RefineParams::Types) {
        const int nb = static_cast<int>(geom->params->npar_per_atom(t) *
                                        geom->params->param_to_atom(t).size());
        if (nb > 0) {
          cum += nb;
          cand_ends.emplace_back(cum, RefineParams::type2str(t));
        }
      }
    }

    struct BlockRange { int b0; int b1; std::string label; };
    std::vector<BlockRange> blocks;
    if (cand_ends.size() <= 1 || cand_ends.back().first != n) {
      blocks.push_back({0, n, cand_ends.size() == 1 ? cand_ends[0].second : "all"});
    } else {
      int start = 0, reach = 0;
      size_t ic = 0;
      std::string cur_label;
      for (int j = 0; j < n; ++j) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(am, j); it; ++it)
          if (it.value() != 0. && it.index() > reach)
            reach = static_cast<int>(it.index());
        while (ic < cand_ends.size() && cand_ends[ic].first - 1 < j) {
          if (!cur_label.empty()) cur_label += "+";
          cur_label += cand_ends[ic].second;
          ++ic;
        }
        if (ic < cand_ends.size() && j == cand_ends[ic].first - 1 && reach == j) {
          if (!cur_label.empty()) cur_label += "+";
          cur_label += cand_ends[ic].second;
          blocks.push_back({start, j + 1, cur_label});
          cur_label.clear();
          start = j + 1;
          reach = start;
          ++ic;
        }
      }
      if (start < n) {
        while (ic < cand_ends.size()) {
          if (!cur_label.empty()) cur_label += "+";
          cur_label += cand_ends[ic].second;
          ++ic;
        }
        blocks.push_back({start, n, cur_label.empty() ? "all" : cur_label});
      }
    }

    stats.n_blocks = static_cast<int>(blocks.size());
    const double total_vnorm2 = vn.squaredNorm();
    Eigen::VectorXd dv = Eigen::VectorXd::Zero(n);

    if (blocks.size() == 1) {
      SymBlockCSR blk;
      blk.build(am, 0, n);
      int it_tot = 0, it_last = 0, gam_cyc = 0, neg_c = 0, div_c = 0;
      bool conv = false;
      solve_subblock(blk, vn, total_vnorm2, gamma, dv,
                     it_tot, it_last, gam_cyc, neg_c, div_c, conv, "", logger);
      stats.n_iter_total = it_tot;
      stats.n_iter_last = it_last;
      stats.n_iter_equiv = static_cast<double>(it_tot);
      stats.n_gamma_cycles = gam_cyc;
      stats.n_neg_curv = neg_c;
      stats.n_diverge = div_c;
      stats.converged = conv;
      stats.block_iters = {it_tot};
      stats.block_names = {blocks[0].label};
      stats.gamma_out = gamma;
      return (p_diag.array() * dv.array()).matrix();
    }

    logger.mesg("Trying gamma equal ", std::to_string(gamma));
    const double gamma_in_val = gamma;
    double gamma_max_out = gamma_in_val;
    int max_it_tot = 0, max_it_last = 0;
    double weighted_iters = 0.;
    long long total_blk_nnz = 0;
    bool all_conv = true;
    std::string summary_parts;

    for (const auto &br : blocks) {
      SymBlockCSR blk;
      blk.build(am, br.b0, br.b1);
      Eigen::VectorXd b_sub = vn.segment(br.b0, br.b1 - br.b0);
      Eigen::VectorXd dv_sub;
      double gam_b = gamma_in_val;
      int it_tot = 0, it_last = 0, gam_cyc = 0, neg_c = 0, div_c = 0;
      bool conv = false;
      solve_subblock(blk, b_sub, total_vnorm2, gam_b, dv_sub,
                     it_tot, it_last, gam_cyc, neg_c, div_c, conv, br.label, logger);
      dv.segment(br.b0, br.b1 - br.b0) = dv_sub;
      gamma_max_out = std::max(gamma_max_out, gam_b);
      max_it_tot = std::max(max_it_tot, it_tot);
      max_it_last = std::max(max_it_last, it_last);
      weighted_iters += static_cast<double>(blk.nnz_block) * static_cast<double>(it_tot);
      total_blk_nnz += blk.nnz_block;
      stats.n_gamma_cycles += gam_cyc;
      stats.n_neg_curv += neg_c;
      stats.n_diverge += div_c;
      all_conv = all_conv && conv;
      stats.block_iters.push_back(it_tot);
      stats.block_names.push_back(br.label);
      if (!summary_parts.empty()) summary_parts += ", ";
      summary_parts += br.label + "=" + std::to_string(it_tot);
    }

    gamma = gamma_max_out;
    stats.n_iter_total = max_it_tot;
    stats.n_iter_last = max_it_last;
    stats.n_iter_equiv = (total_blk_nnz > 0)
      ? (weighted_iters / static_cast<double>(total_blk_nnz))
      : static_cast<double>(max_it_tot);
    stats.converged = all_conv;
    stats.gamma_out = gamma;
    if (all_conv && stats.n_gamma_cycles == 0)
      logger.mesg("Convergence reached after ", std::to_string(max_it_last),
                  " iterations (blocks: ", summary_parts, ") with no gamma cycles");
    return (p_diag.array() * dv.array()).matrix();
  }
};

} // namespace servalcat
#endif
