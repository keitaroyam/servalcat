"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology
    
This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import argparse
import gemmi
import numpy
import time
import os
from servalcat.utils import logger
from servalcat.xtal import sigmaa
from servalcat import utils
from servalcat import ext

#import line_profiler
#profile = line_profiler.LineProfiler()
#import atexit
#atexit.register(profile.print_stats)

integr = sigmaa.integr

def add_arguments(parser):
    parser.description = 'Convert intensity to amplitude'
    parser.add_argument('--hklin', required=True,
                        help='Input MTZ file')
    parser.add_argument('--hklin_index', type=int, default=0,
                        help='block index if hklin is mmcif file (default: %(default)d)')
    parser.add_argument('--labin', 
                        help='MTZ column for I,SIGI')
    parser.add_argument('--d_min', type=float)
    parser.add_argument('--d_max', type=float)
    parser.add_argument('--nbins', type=int,
                        help="Number of bins (default: auto)")
    parser.add_argument('-o','--output_prefix',
                        help='output file name prefix')
# add_arguments()

def parse_args(arg_list):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return parser.parse_args(arg_list)
# parse_args()

def line_search_Sigma(S0, ln_shift, g, f0, compute_ll_func, S_min=0.0, c1=1e-4):
    """
    Line search with expansion (if initial step is too small)
    and backtracking (if initial step is too large).
    """
    S_floor = max(float(S_min), float(numpy.finfo(float).tiny))
    directional_grad = g * ln_shift  # Always < 0 for a descent direction
    alpha = 1.0
    S_trial = max(S_floor, S0 * numpy.exp(alpha * ln_shift))
    f_trial = compute_ll_func(S_trial)
    df = f0 - f_trial
    # Check if alpha = 1.0 satisfies Armijo sufficient decrease
    is_armijo = df >= -c1 * alpha * directional_grad
    # When data are noisy (S0 << sigma_I), the log-likelihood becomes nearly flat
    is_flat_region = (df > 0) and (S0 <= 10.0 * S_floor or abs(directional_grad) < 1e-3)
    if is_armijo or is_flat_region: # expansion
        best_S, best_f, best_alpha = S_trial, f_trial, alpha
        for _ in range(3):
            alpha_next = alpha * 2.0
            S_next = max(S_floor, S0 * numpy.exp(alpha_next * ln_shift))
            f_next = compute_ll_func(S_next)
            # Keep expanding as long as likelihood improves
            if f_next < best_f:
                best_f = f_next
                best_S = S_next
                best_alpha = alpha_next
                alpha = alpha_next
            else:
                break
        return best_S, best_f, True, best_alpha
    else: # backtracking
        for _ in range(6): # Test down to alpha = 0.5^6 ≈ 0.0156
            alpha *= 0.5
            S_trial = max(S_floor, S0 * numpy.exp(alpha * ln_shift))
            f_trial = compute_ll_func(S_trial)
            df = f0 - f_trial
            is_armijo = df >= -c1 * alpha * directional_grad
            is_flat_region = (df > 0) and (S0 <= 10.0 * S_floor or abs(directional_grad) < 1e-3)
            if is_armijo or is_flat_region:
                return S_trial, f_trial, True, alpha
                
        # Line search failed to find a lower point
        return S0, f0, False, 0.0

def optimize_Sigma(hkldata, B, max_cycle=10, gtol=1e-4, ftol=1e-7):
    S_converged = [False for _ in hkldata.binned("ml")]
    k_ani = hkldata.debye_waller_factors(b_cart=B)
    Io = hkldata.df.I.to_numpy()
    sigIo = hkldata.df.SIGI.to_numpy()
    epsilon = hkldata.df.epsilon.to_numpy()
    c = hkldata.df.centric.to_numpy() + 1
    llweight = hkldata.df.llweight.to_numpy()
    
    for i, (i_bin, idxes) in enumerate(hkldata.binned("ml")):
        #logger.writeln("Bin {}".format(i_bin))
        zeros_bin = numpy.zeros(len(idxes))
        S0 = hkldata.binned_df["ml"].loc[i_bin, "S0"]
        k_ani2_bin = numpy.maximum(k_ani[idxes]**2, 1e-30)
        sig_bin = sigIo[idxes] / (epsilon[idxes] * k_ani2_bin)
        sig_pos = sig_bin[numpy.isfinite(sig_bin) & (sig_bin > 0)]
        S_min = 1e-6 * float(numpy.median(sig_pos)) if sig_pos.size > 0 else float(numpy.finfo(float).tiny)
        valid_sig3 = (
            numpy.isfinite(Io[idxes]) & numpy.isfinite(sigIo[idxes]) &
            (sigIo[idxes] > 0) & (llweight[idxes] > 0) & numpy.isfinite(k_ani2_bin)
        )
        if numpy.any(valid_sig3):
            w_b = llweight[idxes][valid_sig3] * (k_ani2_bin[valid_sig3] ** 2)
            w_b_sum = float(numpy.sum(w_b))
            if w_b_sum > 0.0:
                i_sig3 = numpy.maximum(0.0, Io[idxes][valid_sig3] - 3.0 * sigIo[idxes][valid_sig3]) / (
                    epsilon[idxes][valid_sig3] * k_ani2_bin[valid_sig3]
                )
                S_min = max(S_min, 0.25 * float(numpy.sum(w_b * i_sig3) / w_b_sum))
        if S0 < S_min:
            S0 = S_min
        for j in range(max_cycle):
            #print(f"{i_bin=} {j=} {S0=}")
            compute_bin_ll = lambda x: numpy.nansum(integr.ll_int(Io[idxes], sigIo[idxes], k_ani[idxes],
                                                                  x * epsilon[idxes],
                                                                  zeros_bin, c[idxes],
                                                                  llweight[idxes]))
            f0 = compute_bin_ll(S0)
            g, H = ll_shift_bin_S(Io[idxes], sigIo[idxes], k_ani[idxes],
                                  S0, c[idxes], epsilon[idxes],
                                  llweight[idxes])
            ln_shift = numpy.clip(-g / (H + 1e-6), -4., 4.)
            S_next, f_next, step_accepted, alpha_used = line_search_Sigma(S0=S0,
                                                                          ln_shift=ln_shift,
                                                                          g=g,
                                                                          f0=f0,
                                                                          compute_ll_func=compute_bin_ll,
                                                                          S_min=S_min)
            #print(i_bin, "S_next, f_next, step_accepted, alpha_used", S_next, f_next, step_accepted, alpha_used)
            
            if step_accepted:
                df = f0 - f_next  # Positive value indicates decrease in objective
                S0 = S_next
                f0 = f_next
            
                # Check function convergence ONLY on full/expanded steps
                if alpha_used >= 1.0 and df < ftol * (abs(f0) + 1.0):
                    S_converged[i] = True
                    break
            else:
                break  # Exit cycle if search cannot find a valid descent direction
        hkldata.binned_df["ml"].loc[i_bin, "S0"] = S0
    #print(f"{S_converged=}")
    return S_converged
# optimize_Sigma

def determine_initial_Sigma(hkldata, B):
    k_ani = numpy.asarray(hkldata.debye_waller_factors(b_cart=B))
    hkldata.binned_df["ml"]["S0"] = 1.
    I = hkldata.df.I.to_numpy()
    sigI = hkldata.df.SIGI.to_numpy()
    eps = hkldata.df.epsilon.to_numpy()
    k_ani2 = numpy.maximum(k_ani**2, 1e-30)
    I_over_eps = I / (eps * k_ani2)
    sig_over_eps = sigI / (eps * k_ani2)
    sig_all_pos = sig_over_eps[numpy.isfinite(sig_over_eps) & (sig_over_eps > 0)]
    global_fallback = 0.1 * float(numpy.median(sig_all_pos)) if sig_all_pos.size > 0 else float(numpy.finfo(float).tiny)
    # Deterministic anisotropic weights k_ani^4 suppress 1/k_ani^2 noise blowup
    # along weak directions without introducing 1/sigI^2 bias.
    w_all = k_ani2**2
    prev_s0 = None
    for i_bin, idxes in hkldata.binned("ml"):
        valid = numpy.isfinite(I_over_eps[idxes]) & numpy.isfinite(w_all[idxes])
        if numpy.any(valid):
            ii = idxes[valid]
            w_sum = numpy.sum(w_all[ii])
            S0 = numpy.sum(w_all[ii] * I_over_eps[ii]) / w_sum if w_sum > 0 else numpy.nanmean(I_over_eps[ii])
        else:
            S0 = numpy.nanmean(I_over_eps[idxes])
        if not numpy.isfinite(S0) or S0 <= 0:
            if prev_s0 is not None:
                S0 = 0.5 * prev_s0
            else:
                sb = sig_over_eps[idxes]
                sb_pos = sb[numpy.isfinite(sb) & (sb > 0)]
                S0 = 0.1 * float(numpy.median(sb_pos)) if sb_pos.size > 0 else global_fallback
        prev_s0 = S0
        hkldata.binned_df["ml"].loc[i_bin, "S0"] = S0
    logger.writeln("Initial estimates:")
    cols = hkldata.binned_df["ml"].columns.intersection(["d_max", "d_min", "S0"], sort=False)
    logger.writeln(hkldata.binned_df["ml"][cols].to_string())
# determine_initial_Sigma()

def determine_Sigma_and_aniso(hkldata, xtol=1e-4, ftol_rel=1e-7):
    B = gemmi.SMat33d(0,0,0,0,0,0)
    determine_initial_Sigma(hkldata, B)
    optimize_Sigma(hkldata, B)

    adpdirs = utils.model.adp_constraints(hkldata.sg.operations(), hkldata.cell, tr0=True)
    n_adp = adpdirs.shape[0]
    logger.writeln("ADP free parameters = {}".format(n_adp))
    if n_adp == 0:
        logger.writeln("Converged in cycle 0")
        logger.writeln("Refined estimates:")
        logger.writeln(hkldata.binned_df["ml"].to_string())
        logger.writeln("B_aniso= {}".format(B))
        return B

    ssqmat = hkldata.ssq_mat()
    # Log Wilson variance per reflection: eta_i = ln(S0_{b(i)}) - (x @ q_mat)_i + ln(eps_i),
    # where B_6 = x @ adpdirs and k_ani^2 = exp(-2 * (B_6 @ ssqmat)).
    q_mat = 2.0 * numpy.dot(adpdirs, ssqmat)

    Io = hkldata.df.I.to_numpy()
    sigIo = hkldata.df.SIGI.to_numpy()
    eps = hkldata.df.epsilon.to_numpy()
    c = hkldata.df.centric.to_numpy() + 1
    llw = hkldata.df.llweight.to_numpy()
    zeros_all = numpy.zeros(len(Io))

    bins = list(hkldata.binned("ml"))
    n_bins = len(bins)
    bin_ids = [b for b, _ in bins]
    idx_list = [idxes for _, idxes in bins]

    def calc_u_min(k_ani_cur):
        k_ani2_all = numpy.maximum(k_ani_cur**2, 1e-30)
        out = numpy.empty(n_bins)
        for m, idxes in enumerate(idx_list):
            k2_b = k_ani2_all[idxes]
            sb = sigIo[idxes] / (eps[idxes] * k2_b)
            sb_pos = sb[numpy.isfinite(sb) & (sb > 0)]
            S_floor = 1e-6 * float(numpy.median(sb_pos)) if sb_pos.size > 0 else float(numpy.finfo(float).tiny)
            valid_s3 = (
                numpy.isfinite(Io[idxes]) & numpy.isfinite(sigIo[idxes]) &
                (sigIo[idxes] > 0) & (llw[idxes] > 0) & numpy.isfinite(k2_b)
            )
            if numpy.any(valid_s3):
                w_b = llw[idxes][valid_s3] * (k2_b[valid_s3] ** 2)
                w_b_sum = float(numpy.sum(w_b))
                if w_b_sum > 0.0:
                    i_sig3 = numpy.maximum(0.0, Io[idxes][valid_s3] - 3.0 * sigIo[idxes][valid_s3]) / (
                        eps[idxes][valid_s3] * k2_b[valid_s3]
                    )
                    S_floor = max(S_floor, 0.25 * float(numpy.sum(w_b * i_sig3) / w_b_sum))
            out[m] = numpy.log(max(S_floor, float(numpy.finfo(float).tiny)))
        return out

    def eval_f_and_kani(x_vec, u_vec):
        b6 = numpy.dot(x_vec, adpdirs)
        k_ani_v = numpy.exp(numpy.clip(-numpy.dot(b6, ssqmat), -80.0, 80.0))
        S_per_ref = numpy.full(len(Io), numpy.nan)
        for m, idxes in enumerate(idx_list):
            S_per_ref[idxes] = numpy.exp(u_vec[m]) * eps[idxes]
        f_val = float(numpy.nansum(integr.ll_int(Io, sigIo, k_ani_v, S_per_ref, zeros_all, c, llw)))
        return f_val, k_ani_v

    x = numpy.zeros(n_adp, dtype=float)
    u = numpy.log(hkldata.binned_df["ml"].loc[bin_ids, "S0"].to_numpy(dtype=float))
    u_min = calc_u_min(numpy.ones(len(Io)))
    u = numpy.maximum(u, u_min)
    f0, k_ani = eval_f_and_kani(x, u)

    for icyc in range(50):
        g_eta = numpy.zeros(len(Io))
        h_eta = numpy.zeros(len(Io))
        w_opg = numpy.zeros(len(Io))
        w_fsh = numpy.zeros(len(Io))
        for m, idxes in enumerate(idx_list):
            S0_m = float(numpy.exp(u[m]))
            g_m = integr.ll_int_fw_der1_S(
                Io[idxes], sigIo[idxes], k_ani[idxes], S0_m, c[idxes], eps[idxes], llw[idxes]
            ) * S0_m
            valid = (
                numpy.isfinite(g_m) & numpy.isfinite(Io[idxes]) &
                numpy.isfinite(sigIo[idxes]) & (sigIo[idxes] > 0) & (llw[idxes] > 0)
            )
            if not numpy.any(valid):
                continue
            ii = idxes[valid]
            gm_v = g_m[valid]
            wv = llw[ii]
            cv = c[ii]
            sigv = sigIo[ii]
            Sigma_v = numpy.maximum((k_ani[ii] ** 2) * (eps[ii] * S0_m), float(numpy.finfo(float).tiny))
            sig_over_S = sigv / Sigma_v
            to_v = Io[ii] / sigv - sig_over_S / cv
            g_eta[ii] = gm_v
            w_opg[ii] = (gm_v ** 2) / numpy.maximum(wv, 1e-30)
            w_fsh[ii] = numpy.where(sig_over_S < 1e150, wv / (cv + sig_over_S ** 2), 0.0)
            ej_over_S = 1.0 - cv * (gm_v / wv)
            var_over_S2 = numpy.maximum(0.0, (sig_over_S ** 2) / cv + sig_over_S * to_v * ej_over_S - ej_over_S ** 2)
            h_alg = wv * (ej_over_S / cv - var_over_S2 / (cv ** 2))
            h_eta[ii] = numpy.where(to_v > -5.0, h_alg, gm_v + 2.0 * w_fsh[ii])

        # First 2 cycles use Fisher OPG to jump into the quadratic basin from B=0; then exact coupled Newton.
        gu = numpy.array([numpy.sum(g_eta[idxes]) for idxes in idx_list])
        use_newton = (icyc >= 2)
        w_mat = h_eta if use_newton else w_opg

        duu = numpy.zeros(n_bins)
        Hux = numpy.zeros((n_bins, n_adp))
        w_eff = numpy.zeros(len(Io))
        for m, idxes in enumerate(idx_list):
            dm = float(numpy.sum(w_mat[idxes]))
            s_opg = float(numpy.sum(w_opg[idxes]))
            s_fsh = float(numpy.sum(w_fsh[idxes]))
            df_b = max(s_opg, 0.5 * s_fsh)
            if (not use_newton) or dm < 0.1 * df_b:
                w_eff[idxes] = w_opg[idxes] if s_opg >= 0.5 * s_fsh else 0.5 * w_fsh[idxes]
            else:
                w_eff[idxes] = w_mat[idxes]
            duu[m] = float(numpy.sum(w_eff[idxes]))
            Hux[m, :] = -numpy.dot(q_mat[:, idxes], w_eff[idxes])

        active_u = ~((u <= u_min + 1e-12) & (gu >= 0.0)) & (duu > 0.0)
        inv_duu = numpy.where(active_u, 1.0 / numpy.maximum(duu, 1e-30), 0.0)
        gx = -numpy.dot(q_mat, g_eta)
        Hxx = numpy.dot(q_mat * w_eff[None, :], q_mat.T)
        S_xx = Hxx - numpy.dot(Hux.T * inv_duu[None, :], Hux)
        eigvals = numpy.linalg.eigvalsh(S_xx)
        if numpy.min(eigvals) <= 1e-6:
            S_xx = S_xx + (abs(float(numpy.min(eigvals))) + 1.0) * numpy.eye(n_adp)
        dx = numpy.linalg.solve(S_xx, -(gx - numpy.dot(Hux.T, inv_duu * gu)))
        max_db = float(numpy.max(numpy.abs(numpy.dot(dx, adpdirs))))
        if max_db > 50.0:
            dx = dx * (50.0 / max_db)
        du = numpy.clip(numpy.where(active_u, -inv_duu * (gu + numpy.dot(Hux, dx)), 0.0), -4.0, 4.0)

        accepted = False
        f1 = f0
        step_x = numpy.zeros_like(dx)
        tol0 = ftol_rel * (abs(f0) + 1.0)
        for ls in range(8):
            alpha = 0.5 ** ls
            x_try = x + alpha * dx
            if ssqmat.shape[1] > 0:
                max_exp = float(numpy.max(numpy.abs(numpy.dot(numpy.dot(x_try, adpdirs), ssqmat))))
                if max_exp > 25.0:
                    x_try = x_try * (25.0 / max_exp)
            u_try = numpy.maximum(u_min, u + alpha * du)
            f_try, k_try = eval_f_and_kani(x_try, u_try)
            if f_try <= f0:
                step_x = x_try - x
                u_min = calc_u_min(k_try)
                u_clamped = numpy.maximum(u_min, u_try)
                if numpy.any(u_clamped != u_try):
                    u_try = u_clamped
                    f_try, k_try = eval_f_and_kani(x_try, u_try)
                x, u, f1, k_ani = x_try, u_try, f_try, k_try
                accepted = True
                break

        B = gemmi.SMat33d(*numpy.dot(x, adpdirs))
        hkldata.binned_df["ml"].loc[bin_ids, "S0"] = numpy.exp(u)
        if accepted and numpy.max(numpy.abs(step_x)) < 1.0:
            optimize_Sigma(hkldata, B, max_cycle=5)
            u = numpy.maximum(u_min, numpy.log(hkldata.binned_df["ml"].loc[bin_ids, "S0"].to_numpy(dtype=float)))
            f1, k_ani = eval_f_and_kani(x, u)

        df = max(0.0, f0 - f1)
        tol = ftol_rel * (abs(f1) + 1.0)
        logger.writeln(f"cyc= {icyc:2d} f= {f1:4e} df= {df:4e} tol= {tol:4e}")
        f0 = f1
        if (not accepted and df < tol0) or (df < tol and numpy.max(numpy.abs(step_x)) < xtol):
            logger.writeln("Converged in cycle {}".format(icyc))
            logger.writeln("Refined estimates:")
            logger.writeln(hkldata.binned_df["ml"].to_string())
            logger.writeln("B_aniso= {}".format(B))
            break

    return B

def ll_shift_bin_S(Io, sigIo, k_ani, S0, c, eps, llw, exp_trans=True):
    tmp = integr.ll_int_fw_der1_S(Io, sigIo, k_ani, S0, c, eps, llw)
    g = numpy.nansum(tmp)
    H_opg = numpy.nansum(tmp**2)
    # Noise-aware analytical Expected Fisher Information for Wilson intensity likelihood
    valid = numpy.isfinite(Io) & numpy.isfinite(sigIo) & (sigIo > 0) & (llw > 0)
    if numpy.any(valid):
        seps2 = (eps[valid] * S0)**2
        sig_iso2 = (sigIo[valid] / numpy.maximum(k_ani[valid]**2, 1e-30))**2
        h_logS = numpy.sum(llw[valid] * seps2 / numpy.maximum(c[valid] * seps2 + sig_iso2, 1e-30))
    else:
        h_logS = 0.0
    if exp_trans:
        return g * S0, max(H_opg * S0**2, h_logS)
    else:
        return g, max(H_opg, h_logS / max(S0**2, 1e-30))

def expected_F_from_int(Io, sigo, k_ani, eps, c, S0):
    F, Fsq = integr.fw(Io, sigo, k_ani, S0 * eps, c)
    varF = numpy.maximum(0.0, Fsq - F**2)
    return F, numpy.sqrt(varF)

def french_wilson(hkldata, B_aniso, labout=None):
    if labout is None: labout = ["F", "SIGF"]
    k_ani = hkldata.debye_waller_factors(b_cart=B_aniso)
    has_ano = "I(+)" in hkldata.df and "I(-)" in hkldata.df
    if has_ano:
        ano_data = hkldata.df[["I(+)", "SIGI(+)", "I(-)", "SIGI(-)"]].to_numpy()
        if len(labout) == 2:
            labout += ["F(+)", "SIGF(+)", "F(-)", "SIGF(-)"]
    hkldata.df[labout] = numpy.nan
    for i_bin, idxes in hkldata.binned("ml"):
        S0 = hkldata.binned_df["ml"].S0[i_bin]
        c = hkldata.df.centric.to_numpy()[idxes] + 1 # 1 for acentric, 2 for centric
        Io = hkldata.df.I.to_numpy()[idxes]
        sigo = hkldata.df.SIGI.to_numpy()[idxes]
        eps = hkldata.df.epsilon.to_numpy()[idxes]
        F, sigF = expected_F_from_int(Io, sigo, k_ani[idxes], eps, c, S0)
        hkldata.df.loc[idxes, labout[0]] = F
        hkldata.df.loc[idxes, labout[1]] = sigF
        if has_ano:
            Fp, sigFp = expected_F_from_int(ano_data[idxes,0], ano_data[idxes,1], k_ani[idxes], eps, c, S0)
            Fm, sigFm = expected_F_from_int(ano_data[idxes,2], ano_data[idxes,3], k_ani[idxes], eps, c, S0)
            hkldata.df.loc[idxes, labout[2]] = Fp
            hkldata.df.loc[idxes, labout[3]] = sigFp
            hkldata.df.loc[idxes, labout[4]] = Fm
            hkldata.df.loc[idxes, labout[5]] = sigFm

def set_prefix(args):
    if not args.output_prefix:
        args.output_prefix = utils.fileio.splitext(os.path.basename(args.hklin))[0] + "_fw"
# set_prefix()

def main(args):
    set_prefix(args)
    try:
        mtz = utils.fileio.read_mmhkl(args.hklin, cif_index=args.hklin_index)
    except RuntimeError as e:
        raise SystemExit("Error: {}".format(e))
    if not args.labin:
        labin = sigmaa.decide_mtz_labels(mtz, require=("K", "J"))
    else:
        labin = args.labin.split(",")
    try:
        hkldata, _, _, _, _ = sigmaa.process_input(hklin=mtz,
                                                   labin=labin,
                                                   n_bins_ml=args.nbins,
                                                   free=None,
                                                   xyzin=None,
                                                   d_min=args.d_min,
                                                   n_per_mlbin=500,
                                                   max_mlbins=30,
                                                   cif_index=args.hklin_index)
    except RuntimeError as e:
        raise SystemExit("Error: {}".format(e))
    
    B_aniso = determine_Sigma_and_aniso(hkldata)
    french_wilson(hkldata, B_aniso)
    mtz_out = args.output_prefix+".mtz"
    lab_out = ["F", "SIGF", "I", "SIGI"]
    labo_types = {"F":"F", "SIGF":"Q", "I":"J", "SIGI":"Q"}
    if "I(+)" in hkldata.df and "I(-)" in hkldata.df:
        lab_out += ["F(+)", "SIGF(+)", "F(-)", "SIGF(-)"]
        labo_types.update({"F(+)":"G", "SIGF(+)":"L", "F(-)":"G", "SIGF(-)":"L"})
    if len(labin) == 3:
        lab_out.append("FREE")
        labo_types[lab_out[-1]] = "I"
    hkldata.write_mtz(mtz_out, lab_out, types=labo_types)
    return B_aniso, hkldata
# main()

if __name__ == "__main__":
    import sys
    args = parse_args(sys.argv[1:])
    main(args)
