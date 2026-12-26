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
import pandas
import itertools
import time
import scipy.special
import scipy.optimize
from servalcat.utils import logger
from servalcat import utils
from servalcat import ext
from servalcat.xtal.twin import find_twin_domains_from_data, estimate_twin_fractions_from_model, mlopt_twin_fractions

"""
DFc = sum_j D_j F_c,j
The last Fc,n is bulk solvent contribution.
"""

integr = ext.IntensityIntegrator()

def add_arguments(parser):
    parser.description = 'Sigma-A parameter estimation for crystallographic data'
    parser.add_argument('--hklin', required=True,
                        help='Input MTZ file')
    parser.add_argument('--hklin_free',
                        help='Input MTZ file for test flags')
    parser.add_argument('--spacegroup',
                        help='Override space group')
    parser.add_argument('--labin',
                        help='MTZ columns of --hklin for F,SIGF,FREE')
    parser.add_argument('--labin_free',
                        help='MTZ column of --hklin_free')
    parser.add_argument('--free', type=int,
                        help='flag number for test set')
    parser.add_argument('--model', required=True,
                        help='Input atomic model file')
    parser.add_argument("-d", '--d_min', type=float)
    parser.add_argument('--d_max', type=float)
    parser.add_argument('--nbins', type=int,
                        help="Number of bins for statistics (default: auto)")
    parser.add_argument('--nbins_ml', type=int,
                        help="Number of bins for ML parameters (default: auto)")
    parser.add_argument('-s', '--source', choices=["electron", "xray", "neutron"], required=True,
                        help="Scattering factor choice")
    parser.add_argument("--wavelength", type=float, help="For f_prime")
    parser.add_argument('--D_trans', choices=["exp", "splus"],
                        help="estimate D with positivity constraint")
    parser.add_argument('--S_trans', choices=["exp", "splus"],
                        help="estimate variance of unexplained signal with positivity constraint")
    parser.add_argument('--no_solvent',  action='store_true',
                        help="Do not consider bulk solvent contribution")
    parser.add_argument('--use_cc',  action='store_true',
                        help="Use CC(|F1|,|F2|) to CC(F1,F2) conversion to derive D and S")
    parser.add_argument('--use', choices=["all", "work", "test"], default="all",
                        help="Which reflections to be used for the parameter estimate.")
    parser.add_argument('--twin', action="store_true", help="Turn on twin refinement")
    parser.add_argument('--twin_mlalpha', action="store_true", help="Use ML optimisation for twin fractions")
    parser.add_argument('--mask',
                        help="A solvent mask (by default calculated from the coordinates)")
    parser.add_argument('--keep_charges',  action='store_true',
                        help="Use scattering factor for charged atoms. Use it with care.")
    parser.add_argument("--prefer_intensity", action='store_true')
    parser.add_argument("--prefer_anomalous", action='store_true')
    parser.add_argument('-o','--output_prefix', default="sigmaa",
                        help='output file name prefix (default: %(default)s)')
# add_arguments()

def parse_args(arg_list):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return parser.parse_args(arg_list)
# parse_args()

def nanaverage(cc, w):
    sel = ~numpy.isnan(cc)
    if numpy.sum(w[sel]) == 0:
        return numpy.nan
    return numpy.average(cc[sel], weights=w[sel]) 

def calc_r_and_cc(hkldata, twin_data=None):
    has_int = twin_data.is_input_i if twin_data else "I" in hkldata.df
    has_amp = "FP" in hkldata.df
    has_free = "FREE" in hkldata.df
    has_llw = (hkldata.df.llweight != 1.0).any()
    has_ano = not twin_data and ("I(+)" if has_int else "F(+)") in hkldata.df and "FC''" in hkldata.df
    rlab = "R" if has_amp else "R1"
    cclab = "CCI" if has_int else "CCF"
    olab = "Io" if has_int else "Fo"
    clab = "Ic" if has_int else "Fc"
    stats = hkldata.binned_df["stat"].copy()
    stats[[f"Mn({olab})", f"Mn({clab})"]] = numpy.nan
    stats[["n_obs", "n_all"]] = 0
    if has_free:
        stats[["n_work", "n_free"]] = 0
    if has_llw:
        for suf in ("_llw=0", "_llw>0"):
            stats["n"+suf] = 0
    if rlab == "R1":
        if has_free:
            for suf in ("work", "free"):
                stats["n_R1"+suf] = 0
        else:
            stats["n_R1"] = 0
        if has_llw:
            for suf in ("_llw=0", "_llw>0"):
                stats["n_R1"+suf] = 0
    stats["Cmpl"] = 0.
    if twin_data:
        Fc = numpy.sqrt(twin_data.i_calc_twin()) * hkldata.df.k_aniso.to_numpy()
    elif has_ano:
        fcpp = hkldata.df["FC''"].to_numpy()[:,None] * numpy.array([1j, -1j])
        Fc = numpy.abs(hkldata.df.FC.to_numpy()[:,None] + fcpp) * hkldata.df.k_aniso.to_numpy()[:,None]
    else:
        Fc = numpy.abs(hkldata.df.FC.to_numpy() * hkldata.df.k_aniso.to_numpy())
    if has_amp:
        if has_ano:
            obs_sqrt = hkldata.df[["F(+)", "F(-)"]].to_numpy()
        else:
            obs_sqrt = hkldata.df.FP.to_numpy()
        calc_sqrt = Fc
        if not has_int:
            obs = obs_sqrt
            calc = calc_sqrt
    if has_int:
        if has_ano:
            obs = hkldata.df[["I(+)", "I(-)"]].to_numpy()
            sigma = hkldata.df[["SIGI(+)", "SIGI(-)"]].to_numpy()
        else:
            obs = hkldata.df.I.to_numpy()
            sigma = hkldata.df.SIGI.to_numpy()
        calc = Fc**2
        if not has_amp:
            obs_sqrt = numpy.sqrt(numpy.maximum(0, obs))
            obs_sqrt[obs / sigma < 2] = numpy.nan # SHELX equivalent
            calc_sqrt = Fc
    if "CC*" in stats: # swap the positions
        stats.insert(len(stats.columns)-1, "CC*", stats.pop("CC*"))
    if has_free:
        for lab in (cclab, rlab):
            for suf in ("work", "free"):
                stats[lab+suf] = numpy.nan
    else:
        stats[cclab] = numpy.nan
        stats[rlab] = numpy.nan
    if has_llw:
        for lab in (cclab, rlab):
            for suf in ("_llw=0", "_llw>0"):
                stats[lab+suf] = numpy.nan

    centric_and_selections = hkldata.centric_and_selections["stat"]
    sel_llw = [hkldata.df.llweight == 0, hkldata.df.llweight > 0]
    for i_bin, idxes in hkldata.binned("stat"):
        stats.loc[i_bin, "n_obs"] = numpy.sum(numpy.isfinite(obs[idxes]))
        if has_ano:
            stats.loc[i_bin, "n_all"] = sum((len(work) + len(test)) * (1 if c == 1 else 2)
                                            for c, work, test in centric_and_selections[i_bin])
        else:
            stats.loc[i_bin, "n_all"] = len(idxes)
        stats.loc[i_bin, "Cmpl"] = stats.loc[i_bin, "n_obs"] / stats.loc[i_bin, "n_all"] * 100.
        if stats.loc[i_bin, "n_obs"] > 0:
            stats.loc[i_bin, f"Mn({olab})"] = numpy.nanmean(obs[idxes])
        stats.loc[i_bin, f"Mn({clab})"] = numpy.nanmean(calc[idxes])
        if has_free:
            for j, suf in ((1, "work"), (2, "free")):
                idxes2 = numpy.concatenate([sel[j] for sel in centric_and_selections[i_bin]])
                stats.loc[i_bin, "n_"+suf] = numpy.sum(numpy.isfinite(obs[idxes2]))
                stats.loc[i_bin, cclab+suf] = utils.hkl.correlation(obs[idxes2], calc[idxes2])
                stats.loc[i_bin, rlab+suf] = utils.hkl.r_factor(obs_sqrt[idxes2], calc_sqrt[idxes2])
                if rlab == "R1":
                    stats.loc[i_bin, "n_"+rlab+suf] = numpy.sum(numpy.isfinite(obs_sqrt[idxes2]))
        else:
            stats.loc[i_bin, cclab] = utils.hkl.correlation(obs[idxes], calc[idxes])
            stats.loc[i_bin, rlab] = utils.hkl.r_factor(obs_sqrt[idxes], calc_sqrt[idxes])
            if rlab == "R1":
                stats.loc[i_bin, "n_"+rlab] = numpy.sum(numpy.isfinite(obs_sqrt[idxes]))
        if has_llw:
            for j, suf in enumerate(("_llw=0", "_llw>0")):
                sel = sel_llw[j][idxes]
                stats.loc[i_bin, "n"+suf] = numpy.sum(numpy.isfinite(obs[idxes][sel]))
                stats.loc[i_bin, cclab+suf] = utils.hkl.correlation(obs[idxes][sel], calc[idxes][sel])
                stats.loc[i_bin, rlab+suf] = utils.hkl.r_factor(obs_sqrt[idxes][sel], calc_sqrt[idxes][sel])
                if rlab == "R1":
                    stats.loc[i_bin, "n_"+rlab+suf] = numpy.sum(numpy.isfinite(obs_sqrt[idxes][sel]))
    # Overall
    ret = {}
    if has_free:
        for suf in ("work", "free"):
            ret[cclab+suf+"avg"] = nanaverage(stats[cclab+suf], stats["n_"+suf])
        for j, suf in ((1, "work"), (2, "free")):
            idxes = numpy.concatenate([sel[j] for i_bin, _ in hkldata.binned("stat") for sel in centric_and_selections[i_bin]])
            ret[rlab+suf] = utils.hkl.r_factor(obs_sqrt[idxes], calc_sqrt[idxes])
    else:
        ret[cclab+"avg"] = nanaverage(stats[cclab], stats["n_obs"])
        ret[rlab] = utils.hkl.r_factor(obs_sqrt, calc_sqrt)
    if has_llw:
        for j, suf in enumerate(("_llw=0", "_llw>0")):
            ret[cclab+suf+"_avg"] = nanaverage(stats[cclab+suf], stats["n"+suf])
            sel = sel_llw[j]
            ret[rlab+suf] = utils.hkl.r_factor(obs_sqrt[sel], calc_sqrt[sel])
        
    return stats, ret
# calc_r_and_cc()

def subtract_common_aniso_from_model(st, min_b=0.1):
    adpdirs = utils.model.adp_constraints(st.find_spacegroup().operations(), st.cell, tr0=True)
    if adpdirs.size == 0:
        return gemmi.SMat33f(0,0,0,0,0,0)
    cras = []
    aniso_all = []
    u_mat_all = []
    for model in st:
        for cra in model.all():
            if cra.atom.aniso.nonzero():
                cras.append(cra)
                aniso_all.append(cra.atom.aniso.added_kI(-cra.atom.aniso.trace()/3).elements_pdb())
                u_mat_all.append(cra.atom.aniso.as_mat33().array)
    if not aniso_all: # no atoms with aniso ADP
        return gemmi.SMat33f(0,0,0,0,0,0)
    aniso_all = numpy.array(aniso_all)

    # Geometric median (Weiszfeld's algorithm)
    aniso_sub = numpy.median(aniso_all, axis=0)
    aniso_sub = adpdirs.dot(aniso_sub).dot(adpdirs)
    frob_scale = numpy.array([1., 1., 1., 2., 2., 2.])
    for _ in range(50):
        diff = aniso_all - aniso_sub
        dist = numpy.sqrt(numpy.sum(diff * diff * frob_scale, axis=1))
        w = 1.0 / numpy.maximum(dist, 1e-6)
        new_sub = numpy.average(aniso_all, axis=0, weights=w)
        new_sub = adpdirs.dot(new_sub).dot(adpdirs)
        if numpy.max(numpy.abs(new_sub - aniso_sub)) < 1e-7:
            aniso_sub = new_sub
            break
        aniso_sub = new_sub

    if not numpy.any(aniso_sub):
        return gemmi.SMat33f(0,0,0,0,0,0)

    # Scale aniso_sub so all atoms remain >= min_u
    min_u = min_b * utils.model.b_to_u
    u_mat_all = numpy.array(u_mat_all)
    u_sub_mat = gemmi.SMat33f(*aniso_sub).as_mat33().array
    eigvals = numpy.linalg.eigvalsh(u_mat_all - u_sub_mat)
    if numpy.any(eigvals[:, 0] < min_u):
        alpha = 1.0
        for idx in numpy.where(eigvals[:, 0] < min_u)[0]:
            d, Q = numpy.linalg.eigh(u_mat_all[idx] - min_u * numpy.eye(3))
            if d[0] <= 0:
                alpha = 0.0
                break
            inv_sqrt_d = 1.0 / numpy.sqrt(d)
            M = (Q.T @ u_sub_mat @ Q) * numpy.outer(inv_sqrt_d, inv_sqrt_d)
            lmax = numpy.linalg.eigvalsh(M)[-1]
            if lmax > 1.0:
                alpha = min(alpha, 1.0 / lmax)
        aniso_sub = aniso_sub * (alpha * (1.0 - 1e-5))
        if not numpy.any(aniso_sub):
            return gemmi.SMat33f(0,0,0,0,0,0)

    # correct atoms
    smat_sub = gemmi.SMat33f(*aniso_sub)
    for cra in cras:
        cra.atom.aniso -= smat_sub

    b_aniso = smat_sub.scaled(utils.model.u_to_b)
    logger.writeln(f"Subtracting common anisotropic component from model: B= {b_aniso}")
    return b_aniso
# subtract_common_aniso_from_model()

class VarTrans:
    def __init__(self, D_trans, S_trans):
        # splus (softplus) appears to be better than exp
        # exp sometimes results in too large parameter value
        trans_funcs = {"exp": (numpy.exp, # D = f(x)
                               numpy.exp, # dD/dx
                               numpy.log), # x = f^-1(D)
                       "splus": (lambda x: numpy.logaddexp(0, x),
                                 scipy.special.expit, # lambda x: 1. / (1. + numpy.exp(-x))
                                 lambda x: x + numpy.log(-numpy.expm1(-x))),
                       None: (lambda x: x,
                              lambda x: 1,
                              lambda x: x)}
        
        self.D, self.D_deriv, self.D_inv = trans_funcs[D_trans]
        self.S, self.S_deriv, self.S_inv = trans_funcs[S_trans]
# class VarTrans

class LsqScale:
    # parameter x = [k_overall, b_iso, adp_pars, k_sol, B_sol]
    def __init__(self, k_as_exp=False, func_type="log_cosh"):
        assert func_type in ("sq", "log_cosh")
        self.k_trans = lambda x: numpy.exp(x) if k_as_exp else x
        self.k_trans_der = lambda x: numpy.exp(x) if k_as_exp else 1
        self.k_trans_inv = lambda x: numpy.log(x) if k_as_exp else x
        self.func_type = func_type
        self.b_min = 0
        self.B_sol_lim = (10, 400)
        self.k_sol_lim = (1e-4, numpy.inf)
        self.reset()
        
    def reset(self):
        self.k_sol = 0.35 # same default as gemmi/scaling.hpp # refmac seems to use 0.33 and 100? SCALE_LS_PART
        self.b_sol = 46.
        self.k_overall = None
        self.b_iso = None
        self.b_aniso = None
        self.stats = {}

    def set_data(self, hkldata, fc_list, use_int=False, sigma_cutoff=None, twin_data=None):
        assert 0 < len(fc_list) < 3
        self.use_int = use_int
        self.hkldata = hkldata
        sig_col = "SIGI" if use_int else "SIGFP"
        self.sigobs = hkldata.df[sig_col].to_numpy(dtype=float, copy=True) if sig_col in hkldata.df else None
        self.use_unbiased_int = bool(use_int and self.sigobs is not None)
        if sigma_cutoff is not None and (not self.use_unbiased_int or sigma_cutoff > 0):
            if use_int:
                self.sel = (hkldata.df.I / hkldata.df.SIGI > sigma_cutoff).to_numpy()
                self.labcut = "(I/SIGI>{})".format(sigma_cutoff)
            else:
                self.sel = (hkldata.df.FP / hkldata.df.SIGFP > sigma_cutoff).to_numpy()
                self.labcut = "(F/SIGF>{})".format(sigma_cutoff)
        elif self.use_unbiased_int:
            # Include all finite reflections (including I <= 0) to avoid positive noise truncation bias
            self.sel = numpy.isfinite(hkldata.df.I.to_numpy()) & numpy.isfinite(self.sigobs) & (self.sigobs > 0)
            self.labcut = ""
        else:
            self.sel = numpy.isfinite(hkldata.df["I" if use_int else "FP"].to_numpy())
            self.labcut = ""
        self.obs = hkldata.df["I" if use_int else "FP"].to_numpy(dtype=float, copy=True)
        self.obs[~self.sel] = numpy.nan
        self.calc = [x for x in fc_list]
        self.s2mat = hkldata.ssq_mat()
        self.s2 = 1. / hkldata.d_spacings().to_numpy()**2
        self.adpdirs = utils.model.adp_constraints(hkldata.sg.operations(), hkldata.cell, tr0=True)
        self.twin_data = twin_data
        self._int_denom = None
        self._amp_scale = 1.0
        if use_int and not self.use_unbiased_int:
            self.sqrt_obs = numpy.sqrt(self.obs)
        
    def get_solvent_scale(self, k_sol, b_sol, s2=None):
        if s2 is None: s2 = self.s2
        return k_sol * numpy.exp(-b_sol * s2 / 4)

    def get_b_overall(self, x):
        b_iso = x[1]
        iso_tensor = numpy.array([b_iso, b_iso, b_iso, 0.0, 0.0, 0.0])
        nadp = self.adpdirs.shape[0]
        if nadp > 0:
            b_traceless = numpy.dot(x[2:nadp+2], self.adpdirs)
            return iso_tensor + b_traceless
        return iso_tensor
    
    def fc_and_mask_grad(self, x):
        fc0 = self.calc[0]
        if len(self.calc) == 2:
            if self.twin_data:
                r = self.twin_data.scaling_fc_and_mask_grad(self.calc[1], x[-2], x[-1])
                return r[:,0], r[:,1], r[:,2]
            else:
                fmask = self.calc[1]
                temp_sol = numpy.exp(-x[-1] * self.s2 / 4)
                fbulk = x[-2] * temp_sol * fmask
                fc = fc0 + fbulk
                re_fmask_fcconj = (fmask * fc.conj()).real
                fc_abs = numpy.abs(fc)
                tmp = temp_sol / numpy.maximum(fc_abs, 1e-12) * re_fmask_fcconj
                return fc_abs, tmp, -tmp * x[-2] * self.s2 / 4
        else:
            if self.twin_data:
                return numpy.sqrt(self.twin_data.i_calc_twin()), None, None
            else:
                return numpy.abs(fc0), None, None

    def scaled_fc(self, x):
        fc = self.fc_and_mask_grad(x)[0]
        B = self.get_b_overall(x)
        kani = numpy.exp(numpy.clip(numpy.dot(-B, self.s2mat), -50., 50.))
        return self.k_trans(x[0]) * kani * fc

    def _update_irls_scales(self, x):
        y = self.scaled_fc(x)
        # 1.0 unit of model structure factor in obs units (since y = k * kani * fc)
        self._amp_scale = max(float(self.k_trans(x[0])), 1e-30 if self.use_unbiased_int else 1e-12)
        if self.use_unbiased_int:
            y2_sel = y[self.sel]**2
            sig_sel = self.sigobs[self.sel]
            i_rms = max(float(numpy.mean(y2_sel)), 1e-60)
            # Amplitude-equivalent Jacobian (2*y) at high SNR with smooth 1/sigI^2 weighting at low SNR
            self._int_denom = numpy.sqrt(numpy.maximum(4.0 * y2_sel + (sig_sel**2) / i_rms, 1e-60))

    def target(self, x):
        y = self.scaled_fc(x)
        if self.use_unbiased_int:
            if self._int_denom is None:
                self._update_irls_scales(x)
            d = (self.obs[self.sel] - y[self.sel]**2) / self._int_denom
            s = self._amp_scale
            if self.func_type == "sq":
                return 0.5 * numpy.sum((d / s)**2)
            elif self.func_type == "log_cosh":
                return numpy.sum(gemmi.log_cosh(d / s))
            else:
                raise RuntimeError("bad func_type")

        diff = (self.sqrt_obs - y) if self.use_int else (self.obs - y)
        if self.func_type == "sq":
            return numpy.nansum(diff**2)
        elif self.func_type == "log_cosh":
            s = self._amp_scale
            return (s**2) * numpy.nansum(gemmi.log_cosh(diff / s))
        else:
            raise RuntimeError("bad func_type")
        
    def grad(self, x):
        assert self.func_type in ("sq", "log_cosh")
        g = numpy.zeros_like(x)
        fc_abs, der_ksol, der_bsol  = self.fc_and_mask_grad(x)
        nadp = self.adpdirs.shape[0]
        B = self.get_b_overall(x)
        kani = numpy.exp(numpy.clip(numpy.dot(-B, self.s2mat), -50., 50.))
        k = self.k_trans(x[0])
        y = k * kani * fc_abs
        if self.use_unbiased_int:
            if self._int_denom is None:
                self._update_irls_scales(x)
            dfdy = numpy.full_like(y, numpy.nan)
            d = (self.obs[self.sel] - y[self.sel]**2) / self._int_denom
            s = self._amp_scale
            if self.func_type == "sq":
                dfdy2_sel = -d / (self._int_denom * s**2)
            else:
                dfdy2_sel = -numpy.tanh(d / s) / (self._int_denom * s)
            dfdy[self.sel] = 2.0 * y[self.sel] * dfdy2_sel
        else:
            diff = (self.sqrt_obs - y) if self.use_int else (self.obs - y)
            s = self._amp_scale
            dfdy = -2.0 * diff if self.func_type == "sq" else (-s * numpy.tanh(diff / s))

        g[0] = numpy.nansum(kani * fc_abs * dfdy * self.k_trans_der(x[0]))
        g[1] = numpy.nansum(-(self.s2 / 4.0) * y * dfdy)
        if nadp > 0:
            dfdb = numpy.nansum(-self.s2mat * y * dfdy, axis=1)
            g[2:nadp+2] = numpy.dot(dfdb, self.adpdirs.T)
        if len(self.calc) == 2:
            g[-2] = numpy.nansum(k * kani * der_ksol * dfdy)
            g[-1] = numpy.nansum(k * kani * der_bsol * dfdy)

        return g

    def calc_shift(self, x):
        # TODO: sort out code duplication, if we use this.
        g = numpy.zeros((len(self.obs), len(x)))
        H = numpy.zeros((len(x), len(x)))
        fc_abs, der_ksol, der_bsol  = self.fc_and_mask_grad(x)
        nadp = self.adpdirs.shape[0]
        B = self.get_b_overall(x)
        kani = numpy.exp(numpy.clip(numpy.dot(-B, self.s2mat), -50., 50.))
        k = self.k_trans(x[0])
        y = k * kani * fc_abs

        g[:,0] = kani * fc_abs * self.k_trans_der(x[0])
        g[:,1] = -(self.s2 / 4.0) * y
        if nadp > 0:
            dfdb = -self.s2mat * y
            g[:,2:nadp+2] = numpy.dot(dfdb.T, self.adpdirs.T)
        if len(self.calc) == 2:
            g[:,-2] = k * kani * der_ksol
            g[:,-1] = k * kani * der_bsol

        if self.use_unbiased_int:
            if self._int_denom is None:
                self._update_irls_scales(x)
            y_sel = y[self.sel]
            g_sel = g[self.sel, :] * (2.0 * y_sel[:, None])
            d = (self.obs[self.sel] - y_sel**2) / self._int_denom
            s = self._amp_scale
            denom_s = self._int_denom * s
            if self.func_type == "sq":
                dfdy = -d / (self._int_denom * s**2)
                dfdy2 = numpy.full_like(d, 1.0) / (denom_s**2)
            elif self.func_type == "log_cosh":
                u = d / s
                tanh_u = numpy.tanh(u)
                dfdy = -tanh_u / denom_s
                w = numpy.divide(tanh_u, u, out=numpy.ones_like(u), where=numpy.abs(u) > 1e-8)
                dfdy2 = numpy.maximum(w, 1e-4) / (denom_s**2)
            else:
                raise RuntimeError("bad func_type")
            g = g_sel
        else:
            diff = (self.sqrt_obs - y) if self.use_int else (self.obs - y)
            if self.func_type == "sq":
                dfdy = -2 * diff
                dfdy2 = numpy.full_like(diff, 2.0)
            elif self.func_type == "log_cosh":
                s = self._amp_scale
                u = diff / s
                tanh_u = numpy.tanh(u)
                dfdy = -s * tanh_u
                w = numpy.divide(tanh_u, u, out=numpy.ones_like(u), where=u != 0)
                dfdy2 = numpy.maximum(w, 1e-4)
            else:
                raise RuntimeError("bad func_type")
            g, dfdy, dfdy2 = g[self.sel, :], dfdy[self.sel], dfdy2[self.sel]

        H = numpy.dot(g.T, g * dfdy2[:,None])
        # preconditioning
        h_diag = numpy.diag(H)
        h_floor = 1e-300 if self.use_unbiased_int else 1e-12
        h_diag_safe = numpy.where(h_diag > h_floor, h_diag, 1.0)
        d_inv = 1.0 / numpy.sqrt(h_diag_safe)
        H_scaled = d_inv[:, None] * H * d_inv[None, :]
        g = numpy.sum(dfdy[:,None] * g, axis=0)
        g_scaled = g * d_inv
        H_reg_scaled = H_scaled + 1e-5 * numpy.eye(H.shape[0])
        dx_scaled = -numpy.dot(g_scaled, numpy.linalg.pinv(H_reg_scaled))
        dx = dx_scaled * d_inv

        # check parameters violating bounds
        mask = numpy.zeros(len(x), dtype=bool)

        k_min = 0.0 if self.use_unbiased_int else 1e-8
        if self.k_trans(x[0]) <= k_min and dx[0] < 0:
            mask[0] = True
        if x[1] <= self.b_min and dx[1] < 0:
            mask[1] = True
        if len(self.calc) == 2:
            if x[-2] <= self.k_sol_lim[0] and dx[-2] < 0:
                mask[-2] = True
            if x[-1] <= self.B_sol_lim[0] and dx[-1] < 0:
                mask[-1] = True
            elif x[-1] >= self.B_sol_lim[1] and dx[-1] > 0:
                mask[-1] = True

        # if any violation, zero out their rows/cols and re-solve
        if numpy.any(mask):
            for idx in numpy.where(mask)[0]:
                H_reg_scaled[idx, :] = 0.0
                H_reg_scaled[:, idx] = 0.0
                H_reg_scaled[idx, idx] = 1.0
                g_scaled[idx] = 0.0
            
            dx_scaled = -numpy.dot(g_scaled, numpy.linalg.pinv(H_reg_scaled))
            dx = dx_scaled * d_inv
            dx[mask] = 0.0
        
        return dx

    def initial_kb(self):
        fc_abs = self.fc_and_mask_grad([self.k_sol, self.b_sol])[0]
        if self.use_unbiased_int and self.hkldata is not None and "ml" in self.hkldata._bin_and_indices:
            fc2 = fc_abs**2
            bin_s2, bin_log_r, bin_w = [], [], []
            for _, idx in self.hkldata.binned("ml"):
                vv = idx[self.sel[idx]]
                if len(vv) < 5:
                    continue
                m_io = numpy.mean(self.obs[vv])
                m_ic = numpy.mean(fc2[vv])
                # sigma(I)-free SE of mean(Io) from lower-tail spread (Phi(-1) = 15.8655% to 50%);
                # equals sigma_meas/sqrt(N) in pure Gaussian noise and ignores upper-tail structural spikes
                q16_b, q50_b = numpy.percentile(self.obs[vv], [15.8655, 50.0])
                m_sig = max(0.0, float(q50_b - q16_b)) / numpy.sqrt(len(vv))
                if m_io > 2.0 * m_sig and m_ic > 0:
                    bin_s2.append(numpy.mean(self.s2[vv]))
                    bin_log_r.append(numpy.log(m_io / m_ic))
                    bin_w.append(float(len(vv)))
            if len(bin_s2) >= 2:
                bs2 = numpy.array(bin_s2)
                blr = numpy.array(bin_log_r)
                bw = numpy.array(bin_w)
                W = numpy.sum(bw)
                mx = numpy.sum(bw * bs2) / W
                my = numpy.sum(bw * blr) / W
                slope = numpy.sum(bw * (bs2 - mx) * (blr - my)) / max(numpy.sum(bw * (bs2 - mx)**2), 1e-12)
                intercept = my - slope * mx
                k = numpy.exp(0.5 * intercept)
                b = -2.0 * slope
                logger.writeln(" initial k,b = {:.2e} {:.2e}".format(k, b))
                sel_pos = self.sel & (self.obs > 0)
                if numpy.any(sel_pos):
                    logger.writeln("           R{} = {:.4f}".format(self.labcut, utils.hkl.r_factor(self.obs[sel_pos], fc2[sel_pos] * (k**2) * numpy.exp(-2*b*self.s2[sel_pos]/4))))
                return k, b
        sel = self.obs > 0 # exclude nan as well
        f1p, f2p, s2p = self.obs[sel], fc_abs[sel].copy(), self.s2[sel]
        if self.use_int: f2p *= f2p
        tmp = numpy.log(f2p) - numpy.log(f1p)
        # g = [dT/dk, dT/db]
        g = numpy.array([2 * numpy.sum(tmp), -numpy.sum(tmp*s2p)/2])
        H = numpy.zeros((2,2))
        H[0,0] = 2*len(f1p)
        H[1,1] = numpy.sum(s2p**2/8)
        H[0,1] = H[1,0] = -numpy.sum(s2p)/2
        x = -numpy.dot(numpy.linalg.inv(H), g)
        if self.use_int: x /= 2
        k = numpy.exp(x[0])
        b = x[1]
        logger.writeln(" initial k,b = {:.2e} {:.2e}".format(k, b))
        logger.writeln("           R{} = {:.4f}".format(self.labcut, utils.hkl.r_factor(f1p, f2p * (k**2 if self.use_int else k) * numpy.exp(-(2 if self.use_int else 1)*b*self.s2[sel]/4))))
        return k, b
    
    def scale(self, b_min):
        self.b_min = b_min
        nadp = self.adpdirs.shape[0]
        use_sol = len(self.calc) == 2
        msg = "Scaling Fc to {} {} bulk solvent contribution".format("Io" if self.use_int else "Fo",
                                                                     "with" if use_sol else "without")
        logger.writeln(msg)
        if self.k_overall is None or self.b_iso is None:
            k, b = self.initial_kb()
        else:
            k, b = self.k_overall, self.b_iso
        if self.b_aniso is None:
            self.b_aniso = gemmi.SMat33d(0,0,0,0,0,0)
        x0 = [self.k_trans_inv(k), max(b, self.b_min)]
        bounds = [(0, None), (self.b_min, None)]
        if nadp > 0:
            x0.extend(numpy.dot(self.b_aniso.elements_pdb(), self.adpdirs.T))
            bounds.extend([(None, None)]*(len(x0)-2))
        if use_sol:
            x0.extend([self.k_sol, self.b_sol])
            bounds.extend([self.k_sol_lim, self.B_sol_lim])
        if 0:
            f0 = self.target(x0)
            ader = self.grad(x0)
            e = 1e-4
            nder = []
            for i in range(len(x0)):
                x = numpy.copy(x0)
                x[i] += e
                f1 = self.target(x)
                nder.append((f1 - f0) / e)
            print("ADER NDER RATIO")
            print(ader)
            print(nder)
            print(ader / nder)
            quit()

        t0 = time.time()
        if 1:
            def _clamp_aniso_x(x_vec):
                if nadp > 0 and self.s2mat.shape[1] > 0:
                    b_ani = numpy.dot(x_vec[2:nadp+2], self.adpdirs)
                    max_exp = float(numpy.max(numpy.abs(numpy.dot(b_ani, self.s2mat))))
                    if max_exp > 25.0:
                        x_vec[2:nadp+2] *= 25.0 / max_exp

            def _step_norm(step, x_ref):
                r = numpy.abs(step)
                if self.use_unbiased_int:
                    r = r.copy()
                    r[0] = abs(float(self.k_trans_der(x_ref[0]) * step[0])) / max(abs(float(self.k_trans(x_ref[0]))), 1e-30)
                return float(numpy.max(r))

            x = numpy.array(x0, dtype=float)
            _clamp_aniso_x(x)
            n_outer = (6 if self.func_type == "log_cosh" else 4) if self.use_unbiased_int else (3 if self.func_type == "log_cosh" else 1)
            n_inner = 25 if self.use_unbiased_int else 40
            for outer in range(n_outer):
                x_outer_start = x.copy()
                self._update_irls_scales(x)
                for i in range(n_inner):
                    x_ini = x.copy()
                    f0 = f1 = self.target(x)
                    dx = self.calc_shift(x)
                    if _step_norm(dx, x_ini) < 1e-6:
                        break
                    for s in (1, 0.5, 0.25, 0.125):
                        shift = dx * s
                        x = x_ini + shift
                        if self.k_trans(x[0]) <= 0:
                            x[0] = max(x_ini[0] * 0.5, 1e-30 if self.use_unbiased_int else 1e-8)
                        if x[1] < self.b_min:
                            x[1] = self.b_min
                        _clamp_aniso_x(x)
                        if use_sol:
                            if x[-1] < self.B_sol_lim[0]: x[-1] = self.B_sol_lim[0]
                            elif x[-1] > self.B_sol_lim[1]: x[-1] = self.B_sol_lim[1]
                            if x[-2] < self.k_sol_lim[0]: x[-2] = self.k_sol_lim[0]
                            elif x[-2] > self.k_sol_lim[1]: x[-2] = self.k_sol_lim[1]
                        f1 = self.target(x)
                        if f1 < f0: break
                    else:
                        x = x_ini
                        break
                    if 0 <= (f0 - f1) / max(abs(f0), 1.0) < 1e-7:
                        break
                if outer >= 1 and _step_norm(x - x_outer_start, x_outer_start) < 1e-5:
                    break
            res_x = x
            self.stats["fun"] = f1
            self.stats["x"] = x
        else:
            res = scipy.optimize.minimize(fun=self.target, x0=x0, jac=self.grad, bounds=bounds)
            #logger.writeln(str(res))
            logger.writeln(" finished in {} iterations ({} evaluations)".format(res.nit, res.nfev))
            res_x = res.x
            self.stats["fun"] = res.fun
            self.stats["x"] = res.x
        logger.writeln(" time: {:.3f} sec".format(time.time() - t0))
        self.k_overall = self.k_trans(res_x[0])
        b_overall = gemmi.SMat33d(*self.get_b_overall(res_x))
        self.b_iso = b_overall.trace() / 3
        self.b_aniso = b_overall.added_kI(-self.b_iso) # subtract isotropic contribution

        logger.writeln(" k_ov= {:.2e} B_iso= {:.2e} B_aniso= {}".format(self.k_overall, self.b_iso, self.b_aniso))
        if use_sol:
            self.k_sol = res_x[-2] 
            self.b_sol = res_x[-1]
            logger.writeln(" k_sol= {:.2e} B_sol= {:.2e}".format(self.k_sol, self.b_sol))
        calc = self.scaled_fc(res_x)
        if self.use_int: calc *= calc
        self.stats["cc"] = utils.hkl.correlation(self.obs, calc)
        self.stats["r"] = utils.hkl.r_factor(self.obs, calc)
        logger.writeln(" CC{} = {:.4f}".format(self.labcut, self.stats["cc"]))
        logger.writeln(" R{}  = {:.4f}".format(self.labcut, self.stats["r"]))
# class LsqScale

def calc_abs_DFc(Ds, Fcs):
    DFc = sum(Ds[i] * Fcs[i] for i in range(len(Ds)))
    return numpy.abs(DFc)
# calc_abs_DFc()

#import line_profiler
#profile = line_profiler.LineProfiler()
#import atexit
#atexit.register(profile.print_stats)
#@profile
def mlf(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = numpy.vstack([df[lab].to_numpy()[idxes] for lab in fc_labs]).T
    DFc = (Ds * Fcs).sum(axis=1)
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    ll = numpy.nansum(ext.ll_amp(df.FP.to_numpy()[idxes], df.SIGFP.to_numpy()[idxes],
                                 k_ani[idxes], S * df.epsilon.to_numpy()[idxes],
                                 numpy.abs(DFc), df.centric.to_numpy()[idxes]+1,
                                 llw))
    return numpy.nansum(ll)
# mlf()

#@profile
def deriv_mlf_wrt_D_S(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = [df[lab].to_numpy()[idxes] for lab in fc_labs]
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    r = ext.ll_amp_der1_DS(df.FP.to_numpy()[idxes], df.SIGFP.to_numpy()[idxes], k_ani[idxes], S,
                           numpy.vstack(Fcs).T, Ds,
                           df.centric.to_numpy()[idxes]+1, df.epsilon.to_numpy()[idxes],
                           llw)
    g = numpy.zeros(len(fc_labs)+1)
    g[:len(fc_labs)] = numpy.nansum(r[:,:len(fc_labs)], axis=0) # D
    g[-1] = numpy.nansum(r[:,-1]) # S
    return g
# deriv_mlf_wrt_D_S()

#@profile
def mlf_shift_S(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = [df[lab].to_numpy()[idxes] for lab in fc_labs]
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    r = ext.ll_amp_der1_DS(df.FP.to_numpy()[idxes], df.SIGFP.to_numpy()[idxes], k_ani[idxes], S,
                           numpy.vstack(Fcs).T, Ds,
                           df.centric.to_numpy()[idxes]+1, df.epsilon.to_numpy()[idxes],
                           llw)
    g = numpy.nansum(r[:,-1])
    H = numpy.nansum(r[:,-1]**2) # approximating expectation value of second derivative
    return -g / H
# mlf_shift_S()

def mli(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = numpy.vstack([df[lab].to_numpy()[idxes] for lab in fc_labs]).T
    DFc = (Ds * Fcs).sum(axis=1)
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    ll = integr.ll_int(df.I.to_numpy()[idxes], df.SIGI.to_numpy()[idxes],
                       k_ani[idxes], S * df.epsilon.to_numpy()[idxes],
                       numpy.abs(DFc), df.centric.to_numpy()[idxes]+1,
                       llw)
    return numpy.nansum(ll)
# mli()

def deriv_mli_wrt_D_S(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = numpy.vstack([df[lab].to_numpy()[idxes] for lab in fc_labs]).T
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    r = integr.ll_int_der1_DS(df.I.to_numpy()[idxes], df.SIGI.to_numpy()[idxes], k_ani[idxes], S,
                              Fcs, Ds,
                              df.centric.to_numpy()[idxes]+1, df.epsilon.to_numpy()[idxes],
                              llw)
    g = numpy.zeros(len(fc_labs)+1)
    g[:len(fc_labs)] = numpy.nansum(r[:,:len(fc_labs)], axis=0) # D
    g[-1] = numpy.nansum(r[:,-1]) # S
    return g
# deriv_mli_wrt_D_S()

def mli_shift_D(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = numpy.vstack([df[lab].to_numpy()[idxes] for lab in fc_labs]).T
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    r = integr.ll_int_der1_DS(df.I.to_numpy()[idxes], df.SIGI.to_numpy()[idxes], k_ani[idxes], S,
                              Fcs, Ds,
                              df.centric.to_numpy()[idxes]+1, df.epsilon.to_numpy()[idxes],
                              llw)[:,:len(fc_labs)]
    g = numpy.nansum(r, axis=0)# * trans.D_deriv(x[:len(fc_labs)]) # D
    #tmp = numpy.hstack([r[:,:len(fc_labs)] #* trans.D_deriv(x[:len(fc_labs)]),
    #                    r[:,-1,None] * trans.S_deriv(x[-1])])
    H = numpy.nansum(numpy.matmul(r[:,:,None], r[:,None]), axis=0)
    return -numpy.dot(g, numpy.linalg.pinv(H))
# mli_shift_D()

def mli_shift_S(df, fc_labs, Ds, S, k_ani, idxes):
    Fcs = numpy.vstack([df[lab].to_numpy()[idxes] for lab in fc_labs]).T
    llw = (df.llweight * df.robustweight).to_numpy()[idxes]
    r = integr.ll_int_der1_DS(df.I.to_numpy()[idxes], df.SIGI.to_numpy()[idxes], k_ani[idxes], S,
                              Fcs, Ds,
                              df.centric.to_numpy()[idxes]+1, df.epsilon.to_numpy()[idxes],
                              llw)
    g = numpy.nansum(r[:,-1])
    H = numpy.nansum(r[:,-1]**2) # approximating expectation value of second derivative
    return -g / H
# mli_shift_S()

def intensity_ml_weighted_residual(Io, sigIo, k_ani, DFc_abs, eps, S, c):
    """
    calculate (Io - <Io>) / sqrt(var(Io)),
    with <Io> and var(Io) from the likelihood function.
    c is 0 (acentric) or 1 (centric)
    """
    epsS = eps * S
    k_ani2 = k_ani**2
    Io_exp = DFc_abs**2 + epsS
    Io_var = (c + 1) * (2 * DFc_abs**2 * epsS + epsS**2) + (sigIo / k_ani2)**2
    r = (Io / k_ani2 - Io_exp) / numpy.sqrt(Io_var)
    return r
# intensity_ml_weighted_residual()

#debug_twin_count = 0

def mltwin_est_ftrue(twin_data, df, k_ani, idxes):
    kani2_inv = 1 / k_ani**2
    i_sigi = numpy.empty((2, len(df.index)))
    i_sigi[:] = numpy.nan
    i_sigi[0, idxes] = (df.I.to_numpy() * kani2_inv)[idxes]
    i_sigi[1, idxes] = (df.SIGI.to_numpy() * kani2_inv)[idxes]
    #global debug_twin_count
    #debug_twin_count += 1
    # sed -i "s/,]/]/; s/nan/NaN/g" *json
    #twin_data.debug_open(f"twin_debug_{debug_twin_count}.json")
    twin_data.est_f_true(i_sigi[0,:], i_sigi[1,:], 100)
    #twin_data.debug_close()
    return i_sigi[0,:], i_sigi[1,:]
# mltwin_est_ftrue()

def mltwin(df, twin_data, Ds, S, k_ani, idxes, i_bin):
    twin_data.ml_sigma[i_bin] = S
    twin_data.ml_scale[i_bin, :] = Ds
    Io, sigIo = mltwin_est_ftrue(twin_data, df, k_ani, idxes)
    ret = twin_data.ll(Io, sigIo)
    #print("-LL=", ret)
    return ret
# mltwin()
    
def deriv_mltwin_wrt_D_S(df, twin_data, Ds, S, k_ani, idxes, i_bin):
    twin_data.ml_sigma[i_bin] = S
    twin_data.ml_scale[i_bin, :] = Ds
    Io, sigIo = mltwin_est_ftrue(twin_data, df, k_ani, idxes)
    r = twin_data.ll_der_D_S(Io, sigIo)
    g = numpy.zeros(r.shape[1])
    g[:-1] = numpy.nansum(r[:,:-1], axis=0) # D
    g[-1] = numpy.nansum(r[:,-1]) # S
    return g
# deriv_mlf_wrt_D_S()

def mltwin_shift_S(df, twin_data, Ds, S, k_ani, idxes, i_bin):
    twin_data.ml_sigma[i_bin] = S
    twin_data.ml_scale[i_bin, :] = Ds
    Io, sigIo = mltwin_est_ftrue(twin_data, df, k_ani, idxes)
    r = twin_data.ll_der_D_S(Io, sigIo)
    g = numpy.nansum(r[:,-1])
    H = numpy.nansum(r[:,-1]**2) # approximating expectation value of second derivative
    return -g / H
# mlf_shift_S()

def determine_mlf_params_from_cc(hkldata, fc_labs, D_labs, use="all", smoothing="gauss"):
    # theorhetical values
    cc_a = lambda cc: (numpy.pi/4*(1-cc**2)**2 * scipy.special.hyp2f1(3/2, 3/2, 1, cc**2) - numpy.pi/4) / (1-numpy.pi/4)
    cc_c = lambda cc: 2/(numpy.pi-2) * (cc**2*numpy.sqrt(1-cc**2) + cc * numpy.arctan(cc/numpy.sqrt(1-cc**2)) + (1-cc**2)**(3/2)-1)
    table_fsc = numpy.arange(0, 1, 1e-3)
    table_cc = [cc_a(table_fsc), cc_c(table_fsc)]

    for lab in D_labs: hkldata.binned_df["ml"][lab] = 1.
    hkldata.binned_df["ml"]["S"] = 1.
    
    stats = hkldata.binned_df["ml"][["d_max", "d_min"]].copy()
    for i, labi in enumerate(fc_labs):
        stats["CC(FP,{})".format(labi)] = numpy.nan
    for i, labi in enumerate(fc_labs):
        for j in range(i+1, len(fc_labs)):
            labj = fc_labs[j]
            stats["CC({},{})".format(labi, labj)] = numpy.nan

    centric_and_selections = hkldata.centric_and_selections["ml"]
    # sqrt of eps * c; c = 1 for acentrics and 2 for centrics
    inv_sqrt_c_eps = 1. / numpy.sqrt(hkldata.df.epsilon.to_numpy() * (hkldata.df.centric.to_numpy() + 1))
    for i_bin, _ in hkldata.binned("ml"):
        # assume they are all acentrics.. only correct by c
        if use == "all":
            cidxes = numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin] for i in (1,2)])
        else:
            i = 1 if use == "work" else 2
            cidxes = numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin]])
        valid_sel = numpy.isfinite(hkldata.df.FP.to_numpy()[cidxes])
        cidxes = cidxes[valid_sel]
        factor = inv_sqrt_c_eps[cidxes]
        k_ani = hkldata.df.k_aniso.to_numpy()[cidxes]
        Fo = hkldata.df.FP.to_numpy()[cidxes] * factor / k_ani
        mean_Fo2 = numpy.mean(Fo**2)
        SigFo = hkldata.df.SIGFP.to_numpy()[cidxes] / k_ani
        Fcs = [hkldata.df[lab].to_numpy()[cidxes] * factor for lab in fc_labs]
        mean_Fk2 = numpy.array([numpy.mean(numpy.abs(fk)**2) for fk in Fcs])
        
        # estimate D
        cc_fo_fj = [numpy.corrcoef(numpy.abs(fj), Fo)[1,0] for fj in Fcs]
        for i in range(len(fc_labs)): stats.loc[i_bin, "CC(FP,{})".format(fc_labs[i])] = cc_fo_fj[i]
        mat = [[numpy.sqrt(numpy.mean(numpy.abs(fk)**2)/mean_Fo2) * numpy.real(numpy.corrcoef(fk, fj)[1,0])
                for fk in Fcs]
               for fj in Fcs]
        A = [[numpy.sqrt(numpy.mean(numpy.abs(fk)**2) * numpy.mean(numpy.abs(fj)**2))/mean_Fo2 * numpy.real(numpy.corrcoef(fk, fj)[1,0])
                for fk in Fcs]
               for fj in Fcs]
        A = numpy.array([[numpy.real(numpy.corrcoef(fk, fj)[1,0]) for fk in Fcs] for fj in Fcs])
        v = numpy.interp(cc_fo_fj, table_cc[0], table_fsc)

        for i in range(len(fc_labs)):
            labi = fc_labs[i]
            for j in range(i+1, len(fc_labs)):
                labj = fc_labs[j]
                stats.loc[i_bin, "CC({},{})".format(labi, labj)] = numpy.real(numpy.corrcoef(Fcs[i], Fcs[j])[1,0])

        # test all signs, fixing first Fc positive.
        cc_max = -2
        for v_test in itertools.product(*((x, -x) for x in v[1:])):
            v_test = numpy.array((v[0],)+v_test)
            Dj_test = numpy.dot(numpy.linalg.pinv(A), v_test) * numpy.sqrt(mean_Fo2 / mean_Fk2)
            DFc_test = calc_abs_DFc(Dj_test, Fcs)
            cc_test = numpy.corrcoef(Fo, numpy.abs(DFc_test))[1,0]
            if cc_test > cc_max:
                cc_max = cc_test
                v_max = v_test
                DFc = DFc_test
                Dj = Dj_test

        for lab, D in zip(D_labs, Dj):
            hkldata.binned_df["ml"].loc[i_bin, lab] = D

        # estimate S
        mean_DFc2 = numpy.mean(DFc**2)
        est_fsc_fo_fc = numpy.interp(numpy.corrcoef(Fo, DFc)[1,0], table_cc[0], table_fsc)
        S = mean_Fo2 - 2 * numpy.sqrt(mean_Fo2 * mean_DFc2) * est_fsc_fo_fc + mean_DFc2 - numpy.mean(SigFo**2)
        hkldata.binned_df["ml"].loc[i_bin, "S"] = S

    logger.writeln("\nCC:")
    logger.writeln(stats.to_string())
    logger.writeln("\nEstimates:")
    logger.writeln(hkldata.binned_df["ml"].to_string())
    smooth_params(hkldata, D_labs, smoothing)
# determine_mlf_params_from_cc()

def _calc_sigfree_shell_info(hkldata, b_aniso, est_mask=None):
    if "I" not in hkldata.df:
        return None
    df = hkldata.df
    Io_all = df.I.to_numpy(dtype=float)
    eps = df.epsilon.to_numpy(dtype=float)
    c = df.centric.to_numpy(dtype=float) + 1.0
    llw = df.llweight.to_numpy(dtype=float)
    k_ani = numpy.ones(len(df.index), dtype=float) if b_aniso is None else numpy.asarray(hkldata.debye_waller_factors(b_cart=b_aniso), dtype=float)
    k2 = numpy.maximum(k_ani ** 2, 1e-30)

    s0_data_map = {}
    v_noise_map = {}
    n_info_all_map = {}
    n_eff_est_map = {}

    for i_bin, b_idx in hkldata.binned("ml"):
        valid_b = numpy.isfinite(Io_all[b_idx]) & (llw[b_idx] > 0) & (eps[b_idx] > 0)
        s0_b = 0.0
        vn_b = 0.0
        n_all_b = 0.0
        n_est_b = 0.0
        if numpy.any(valid_b):
            bb = b_idx[valid_b]
            a_all = eps[bb] * k2[bb]
            w_all = llw[bb]
            den = float(numpy.sum(w_all * (a_all ** 2)))
            num = float(numpy.sum(w_all * a_all * Io_all[bb]))
            s0_b = max(0.0, num / den) if den > 1e-30 else 0.0
            mu_all = a_all * s0_b
            vn_b = utils.hkl.calc_lowtail_vnoise(Io_all[bb], mu_all, c[bb])
            if s0_b > 0.0:
                vsig_all = c[bb] * (mu_all ** 2)
                n_all_b = float(numpy.sum(w_all * vsig_all / numpy.maximum(vsig_all + vn_b, 1e-30)))
                if est_mask is not None:
                    be = bb[est_mask[bb]]
                    if len(be) > 0:
                        wk2_sum = float(numpy.sum(llw[be] * k2[be]))
                        wk4_sum = float(numpy.sum(llw[be] * (k2[be] ** 2)))
                        n_dir_e = (wk2_sum ** 2) / max(wk4_sum, 1e-30)
                        mu_e = eps[be] * k2[be] * s0_b
                        vsig_e = c[be] * (mu_e ** 2)
                        n_inf_e = float(numpy.sum(llw[be] * vsig_e / numpy.maximum(vsig_e + vn_b, 1e-30)))
                        n_est_b = min(n_dir_e, n_inf_e)
        s0_data_map[i_bin] = s0_b
        v_noise_map[i_bin] = vn_b
        n_info_all_map[i_bin] = n_all_b
        n_eff_est_map[i_bin] = n_est_b
    return s0_data_map, v_noise_map, n_info_all_map, n_eff_est_map

def _fit_exp_sa2_prior(s2_bins, y_unclipped, w_prec):
    n_bins = len(s2_bins)
    mask = (w_prec > 1e-6) & numpy.isfinite(y_unclipped)
    fit_m = (mask & (s2_bins >= 0.04)) if numpy.any(mask & (s2_bins >= 0.04)) else mask
    if numpy.sum(fit_m) < 2:
        val = float(numpy.clip(numpy.average(y_unclipped[mask], weights=w_prec[mask]) if numpy.any(mask) else 0.5, 0.05, 0.95))
        return numpy.full(n_bins, val, dtype=float)
    s2_f = s2_bins[fit_m]
    y_f = numpy.clip(y_unclipped[fit_m], -0.5, 1.2)
    w_f = w_prec[fit_m]
    s2_span = max(float(numpy.max(s2_f) - numpy.min(s2_f)), 1e-3)
    betas = numpy.linspace(0.0, 40.0 / s2_span, 81)
    best_loss = numpy.inf
    best_curve = numpy.full(n_bins, 0.5, dtype=float)
    for beta in betas:
        eb = numpy.exp(-beta * (s2_f - s2_f[0]))
        den = float(numpy.sum(w_f * eb * eb))
        c0 = float(numpy.sum(w_f * y_f * eb)) / max(den, 1e-30)
        c0 = float(numpy.clip(c0, 1e-4, (0.985 ** 2) * numpy.exp(beta * (0.0 - s2_f[0]))))
        pred_f = numpy.clip(c0 * eb, 0.0, 0.985 ** 2)
        loss = float(numpy.sum(w_f * ((y_f - pred_f) ** 2)))
        if loss < best_loss:
            best_loss = loss
            best_curve = numpy.clip(c0 * numpy.exp(-beta * (s2_bins - s2_f[0])), 0.0, 0.985 ** 2)
    return best_curve

def _clamp_S_with_S0(hkldata, b_aniso, fc_labs=None, D_labs=None):
    if "S0" not in hkldata.binned_df["ml"]:
        return
    shell_info = _calc_sigfree_shell_info(hkldata, b_aniso)
    if shell_info is None:
        hkldata.binned_df["ml"]["S"] = hkldata.binned_df["ml"][["S", "S0"]].min(axis=1)
        return
    s0_data_map, _, n_info_all_map, _ = shell_info
    active_d_labs = []
    if D_labs is not None and fc_labs is not None and len(D_labs) == len(fc_labs):
        for d_lab, fc_lab in zip(D_labs, fc_labs):
            if fc_lab in hkldata.df:
                af = numpy.nanmax(numpy.abs(hkldata.df[fc_lab].to_numpy()))
                if numpy.isfinite(af) and af > 1e-9:
                    active_d_labs.append(d_lab)
            else:
                active_d_labs.append(d_lab)
    for i_bin, _ in hkldata.binned("ml"):
        if n_info_all_map.get(i_bin, 0.0) >= 10.0:
            s_ceil = max(float(hkldata.binned_df["ml"].loc[i_bin, "S0"]), s0_data_map.get(i_bin, 0.0))
            s_old = float(hkldata.binned_df["ml"].loc[i_bin, "S"])
            if s_ceil > 0.0 and s_old > s_ceil:
                hkldata.binned_df["ml"].loc[i_bin, "S"] = s_ceil
                if active_d_labs:
                    scale_d = numpy.sqrt(s_ceil / s_old)
                    for d_lab in active_d_labs:
                        hkldata.binned_df["ml"].loc[i_bin, d_lab] *= scale_d

def initialize_ml_params(hkldata, use_int, D_labs, b_aniso, use, twin_data=None):
    hkldata.binned_df["ml"]["n_ref"] = 0
    # Initial values
    hkldata.binned_df["ml"][D_labs] = 1.
    hkldata.binned_df["ml"]["S"] = 10000.
    k_ani = numpy.asarray(hkldata.debye_waller_factors(b_cart=b_aniso), dtype=float)
    lab_obs = "I" if use_int else "FP"
    centric_and_selections = hkldata.centric_and_selections["ml"]
    eps = hkldata.df.epsilon.to_numpy(dtype=float)

    if not use_int:
        for i_bin, _ in hkldata.binned("ml"):
            if use == "all":
                idxes = numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin] for i in (1,2)])
            else:
                i = 1 if use == "work" else 2
                idxes = numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin]])
            valid_sel = numpy.isfinite(hkldata.df.loc[idxes, lab_obs])
            valid_sel &= hkldata.df.llweight[idxes] > 0
            hkldata.binned_df["ml"].loc[i_bin, "n_ref"] = valid_sel.sum()
            if numpy.sum(valid_sel) < 3:
                continue
            idxes = idxes[valid_sel]
            kani2_eps = k_ani[idxes]**2 * eps[idxes]
            Io = hkldata.df.FP.to_numpy()[idxes]**2 / kani2_eps
            if twin_data:
                Ic = twin_data.i_calc_twin()[idxes]
            else:
                Ic = numpy.abs(hkldata.df.FC.to_numpy()[idxes])**2
            Ic /= eps[idxes]
            w = hkldata.df.llweight[idxes].to_numpy().copy()
            D2, S = numpy.nan, numpy.nan
            for itr in range(5):
                w_sum = numpy.sum(w)
                if w_sum <= 0:
                    break
                mean_x = numpy.sum(w * Ic) / w_sum
                mean_y = numpy.sum(w * Io) / w_sum
                cov_xy = numpy.sum(w * (Ic - mean_x) * (Io - mean_y))
                var_x = numpy.sum(w * (Ic - mean_x)**2)
                if var_x > 1e-8:
                    D2 = cov_xy / var_x
                    S = mean_y - D2 * mean_x
                    if D2 < 0:
                        D2 = 0.
                        S = max(mean_y * 0.01, 0.01)
                    elif S <= 1e-6:
                        S = max(mean_y * 0.01, 0.01)
                        num = numpy.sum(w * (Io - S) * Ic)
                        den = numpy.sum(w * Ic**2)
                        D2 = max(0.0, num / den) if den > 1e-8 else 0.
                else:
                    D2 = 0.
                    S = max(mean_y * 0.01, 0.01)
                    break
                r = Io - (D2 * Ic + S)
                scale = max(1.4826 * numpy.median(numpy.abs(r)), 1e-6)
                huber_w = numpy.where(numpy.abs(r) / scale <= 1.345, 1, 1.345 / (numpy.abs(r) / scale))
                w = hkldata.df.llweight[idxes].to_numpy().copy() * huber_w
            if D2 > 0:
                D = numpy.sqrt(D2)
            else:
                D = numpy.nan
                S = max(mean_y, 0.01)
            hkldata.binned_df["ml"].loc[i_bin, D_labs] = min(D, 2)
            hkldata.binned_df["ml"].loc[i_bin, "S"] = S

        for D_lab in D_labs:
            last_valid_D = 0.9
            for i_bin, _ in hkldata.binned("ml"):
                if numpy.isnan(hkldata.binned_df["ml"].loc[i_bin, D_lab]):
                    hkldata.binned_df["ml"].loc[i_bin, D_lab] = last_valid_D * 0.8
                    logger.writeln(f"WARNING: negative {D_lab} is detected in bin {i_bin}; replacing with 0.8 * {last_valid_D}")
                last_valid_D = hkldata.binned_df["ml"].loc[i_bin, D_lab]
        _clamp_S_with_S0(hkldata, b_aniso)
    else:
        df = hkldata.df
        Io_all = df.I.to_numpy(dtype=float)
        llw = df.llweight.to_numpy(dtype=float)
        Ic_raw_all = numpy.asarray(twin_data.i_calc_twin(), dtype=float) if twin_data else (numpy.abs(df.FC.to_numpy()) ** 2)
        n_bins = len(hkldata.binned_df["ml"])

        est_mask = numpy.zeros(len(df.index), dtype=bool)
        bin_est_idx = {}
        for i_bin, _ in hkldata.binned("ml"):
            if use == "all":
                idxes = numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin] for i in (1, 2)])
            else:
                i = 1 if use == "work" else 2
                idxes = numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin]])
            valid_sel = numpy.isfinite(Io_all[idxes]) & (llw[idxes] > 0) & (eps[idxes] > 0)
            hkldata.binned_df["ml"].loc[i_bin, "n_ref"] = int(numpy.sum(valid_sel))
            idx_v = idxes[valid_sel]
            bin_est_idx[i_bin] = idx_v
            est_mask[idx_v] = True

        s0_data_map, _, n_info_all_map, n_eff_est_map = _calc_sigfree_shell_info(hkldata, b_aniso, est_mask=est_mask)
        bin_keys = [i_bin for i_bin, _ in hkldata.binned("ml")]
        s2_bins = (0.5 / (hkldata.binned_df["ml"][["d_min", "d_max"]] ** 2)).sum(axis=1).to_numpy(dtype=float)
        y_unclipped = numpy.zeros(n_bins, dtype=float)
        mean_x_arr = numpy.ones(n_bins, dtype=float)
        s0_env_arr = numpy.ones(n_bins, dtype=float)
        s0_data_arr = numpy.array([s0_data_map.get(b, 0.0) for b in bin_keys], dtype=float)
        n_info_all_arr = numpy.array([n_info_all_map.get(b, 0.0) for b in bin_keys], dtype=float)
        n_eff_est_arr = numpy.array([n_eff_est_map.get(b, 0.0) for b in bin_keys], dtype=float)

        prev_ratio = 1.0
        for pos_b, (i_bin, all_b_idx) in enumerate(hkldata.binned("ml")):
            idx_v = bin_est_idx[i_bin]
            s0_b = s0_data_arr[pos_b]
            if len(idx_v) < 3:
                fc2_all = Ic_raw_all[all_b_idx] / numpy.maximum(eps[all_b_idx], 1.0)
                mean_x_arr[pos_b] = max(float(numpy.nanmean(fc2_all)) if len(fc2_all) > 0 else 1.0, 1e-6)
                s0_env_arr[pos_b] = max(s0_b, 0.25 * prev_ratio * mean_x_arr[pos_b], 1e-6)
                y_unclipped[pos_b] = 0.0
                continue

            k2_b = numpy.maximum(k_ani[idx_v] ** 2, 1e-30)
            Io = Io_all[idx_v] / (eps[idx_v] * k2_b)
            Ic = Ic_raw_all[idx_v] / eps[idx_v]
            w_base = llw[idx_v] * (k2_b ** 2)
            w = w_base.copy()
            w_sum0 = float(numpy.sum(w_base))
            mean_x0 = float(numpy.sum(w_base * Ic) / w_sum0) if w_sum0 > 0.0 else max(float(numpy.nanmedian(Ic)), 1e-6)
            mean_x_arr[pos_b] = max(mean_x0, 1e-12)

            if s0_b > 0.0 and n_info_all_arr[pos_b] >= 5.0:
                prev_ratio = float(numpy.clip(s0_b / mean_x_arr[pos_b], 1e-2, 10.0))
                s0_env_arr[pos_b] = s0_b
            else:
                s0_env_arr[pos_b] = max(s0_b, 0.25 * prev_ratio * mean_x_arr[pos_b], 1e-6)

            beta = 0.0
            mean_x = mean_x_arr[pos_b]
            for _ in range(5):
                w_sum = float(numpy.sum(w))
                if w_sum <= 0.0:
                    break
                mean_x = float(numpy.sum(w * Ic) / w_sum)
                mean_y_obs = float(numpy.sum(w * Io) / w_sum)
                cov_xy = float(numpy.sum(w * (Ic - mean_x) * (Io - mean_y_obs)))
                var_x = float(numpy.sum(w * ((Ic - mean_x) ** 2)))
                if var_x <= 1e-12:
                    beta = 0.0
                    break
                beta = cov_xy / var_x
                d2_pos = max(0.0, beta)
                s_pos = max(s0_env_arr[pos_b] - d2_pos * mean_x, 0.05 * s0_env_arr[pos_b])
                r = k2_b * (Io - (d2_pos * Ic + s_pos))
                scale = max(1.4826 * float(numpy.median(numpy.abs(r))), 1e-6)
                az = numpy.abs(r) / scale
                w = w_base * numpy.where(az <= 1.345, 1.0, 1.345 / numpy.maximum(az, 1e-12))

            mean_x_arr[pos_b] = max(mean_x, 1e-12)
            alpha_s0 = n_info_all_arr[pos_b] / (n_info_all_arr[pos_b] + 5.0)
            s0_denom = alpha_s0 * s0_b + (1.0 - alpha_s0) * s0_env_arr[pos_b]
            y_unclipped[pos_b] = (beta * mean_x_arr[pos_b]) / max(s0_denom, 1e-12)

        exp_sa2 = _fit_exp_sa2_prior(s2_bins, y_unclipped, n_eff_est_arr)
        n0 = 15.0
        alpha_eb = n_eff_est_arr / (n_eff_est_arr + n0)
        sa2_eb = alpha_eb * numpy.clip(y_unclipped, -0.25, 0.99 ** 2) + (1.0 - alpha_eb) * exp_sa2

        sa2_smooth = sa2_eb.copy()
        start_iso = min(max(int(numpy.searchsorted(s2_bins, 0.06)), 2), n_bins)
        if start_iso < n_bins:
            w_iso = n_eff_est_arr[start_iso:] + n0
            y_iso = sa2_eb[start_iso:].copy()
            low_cap = float(numpy.max(sa2_eb[:start_iso])) if start_iso > 0 else 0.985 ** 2
            y_iso = numpy.minimum(y_iso, max(low_cap, 0.5))
            blocks = [[float(y_iso[k]), float(w_iso[k]), 1] for k in range(len(y_iso))]
            k = 0
            while k < len(blocks) - 1:
                if blocks[k][0] < blocks[k + 1][0]:
                    w_tot = blocks[k][1] + blocks[k + 1][1]
                    v_avg = (blocks[k][0] * blocks[k][1] + blocks[k + 1][0] * blocks[k + 1][1]) / w_tot
                    blocks[k] = [v_avg, w_tot, blocks[k][2] + blocks[k + 1][2]]
                    blocks.pop(k + 1)
                    if k > 0:
                        k -= 1
                else:
                    k += 1
            out_iso = []
            for val, _, cnt in blocks:
                out_iso.extend([val] * cnt)
            sa2_smooth[start_iso:] = numpy.array(out_iso, dtype=float)

        sa2_smooth = numpy.clip(sa2_smooth, 0.0, 0.985 ** 2)

        for pos_b, i_bin in enumerate(bin_keys):
            psig = sa2_smooth[pos_b] * s0_data_arr[pos_b]
            stot = max(s0_data_arr[pos_b], s0_env_arr[pos_b])
            D_b = min(2.0, float(numpy.sqrt(max(psig, 0.0) / mean_x_arr[pos_b])))
            S_b = max(stot - psig, 0.02 * stot, 1e-6)
            hkldata.binned_df["ml"].loc[i_bin, D_labs] = max(D_b, 1e-4)
            hkldata.binned_df["ml"].loc[i_bin, "S"] = S_b

        _clamp_S_with_S0(hkldata, b_aniso, D_labs=D_labs)
            
    if twin_data:
        twin_data.ml_scale[:] = hkldata.binned_df["ml"].loc[:, D_labs]
        twin_data.ml_sigma[:] = hkldata.binned_df["ml"].loc[:, "S"]
            
    logger.writeln("Initial estimates:")
    cols = hkldata.binned_df["ml"].columns.intersection(["d_max", "d_min", "S0", "n_ref"]+D_labs+["S"], sort=False)
    logger.writeln(hkldata.binned_df["ml"][cols].to_string())
# initialize_ml_params()

def refine_ml_params(hkldata, use_int, fc_labs, D_labs, b_aniso,
                     D_trans=None, S_trans=None, use="all", n_cycle=1, twin_data=None,
                     single_D=False):
    trans = VarTrans(D_trans, S_trans)
    lab_obs = "I" if use_int else "FP"
    centric_and_selections = hkldata.centric_and_selections["ml"]
    def get_idxes(i_bin):
        if use == "all":
            return numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin] for i in (1,2)])
        else:
            i = 1 if use == "work" else 2
            return numpy.concatenate([sel[i] for sel in centric_and_selections[i_bin]])

    s2_bin_ml = (0.5 / hkldata.binned_df["ml"][["d_min", "d_max"]]**2).sum(axis=1).to_numpy()
    mu_delta_ml = -0.25 * 45.0 * numpy.maximum(0.0, s2_bin_ml - 0.09)
    active_sec = [True]
    if not single_D and len(fc_labs) > 1:
        for j in range(1, len(fc_labs)):
            if twin_data:
                af = numpy.nanmax(numpy.abs(twin_data.f_calc[:, j]))
            else:
                af = numpy.nanmax(numpy.abs(hkldata.df[fc_labs[j]].to_numpy()))
            is_act = bool(numpy.isfinite(af) and af > 1e-9)
            active_sec.append(is_act)
            if not is_act:
                hkldata.binned_df["ml"][D_labs[j]] = 1.0

    refpar = "all"
    for i_cyc in range(n_cycle):
        t0 = time.time()
        nfev_total = 0
        k_ani = hkldata.debye_waller_factors(b_cart=b_aniso)
        for i_bin, _ in hkldata.binned("ml"):
            idxes = get_idxes(i_bin)
            valid_sel = numpy.isfinite(hkldata.df.loc[idxes, lab_obs]) # as there is no nan-safe numpy.corrcoef
            if numpy.sum(valid_sel) < 5:
                logger.writeln("WARNING: bin {} has no sufficient reflections".format(i_bin))
                continue

            def _apply_inactive_Ds(Ds_in):
                Ds_out = numpy.array(Ds_in, dtype=float, copy=True)
                if not single_D and len(fc_labs) > 1:
                    for j in range(1, len(fc_labs)):
                        if not active_sec[j]:
                            Ds_out[j] = 1.0
                return Ds_out

            def target(x):
                if refpar == "all":
                    Ds = _apply_inactive_Ds(trans.D(x[:len(fc_labs)]))
                    S = trans.S(x[-1])
                elif refpar == "D":
                    Ds = _apply_inactive_Ds(trans.D(x[:len(fc_labs)]))
                    S = hkldata.binned_df["ml"].loc[i_bin, "S"]
                else:
                    Ds = _apply_inactive_Ds([hkldata.binned_df["ml"].loc[i_bin, lab] for lab in D_labs])
                    S = trans.S(x[-1])

                if twin_data:
                    val = mltwin(hkldata.df, twin_data, Ds, S, k_ani, idxes, i_bin)
                else:
                    f = mli if use_int else mlf
                    val = f(hkldata.df, fc_labs, Ds, S, k_ani, idxes)
                if not single_D and len(fc_labs) > 1 and refpar in ("all", "D"):
                    d0_v = max(float(Ds[0]), 1e-8)
                    for j in range(1, len(fc_labs)):
                        if not active_sec[j]:
                            continue
                        dj_v = max(float(Ds[j]), 1e-8)
                        mub = float(mu_delta_ml[i_bin]) if j == len(fc_labs) - 1 else 0.0
                        res_b = numpy.log(dj_v / d0_v) - mub
                        val += 0.5 * 0.5 * (res_b**2)
                        if i_bin > 0:
                            mup = float(mu_delta_ml[i_bin - 1]) if j == len(fc_labs) - 1 else 0.0
                            d0_p = max(float(hkldata.binned_df["ml"].loc[i_bin - 1, D_labs[0]]), 1e-8)
                            dj_p = max(float(hkldata.binned_df["ml"].loc[i_bin - 1, D_labs[j]]), 1e-8)
                            prev_res = numpy.log(dj_p / d0_p) - mup
                            val += 0.5 * 8.0 * ((res_b - prev_res)**2)
                return val

            def grad(x):
                if refpar == "all":
                    Ds = _apply_inactive_Ds(trans.D(x[:len(fc_labs)]))
                    S = trans.S(x[-1])
                    n_par = len(fc_labs)+1
                elif refpar == "D":
                    Ds = _apply_inactive_Ds(trans.D(x[:len(fc_labs)]))
                    S = hkldata.binned_df["ml"].loc[i_bin, "S"]
                    n_par = len(fc_labs)
                else:
                    Ds = _apply_inactive_Ds([hkldata.binned_df["ml"].loc[i_bin, lab] for lab in D_labs])
                    S = trans.S(x[-1])
                    n_par = 1
                if twin_data:
                    r = deriv_mltwin_wrt_D_S(hkldata.df, twin_data, Ds, S, k_ani, idxes, i_bin)
                else:
                    calc_deriv = deriv_mli_wrt_D_S if use_int else deriv_mlf_wrt_D_S
                    r = calc_deriv(hkldata.df, fc_labs, Ds, S, k_ani, idxes)
                g = numpy.zeros(n_par)
                if refpar in ("all", "D"):
                    r_d = numpy.array(r[:len(fc_labs)], dtype=float, copy=True)
                    if not single_D and len(fc_labs) > 1:
                        d0_v = max(float(Ds[0]), 1e-8)
                        for j in range(1, len(fc_labs)):
                            if not active_sec[j]:
                                r_d[j] = 0.0
                                continue
                            dj_v = max(float(Ds[j]), 1e-8)
                            mub = float(mu_delta_ml[i_bin]) if j == len(fc_labs) - 1 else 0.0
                            res_b = numpy.log(dj_v / d0_v) - mub
                            g_del = 0.5 * res_b
                            if i_bin > 0:
                                mup = float(mu_delta_ml[i_bin - 1]) if j == len(fc_labs) - 1 else 0.0
                                d0_p = max(float(hkldata.binned_df["ml"].loc[i_bin - 1, D_labs[0]]), 1e-8)
                                dj_p = max(float(hkldata.binned_df["ml"].loc[i_bin - 1, D_labs[j]]), 1e-8)
                                prev_res = numpy.log(dj_p / d0_p) - mup
                                g_del += 8.0 * (res_b - prev_res)
                            r_d[0] -= g_del / d0_v
                            r_d[j] += g_del / dj_v
                    g[:len(fc_labs)] = r_d * trans.D_deriv(x[:len(fc_labs)])
                    if single_D:
                        g[:len(fc_labs)] = g[:len(fc_labs)].sum()
                if refpar in ("all", "S"):
                    g[-1] = r[-1]
                    g[-1] *= trans.S_deriv(x[-1])
                return g

            if 0:
                refpar = "S"
                x0 = trans.S_inv(hkldata.binned_df["ml"].loc[i_bin, "S"])
                with open("s_line_{}.dat".format(i_bin), "w") as ofs:
                    for sval in numpy.linspace(1, x0*2, 100):
                        ofs.write("{:.4e} {:.10e} {:.10e}\n".format(sval,
                                                                    target([sval]),
                                                                    grad([sval])[0]))
                continue
            #print("Bin", i_bin)
            if 1: # refine D and S iteratively
                vals_last = None
                for ids in range(10):
                    refpar = "D"
                    x0 = numpy.array([trans.D_inv(hkldata.binned_df["ml"].loc[i_bin, lab]) for lab in D_labs])
                    #print("MLTWIN=", target(x0))
                    #quit()
                    if 0 and ids == 0: # debug
                        x = x0.copy()
                        with open(f"debug_d_{i_bin}.dat", "w") as ofs:
                            ofs.write("x f der1 shift\n")
                            for d in numpy.linspace(0.001, 1.2, 100):
                                x[0] = d
                                #shift = mli_shift_D(hkldata.df, fc_labs, trans.D(x), hkldata.binned_df.loc[i_bin, "S"], k_ani, idxes)[0]
                                shift = numpy.nan
                                der1 = grad(x)[0]
                                f = target(x)
                                ofs.write(f"{d} {f} {der1} {shift}\n")
                    if 0:
                        h = 1e-3
                        f00 = target(x0)
                        g00 = grad(x0)
                        for ii in range(len(x0)):
                            xx = x0.copy()
                            xx[ii] += h
                            f01 = target(xx)
                            nder = (f01 - f00) / h
                            logger.writeln(f"DEBUG_der_D bin_{i_bin} {ii} ad={g00[ii]} nd={nder} r={g00[ii]/nder}")
                    vals_now = []
                    if 0:
                        f0 = target(x0)
                        nfev_total += 1
                        shift = mli_shift_D(hkldata.df, fc_labs, trans.D(x0), hkldata.binned_df["ml"].loc[i_bin, "S"], k_ani, idxes)
                        shift /= trans.D_deriv(x0)
                        #if abs(shift) < 1e-3: break
                        for itry in range(10):
                            x1 = x0 + shift
                            if (D_trans and any(x1 < -3)) or (not D_trans and any(x1 < 5e-2)):
                                #print(i_bin, cyc_s, trans.S(x0), trans.S(x1), shift, "BAD")
                                shift /= 2
                                continue
                            f1 = target(x1)
                            nfev_total += 1
                            if f1 > f0:
                                shift /= 2
                                continue
                            else: # good
                                for i, lab in enumerate(D_labs):
                                    hkldata.binned_df["ml"].loc[i_bin, lab] = trans.D(x1[i])
                                    vals_now.append(hkldata.binned_df["ml"].loc[i_bin, lab])
                                break
                        else:
                            break
                    else:
                        #print(mli_shift_D(hkldata.df, fc_labs, trans.D(x0), hkldata.binned_df["ml"].S[i_bin], k_ani, idxes))
                        res = scipy.optimize.minimize(fun=target, x0=x0, jac=grad,
                                                      bounds=((-6 if D_trans else 1e-4, None),)*len(x0))
                        nfev_total += res.nfev
                        #print(i_bin, "mini cycle", ids, refpar)
                        #print(res)
                        res_Ds = _apply_inactive_Ds(trans.D(res.x))
                        for i, lab in enumerate(D_labs):
                            hkldata.binned_df["ml"].loc[i_bin, lab] = res_Ds[i]
                            vals_now.append(hkldata.binned_df["ml"].loc[i_bin, lab])
                        if twin_data:
                            twin_data.ml_scale[i_bin, :] = res_Ds
                    refpar = "S"
                    if 1:
                        for cyc_s in range(1):
                            x0 = trans.S_inv(hkldata.binned_df["ml"].loc[i_bin, "S"])
                            if 0:
                                h = 1e-1
                                f00 = target([x0])
                                g00 = grad([x0])
                                xx = x0 + h
                                f01 = target([xx])
                                nder = (f01 - f00) / h
                                logger.writeln(f"DEBUG_der_S bin_{i_bin} ad={g00} nd={nder} r={g00/nder}")

                            f0 = target([x0])
                            Ds = [hkldata.binned_df["ml"].loc[i_bin, lab] for lab in D_labs]
                            nfev_total += 1
                            if 0 and ids == 0: # debug
                                x = x0.copy()
                                with open(f"debug_s_{i_bin}.dat", "w") as ofs:
                                    ofs.write("x f der1 shift\n")
                                    for s in numpy.linspace(-5,5,100):
                                        x = x0 * 10**s
                                        if twin_data:
                                            shift = mltwin_shift_S(hkldata.df, twin_data, Ds, trans.S(x), k_ani, idxes, i_bin)
                                        else:
                                            calc_shift_S = mli_shift_S if use_int else mlf_shift_S
                                            shift = calc_shift_S(hkldata.df, fc_labs, Ds, trans.S(x), k_ani, idxes)
                                        der1 = grad([x])[0]
                                        f = target([x])
                                        ofs.write(f"{x} {f} {der1} {shift}\n")
                            if twin_data:
                                shift = mltwin_shift_S(hkldata.df, twin_data, Ds, trans.S(x0), k_ani, idxes, i_bin)
                            else:
                                calc_shift_S = mli_shift_S if use_int else mlf_shift_S
                                shift = calc_shift_S(hkldata.df, fc_labs, Ds, trans.S(x0), k_ani, idxes)
                            shift /= trans.S_deriv(x0)
                            if abs(shift) < 1e-3: break
                            for itry in range(10):
                                x1 = x0 + shift
                                if (S_trans and x1 < -3) or (not S_trans and x1 < 5e-2):
                                    #print(i_bin, cyc_s, trans.S(x0), trans.S(x1), shift, "BAD")
                                    shift /= 2
                                    continue
                                f1 = target([x1])
                                nfev_total += 1
                                if f1 > f0:
                                    shift /= 2
                                    continue
                                else: # good
                                    #print(i_bin, cyc_s, trans.S(x0), trans.S(x1), shift)
                                    hkldata.binned_df["ml"].loc[i_bin, "S"] = trans.S(x1)
                                    break
                            else:
                                #print("all bad")
                                break
                        if twin_data:
                            twin_data.ml_sigma[i_bin] = hkldata.binned_df["ml"].loc[i_bin, "S"]
                    else:
                        # somehow this does not work well.
                        x0 = [trans.S_inv(hkldata.binned_df["ml"].loc[i_bin, "S"])]
                        res = scipy.optimize.minimize(fun=target, x0=x0, jac=grad,
                                                      bounds=((-3 if S_trans else 5e-2, None),))
                        nfev_total += res.nfev
                        #print(i_bin, "mini cycle", ids, refpar)
                        #print(res)
                        hkldata.binned_df["ml"].loc[i_bin, "S"] = trans.S(res.x[-1])
                        if twin_data:
                            twin_data.ml_sigma[i_bin] = trans.S(res.x[-1])
                    vals_now.append(hkldata.binned_df["ml"].loc[i_bin, "S"])
                    vals_now = numpy.array(vals_now)
                    if vals_last is not None and numpy.all(numpy.abs((vals_last - vals_now) / vals_now) < 1e-2):
                        #logger.writeln("converged in mini cycle {}".format(ids+1))
                        break
                    vals_last = vals_now
            else:
                x0 = [trans.D_inv(hkldata.binned_df["ml"].loc[i_bin, lab]) for lab in D_labs] + [trans.S_inv(hkldata.binned_df["ml"].loc[i_bin, "S"])]
                res = scipy.optimize.minimize(fun=target, x0=x0, jac=grad,
                                              bounds=((-5 if D_trans else 1e-5, None), )*len(D_labs) + ((-3 if S_trans else 5e-2, None),))
                nfev_total += res.nfev
                #print(i_bin)
                #print(res)
                for i, lab in enumerate(D_labs):
                    hkldata.binned_df["ml"].loc[i_bin, lab] = trans.D(res.x[i])
                hkldata.binned_df["ml"].loc[i_bin, "S"] = trans.S(res.x[-1])
                if twin_data:
                    twin_data.ml_scale[i_bin, :] = trans.D(res.x[:-1])
                    twin_data.ml_sigma[i_bin] = trans.S(res.x[-1])

        if twin_data:
            dfc = numpy.abs(twin_data.f_calc) * twin_data.ml_scale_array()
            for i_bin, idxes in hkldata.binned("ml"):
                dfc_bin = dfc[numpy.asarray(twin_data.bin)==i_bin,:]
                mean_dfc = numpy.nanmean(dfc_bin, axis=0)
                for i, (dlab, fclab) in enumerate(zip(D_labs, fc_labs)):
                    hkldata.binned_df["ml"].loc[i_bin, "Mn(|{}*{}|)".format(dlab, fclab)] = mean_dfc[i]
        else:
            for i_bin, idxes in hkldata.binned("ml"):
                for dlab, fclab in zip(D_labs, fc_labs):
                    mean_dfc = numpy.nanmean(numpy.abs(hkldata.binned_df["ml"][dlab][i_bin] * hkldata.df[fclab][idxes]))
                    hkldata.binned_df["ml"].loc[i_bin, "Mn(|{}*{}|)".format(dlab, fclab)] = mean_dfc
                
        #logger.writeln("Refined estimates:")
        #logger.writeln(hkldata.binned_df["ml"].to_string())
        #numpy.testing.assert_allclose(hkldata.binned_df["ml"].S, twin_data.ml_sigma)
        #numpy.testing.assert_allclose(hkldata.binned_df["ml"][D_labs], twin_data.ml_scale)
        #logger.writeln("time: {:.1f} sec ({} evaluations)".format(time.time() - t0, nfev_total))

        if not use_int or twin_data:
            break # did not implement MLF B_aniso optimization
        
        # Refine b_aniso
        adpdirs = utils.model.adp_constraints(hkldata.sg.operations(), hkldata.cell, tr0=True)
        SMattolist = lambda B: [B.u11, B.u22, B.u33, B.u12, B.u13, B.u23]

        def target_ani(x):
            b = gemmi.SMat33d(*numpy.dot(x, adpdirs))
            k_ani = hkldata.debye_waller_factors(b_cart=b)
            ret = 0.
            for i_bin, idxes in hkldata.binned("ml"):
                Ds = [hkldata.binned_df["ml"].loc[i_bin, lab] for lab in D_labs]
                ret += mli(hkldata.df, fc_labs, Ds, hkldata.binned_df["ml"].loc[i_bin, "S"], k_ani, idxes)
            return ret
        def grad_ani(x):
            b = gemmi.SMat33d(*numpy.dot(x, adpdirs))
            k_ani = hkldata.debye_waller_factors(b_cart=b)
            S2mat = hkldata.ssq_mat() # ssqmat
            g = numpy.zeros(6)
            for i_bin, idxes in hkldata.binned("ml"):
                llw = (hkldata.df.llweight * hkldata.df.robustweight).to_numpy()[idxes]
                r = integr.ll_int_der1_ani(hkldata.df.I.to_numpy()[idxes], hkldata.df.SIGI.to_numpy()[idxes],
                                           k_ani[idxes], hkldata.binned_df["ml"].loc[i_bin, "S"],
                                           hkldata.df[fc_labs].to_numpy()[idxes], hkldata.binned_df["ml"].loc[i_bin, D_labs],
                                           hkldata.df.centric.to_numpy()[idxes]+1, hkldata.df.epsilon.to_numpy()[idxes],
                                           llw)
                S2 = S2mat[:,idxes]
                g += -numpy.nansum(S2 * r[:,0], axis=1) # k_ani is already multiplied in r
            return numpy.dot(g, adpdirs.T)
        def shift_ani(x):
            b = gemmi.SMat33d(*numpy.dot(x, adpdirs))
            k_ani = hkldata.debye_waller_factors(b_cart=b)
            S2mat = hkldata.ssq_mat() # ssqmat
            g = numpy.zeros(6)
            H = numpy.zeros((6, 6))
            for i_bin, idxes in hkldata.binned("ml"):
                llw = (hkldata.df.llweight * hkldata.df.robustweight).to_numpy()[idxes]
                r = integr.ll_int_der1_ani(hkldata.df.I.to_numpy()[idxes], hkldata.df.SIGI.to_numpy()[idxes],
                                           k_ani[idxes], hkldata.binned_df["ml"].loc[i_bin, "S"],
                                           hkldata.df[fc_labs].to_numpy()[idxes], list(hkldata.binned_df["ml"].loc[i_bin, D_labs]),
                                           hkldata.df.centric.to_numpy()[idxes]+1, hkldata.df.epsilon.to_numpy()[idxes],
                                           llw)
                S2 = S2mat[:,idxes]
                g += -numpy.nansum(S2 * r[:,0], axis=1) # k_ani is already multiplied in r
                H += numpy.nansum(numpy.matmul(S2[None,:].T, S2.T[:,None]) * (r[:,0]**2)[:,None,None], axis=0)

            g, H = numpy.dot(g, adpdirs.T), numpy.dot(adpdirs, numpy.dot(H, adpdirs.T))
            return -numpy.dot(g, numpy.linalg.pinv(H))

        logger.writeln("Refining B_aniso. Current = {}".format(b_aniso))
        if 0:
            x0 = numpy.dot(SMattolist(b_aniso), numpy.linalg.pinv(adpdirs))
            res = scipy.optimize.minimize(fun=target_ani, x0=x0, jac=grad_ani)
            print(res)
            b_aniso = gemmi.SMat33d(*numpy.dot(res.x, adpdirs))
            f1 = res.fun
        else:
            S2mat_all = hkldata.ssq_mat()
            B_converged = False
            for j in range(10):
                x = numpy.dot(SMattolist(b_aniso), numpy.linalg.pinv(adpdirs))
                if S2mat_all.shape[1] > 0:
                    max_exp0 = float(numpy.max(numpy.abs(numpy.dot(numpy.dot(x, adpdirs), S2mat_all))))
                    if max_exp0 > 25.0:
                        x = x * (25.0 / max_exp0)
                        b_aniso = gemmi.SMat33d(*numpy.dot(x, adpdirs))
                f0 = target_ani(x)
                shift = shift_ani(x)
                for i in range(3):
                    ss = shift / 2**i
                    x_try = x + ss
                    if S2mat_all.shape[1] > 0:
                        max_exp = float(numpy.max(numpy.abs(numpy.dot(numpy.dot(x_try, adpdirs), S2mat_all))))
                        if max_exp > 25.0:
                            x_try = x_try * (25.0 / max_exp)
                    f1 = target_ani(x_try)
                    #logger.writeln("{:2d} f0 = {:.3e} shift = {} df = {:.3e}".format(j, f0, ss, f1 - f0))
                    if f1 < f0:
                        b_aniso = gemmi.SMat33d(*numpy.dot(x_try, adpdirs))
                        if numpy.max(numpy.abs(x_try - x)) < 1e-4: B_converged = True
                        break
                else:
                    B_converged = True
                if B_converged: break

        logger.writeln("Refined B_aniso = {}".format(b_aniso))
        logger.writeln("cycle {} f= {}".format(i_cyc, f1))

    return b_aniso
# refine_ml_params()

def determine_ml_params(hkldata, use_int, fc_labs, D_labs, b_aniso,
                        D_trans=None, S_trans=None, use_in_est="all", use_in_target="all",
                        n_cycle=1, smoothing="gauss", twin_data=None, single_D=False):
    assert use_in_est in ("all", "work", "test")
    assert use_in_target in ("all", "work", "test")
    assert smoothing in (None, "gauss")
    logger.write(f"Estimating sigma-A parameters from {'intensities' if use_int else 'amplitudes'} using {use_in_est} reflections")
    logger.writeln(f"{' (twin)' if twin_data else ''}")
    centric_and_selections = hkldata.centric_and_selections["ml"]

    if use_int or not set(D_labs + ["S"]).issubset(hkldata.binned_df["ml"]):
        initialize_ml_params(hkldata, use_int, D_labs, b_aniso, use_in_est, twin_data=twin_data)
        for dlab, fclab in zip(D_labs, fc_labs):
            hkldata.binned_df["ml"]["Mn(|{}*{}|)".format(dlab, fclab)] = numpy.nan

    t0 = time.time()
    if twin_data or use_int:
        if use_in_est == "all":
            idxes = numpy.concatenate([sel[i] for i_bin, _ in hkldata.binned("ml")
                                       for sel in centric_and_selections[i_bin] for i in (1,2)])
        else:
            i = 1 if use_in_est == "work" else 2
            idxes = numpy.concatenate([sel[i] for i_bin, _ in hkldata.binned("ml")
                                       for sel in centric_and_selections[i_bin]])
        k_ani = hkldata.debye_waller_factors(b_cart=b_aniso)
        i_sigi = numpy.empty((2, len(hkldata.df.index)))
        i_sigi[:] = numpy.nan
        s2_bin_ml = list((0.5 / hkldata.binned_df["ml"][["d_min", "d_max"]]**2).sum(axis=1).to_numpy())
        if twin_data:
            kani2_inv = 1 / k_ani**2
            i_sigi[0, idxes] = (hkldata.df.I.to_numpy() * kani2_inv)[idxes]
            i_sigi[1, idxes] = (hkldata.df.SIGI.to_numpy() * kani2_inv)[idxes]
            #twin_data.debug_open("twin_debug.json")
            twin_data.ll_refine_D_S(i_sigi[0,:], i_sigi[1,:], 20, single_D, s2_bin_ml)
            #twin_data.debug_close()
            dfc = numpy.abs(twin_data.f_calc) * twin_data.ml_scale_array()
            for i_bin, idxes in hkldata.binned("ml"):
                hkldata.binned_df["ml"].loc[i_bin, D_labs] = twin_data.ml_scale[i_bin, :]
                hkldata.binned_df["ml"].loc[i_bin, "S"] = twin_data.ml_sigma[i_bin]
                dfc_bin = dfc[numpy.asarray(twin_data.bin)==i_bin,:]
                mean_dfc = numpy.nanmean(dfc_bin, axis=0)
                for i, (dlab, fclab) in enumerate(zip(D_labs, fc_labs)):
                    hkldata.binned_df["ml"].loc[i_bin, "Mn(|{}*{}|)".format(dlab, fclab)] = mean_dfc[i]
        else:
            i_sigi[0, idxes] = hkldata.df.I.to_numpy()[idxes]
            i_sigi[1, idxes] = hkldata.df.SIGI.to_numpy()[idxes]
            w = hkldata.df.llweight.to_numpy() * hkldata.df.robustweight.to_numpy()
            DS = integr.ll_refine_D_S(i_sigi[0,:], i_sigi[1,:], k_ani,
                                      hkldata.binned_df["ml"].loc[:, "S"].to_numpy(), hkldata.df[fc_labs].to_numpy(),
                                      hkldata.binned_df["ml"].loc[:, D_labs].to_numpy(), hkldata.df.centric.to_numpy()+1,
                                      hkldata.df.epsilon.to_numpy(), w,
                                      hkldata.df.bin_ml.to_numpy(), 25, single_D, s2_bin_ml)
            for i_bin, idxes in hkldata.binned("ml"):
                hkldata.binned_df["ml"].loc[i_bin, D_labs] = DS[i_bin, :-1]
                hkldata.binned_df["ml"].loc[i_bin, "S"] = DS[i_bin, -1]
                for dlab, fclab in zip(D_labs, fc_labs):
                    mean_dfc = numpy.nanmean(numpy.abs(hkldata.binned_df["ml"][dlab][i_bin] * hkldata.df[fclab][idxes]))
                    hkldata.binned_df["ml"].loc[i_bin, "Mn(|{}*{}|)".format(dlab, fclab)] = mean_dfc
    else:
        b_aniso = refine_ml_params(hkldata, use_int, fc_labs, D_labs, b_aniso,
                                   D_trans, S_trans, use_in_est, n_cycle, twin_data,
                                   single_D=single_D)

    _clamp_S_with_S0(hkldata, b_aniso, fc_labs=fc_labs, D_labs=D_labs)
    
    smooth_params(hkldata, D_labs, smoothing)
    if twin_data:
        calculate_maps_twin(hkldata, b_aniso, fc_labs, D_labs, twin_data, use_in_target)
    else:
        calculate_maps(hkldata, b_aniso, fc_labs, D_labs, use_int, use_in_target)

    logger.writeln("Refined estimates:")
    logger.writeln(hkldata.binned_df["ml"].to_string())
    logger.writeln(f"time: {time.time()-t0:.1f} sec")
    return b_aniso
# determine_ml_params()

def smooth_params(hkldata, D_labs, smoothing): # XXX twin_data
    if smoothing is None or len(hkldata.binned("ml")) < 2:
        for i, lab in enumerate(D_labs + ["S"]):
            hkldata.df[lab] = hkldata.binned_data_as_array("ml", lab)

    elif smoothing == "gauss":
        bin_centers = (0.5 / hkldata.binned_df["ml"][["d_min", "d_max"]]**2).sum(axis=1).to_numpy()
        vals = ext.smooth_gauss(bin_centers,
                                hkldata.binned_df["ml"][D_labs + ["S"]].to_numpy(),
                                1./hkldata.df.d.to_numpy()**2,
                                100, # min(n_ref?)
                                (bin_centers[1] - bin_centers[0]))
        for i, lab in enumerate(D_labs + ["S"]):
            hkldata.df[lab] = vals[:, i]
        # Update smoothened average; this affects next refinement.
        # TODO: update Mn(|Dj*FCj|) as well.
        #for i_bin, idxes in hkldata.binned("ml"):
        #    for lab in D_labs + ["S"]:
        #        hkldata.binned_df["ml"].loc[i_bin, lab] = numpy.mean(hkldata.df[lab].to_numpy()[idxes])
    else:
        raise RuntimeError("unknown smoothing method: {}".format(smoothing))
# smooth_params()

def expected_F_from_int(Io, sigIo, k_ani, DFc, eps, c, S):
    if numpy.isscalar(c): c = numpy.repeat(c, Io.size)
    f, m_proxy = integr.expected_F(Io, sigIo, k_ani, S * eps, numpy.abs(DFc), c + 1)
    return f, m_proxy
# expected_F_from_int()

def calc_fc_dano(hkldata, D_labs, DFc):
    # assuming only first components have anomalous scatterers
    fcpp = hkldata.df["FC''"].to_numpy() * hkldata.df[D_labs[0]].to_numpy() * 1j
    fc_dano = numpy.abs(DFc + fcpp) - numpy.abs(DFc - fcpp) # this includes centrics (should be zero)
    return fc_dano
# calc_fc_dano()

def calculate_maps_twin(hkldata, b_aniso, fc_labs, D_labs, twin_data, use="all"):
    k_ani2_inv = 1 / hkldata.debye_waller_factors(b_cart=b_aniso)**2
    Io = hkldata.df.I.to_numpy(copy=True) * k_ani2_inv
    sigIo = hkldata.df.SIGI.to_numpy(copy=True) * k_ani2_inv
    # Mask Io
    for i_bin, idxes in hkldata.binned("ml"):
        for c, work, test in hkldata.centric_and_selections["ml"][i_bin]:
            if use != "all":
                tohide = test if use == "work" else work
                Io[tohide] = numpy.nan
    
    twin_data.est_f_true(Io, sigIo)
    Ds = twin_data.ml_scale_array()
    DFc = (twin_data.f_calc * Ds).sum(axis=1)
    exp_ip = numpy.exp(numpy.angle(DFc)*1j)
    Ft = numpy.asarray(twin_data.f_true_max)
    m = twin_data.calc_fom()
    Fexp = twin_data.expected_F(Io, sigIo)
    fwt = 2 * Fexp * exp_ip - DFc
    delfwt = Fexp * exp_ip - DFc

    # If this takes time, this should be part of twin_data
    hmatch = gemmi.HklMatch(twin_data.asu, hkldata.miller_array())
    pos = numpy.asarray(hmatch.pos)
    assert not numpy.any(pos < 0)
    hkldata.df[fc_labs] = twin_data.f_calc[pos,:]
    hkldata.df["FWT"] = fwt[pos]
    hkldata.df["DELFWT"] = delfwt[pos]
    hkldata.df["FOM"] = m[pos]
    hkldata.df["F_est"] = Ft[pos]
    hkldata.df["F_exp"] = Fexp[pos]
    hkldata.df["FC"] = twin_data.f_calc.sum(axis=1)[pos]
    hkldata.df["DFC"] = DFc[pos]
    hkldata.df[D_labs] = Ds[pos]
    hkldata.df["S"] = twin_data.ml_sigma_array()[pos]
    hkldata.df["FWT_nofill"] = hkldata.df["FWT"]
    fill_sel = numpy.isnan(hkldata.df["FWT"].to_numpy())
    hkldata.df.loc[fill_sel, "FWT"] = hkldata.df["DFC"][fill_sel]

    # Mean FOM
    hkldata.binned_df["ml"][["FOM_a", "FOM_c"]] = numpy.nan
    for i_bin, idxes in hkldata.binned("ml"):
        for c, work, test in hkldata.centric_and_selections["ml"][i_bin]:
            cidxes = numpy.concatenate([work, test])
            m = hkldata.df["FOM"].to_numpy()[cidxes]
            if numpy.any(numpy.isfinite(m)):
                lab = "FOM_" + ("a", "c")[c]
                hkldata.binned_df["ml"].loc[i_bin, lab] = numpy.nanmean(m)
# calculate_maps_twin()

def decide_mtz_labels(mtz, find_free=True, require=None, prefer_intensity=False,
                      prefer_anomalous=False):
    """
    https://www.ccp4.ac.uk/html/mtzformat.html
    J intensity
    F structure amplitude
    G structure amplitude associated with one member of an hkl -h-k-l pair
    K intensity associated with one member of an hkl -h-k-l pair, I(+) or I(-)
    """
    if prefer_intensity:
        if prefer_anomalous:
            obs_types = ("K", "G", "J", "F")
        else:
            obs_types = ("J", "K", "F", "G")
    else:
        if prefer_anomalous:
            obs_types = ("G", "K", "F", "J")
        else:
            obs_types = ("F", "J", "G", "K")
    if require:
        assert set(require).issubset(obs_types)
    else:
        require = obs_types
    dlabs = utils.hkl.mtz_find_data_columns(mtz)
    logger.writeln("Finding possible options from MTZ:")
    for typ in dlabs:
        for labs in dlabs[typ]:
            logger.writeln(" --labin '{}'".format(",".join(labs)))
    for typ in require:
        if dlabs[typ]:
            labin = dlabs[typ][0]
            break
    else:
        raise RuntimeError(f"Error: Observation or sigma not found in MTZ")
    if find_free:
        flabs = utils.hkl.mtz_find_free_columns(mtz)
        if flabs:
            labin += [flabs[0]]
    logger.writeln("MTZ columns automatically selected: {}".format(labin))
    return labin
# decide_mtz_labels()

def decide_spacegroup(sg_user, sg_st, sg_hkl):
    assert sg_hkl is not None
    ret = None
    if sg_user is not None:
        ret = sg_user
        logger.writeln(f"Space group overridden by user. Using {ret.xhm()}")
    else:
        ret = sg_hkl
        if sg_hkl != sg_st:
            if sg_st and sg_st.laue_str() != sg_hkl.laue_str():
                raise RuntimeError("Crystal symmetry mismatch between model and data")
            logger.writeln("Warning: space group mismatch between model and mtz")
            if sg_st and sg_st.laue_str() == sg_hkl.laue_str():
                logger.writeln("         using space group from model")
                ret = sg_st
            else:
                logger.writeln("         using space group from mtz")
            logger.writeln("")

    return ret
# decide_spacegroup

def process_input(hklin, labin, n_bins_ml, free, xyzin=None, d_max=None, d_min=None,
                  n_per_mlbin=None, use="all", max_mlbins=None, cif_index=0, keep_charges=False,
                  allow_unusual_occupancies=False, ignore_multi_models=True, space_group=None,
                  hklin_free=None, labin_free=None, labin_llweight=None, n_bins_stat=None, max_statbins=20):
    if labin: assert 1 < len(labin) < 6
    assert use in ("all", "work", "test")

    if type(xyzin) is gemmi.Structure:
        st = xyzin
    else:
        st = None
    
    if type(hklin) is gemmi.Mtz or utils.fileio.is_mmhkl_file(hklin):
        if type(hklin) is gemmi.Mtz:
            mtz = hklin
        else:
            mtz = utils.fileio.read_mmhkl(hklin, cif_index=cif_index)
        if st is None and xyzin is not None:
            st = utils.fileio.read_structure(xyzin)
    else:
        st, mtz = utils.fileio.read_small_molecule_files(hklin=hklin, xyzin=xyzin)
        if mtz is None or (xyzin is not None and st is None):
            raise RuntimeError("Failed to read small molecule file(s)")

    if ignore_multi_models and st and len(st) > 1:
        logger.writeln(f"{len(st)} models detected, but only the first one will be kept")
        del st[1:]
    if st:
        utils.model.check_occupancies(st, raise_error=not allow_unusual_occupancies)
        
    sg_use = decide_spacegroup(sg_user=gemmi.SpaceGroup(space_group) if space_group else None,
                               sg_st=st.find_spacegroup() if st else None,
                               sg_hkl=mtz.spacegroup)
    if not labin:
        labin = decide_mtz_labels(mtz, find_free=hklin_free is None)
    col_types = {x.label:x.type for x in mtz.columns}
    if labin[0] not in col_types:
        raise RuntimeError("MTZ column not found: {}".format(labin[0]))
    labs_and_types = {"F": ("amplitude", ["FP","SIGFP"], ["F", "Q"]),
                      "J": ("intensity", ["I","SIGI"], ["J", "Q"]),
                      "G": ("anomalous amplitude", ["F(+)","SIGF(+)", "F(-)", "SIGF(-)"], ["G", "L", "G", "L"]),
                      "K": ("anomalous intensity", ["I(+)","SIGI(+)", "I(-)", "SIGI(-)"], ["K", "M", "K", "M"])}
    if col_types[labin[0]] not in labs_and_types:
        raise RuntimeError("MTZ column {} is neither amplitude nor intensity".format(labin[0]))
    if col_types[labin[0]] == "J": # may be unmerged data
        hkl_arr = mtz.make_miller_array()
        sel_non0 = ~numpy.all(hkl_arr == 0, axis=1)
        if (d_min, d_max).count(None) != 2:
            d_array = mtz.make_d_array()
            sel = sel_non0 & ((0 if d_min is None else d_min) < d_array) & (d_array < (numpy.inf if d_max is None else d_max))
        else:
            sel = sel_non0
        ints = gemmi.Intensities()
        ints.set_data(mtz.cell, sg_use, hkl_arr[sel],
                      mtz.array[sel,mtz.column_labels().index(labin[0])],
                      mtz.array[sel,mtz.column_labels().index(labin[1])])
        dtype = ints.prepare_for_merging(gemmi.DataType.Mean) # do we want Anomalous?
        ints_bak = ints.clone() # for stats
        ints.merge_in_place(dtype)
        if (ints.nobs_array > 1).any():
            mtz = ints.prepare_merged_mtz(with_nobs=False)
            labin = mtz.column_labels()[3:]
            col_types = {x.label:x.type for x in mtz.columns}
            mult = ints.nobs_array.mean()
            logger.writeln(f"Input data were merged (multiplicity: {mult:.2f}). Overriding labin={','.join(labin)}")
        else:
            ints_bak = None
    else:
        ints_bak = None
        
    name, newlabels, require_types = labs_and_types[col_types[labin[0]]]
    logger.writeln("Observation type: {}".format(name))
    if len(newlabels) < len(labin): newlabels.append("FREE")
    hkldata = utils.hkl.hkldata_from_mtz(mtz, labin, newlabels=newlabels, require_types=require_types)
    hkldata.sg = sg_use
    hkldata.mask_invalid_obs_values(newlabels)
    if newlabels[0] == "F(+)":
        hkldata.merge_anomalous(newlabels[:4], ["FP", "SIGFP"])
        newlabels = ["FP", "SIGFP"] + newlabels[4:]
    elif newlabels[0] == "I(+)":
        hkldata.merge_anomalous(newlabels[:4], ["I", "SIGI"])
        newlabels = ["I", "SIGI"] + newlabels[4:]

    if hkldata.df.empty:
        raise RuntimeError("No data in hkl data")

    if st:
        if st[0].count_atom_sites() == 0:
            raise RuntimeError("No atom in the model")
        if not hkldata.cell.approx(st.cell, 1e-3):
            logger.writeln("Warning: unit cell mismatch between model and reflection data")
            logger.writeln("         using unit cell from mtz")

        st.cell = hkldata.cell # mtz cell is used in any case
        st.spacegroup_hm = sg_use.xhm()
        st.setup_cell_images()

        if not keep_charges:
            utils.model.remove_charge(st)

    hkldata.switch_to_asu()
    hkldata.remove_systematic_absences()
    sel_000 = (hkldata.df.H == 0) & (hkldata.df.K == 0) & (hkldata.df.L == 0)
    if sel_000.any():
        logger.writeln("Removing (0,0,0) reflection")
        hkldata.df = hkldata.df[~sel_000]
    #hkldata.df = hkldata.df.astype({name: 'float64' for name in ["I","SIGI","FP","SIGFP"] if name in hkldata.df})
    d_min_max_data = hkldata.d_min_max(newlabels)
    if d_min is None and hkldata.d_min_max()[0] != d_min_max_data[0]:
        d_min = d_min_max_data[0]
        logger.writeln(f"Changing resolution to {d_min:.3f} A")
    if (d_min, d_max).count(None) != 2:
        hkldata = hkldata.copy(d_min=d_min, d_max=d_max)
        d_min_max_data = hkldata.d_min_max(newlabels)
    if hkldata.df.empty:
        raise RuntimeError("No data left in hkl data")

    if hklin_free is not None:
        mtz2 = utils.fileio.read_mmhkl(hklin_free)
        for lab in (labin_free, labin_llweight):
            if lab and lab not in mtz2.column_labels():
                raise RuntimeError(f"specified label ({labin_free}) not found in {hklin_free}")
        if not labin_free:
            tmp = utils.hkl.mtz_find_free_columns(mtz2)
            if tmp:
                labin_free = tmp[0]
            elif not labin_llweight:
                raise RuntimeError(f"Test flag label not found in {hklin_free}")
        labs, newlabs = [], []
        for lab, newlab in ((labin_free, "FREE"), (labin_llweight, "llweight")):
            if lab:
                labs.append(lab)
                newlabs.append(newlab)
        tmp = utils.hkl.hkldata_from_mtz(mtz2, labs, newlabels=newlabs)
        tmp.sg = sg_use
        tmp.switch_to_asu()
        tmp.remove_systematic_absences()
        tmp = tmp.copy(d_min=d_min_max_data[0], d_max=d_min_max_data[1])
        hkldata.complete()
        tmp.complete()
        hkldata.merge(tmp.df[["H","K","L"] + newlabs])
        
    hkldata.complete()
    hkldata.sort_by_resolution()
    hkldata.calc_epsilon()
    hkldata.calc_centric()

    # fill dummy value for missing where observation is also missing
    for lab in ("FREE", "llweight"):
        if lab in hkldata.df:
            if (hkldata.df[lab].isna() & ~hkldata.df[newlabels[0]].isna()).any():
                raise RuntimeError(f"Missing {lab} reflection(s).")
            hkldata.df[lab] = hkldata.df[lab].fillna(0)

    if "llweight" not in hkldata.df:
        hkldata.df["llweight"] = 1.
    else:
        hkldata.df["llweight"] = hkldata.df["llweight"].astype(float)
    hkldata.df["robustweight"] = 1.

    if "FREE" in hkldata.df and free is None:
        free = hkldata.guess_free_number(newlabels[0]) # also check NaN

    auto_ml_bins = (n_bins_ml is None)
    if n_bins_ml is None:
        n_bins_ml, use = utils.hkl.decide_ml_binning(hkldata, data_label=newlabels[0],
                                                     free_label="FREE", free=free,
                                                     use=use, n_per_bin=n_per_mlbin,
                                                     max_bins=max_mlbins)
        if n_bins_ml < 3 and use == "test":
            logger.writeln("Warning: Not enough reflections for ML parameters.")
            logger.writeln("Switching to use=work, i.e. use working reflections for ML estimation")
            use = "work"
            n_bins_ml, use = utils.hkl.decide_ml_binning(hkldata, data_label=newlabels[0],
                                                         free_label="FREE", free=free,
                                                         use=use, n_per_bin=n_per_mlbin,
                                                         max_bins=max_mlbins)
    if n_bins_stat is None:
        sel = hkldata.df[newlabels[0]].notna()
        if "FREE" in hkldata.df:
            sel &= hkldata.df["FREE"] == free
        s_array = 1/hkldata.d_spacings()[sel]
        n_bins_stat = utils.hkl.decide_n_bins(10, s_array, min_bins=2, max_bins=max_statbins)

    hkldata.setup_binning(n_bins=n_bins_ml, name="ml")
    if auto_ml_bins and ints_bak is None:
        est_sel = hkldata.df[newlabels[0]].notna() & (hkldata.df["llweight"] > 0)
        if "FREE" in hkldata.df and free is not None and use != "all":
            if use == "test":
                est_sel &= (hkldata.df["FREE"] == free)
            elif use == "work":
                est_sel &= (hkldata.df["FREE"] != free)
        target_per_bin = n_per_mlbin if n_per_mlbin is not None else (50 if use == "test" else 100)
        min_outer_bin = max(15, int(0.6 * target_per_bin))
        n_bins_ml = hkldata.merge_sparse_outer_bins("ml", est_sel.to_numpy(), min_per_bin=min_outer_bin, keep_inner=3)
    hkldata.setup_binning(n_bins=n_bins_stat, name="stat")
    hkldata.setup_centric_and_selections("ml", data_lab=newlabels[0], free=free)
    hkldata.setup_centric_and_selections("stat", data_lab=newlabels[0], free=free)
    fc_labs = ["FC0"] if st else []

    # Create a centric selection table for faster look up
    stats = hkldata.binned_df["stat"].copy()
    stats["n_all"] = 0
    stats["n_obs"] = 0
    stats[newlabels[0]] = numpy.nan
    snr = "I/sigma" if newlabels[0] == "I" else "F/sigma"
    stats[snr] = numpy.nan
    if newlabels[0] == "I":
        stats["Mn(I)/Std(I)"] = numpy.nan
    if "FREE" in hkldata.df:
        stats["n_work"] = 0
        stats["n_test"] = 0
        
    for i_bin, idxes in hkldata.binned("stat"):
        n_work, n_test = 0, 0
        for c, work, test in hkldata.centric_and_selections["stat"][i_bin]:
            n_work += numpy.sum(numpy.isfinite(hkldata.df.loc[work, newlabels[0]]))
            n_test += numpy.sum(numpy.isfinite(hkldata.df.loc[test, newlabels[0]]))
        n_obs = n_work + n_test
        stats.loc[i_bin, "n_obs"] = n_obs
        stats.loc[i_bin, "n_all"] = len(idxes)
        obs = hkldata.df[newlabels[0]].to_numpy()[idxes]
        sigma = hkldata.df[newlabels[1]].to_numpy()[idxes]
        if n_obs > 0:
            stats.loc[i_bin, snr] = numpy.nanmean(obs / sigma)
            mean_obs = numpy.nanmean(obs)
            stats.loc[i_bin, newlabels[0]] = mean_obs
            if newlabels[0] == "I" and obs.size > 0 and numpy.any(~numpy.isnan(obs)):
                stats.loc[i_bin, "Mn(I)/Std(I)"] = mean_obs / numpy.nanstd(obs)
        if "FREE" in hkldata.df:
            stats.loc[i_bin, "n_work"] = n_work
            stats.loc[i_bin, "n_test"] = n_test
            
    stats["completeness"] = stats["n_obs"] / stats["n_all"] * 100
    logger.writeln("Data completeness: {:.2%}".format(stats["n_obs"].sum() / stats["n_all"].sum()))
    if ints_bak is not None: # TODO ensure the same binning (use hkldata's binning)
        binner = gemmi.Binner()
        for name, n_bins in (("stat", n_bins_stat), ("ml", n_bins_ml)):
            binner.setup(n_bins, gemmi.Binner.Method.Dstar2, ints_bak)
            bin_stats = ints_bak.calculate_merging_stats(binner, use_weights="X")
            cc12 = numpy.array([stats.cc_half() for stats in bin_stats])
            if name == "stat": stats["CC1/2"] = cc12
            hkldata.binned_df[name]["CC1/2"] = cc12
            hkldata.binned_df[name]["CC*"] = numpy.sqrt(2 * cc12 / (1 + cc12))
    
    logger.writeln(stats.to_string())
    return hkldata, st, fc_labs, free, use
# process_input()

def update_fc(st, fc_labs, d_min, monlib, source, mott_bethe, hkldata=None, twin_data=None, addends=None, addends2=None):
    #assert (hkldata, twin_data).count(None) == 1
    # hkldata not updated when twin_data is given
    if addends2:
        hkldata.df["FC''"] = 0.
    if st.ncs:
        st = st.clone()
        st.expand_ncs(gemmi.HowToNameCopiedChain.Dup, merge_dist=0)
    if twin_data:
        hkl = twin_data.asu
    else:
        hkl = hkldata.miller_array()
    fc = utils.model.calc_fc_fft(st, d_min - 1e-6,
                                 monlib=monlib,
                                 source=source,
                                 mott_bethe=mott_bethe,
                                 miller_array=hkl,
                                 addends=addends)
    if addends2 and not twin_data:
        fcpp = utils.model.calc_fcpp_fft(st, d_min - 1e-6, addends2, miller_array=hkl)
        hkldata.df["FC''"] += fcpp
    if twin_data:
        twin_data.f_calc[:,0] = fc
    else:
        hkldata.df[fc_labs[0]] = fc
    if not twin_data:
        hkldata.df["FC"] = hkldata.df[fc_labs].sum(axis=1)
# update_fc()

def calc_Fmask(st, d_min, miller_array, use_non_binary_mask=False):
    logger.writeln("Calculating solvent contribution..")
    if st.ncs:
        st = st.clone()
        st.expand_ncs(gemmi.HowToNameCopiedChain.Short, merge_dist=0)
        
    grid = gemmi.FloatGrid()
    grid.setup_from(st, spacing=min(0.6, (d_min-1e-6) / 2 - 1e-9))
    masker = gemmi.SolventMasker(gemmi.AtomicRadiiSet.Refmac)
    if use_non_binary_mask:
        logger.writeln(" Using non-binary solvent mask")
        masker.use_atom_occupancy = True
        
    if len(st) == 1:
        masker.put_mask_on_float_grid(grid, st[0])
    else:
        logger.writeln(f" Averaging solvent masks from {len(st)} models")
        for model in st:
            tmp = utils.maps.new_grid_like(grid)
            masker.put_mask_on_float_grid(tmp, model)
            grid.array[:] += tmp.array
        grid.array[:] /= len(st)
    
    #utils.maps.write_ccp4_map("solmask.ccp4", grid)
    fmask_gr = gemmi.transform_map_to_f_phi(grid)
    Fmask = fmask_gr.get_value_by_hkl(miller_array)
    return Fmask
# calc_Fmask()

def bulk_solvent_and_lsq_scales(hkldata, st, fc_labs, use_solvent=True, use_int=False, mask=None, func_type="log_cosh", twin_data=None):
    # fc_labs must have solvent part at the end
    miller_array = twin_data.asu if twin_data else hkldata.miller_array()
    d_min = twin_data.d_min(st.cell) if twin_data else hkldata.d_min_max()[0]
    if use_solvent:
        if mask is None:
            Fmask = calc_Fmask(st, d_min, miller_array)
        else:
            fmask_gr = gemmi.transform_map_to_f_phi(mask)
            Fmask = fmask_gr.get_value_by_hkl(miller_array)
        if twin_data:
            fc_sum = twin_data.f_calc[:,:-1].sum(axis=1)
        else:
            fc_sum = hkldata.df[fc_labs[:-1]].sum(axis=1).to_numpy()
        fc_list = [fc_sum, Fmask]
    else:
        if twin_data:
            fc_list = [twin_data.f_calc.sum(axis=1)]
        else:
            fc_list = [hkldata.df[fc_labs].sum(axis=1).to_numpy()]

    scaling = LsqScale(func_type=func_type)
    scaling.set_data(hkldata, fc_list, use_int, sigma_cutoff=0, twin_data=twin_data)
    min_b_model = st[0].calculate_b_aniso_range()[0]
    scaling.scale(b_min=0.1 - min_b_model)
    b_iso = scaling.b_iso
    k_aniso = hkldata.debye_waller_factors(b_cart=scaling.b_aniso)
    hkldata.df["k_aniso"] = k_aniso # we need it later when calculating stats
    
    if use_solvent:
        if twin_data:
            s2 = numpy.asarray(twin_data.s2_array)
        else:
            s2 = 1. / hkldata.d_spacings().to_numpy()**2
        Fbulk = Fmask * scaling.get_solvent_scale(scaling.k_sol, scaling.b_sol, s2)
        if twin_data:
            twin_data.f_calc[:,-1] = Fbulk
        else:
            hkldata.df[fc_labs[-1]] = Fbulk

    # Apply scales
    if use_int:
        # in intensity case, we try to refine b_aniso with ML. perhaps we should do it in amplitude case also
        o_labs = ["I", "SIGI", "I(+)","SIGI(+)", "I(-)", "SIGI(-)"]
        hkldata.df[hkldata.df.columns.intersection(o_labs)] /= scaling.k_overall**2
    else:
        o_labs = ["FP", "SIGFP", "F(+)","SIGF(+)", "F(-)", "SIGF(-)"]
        hkldata.df[hkldata.df.columns.intersection(o_labs)] /= scaling.k_overall
    if twin_data:
        twin_data.f_calc[:] *= twin_data.debye_waller_factors(b_iso=b_iso)[:,None]
    else:
        k_iso = hkldata.debye_waller_factors(b_iso=b_iso)
        for lab in fc_labs + ["FC''"]:
            if lab in hkldata.df:
                hkldata.df[lab] *= k_iso
        # total Fc
        hkldata.df["FC"] = hkldata.df[fc_labs].sum(axis=1)
    return scaling
# bulk_solvent_and_lsq_scales()

def calculate_maps(hkldata, b_aniso, fc_labs, D_labs, use_int, use="all"):
    hkldata.df[["FWT", "FWT_nofill", "DELFWT"]] = 0j * numpy.nan
    hkldata.df["FOM"] = numpy.nan
    hkldata.binned_df["ml"][["FOM_a", "FOM_c"]] = numpy.nan
    if use_int:
        hkldata.df["F_est"] = numpy.nan
        has_ano = "I(+)" in hkldata.df and "I(-)" in hkldata.df
        obs = hkldata.df.I.to_numpy()
        sigobs = hkldata.df.SIGI.to_numpy()
    else:
        has_ano = "F(+)" in hkldata.df and "F(-)" in hkldata.df
        obs = hkldata.df.FP.to_numpy()
        sigobs = hkldata.df.SIGFP.to_numpy()
        
    stats_data = []
    k_ani = hkldata.debye_waller_factors(b_cart=b_aniso)
    Ds = numpy.vstack([hkldata.df[lab].to_numpy() for lab in D_labs]).T
    Fcs = numpy.vstack([hkldata.df[lab].to_numpy() for lab in fc_labs]).T
    DFc = (Ds * Fcs).sum(axis=1)
    hkldata.df["DFC"] = DFc
    if has_ano:
        hkldata.df["FAN"] = 0j * numpy.nan
        if use_int:
            ano_data = hkldata.df[["I(+)", "SIGI(+)", "I(-)", "SIGI(-)"]].to_numpy()
        else:
            ano_data = hkldata.df[["F(+)", "SIGF(+)", "F(-)", "SIGF(-)"]].to_numpy()
        if "FC''" in hkldata.df:
            fc_dano = calc_fc_dano(hkldata, D_labs, DFc)
            hkldata.df["DELFAN"] = 0j * numpy.nan
    for i_bin, idxes in hkldata.binned("ml"):
        # 0: acentric 1: centric
        for c, work, test in hkldata.centric_and_selections["ml"][i_bin]:
            cidxes = numpy.concatenate([work, test])
            S = hkldata.df["S"].to_numpy()[cidxes]
            expip = numpy.exp(numpy.angle(DFc[cidxes])*1j)
            eps = hkldata.df.epsilon.to_numpy()[cidxes]
            nrefs = numpy.sum(numpy.isfinite(obs))
            DFc_abs = numpy.abs(DFc[cidxes])
            w = hkldata.df.robustweight.to_numpy()[cidxes]
            if use_int:
                # this is FOM proxy
                f, m = expected_F_from_int(obs[cidxes], sigobs[cidxes], k_ani[cidxes], DFc[cidxes], eps, c, S)
                hkldata.df.loc[cidxes, "F_est"] = f
            else:
                Fo = obs[cidxes] / k_ani[cidxes]
                SigFo = sigobs[cidxes] / k_ani[cidxes]
                Sigma = (2 - c) * SigFo**2 + eps * S
                X = (2 - c) * Fo * DFc_abs / Sigma
                m = gemmi.bessel_i1_over_i0(X) if c == 0 else numpy.tanh(X)
                f = m * Fo
            hkldata.df.loc[cidxes, "FWT"] = w * (2 * f - DFc_abs) * expip
            hkldata.df.loc[cidxes, "DELFWT"] = w * (f - DFc_abs) * expip
            hkldata.df.loc[cidxes, "FOM"] = m
            if nrefs > 0:
                lab = "FOM_" + ("a", "c")[c]
                if m.size > 0 and numpy.any(~numpy.isnan(m)): # to suppress "RuntimeWarning: Mean of empty slice"
                    hkldata.binned_df["ml"].loc[i_bin, lab] = numpy.nanmean(m)
            #hkldata.df.loc[cidxes, "LL"] = ext.ll_amp(obs[cidxes],
            #                                          sigobs[cidxes],
            #                                          k_ani[cidxes], S * eps,
            #                                          DFc_abs, numpy.full(cidxes.shape, c + 1),
            #                                          hkldata.df.llweight.to_numpy()[cidxes])
            if has_ano:
                if use_int:
                    f_p, _ = expected_F_from_int(ano_data[cidxes,0], ano_data[cidxes,1],
                                                 k_ani[cidxes], DFc[cidxes], eps, c, S)
                    f_m, _ = expected_F_from_int(ano_data[cidxes,2], ano_data[cidxes,3],
                                                 k_ani[cidxes], DFc[cidxes], eps, c, S)
                    f_diff = f_p - f_m
                else:
                    f_diff = m * (ano_data[cidxes,0] - ano_data[cidxes,2]) / k_ani[cidxes]
                hkldata.df.loc[cidxes, "FAN"] = f_diff * expip / 2j
                if has_ano and "FC''" in hkldata.df:
                    # for centrics Fo_dano should be NaN; no need to mask fc_dano
                    hkldata.df.loc[cidxes, "DELFAN"] = (f_diff - fc_dano[cidxes]) * expip / 2j
            
            # remove reflections that should be hidden
            if use != "all":
                # usually use == "work"
                tohide = test if use == "work" else work
                hkldata.df.loc[tohide, "FWT"] = 0j * numpy.nan
                hkldata.df.loc[tohide, "DELFWT"] = 0j * numpy.nan
            fill_sel = numpy.isnan(hkldata.df["FWT"][cidxes].to_numpy())
            hkldata.df.loc[cidxes, "FWT_nofill"] = hkldata.df["FWT"][cidxes]
            hkldata.df.loc[cidxes[fill_sel], "FWT"] = DFc[cidxes][fill_sel]
# calculate_maps()

def main(args):
    if args.wavelength is not None and args.source != "xray":
        raise SystemExit("Error: Wavelength is only available for X-ray source")
    hklin = args.hklin
    labin = args.labin
    if labin is not None:
        labin = labin.split(",")
    elif utils.fileio.is_mmhkl_file(hklin):
        hklin = utils.fileio.read_mmhkl(hklin)
        labin = decide_mtz_labels(hklin, prefer_intensity=args.prefer_intensity,
                                  prefer_anomalous=args.prefer_anomalous)
    try:
        hkldata, st, fc_labs, free, args.use = process_input(
            hklin=hklin,
            labin=labin,
            n_bins_ml=args.nbins_ml,
            n_bins_stat=args.nbins,
            free=args.free,
            xyzin=args.model,
            d_max=args.d_max,
            d_min=args.d_min,
            use=args.use,
            max_mlbins=30,
            keep_charges=args.keep_charges,
            ignore_multi_models=False,
            space_group=args.spacegroup,
            hklin_free=args.hklin_free,
            labin_free=args.labin_free)
    except RuntimeError as e:
        raise SystemExit("Error: {}".format(e))
    
    if args.source != "xray":
        if hkldata.wavelength:
            logger.writeln(f"Ignoring wavelength in the input file")
        hkldata.wavelength = None
    elif args.wavelength == 0:
        logger.writeln(f"Ignoring wavelength as --wavelength=0 was given")
        hkldata.wavelength = None
    elif args.wavelength:
        if hkldata.wavelength and abs(hkldata.wavelength - args.wavelength) > 0.0001:
            logger.writeln(f"Updating wavelength using --wavelength={args.wavelength}")
        hkldata.wavelength = args.wavelength

    addends, addends2 = utils.model.check_atomsf(st, args.source, mott_bethe=(args.source=="electron"), wavelength=hkldata.wavelength)
    utils.model.find_special_positions(st, fix_occ=True, fix_pos=False, fix_adp=False) # TODO support multiple models

    if args.twin:
        twin_data, _ = find_twin_domains_from_data(hkldata)
    else:
        twin_data = None
    if twin_data:
        twin_data.setup_f_calc(1 + (0 if args.no_solvent else 1))

    subtract_common_aniso_from_model(st)
    update_fc(st, fc_labs, d_min=hkldata.d_min_max()[0], monlib=None,
              source=args.source, mott_bethe=(args.source=="electron"),
              hkldata=hkldata, twin_data=twin_data, addends=addends, addends2=addends2)
    is_int = "I" in hkldata.df

    if args.mask:
        mask = utils.fileio.read_ccp4_map(args.mask)[0]
    else:
        mask = None
    
    # Overall scaling & bulk solvent
    # FP/SIGFP will be scaled. Total FC will be added.
    if not args.no_solvent:
        fc_labs.append("Fbulk")
    lsq = bulk_solvent_and_lsq_scales(hkldata, st, fc_labs, use_solvent=not args.no_solvent,
                                      use_int=is_int, mask=mask, twin_data=twin_data)
    b_aniso = lsq.b_aniso
    if twin_data:
        estimate_twin_fractions_from_model(twin_data, hkldata)
        #del hkldata.df["FC"]
        #del hkldata.df["Fbulk"]
        # Need to redo scaling?
        lsq = bulk_solvent_and_lsq_scales(hkldata, st, fc_labs, use_solvent=not args.no_solvent,
                                          use_int=is_int, mask=mask, twin_data=twin_data)
        b_aniso = lsq.b_aniso

    if is_int:
        from servalcat.xtal import french_wilson as fw
        fw.determine_initial_Sigma(hkldata, b_aniso)
        fw.optimize_Sigma(hkldata, b_aniso)
        fw.french_wilson(hkldata, b_aniso, labout=["FP", "SIGFP"])

    # Estimate ML parameters
    D_labs = ["D{}".format(i) for i in range(len(fc_labs))]

    if args.use_cc:
        assert not is_int
        assert not args.twin
        logger.writeln("Estimating sigma-A parameters from CC..")
        determine_mlf_params_from_cc(hkldata, fc_labs, D_labs, args.use)
        calculate_maps(hkldata, b_aniso, fc_labs, D_labs, False,
                       {"all": "all", "work": "work", "test": "work"}[args.use])
    else:
        b_aniso = determine_ml_params(hkldata, is_int, fc_labs, D_labs, b_aniso, args.D_trans, args.S_trans, args.use,
                                      {"all": "all", "work": "work", "test": "work"}[args.use],
                                      twin_data=twin_data)
        if twin_data and args.twin_mlalpha:
            mlopt_twin_fractions(hkldata, twin_data, b_aniso)

    # stats
    stats, overall = calc_r_and_cc(hkldata, twin_data)
    if any(l.startswith("R1") for l in stats):
        logger.writeln("R1 is calculated for reflections with I/sigma>2.")
    for lab in "R", "CC":
        logger.writeln(" ".join("{} = {:.4f}".format(x, overall[x]) for x in overall if x.startswith(lab)))
    logger.writeln(stats.to_string() + "\n")

    # Write mtz file
    if twin_data:
        labs = ["F_est", "F_exp"]
    elif is_int:
        labs = ["I", "SIGI", "F_est"]
    else:
        labs = ["FP", "SIGFP"]
    labs.extend(["FOM", "FWT", "FWT_nofill", "DELFWT", "FC", "DFC"])
    if "FAN" in hkldata.df:
        labs.append("FAN")
    if "DELFAN" in hkldata.df:
        labs.append("DELFAN")
    if not args.no_solvent:
        labs.append("Fbulk")
    if "FREE" in hkldata.df:
        labs.append("FREE")
    if "F_true_est" in hkldata.df:
        labs.append("F_true_est")
    labs += D_labs + ["S"]
    mtz_out = args.output_prefix+".mtz"
    hkldata.write_mtz(mtz_out, labs=labs, types={"FOM": "W", "FP":"F", "SIGFP":"Q", "F_est": "F", "F_exp": "F"})
    return hkldata
# main()
if __name__ == "__main__":
    import sys
    args = parse_args(sys.argv[1:])
    main(args)
