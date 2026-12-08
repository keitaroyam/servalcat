"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology

This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import gemmi
import numpy
import json
import scipy.sparse
from servalcat.utils import logger
from servalcat.xtal import sigmaa
from servalcat import utils
from servalcat import ext
from servalcat.xtal.twin import find_twin_domains_from_data, estimate_twin_fractions_from_model, mlopt_twin_fractions
from servalcat.xtal import french_wilson as fw
b_to_u = utils.model.b_to_u
u_to_b = utils.model.u_to_b
integr = sigmaa.integr

class LL_Xtal:
    def __init__(self, hkldata, free, st, monlib, source="xray", mott_bethe=True,
                 use_solvent=0, use_in_est="all", use_in_target="all", twin=False, twin_mlalpha=False,
                 addends=None, addends2=None, is_int=None, robust_func=None, fisher="nondiag"):
        assert source in ("electron", "xray", "neutron", "custom")
        assert fisher in ("diagonal", "nondiag", "nondiag_all")
        self.source = source
        self.fisher = fisher
        self.mott_bethe = False if source != "electron" else mott_bethe
        self.hkldata = hkldata
        self.free = free
        self.st = st
        self.monlib = monlib
        self.d_min_max = hkldata.d_min_max()
        self.fc_labs = ["FC0"]
        self.use_solvent = use_solvent
        if use_solvent: # 0: no solvent, 1: use solvent, 2: non-binary solvent mask
            self.fc_labs.append("FCbulk")
            self.hkldata.df["FCbulk"] = 0j
            self.use_non_binary_mask = use_solvent == 2
        self.D_labs = ["D{}".format(i) for i in range(len(self.fc_labs))]
        self.k_overall = numpy.ones(len(self.hkldata.df.index))
        self.b_aniso = gemmi.SMat33d(0,0,0,0,0,0)
        self.hkldata.df["k_aniso"] = 1.
        self.use_in_est = use_in_est
        self.use_in_target = use_in_target
        self.ll = None
        self.addends = addends
        self.addends2 = addends2
        self.scaling = sigmaa.LsqScale()
        if twin:
            self.twin_data, _ = find_twin_domains_from_data(self.hkldata)
        else:
            self.twin_data = None
        self.twin_mlalpha = twin_mlalpha
        if self.twin_data:
            self.twin_data.setup_f_calc(len(self.fc_labs))
        if is_int is None:
            self.is_int = "I" in self.hkldata.df
        else:
            self.is_int = is_int
        self.robust_func = robust_func
        logger.writeln("will use {} reflections for parameter estimation".format(self.use_in_est))
        logger.writeln("will use {} reflections for refinement".format(self.use_in_target))

    def refine_id(self):
        return {"xray": "X-RAY", "electron": "ELECTRON", "neutron": "NEUTRON", "custom": "CUSTOM"}.get(self.source, "") + " DIFFRACTION"

    def update_ml_params(self):
        is_first = not set(self.D_labs + ["S"]).issubset(self.hkldata.binned_df["ml"])
        for i in range(2):
            if i == 1 and (self.robust_func is None or not is_first): break
            self.b_aniso = sigmaa.determine_ml_params(self.hkldata, self.is_int, self.fc_labs, self.D_labs, self.b_aniso,
                                                      use_in_est=self.use_in_est,
                                                      use_in_target=self.use_in_target,
                                                      twin_data=self.twin_data)#D_trans="splus", S_trans="splus")
            self.hkldata.df["k_aniso"] = self.hkldata.debye_waller_factors(b_cart=self.b_aniso)
            if self.is_int and self.robust_func is not None:
                Ds = numpy.vstack([self.hkldata.df[lab].to_numpy() for lab in self.D_labs]).T
                Fcs = numpy.vstack([self.hkldata.df[lab].to_numpy() for lab in self.fc_labs]).T
                DFc = (Ds * Fcs).sum(axis=1)
                r = sigmaa.intensity_ml_weighted_residual(self.hkldata.df.I.to_numpy(),
                                                          self.hkldata.df.SIGI.to_numpy(),
                                                          self.hkldata.df.k_aniso.to_numpy(),
                                                          numpy.abs(DFc), self.hkldata.df.epsilon.to_numpy(),
                                                          self.hkldata.df.S.to_numpy(), self.hkldata.df.centric.to_numpy())
                w = self.robust_func(numpy.abs(r))
                self.hkldata.df["robustweight"] = w
                self.hkldata.df["intensity_z"] = r
        #determine_mlf_params_from_cc(self.hkldata, self.fc_labs, self.D_labs)
        if self.twin_data and self.twin_mlalpha:
            mlopt_twin_fractions(self.hkldata, self.twin_data, self.b_aniso)
            # recalc maps?
    def update_fc(self):
        # modify st before fc calculation
        d_min = max(self.twin_data.s2_array)**(-0.5) if self.twin_data else self.d_min_max[0]
        sigmaa.update_fc(self.st, fc_labs=self.fc_labs,
                         d_min=d_min, monlib=self.monlib,
                         source=self.source, mott_bethe=self.mott_bethe,
                         hkldata=self.hkldata, twin_data=self.twin_data,
                         addends=self.addends, addends2=self.addends2)

    def prepare_target(self):
        if self.twin_data:
            if self.use_in_target == "all":
                idxes = numpy.concatenate([sel[i] for i_bin, _ in self.hkldata.binned("ml")
                                           for sel in self.hkldata.centric_and_selections["ml"][i_bin] for i in (1,2)])
            else:
                i = 1 if self.use_in_target == "work" else 2
                idxes = numpy.concatenate([sel[i] for i_bin, _ in self.hkldata.binned("ml")
                                           for sel in self.hkldata.centric_and_selections["ml"][i_bin]])
            mask = numpy.empty(len(self.hkldata.df.index)) * numpy.nan
            mask[idxes] = 1 / self.hkldata.debye_waller_factors(b_cart=self.b_aniso)[idxes]**2
            self.twin_data.est_f_true(self.hkldata.df.I.to_numpy() * mask,
                                      self.hkldata.df.SIGI.to_numpy() * mask)
            self.k_ani2_inv_masked = mask
        
    def _overall_scale(self, min_b=0.1):
        miller_array = self.twin_data.asu if self.twin_data else self.hkldata.miller_array()
        d_min = max(self.twin_data.s2_array)**(-0.5) if self.twin_data else self.d_min_max[0]
        if self.use_solvent:
            Fmask = sigmaa.calc_Fmask(self.st, d_min, miller_array, self.use_non_binary_mask)
            if self.twin_data:
                fc_sum = self.twin_data.f_calc[:,:-1].sum(axis=1)
            else:
                fc_sum = self.hkldata.df[self.fc_labs[:-1]].sum(axis=1).to_numpy()
            fc_list = [fc_sum, Fmask]
        else:
            if self.twin_data:
                fc_list = [self.twin_data.f_calc.sum(axis=1)]
            else:
                fc_list = [self.hkldata.df[self.fc_labs].sum(axis=1).to_numpy()]
        self.scaling.set_data(self.hkldata, fc_list, self.is_int, sigma_cutoff=0, twin_data=self.twin_data)
        min_b_model = self.st[0].calculate_b_aniso_range()[0] # actually min of aniso too
        self.scaling.b_aniso = self.b_aniso
        self.scaling.scale(b_min=min_b - min_b_model)
        self.b_aniso = self.scaling.b_aniso
        logger.writeln(" Applying overall B to model: {:.2f}".format(self.scaling.b_iso))
        clamped = utils.model.shift_b(self.st[0], self.scaling.b_iso, min_b=min_b)
        k_iso = self.hkldata.debye_waller_factors(b_iso=self.scaling.b_iso)
        self.hkldata.df["k_aniso"] = self.hkldata.debye_waller_factors(b_cart=self.b_aniso)
        if self.use_solvent:
            if self.twin_data:
                s2 = numpy.asarray(self.twin_data.s2_array)
            else:
                s2 = 1. / self.hkldata.d_spacings().to_numpy()**2
            Fbulk = Fmask * self.scaling.get_solvent_scale(self.scaling.k_sol, self.scaling.b_sol, s2)
            if self.twin_data:
                self.twin_data.f_calc[:,-1] = Fbulk
            else:
                self.hkldata.df[self.fc_labs[-1]] = Fbulk
        if "I" in self.hkldata.df:
            o_labs = self.hkldata.df.columns.intersection(["I", "SIGI",
                                                           "I(+)","SIGI(+)", "I(-)", "SIGI(-)"])
            self.hkldata.df[o_labs] /= self.scaling.k_overall**2
        if "FP" in self.hkldata.df:
            o_labs = self.hkldata.df.columns.intersection(["FP", "SIGFP",
                                                           "F(+)","SIGF(+)", "F(-)", "SIGF(-)"])
            self.hkldata.df[o_labs] /= self.scaling.k_overall
            if not self.is_int and "S0" in self.hkldata.binned_df["ml"]:
                self.hkldata.binned_df["ml"]["S0"] /= self.scaling.k_overall**2

        if clamped:
            extra_end = len(self.fc_labs)
            if self.twin_data:
                if self.twin_data.f_calc.shape[1] > 1:
                    k_iso_tw = self.twin_data.debye_waller_factors(b_iso=self.scaling.b_iso)[:, None]
                    self.twin_data.f_calc[:, 1:extra_end] *= k_iso_tw
            else:
                for lab in self.fc_labs[1:extra_end]:
                    self.hkldata.df[lab] *= k_iso
            self.update_fc()
        elif self.twin_data:
            self.twin_data.f_calc[:] *= self.twin_data.debye_waller_factors(b_iso=self.scaling.b_iso)[:,None]
        else:
            for lab in self.fc_labs: self.hkldata.df[lab] *= k_iso
            if "FC''" in self.hkldata.df:
                self.hkldata.df["FC''"] *= k_iso
            self.hkldata.df["FC"] = self.hkldata.df[self.fc_labs].sum(axis=1)

        if self.is_int:
            first_cycle = "S0" not in self.hkldata.binned_df["ml"]
            fw.determine_initial_Sigma(self.hkldata, self.b_aniso)
            fw.optimize_Sigma(self.hkldata, self.b_aniso)
            if first_cycle:
                # do not update F every cycle (for now), to avoid complication in R stats
                fw.french_wilson(self.hkldata, self.b_aniso, labout=["FP", "SIGFP"])
            
        # for next cycle
        if self.use_solvent:
            self.scaling.b_sol = float(numpy.clip(self.scaling.b_sol + self.scaling.b_iso, *self.scaling.B_sol_lim))
        self.scaling.k_overall = 1.
        self.scaling.b_iso = 0.
    # _overall_scale()
    
    def overall_scale(self, min_b=0.1):
        b_resid = sigmaa.subtract_common_aniso_from_model(self.st, min_b=min_b)
        if any(b_resid.elements_pdb()):
            if self.scaling.b_aniso is not None:
                self.scaling.b_aniso += gemmi.SMat33d(*b_resid.elements_pdb())
            if not self.twin_data and all(cra.atom.aniso.nonzero() for m in self.st for cra in m.all()):
                k_resid_inv = self.hkldata.debye_waller_factors(
                    b_cart=gemmi.SMat33d(*(-x for x in b_resid.elements_pdb()))
                )
                self.hkldata.df[self.fc_labs[0]] *= k_resid_inv
                if "FC''" in self.hkldata.df:
                    self.hkldata.df["FC''"] *= k_resid_inv
                self.hkldata.df["FC"] = self.hkldata.df[self.fc_labs].sum(axis=1)
            else:
                self.update_fc()
        self._overall_scale(min_b)
        #for i_bin, idxes in self.hkldata.binned("stat"):
        #    obs = self.hkldata.df["FP"].to_numpy()[idxes]
        #    calc = numpy.abs(self.hkldata.df["FC"].to_numpy()[idxes])
        #    k = numpy.nansum(obs * calc) / numpy.nansum(obs**2)
        #    #logger.writeln(f"debug: {k=}")
        #    #self.hkldata.df.loc[idxes, "FP"] *= k
        if self.twin_data:
            estimate_twin_fractions_from_model(self.twin_data, self.hkldata)
            self._overall_scale(min_b)
    # overall_scale()

    def calc_target(self): # -LL target for MLF or MLI
        ret = 0
        if self.twin_data:
            Io = self.hkldata.df.I.to_numpy() * self.k_ani2_inv_masked
            sigIo = self.hkldata.df.SIGI.to_numpy() * self.k_ani2_inv_masked
            self.twin_data.est_f_true(Io, sigIo)
            ret = self.twin_data.ll(Io, sigIo)
        else:
            k_aniso = self.hkldata.debye_waller_factors(b_cart=self.b_aniso)
            f = sigmaa.mli if self.is_int else sigmaa.mlf
            for i_bin, _ in self.hkldata.binned("ml"):
                if self.use_in_target == "all":
                    idxes = numpy.concatenate([sel[i] for sel in self.hkldata.centric_and_selections["ml"][i_bin] for i in (1,2)])
                else:
                    i = 1 if self.use_in_target == "work" else 2
                    idxes = numpy.concatenate([sel[i] for sel in self.hkldata.centric_and_selections["ml"][i_bin]])
                ret += f(self.hkldata.df,
                         self.fc_labs,
                         numpy.vstack([self.hkldata.df[lab].to_numpy()[idxes] for lab in self.D_labs]).T,
                         self.hkldata.df.S.to_numpy()[idxes],
                         k_aniso,
                         idxes)
        return ret * 2 # friedel mates
    # calc_target()

    def calc_stats(self, bin_stats=False):
        stats, overall = sigmaa.calc_r_and_cc(self.hkldata, self.twin_data)
        ret = {"summary": overall}
        ret["summary"]["FOM"] = numpy.nanmean(self.hkldata.df["FOM"])
        ret["summary"]["-LL"] = self.calc_target()
        if self.twin_data:
            ret["twin_alpha"] = {op.as_hkl().triplet(): a
                                 # ops does not include identity
                                 for op, a in zip([gemmi.Op()]+self.twin_data.ops, self.twin_data.alphas)}
        if bin_stats:
            ret["bin_stats"] = stats
            ret["ml"] = self.hkldata.binned_df["ml"].copy()
        for lab in "R", "CC":
            logger.writeln(" ".join("{} = {:.4f}".format(x, overall[x]) for x in overall if x.startswith(lab)))
        if any(l.startswith("R1") for l in stats):
            logger.writeln("R1 is calculated for reflections with I/sigma>2.")
        return ret

    def calc_grad(self, refine_params, specs=None, ns=None):
        blur = utils.model.determine_blur_for_dencalc(self.st, self.d_min_max[0] / 3) # TODO need more work
        logger.writeln("blur for deriv= {:.2f}".format(blur))
        if self.twin_data:
            Io = self.hkldata.df.I.to_numpy() * self.k_ani2_inv_masked
            sigIo = self.hkldata.df.SIGI.to_numpy() * self.k_ani2_inv_masked
            dll_dab, d2ll_dab2 = self.twin_data.ll_der_fc0(Io, sigIo)
            dll_dab *= self.twin_data.debye_waller_factors(b_iso=-blur)
        else:
            dll_dab = numpy.zeros(len(self.hkldata.df.FC), dtype=numpy.complex128)
            d2ll_dab2 = numpy.full(len(self.hkldata.df.index), numpy.nan)
            k_ani = self.hkldata.debye_waller_factors(b_cart=self.b_aniso)
            centric_and_selections = self.hkldata.centric_and_selections["ml"]
            if self.is_int:
                if self.use_in_target == "all":
                    target_indices = (1, 2)
                else:
                    target_indices = (1,) if self.use_in_target == "work" else (2,)
                    
                idxes = numpy.concatenate([sel[i]
                                           for i_bin, _ in self.hkldata.binned("ml") 
                                           for sel in centric_and_selections[i_bin] 
                                           for i in target_indices])
                Fcs = self.hkldata.df[self.fc_labs].to_numpy()[idxes]
                Ds = self.hkldata.df[self.D_labs].to_numpy()[idxes]
                S = self.hkldata.df["S"].to_numpy()[idxes]
                Fc = (Ds * Fcs).sum(axis=1)
                expip = numpy.exp(1j * numpy.angle(Fc))
                io_arr = self.hkldata.df.I.to_numpy()[idxes]
                sigio_arr = self.hkldata.df.SIGI.to_numpy()[idxes]
                kani_arr = numpy.asarray(k_ani)[idxes]
                fc_abs_arr = numpy.abs(Fc)
                c_arr = self.hkldata.df.centric.to_numpy()[idxes] + 1
                eps_arr = self.hkldata.df.epsilon.to_numpy()[idxes]
                g, d2 = integr.ll_int_der12_fc(io_arr, sigio_arr, kani_arr, S, fc_abs_arr,
                                               c_arr, eps_arr)
                sig_iso = sigio_arr / numpy.maximum(kani_arr**2, 1e-30)
                m_c2 = fc_abs_arr**2 / numpy.maximum(fc_abs_arr**2 + eps_arr * S + sig_iso, 1e-30)
                d2 = numpy.where(c_arr == 2, d2 * (1.0 + m_c2), d2)
                g *= Ds[:,0]
                dll_dab[idxes] = g * expip
                d2ll_dab2[idxes] = d2 * Ds[:,0]**2
            else:
                for i_bin, _ in self.hkldata.binned("ml"):
                    for c, work, test in centric_and_selections[i_bin]:
                        if self.use_in_target == "all":
                            cidxes = numpy.concatenate([work, test])
                        else:
                            cidxes = work if self.use_in_target == "work" else test
                        epsilon = self.hkldata.df.epsilon.to_numpy()[cidxes]
                        Fcs = self.hkldata.df[self.fc_labs].to_numpy()[cidxes]
                        Ds = self.hkldata.df[self.D_labs].to_numpy()[cidxes]
                        S = self.hkldata.df["S"].to_numpy()[cidxes]
                        Fc = (Ds * Fcs).sum(axis=1)
                        Fc_abs = numpy.abs(Fc)
                        expip = numpy.exp(1j * numpy.angle(Fc))
                        Fo = self.hkldata.df.FP.to_numpy()[cidxes] / k_ani[cidxes]
                        SigFo = self.hkldata.df.SIGFP.to_numpy()[cidxes] / k_ani[cidxes]
                        if c == 0: # acentric
                            Sigma = 2 * SigFo**2 + epsilon * S
                            X = 2 * Fo * Fc_abs / Sigma
                            m = gemmi.bessel_i1_over_i0(X)
                            g = 2 * (Fc_abs - m * Fo) / Sigma * Ds[:,0]  # XXX assuming 0 is atomic structure
                            dll_dab[cidxes] = g * expip
                            d2ll_dab2[cidxes] = (2 / Sigma - (1 - m / X - m**2) * (2 * Fo / Sigma)**2) * Ds[:,0]**2
                        else:
                            Sigma = SigFo**2 + epsilon * S
                            X = Fo * Fc_abs / Sigma
                            #X = X.astype(numpy.float64)
                            m = numpy.tanh(X)
                            g = (Fc_abs - m * Fo) / Sigma * Ds[:,0]
                            dll_dab[cidxes] = g * expip
                            d2ll_dab2[cidxes] = (1. / Sigma - (Fo / Sigma)**2 * (1. - m**2)) * (1. + m**2) * Ds[:,0]**2
            dll_dab *= self.hkldata.debye_waller_factors(b_iso=-blur)

        if self.mott_bethe:
            d2 = numpy.reciprocal(self.twin_data.s2_array) if self.twin_data else self.hkldata.d_spacings()**2
            dll_dab *= d2 * gemmi.mott_bethe_const()
            d2ll_dab2 *= gemmi.mott_bethe_const()**2

        ncen = len(self.hkldata.sg.operations().cen_ops)
        if self.twin_data:
            c_arr = numpy.asarray(self.twin_data.centric, dtype=numpy.int32) + 1
            eps_arr = numpy.asarray(self.twin_data.epsilon, dtype=numpy.float64)
            dll_dab *= ncen * c_arr * eps_arr
            d2ll_dab2 *= ncen * eps_arr
        else:
            w = (self.hkldata.df.llweight * self.hkldata.df.robustweight).to_numpy() * ncen
            c_arr = self.hkldata.df.centric.to_numpy() + 1
            eps_arr = self.hkldata.df.epsilon.to_numpy()
            dll_dab *= w * c_arr * eps_arr
            d2ll_dab2 *= w * eps_arr
            
        # we need V**2/n for gradient.
        if self.twin_data:
            dll_dab_den = utils.hkl.fft_map(self.hkldata.cell, self.hkldata.sg, self.twin_data.asu, data=dll_dab)
        else:
            dll_dab_den = self.hkldata.fft_map(data=dll_dab)
        dll_dab_den.array[:] *= self.hkldata.cell.volume**2 / dll_dab_den.point_count
        #asu = dll_dab_den.masked_asu()
        #dll_dab_den.array[:] *= 1 - asu.mask_array # 0 to use
        
        self.ll = ext.LL(self.st, refine_params, self.mott_bethe, self.addends)
        self.ll.set_ncs([x.tr for x in self.st.ncs if not x.given])
        if self.source == "custom":
            self.ll.calc_grad_custom(dll_dab_den, blur)
        elif self.source == "neutron":
            self.ll.calc_grad_n92(dll_dab_den, blur)
        else:
            self.ll.calc_grad_it92(dll_dab_den, blur)

        # second derivative
        s_array = numpy.sqrt(self.twin_data.s2_array) if self.twin_data else 1./self.hkldata.d_spacings().to_numpy()
        inc_xbq = (self.fisher == "nondiag_all")
        if self.source == "custom":
            self.ll.make_fisher_table_diag_direct_custom(s_array, d2ll_dab2)
            self.ll.fisher_diag_from_table_custom()
            if self.fisher != "diagonal":
                self.ll.make_fisher_table_nondiag_custom(s_array, d2ll_dab2, include_x_b_q=inc_xbq)
                self.ll.fisher_nondiag_from_table_custom(include_x_b_q=inc_xbq, ns=ns)
        elif self.source == "neutron":
            self.ll.make_fisher_table_diag_direct_n92(s_array, d2ll_dab2)
            self.ll.fisher_diag_from_table_n92()
            if self.fisher != "diagonal":
                self.ll.make_fisher_table_nondiag_n92(s_array, d2ll_dab2, include_x_b_q=inc_xbq)
                self.ll.fisher_nondiag_from_table_n92(include_x_b_q=inc_xbq, ns=ns)
        else:
            self.ll.make_fisher_table_diag_direct_it92(s_array, d2ll_dab2)
            self.ll.fisher_diag_from_table_it92()
            if self.fisher != "diagonal":
                self.ll.make_fisher_table_nondiag_it92(s_array, d2ll_dab2, include_x_b_q=inc_xbq)
                self.ll.fisher_nondiag_from_table_it92(include_x_b_q=inc_xbq, ns=ns)
        #json.dump(dict(b=self.ll.table_bs, pp1=self.ll.pp1, bb=self.ll.bb),
        #          open("ll_fisher.json", "w"), indent=True)
        #a, (b,c) = ll.fisher_for_coo()
        #json.dump(([float(x) for x in a], ([int(x) for x in b], [int(x) for x in c])), open("fisher.json", "w"))
        if specs is not None:
            self.ll.spec_correction(specs)
