"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology
    
This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import unittest
import numpy
import pandas
import json
import gemmi
import os
import shutil
import sys
import tempfile
import hashlib
from servalcat import utils
from servalcat.xtal import sigmaa
from servalcat.xtal import french_wilson
from servalcat.__main__ import main

root = os.path.abspath(os.path.dirname(__file__))

class XtalTests(unittest.TestCase):
    def setUp(self):
        self.wd = tempfile.mkdtemp(prefix="servaltest_")
        os.chdir(self.wd)
        print("In", self.wd)
    # setUp()
    
    def tearDown(self):
        os.chdir(root)
        shutil.rmtree(self.wd)
    # tearDown()

    def test_scale(self):
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        st = utils.fileio.read_structure(pdbin)
        mtz = gemmi.read_mtz_file(mtzin)
        hkldata = utils.hkl.hkldata_from_asu_data(mtz.get_float("I"), "I")

        hkldata.df["FC"] = utils.model.calc_fc_fft(st, mtz.resolution_high(), "xray", mott_bethe=False,
                                                   miller_array=hkldata.miller_array())
        hkldata.df["IC"] = numpy.abs(hkldata.df["FC"].to_numpy())**2
        k, b = hkldata.scale_k_and_b("I", "IC")
        self.assertAlmostEqual(k, 0.00665, places=5)
        self.assertAlmostEqual(b, -8.6132, places=3)
    # test_scale()

    def test_sigmaa(self):
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        args = sigmaa.parse_args(["--hklin", mtzin, "--model", pdbin, "--D_trans", "exp", "--S_trans", "exp",
                                  "--labin", "FP,SIGFP", "--nbins", "10", "--nbins_ml", "10", "--source", "xray"])
        hkldata = sigmaa.main(args)
        os.remove("sigmaa.mtz")

        numpy.testing.assert_allclose(hkldata.binned_df["ml"].d_min,
                                      [5.0834, 3.6631, 3.0103, 2.6155, 2.344 , 2.1426, 1.9855, 1.8586,
                                       1.7532, 1.664 ],
                                      rtol=1e-4)
        numpy.testing.assert_allclose(hkldata.binned_df["ml"].D0,
                                      [0.710597, 0.885667, 0.96053 , 0.949096, 1.007215, 1.071185,
                                       1.086722, 1.125288, 1.139612, 1.146343],
                                      rtol=1e-2)
        numpy.testing.assert_allclose(hkldata.binned_df["ml"].D1, 1.0, rtol=1e-5)
        numpy.testing.assert_allclose(hkldata.binned_df["ml"].S,
                                      [67.11466 , 64.840821, 51.944463, 49.493034, 50.935392,
                                       81.079998, 81.487711, 67.184723, 18.247524, 32.57622],
                                      rtol=1e-2)

    # test_sigmaa()
    
    def test_sigmaa_int(self):
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        args = sigmaa.parse_args(["--hklin", mtzin, "--model", pdbin, "--D_trans", "splus", "--S_trans", "splus",
                                  "--labin", "I,SIGI", "--nbins", "10", "--nbins_ml", "10", "--source", "xray"])
        hkldata = sigmaa.main(args)
        os.remove("sigmaa.mtz")
        numpy.testing.assert_allclose(hkldata.binned_df["ml"].D0,
                                      [0.71153 , 0.886189, 0.962223, 0.94675 , 1.009506,
                                       1.073513, 1.09429 , 1.129832, 1.124841, 1.136765],
                                      rtol=1e-2)
        numpy.testing.assert_allclose(hkldata.binned_df["ml"].D1, 1.0, rtol=1e-5)
        numpy.testing.assert_allclose(hkldata.binned_df["ml"].S,
                                      [62.142032, 65.630876, 56.240723, 63.219252, 51.310724,
                                       82.216481, 92.410988, 70.899169, 63.864277, 33.416158],
                                      rtol=1e-2)

    def test_sigmaa_int_solvent(self):
        hklin = os.path.join(root, "1l2h", "1l2h.mtz.gz")
        xyzin = os.path.join(root, "1l2h", "1l2h.cif.gz")
        args = sigmaa.parse_args(["--hklin", hklin, "--model", xyzin, "--prefer_intensity",
                                  "--nbins", "8", "--nbins_ml", "8", "--source", "xray"])
        hkldata = sigmaa.main(args)
        os.remove("sigmaa.mtz")
        d0 = hkldata.binned_df["ml"].D0.to_numpy()
        d1 = hkldata.binned_df["ml"].D1.to_numpy()
        s = hkldata.binned_df["ml"].S.to_numpy()
        self.assertGreater(hkldata.binned_df["ml"]["Mn(|D1*Fbulk|)"].iloc[0], 0.0)
        self.assertTrue(numpy.all(numpy.isfinite(d0)) and numpy.all((d0 > 0.1) & (d0 < 3.0)))
        self.assertTrue(numpy.all(numpy.isfinite(d1)) and numpy.all((d1 > 1e-4) & (d1 < 3.0)))
        self.assertTrue(numpy.all(numpy.isfinite(s)) and numpy.all(s > 0))
        self.assertLess(d1[-1], d0[-1])

    def test_lsqscale_int_grad_and_scale_equivariance(self):
        hklin = os.path.join(root, "1l2h", "1l2h.mtz.gz")
        xyzin = os.path.join(root, "1l2h", "1l2h.cif.gz")
        hkldata, st, fc_labs, _, _ = sigmaa.process_input(
            hklin=hklin, labin=["IMEAN", "SIGIMEAN", "FreeR_flag"],
            n_bins_ml=8, free=0, xyzin=xyzin)
        d_min = hkldata.d_min_max()[0]
        sigmaa.update_fc(st, fc_labs, d_min=d_min, monlib=None, source="xray", mott_bethe=False, hkldata=hkldata)
        fmask = sigmaa.calc_Fmask(st, d_min, hkldata.miller_array(), False)
        fc_list = [hkldata.df[fc_labs[0]].to_numpy(), fmask]

        for ft in ("log_cosh", "sq"):
            lsq = sigmaa.LsqScale(func_type=ft)
            lsq.set_data(hkldata, fc_list, use_int=True, sigma_cutoff=0)
            x0 = numpy.array([0.39, 1.5] + [0.5] * lsq.adpdirs.shape[0] + [0.42, 55.0], dtype=float)
            lsq._update_irls_scales(x0)
            ader = lsq.grad(x0)
            nder = numpy.zeros_like(x0)
            for i in range(len(x0)):
                ei = 1e-6 * max(1.0, abs(float(x0[i])))
                xp, xm = x0.copy(), x0.copy()
                xp[i] += ei
                xm[i] -= ei
                nder[i] = (lsq.target(xp) - lsq.target(xm)) / (2.0 * ei)
            numpy.testing.assert_allclose(ader, nder, rtol=1e-6)

        lsq_ref = sigmaa.LsqScale(func_type="log_cosh")
        lsq_ref.set_data(hkldata, fc_list, use_int=True, sigma_cutoff=0)
        lsq_ref.scale(b_min=-10.0)
        import copy
        for alpha in (1e-8, 1e8):
            hk_sc = copy.deepcopy(hkldata)
            hk_sc.df["I"] = hk_sc.df["I"].astype(float) * alpha
            hk_sc.df["SIGI"] = hk_sc.df["SIGI"].astype(float) * alpha
            lsq_sc = sigmaa.LsqScale(func_type="log_cosh")
            lsq_sc.set_data(hk_sc, fc_list, use_int=True, sigma_cutoff=0)
            lsq_sc.scale(b_min=-10.0)
            numpy.testing.assert_allclose(lsq_sc.k_overall / numpy.sqrt(alpha), lsq_ref.k_overall, rtol=1e-4)
            numpy.testing.assert_allclose(lsq_sc.b_iso, lsq_ref.b_iso, atol=1e-3)
            numpy.testing.assert_allclose(lsq_sc.k_sol, lsq_ref.k_sol, atol=1e-3)
            numpy.testing.assert_allclose(lsq_sc.b_sol, lsq_ref.b_sol, rtol=1e-3)
            numpy.testing.assert_allclose(lsq_sc.b_aniso.elements_pdb(), lsq_ref.b_aniso.elements_pdb(), atol=1e-3)

    def test_int_expected_der2_pade(self):
        from servalcat import ext
        integr = ext.IntensityIntegrator()
        pts_h, wts_h = numpy.polynomial.hermite.hermgauss(20)
        zn = numpy.sqrt(2.0) * pts_h
        wn = wts_h / numpy.sqrt(numpy.pi)

        for c in (1, 2):
            for x in (0.0, 0.02, 0.5, 5.0):
                for tau in (0.1, 1.5, 10.0):
                    fc = numpy.sqrt(x)
                    g0, d2_pade = integr.ll_int_der12_fc(
                        numpy.array([1.0, -1.0]), numpy.array([tau, tau]),
                        numpy.array([1.0, 1.0]), numpy.array([1.0, 1.0]),
                        numpy.array([fc, fc]), numpy.array([c, c], dtype=numpy.int32),
                        numpy.array([1, 1], dtype=numpy.int32))
                    self.assertTrue(numpy.all(d2_pade >= 0.0))
                    self.assertAlmostEqual(d2_pade[0], d2_pade[1], places=12)
                    if x == 0.0:
                        self.assertEqual(d2_pade[0], 0.0)
                        continue
                    if c == 1:
                        U1, U2, ZN = numpy.meshgrid(zn, zn, zn, indexing="ij")
                        W = (wn[:, None, None] * wn[None, :, None] * wn[None, None, :]).ravel()
                        F2 = (fc + U1.ravel() * numpy.sqrt(0.5))**2 + (U2.ravel() * numpy.sqrt(0.5))**2
                        Io = F2 + tau * ZN.ravel()
                    else:
                        U1, ZN = numpy.meshgrid(zn, zn, indexing="ij")
                        W = (wn[:, None] * wn[None, :]).ravel()
                        F2 = (fc + U1.ravel())**2
                        Io = F2 + tau * ZN.ravel()
                    n = len(Io)
                    g, _ = integr.ll_int_der12_fc(
                        Io, numpy.full(n, tau), numpy.ones(n), numpy.ones(n),
                        numpy.full(n, fc), numpy.full(n, c, dtype=numpy.int32),
                        numpy.ones(n, dtype=numpy.int32))
                    eg2 = float(numpy.sum(W * (g**2)))
                    self.assertAlmostEqual(d2_pade[0], eg2, delta=0.045 * eg2)

    def test_fw(self):
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        args = french_wilson.parse_args(["--hklin", mtzin, "--labin", "I,SIGI"])
        B_aniso, hkldata = french_wilson.main(args)
        os.remove("5e5z_fw.mtz")
        numpy.testing.assert_allclose(B_aniso.elements_pdb(),
                                      [2.623703, 1.711022, -4.334725, 0., -1.084285, 0.],
                                      rtol=1e-3)
        s0_ref = hkldata.binned_df["ml"].S0.to_numpy()
        f_ref = hkldata.df.F.to_numpy()
        sigf_ref = hkldata.df.SIGF.to_numpy()

        # Verify scale equivariance across extreme non-absolute intensity scales (1e-8 and 1e+8)
        for scale in (1e-8, 1e8):
            mtz_sc = gemmi.read_mtz_file(mtzin)
            for col_name in ("I", "SIGI"):
                col = mtz_sc.column_with_label(col_name)
                col.array[:] *= scale
            mtz_sc.write_to_file("scaled_in.mtz")
            B_sc, hkl_sc = french_wilson.main(
                french_wilson.parse_args(["--hklin", "scaled_in.mtz", "--labin", "I,SIGI", "-o", "scaled_fw"])
            )
            os.remove("scaled_in.mtz")
            os.remove("scaled_fw.mtz")
            numpy.testing.assert_allclose(B_sc.elements_pdb(), B_aniso.elements_pdb(), rtol=2e-3, atol=2e-3)
            numpy.testing.assert_allclose(hkl_sc.binned_df["ml"].S0.to_numpy(), s0_ref * scale, rtol=2e-3)
            valid = numpy.isfinite(f_ref)
            numpy.testing.assert_allclose(hkl_sc.df.F.to_numpy()[valid], f_ref[valid] * numpy.sqrt(scale), rtol=2e-3)
            numpy.testing.assert_allclose(hkl_sc.df.SIGF.to_numpy()[valid], sigf_ref[valid] * numpy.sqrt(scale), rtol=2e-3)

    @unittest.skipUnless(utils.refmac.check_version(), "refmac unavailable")
    def test_refine_cx(self):
        mtzin = os.path.join(root, "biotin", "biotin_talos.mtz")
        pdbin = os.path.join(root, "biotin", "biotin_talos.pdb")
        sys.argv = ["", "refine_cx", "--model", pdbin,
                    "--hklin", mtzin, "--bref", "iso_then_aniso"]
        main()
        self.assertTrue(os.path.isfile("refined_2_aniso.mtz"))
        r_factor = None
        with open("refined_2_aniso.log") as ifs:
            for l in ifs:
                if l.startswith("           R factor"):
                    r_factor = float(l.split()[-1])
        self.assertLess(r_factor, 0.185)
    # test_refine_cx()
    
# class XtalTests

if __name__ == '__main__':
    unittest.main()

