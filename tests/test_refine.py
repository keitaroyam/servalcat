"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology

This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import unittest
import json
import os
import shutil
import tempfile
import sys
import numpy
import pandas
import gemmi
import test_spa
from pandas.testing import assert_frame_equal
from servalcat import utils
from servalcat.refine.refine import Geom, RefineParams, load_config
from servalcat.refmac import refmac_keywords
from servalcat.__main__ import main

root = os.path.abspath(os.path.dirname(__file__))

class TestRefine(unittest.TestCase):
    def setUp(self):
        self.wd = tempfile.mkdtemp(prefix="servaltest_")
        os.chdir(self.wd)
        print("In", self.wd)
    # setUp()

    def tearDown(self):
        os.chdir(root)
        shutil.rmtree(self.wd)
    # tearDown()

    def _load_report_data(self, html_path):
        self.assertTrue(os.path.isfile(html_path))
        with open(html_path, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn("<script src=", text)
        self.assertLess(text.index('id="chains-links-top"'), text.index('id="plots-grid"'))
        prefix = "const REPORT_DATA = "
        i0 = text.index(prefix) + len(prefix)
        i1 = text.index(";\n", i0)
        rep = json.loads(text[i0:i1].replace("<\\/", "</"))
        self.assertNotIn("__main__.py", rep["meta"]["command"])
        self.assertNotIn("LL", rep["verdict"]["headline"])
        for b in rep["verdict"]["bullets"]:
            self.assertNotIn("LL", b["text"])
            self.assertNotIn("; overall median B", b["text"])
        if rep["adpChains"]:
            self.assertTrue(any(b["text"].startswith("Overall B-values:") for b in rep["verdict"]["bullets"]))
        for k in rep["kpis"]:
            self.assertNotIn("LL", k["label"])
            self.assertNotIn("Δxyz", k["label"])
            self.assertNotIn("Target band", k["sub"])
        return rep

    def test_refine_geom(self):
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        sys.argv = ["", "refine_geom", "--model", pdbin, "--rand", "0.5"]
        main()
        with open("5e5z_refined_stats.json") as f:
            stats = json.load(f)
        self.assertLess(stats[-1]["geom"]["summary"]["r.m.s.d."]["Bond distances, non H"], 0.01)
        rep = self._load_report_data("5e5z_refined_report.html")
        self.assertTrue(rep["isGeomOnly"])
        self.assertEqual(rep["adpChains"], [])
        self.assertFalse(any("B-value" in b["text"] for b in rep["verdict"]["bullets"]))
        self.assertFalse(any("Final weight" in k["sub"] for k in rep["kpis"]))
        self.assertEqual(rep["meta"]["cycles"], stats[-1]["Ncyc"])
        self.assertGreater(len(rep["chainInfo"]), 0)
        self.assertIn("defined", rep["linkInfo"])
        self.assertIn("found", rep["linkInfo"])
        self.assertGreater(len(rep["outliers0"]), len(rep["outliers"]))
        
    def test_refine_xtal_int(self):
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin, "--rand", "0.5",
                    "--hklin", mtzin, "-s", "xray", "--labin", "I,SIGI,FREE", "--nbins", "5"]
        main()
        with open("5e5z_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIfreeavg"], 0.70)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIworkavg"], 0.91)
        rep = self._load_report_data("5e5z_refined_report.html")
        self.assertEqual(rep["obsLabels"], ["Mn(Io)", "Mn(Ic)", "Mn(|∑DFc|²)", "Σ"])
        self.assertEqual(len(rep["shells"]), len(stats[-1]["data"]["binned"]))
        self.assertIsNotNone(rep["shells"][0]["dfc"])
        self.assertIsNotNone(rep["shells"][0]["sigma"])
        self.assertTrue(any(v > 0 for v in rep["cycles"]["rms_dB"]))
        self.assertGreater(len(rep["chainInfo"]), 0)
        self.assertIsNotNone(rep["linkInfo"])
        geom_kpis = [k for k in rep["kpis"] if k["label"] == "Bond & Angle RMSD (rmsZ)"]
        self.assertEqual(len(geom_kpis), 1)
        self.assertEqual([r["name"] for r in geom_kpis[0]["rows"]], ["Bond", "Angle"])
        self.assertIn("Å (", geom_kpis[0]["rows"][0]["val"])
        self.assertIn("° (", geom_kpis[0]["rows"][1]["val"])
        self.assertIn("Final weight =", geom_kpis[0]["sub"])

    def test_refine_xtal_weight_and_adjust(self):
        from servalcat.refine.refine_xtal import calc_opa_weight, default_target_bond_rmsz_range
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        mtz = gemmi.read_mtz_file(mtzin)
        i_arr = mtz.column_with_label("I").array
        n_obs = int(numpy.sum(numpy.isfinite(i_arr)))
        d_min = float(mtz.resolution_high())
        st = gemmi.read_structure(pdbin)
        n_atoms = sum(1 for cra in st[0].all() if not cra.atom.is_hydrogen())

        # 1) Default C2_opa initial weight
        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin,
                    "--hklin", mtzin, "-s", "xray", "--labin", "I,SIGI,FREE",
                    "--nbins", "5", "--ncycle", "2", "--no_weight_adjust", "-o", "opa_run"]
        main()
        with open("opa_run_stats.json") as f:
            st_opa = json.load(f)
        self.assertAlmostEqual(
            st_opa[1]["weight"],
            calc_opa_weight(n_obs, n_atoms),
            places=5,
        )

        # 2) Resolution-aware weight_adjust brings inflated and tiny weights into target rmsZ band
        exp_band = default_target_bond_rmsz_range(d_min)
        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin,
                    "--hklin", mtzin, "-s", "xray", "--labin", "I,SIGI,FREE",
                    "--nbins", "5", "--ncycle", "8", "--weight", "25.0",
                    "-o", "highw_improved"]
        main()
        with open("highw_improved_stats.json") as f:
            st_imp = json.load(f)
        self.assertLess(st_imp[-1]["weight"], 10.0)
        self.assertLessEqual(st_imp[-1]["geom"]["summary"]["r.m.s.Z"]["Bond distances, non H"], exp_band[1] + 0.05)

        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin,
                    "--hklin", mtzin, "-s", "xray", "--labin", "I,SIGI,FREE",
                    "--nbins", "5", "--ncycle", "8", "--weight", "0.25",
                    "-o", "loww_improved"]
        main()
        with open("loww_improved_stats.json") as f:
            st_low = json.load(f)
        self.assertGreater(st_low[-1]["weight"], 1.0)
        self.assertGreaterEqual(st_low[-1]["geom"]["summary"]["r.m.s.Z"]["Bond distances, non H"], exp_band[0] - 0.05)

    def test_refine_xtal(self):
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin, "--rand", "0.5",
                    "--hklin", mtzin, "-s", "xray", "--labin", "FP,SIGFP,FREE"]
        main()
        with open("5e5z_refined_stats.json") as f:
            stats = json.load(f)
        self.assertLess(stats[-1]["data"]["summary"]["Rfree"], 0.225)
        self.assertLess(stats[-1]["data"]["summary"]["Rwork"], 0.20)
        rep = self._load_report_data("5e5z_refined_report.html")
        self.assertEqual(rep["obsLabels"], ["Mn(|Fo|²)", "Mn(|Fc|²)", "Mn(|∑DFc|²)", "Σ"])

    def test_refine_small_hkl(self):
        hklin = os.path.join(root, "biotin", "biotin_talos.hkl")
        xyzin = os.path.join(root, "biotin", "biotin_talos.ins")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", hklin, "-s", "electron", "--unrestrained"]
        main()
        with open("biotin_talos_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIavg"], 0.64)
        rep = self._load_report_data("biotin_talos_refined_report.html")
        self.assertIsNone(rep["cycles"]["rLabel"][1])

    def test_refine_small_cif(self):
        cifin = os.path.join(root, "biotin", "biotin_talos.cif")
        sys.argv = ["", "refine_xtal_norefmac", "--model", cifin,
                    "--hklin", cifin, "-s", "electron", "--unrestrained"]
        main()
        with open("biotin_talos_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIavg"], 0.64)
    
    def test_refine_aniso(self):
        hklin = os.path.join(root, "biotin", "biotin_talos.hkl")
        xyzin = os.path.join(root, "biotin", "biotin_talos.ins")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", hklin, "-s", "electron", "--unrestrained",
                    "--adp", "aniso"]
        main()
        with open("biotin_talos_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIavg"], 0.64)
        st = utils.fileio.read_structure("biotin_talos_refined.mmcif")
        self.assertTrue(all(x.atom.aniso.nonzero() for x in st[0].all()))

    def test_refine_aniso_occ(self):
        hklin = os.path.join(root, "biotin", "biotin_talos.hkl")
        xyzin = os.path.join(root, "biotin", "biotin_talos.ins")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", hklin, "-s", "electron", "--unrestrained",
                    "--adp", "aniso", "--refine_all_occ"]
        main()
        with open("biotin_talos_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIavg"], 0.64)
        st = utils.fileio.read_structure("biotin_talos_refined.mmcif")
        self.assertTrue(all(x.atom.aniso.nonzero() for x in st[0].all()))
        self.assertTrue(sum(x.atom.occ < 1 for x in st[0].all()) > 0.5 * st[0].count_atom_sites())
        
    def test_refine_spa(self):
        data = test_spa.data
        sys.argv = ["", "refine_spa_norefmac", "--halfmaps", data["half1"], data["half2"],
                    "--model", data["pdb"],
                    "--resolution", "1.9", "--ncycle", "2", "--write_trajectory"]
        main()
        self.assertTrue(os.path.isfile("refined_fsc.json"))
        self.assertTrue(os.path.isfile("refined.mmcif"))
        self.assertTrue(os.path.isfile("refined_maps.mtz"))
        self.assertTrue(os.path.isfile("refined_expanded.pdb"))
        with open("refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["FSCaverage"], 0.66)
        rep = self._load_report_data("refined_report.html")
        self.assertTrue(rep["isSpa"])
        self.assertTrue(rep["hasPostFsc"])
        self.assertIn("Nyquist", rep["meta"]["resolution"])
        self.assertNotIn("FSC to", rep["meta"]["resolution"])
        self.assertEqual(rep["meta"]["spacegroup"], "C1")
        self.assertEqual(rep["obsLabels"], ["Mn(|Fo|²)", "Mn(|Fc|²)", "Mn(|DFc|²)", "Σ"])
        self.assertGreater(len(rep["chainInfo"]), 0)
        self.assertIn("defined", rep["linkInfo"])
        self.assertIn("found", rep["linkInfo"])
        self.assertIsInstance(rep["outliers0"], list)
        self.assertEqual(len(rep["spaRefineShells"]), len(stats[-1]["data"]["binned"]))
        self.assertAlmostEqual(rep["spaRefineShells"][0]["fsc0"], stats[0]["data"]["binned"][0]["fsc_FC_full"], places=5)
        self.assertAlmostEqual(rep["spaRefineShells"][-1]["fsc1"], stats[-1]["data"]["binned"][-1]["fsc_FC_full"], places=5)
        self.assertGreaterEqual(rep["spaRefineShells"][-1]["d_min"], 1.89)
        self.assertLess(rep["shells"][-1]["d_min"], 1.85)
        self.assertTrue(all(v is not None for v in rep["cycles"]["rmsBOND"]))
        self.assertTrue(all(v is not None for v in rep["cycles"]["rmsANGL"]))

    def test_refine_group_occ(self):
        mtzin = os.path.join(root, "6mw0", "6mw0-sf.cif.gz")
        xyzin = os.path.join(root, "6mw0", "6mw0.cif")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", mtzin, "-s", "xray", "--labin", "IMEAN,SIGIMEAN",
                    "--bfactor", "5", "--keywords",
                    "occupancy group id 1 chain A alt A",
                    "occupancy group id 2 chain A alt B",
                    "occupancy group alts complete 1 2",
                    "occupancy refine ncycle 5"]
        main()
        with open("6mw0_refined_stats.json") as f:
            stats = json.load(f)
        self.assertLess(stats[-1]["data"]["summary"]["R"], 0.26)
        st = utils.fileio.read_structure("6mw0_refined.pdb")
        occ_a = tuple({round(a.occ, 6) for r in st[0]["A"] for a in r if a.altloc == "A"})
        occ_b = tuple({round(a.occ, 6) for r in st[0]["A"] for a in r if a.altloc == "B"})
        self.assertEqual(len(occ_a), 1)
        self.assertEqual(len(occ_b), 1)
        self.assertGreaterEqual(min(occ_a[0], occ_b[0]), 0.)
        self.assertLessEqual(max(occ_a[0], occ_b[0]), 1.)
        self.assertAlmostEqual(occ_a[0] + occ_b[0], 1.)

    def test_refine_dfrac(self):
        hklin = os.path.join(root, "1v9g", "1v9g-sf.cif.gz")
        xyzin = os.path.join(root, "1v9g", "1v9g-spk.cif.gz")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", hklin, "-s", "neutron",
                    "--hydr", "yes", "--hout", "--refine_dfrac"]
        main()
        with open("1v9g-spk_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCFfreeavg"], 0.52)
        st = utils.fileio.read_structure("1v9g-spk_refined.mmcif")
        self.assertGreater(numpy.std([x.atom.fraction for x in st[0].all() if x.atom.is_hydrogen()]), 0.3)

    def test_refine_twin(self):
        hklin = os.path.join(root, "1l2h", "1l2h.mtz.gz")
        xyzin = os.path.join(root, "1l2h", "1l2h.cif.gz")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", hklin, "-s", "xray", "--twin",
                    "--ncycle", "5"]
        main()
        with open("1l2h_refined_stats.json") as f:
            stats = json.load(f)
        self.assertEqual(list(stats[-1]["twin_alpha"]), ['h,k,l', '-h,k,-l'])
        self.assertAlmostEqual(stats[-1]["twin_alpha"]["h,k,l"], 0.66, delta=0.02)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIfreeavg"], 0.81)

    def test_180deg(self):
        xyzin = "mg.pdb"
        exte = "exte.txt"
        with open(xyzin, "w") as ofs:
            ofs.write("""\
HETATM    1  MG  MG  A   1       0.000   0.000   0.000  1.00 10.00          MG
HETATM    2   O  HOH A   2       2.080   0.000   0.000  1.00 10.00           O
HETATM    3   O  HOH A   3      -2.080   0.000   0.000  1.00 10.00           O
HETATM    4   O  HOH A   4       0.000   2.080   0.000  1.00 10.00           O
HETATM    5   O  HOH A   5       0.000  -2.080   0.000  1.00 10.00           O
HETATM    6   O  HOH A   6       0.000   0.000   2.080  1.00 10.00           O
HETATM    7   O  HOH A   7       0.000   0.000  -2.080  1.00 10.00           O
""")
        with open(exte, "w") as ofs:
            ofs.write("""\
exte dist firs chai A resi 1 atom MG seco chai A resi 2 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 3 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 4 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 5 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 6 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 7 atom O valu 2.07 sigm 0.04 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 3 atom O valu 180 sigm 6.67 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 4 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 5 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 7 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 3 atom O next chai A resi 1 atom MG next chai A resi 4 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 3 atom O next chai A resi 1 atom MG next chai A resi 5 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 3 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 3 atom O next chai A resi 1 atom MG next chai A resi 7 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 4 atom O next chai A resi 1 atom MG next chai A resi 5 atom O valu 180 sigm 6.67 type 0
exte angl firs chai A resi 4 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 4 atom O next chai A resi 1 atom MG next chai A resi 7 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 5 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 5 atom O next chai A resi 1 atom MG next chai A resi 7 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 6 atom O next chai A resi 1 atom MG next chai A resi 7 atom O valu 180 sigm 6.67 type 0
""")
            
        sys.argv = ["", "refine_geom", "--model", xyzin,
                    "--rand", "0.1", "--keyword_file", exte]
        main()
        with open("mg_refined_stats.json") as f:
            stats = json.load(f)
        self.assertLess(stats[-1]["geom"]["summary"]["r.m.s.d."]["Bond angles, non H"], 1e-4)

    def test_180deg_symm(self):
        xyzin = "mg.pdb"
        exte = "exte.txt"
        with open(xyzin, "w") as ofs:
            ofs.write("""\
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1 2 1                  
HETATM    1  MG  MG  A   1       0.000   0.000   0.000  1.00 10.00          MG
HETATM    2   O  HOH A   2       2.080   0.000   0.000  1.00 10.00           O
HETATM    4   O  HOH A   4       0.000   2.080   0.000  1.00 10.00           O
HETATM    5   O  HOH A   5       0.000  -2.080   0.000  1.00 10.00           O
HETATM    6   O  HOH A   6       0.000   0.000   2.080  1.00 10.00           O
""")
        with open(exte, "w") as ofs:
            ofs.write("""\
exte dist firs chai A resi 1 atom MG seco chai A resi 2 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 4 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 5 atom O valu 2.07 sigm 0.04 type 0
exte dist firs chai A resi 1 atom MG seco chai A resi 6 atom O valu 2.07 sigm 0.04 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 2 atom O symm y valu 180 sigm 6.67 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 4 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 2 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 4 atom O next chai A resi 1 atom MG next chai A resi 5 atom O valu 180 sigm 6.67 type 0
exte angl firs chai A resi 4 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 5 atom O next chai A resi 1 atom MG next chai A resi 6 atom O valu 90 sigm 4.18 type 0
exte angl firs chai A resi 6 atom O next chai A resi 1 atom MG next chai A resi 6 atom O symm y valu 180 sigm 6.67 type 0
""")
            
        sys.argv = ["", "refine_geom", "--model", xyzin,
                    "--rand", "0.1", "--keyword_file", exte]
        main()
        with open("mg_refined_stats.json") as f:
            stats = json.load(f)
            
        # doesn't work??
        #self.assertLess(stats[-1]["geom"]["summary"]["r.m.s.d."]["Bond angles, non H"], 1e-4)
        
    def test_exte(self):
        xyzin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        st = utils.fileio.read_structure(xyzin)
        utils.model.setup_entities(st, clear=True, force_subchain_names=True, overwrite_entity_type=True)
        
        def get_geom(keywords):
            refmackwds = refmac_keywords.RefmacKeywords(keywords, None)
            refine_cfg = load_config(None, None, refmackwds)
            monlib = utils.restraints.load_monomer_library(st, stop_for_unknowns=True, refmackwds=refmackwds)
            utils.restraints.find_and_fix_links(st, monlib, find_metal_links=False, add_found=True)
            topo, _ = utils.restraints.prepare_topology(st, monlib, h_change=gemmi.HydrogenChange.NoChange,
                                                        refmackwds=refmackwds)
            refine_params = RefineParams(st, refine_xyz=True)
            geom = Geom(st, topo, monlib, refine_params, refine_cfg, refmackwds=refmackwds)
            geom.setup_nonbonded()
            return geom.show_model_stats()

        # test dist
        geo = get_geom([["exte dist firs chai A resi 2 ins . atom O seco chai A resi 3 ins . atom N value 2.9 sigma 0.1 alph 2"]])
        expected_df = pandas.DataFrame({"atom1": ["A/VAL 2/O"], "atom2": ["A/HIS 3/N"],
                                        "value": [2.247], "ideal": [2.900], "sigma": [0.100],
                                        "z": [-6.525], "type": [2], "alpha": [2.000]})
        assert_frame_equal(geo["outliers"]["bond"], expected_df, atol=0.001)

        # test dist symm
        geo = get_geom([["exte symall y exclude self",
                         "exte dist firs chai A resi 2 ins . atom O seco chai A resi 3 ins . atom N value 2.9 sigma 0.001 alph 2"]])
        expected_df = pandas.DataFrame({"atom1": ["A/VAL 2/O"], "atom2": ["A/HIS 3/N (2;1,0,0)"],
                                        "value": [2.941], "ideal": [2.900], "sigma": [0.001],
                                        "z": [40.642489], "type": [2], "alpha": [2.000]})
        assert_frame_equal(geo["outliers"]["bond"], expected_df, atol=0.001)

        # test override dist
        geo = get_geom([["exte dist firs chai A resi 2 ins . atom O seco chai A resi 2 ins . atom C value 1.2 sigma 0.001 type 0",
                         "exte dist firs chai A resi 2 ins . atom O seco chai A resi 2 ins . atom C value 1.9 sigma 0.001 type 1"]])
        expected_df = pandas.DataFrame({"atom1": ["A/VAL 2/C"], "atom2": ["A/VAL 2/O"],
                                        "value": [1.231], "ideal": [1.2], "sigma": [0.001],
                                        "z": [30.561], "type": [0], "alpha": [1.0]})
        assert_frame_equal(geo["outliers"]["bond"], expected_df, atol=0.001)

        # test tors
        geo = get_geom([["exte tors firs chai A resi 2 atom N seco chai A resi 2 atom CA thir chai A resi 2 atom C four chai A resi 2 atom O valu 90 sigma 10"]])
        expected_df = pandas.DataFrame({"label": "", "atom1": ["A/VAL 2/N"], "atom2": ["A/VAL 2/CA"], "atom3": ["A/VAL 2/C"], "atom4": ["A/VAL 2/O"], 
                                        "value": [-45.12], "ideal": [90.], "sigma": [10.], "per": [1],
                                        "z": [-13.512]})
        assert_frame_equal(geo["outliers"]["torsion"], expected_df, atol=0.001)

        # test inte
        geo = get_geom([["exte inte firs chai A resi 2 ins . atom O seco chai A resi 4 ins . atom N dmax 2.9 smax 0.001 dmin 2 smin 0.001",
                         "exte inte firs chai A resi 2 ins . atom O seco chai A resi 4 ins . atom N dmax 3.9 smax 0.001 dmin 3 smin 0.001"]])
        expected_df = pandas.DataFrame({"atom1": ["A/VAL 2/O"]*2, "atom2": ["A/SER 4/N"]*2,
                                        "value": [4.621]*2, "ideal": [2.9, 3.9], "sigma": [0.001]*2,
                                        "z": [1720.616, 720.617],})
        assert_frame_equal(geo["outliers"]["interval"], expected_df, atol=0.001)

    def test_centroid(self):
        xyzin = os.path.join(root, "1e8a", "1e8a.cif.gz")
        with open("exte.json", "w") as ofs:
            data = [{"rest_type": "cdist", "restr": {"specs": [[{"chain": "A", "resi": 1090, "names": ["CA"]}],
                                                               [{"chain": "A", "resi": 65, "names": ["OD1","OD2"]}]],
                                                     "value": 2.15, "sigma": 0.08}},
                    {"rest_type": "cdist", "restr": {"specs": [[{"chain": "A", "resi": 1090, "names": ["CA"]}],
                                                               [{"chain": "A", "resi": 72, "names": ["OE1","OE2"]}]],
                                                     "value": 2.13, "sigma": 0.08}},
                    {"rest_type": "cangl", "restr": {"specs": [[{"chain": "A", "resi": 2084, "names": ["O"]}],
                                                               [{"chain": "A", "resi": 1090, "names": ["CA"]}],
                                                               [{"chain": "A", "resi": 65, "names": ["OD1","OD2"]}]],
                                                     "value": 90.0, "sigma": 1.0}},
                    {"rest_type": "cangl", "restr": {"specs": [[{"chain": "A", "resi": 65, "names": ["OD1","OD2"]}],
                                                               [{"chain": "A", "resi": 1090, "names": ["CA"]}],
                                                               [{"chain": "A", "resi": 72, "names": ["OE1","OE2"]}]],
                                                     "value": 180.0, "sigma": 1.0}}
                    ]
            json.dump(data, ofs)
        
        with open("config.yaml", "w") as ofs:
            ofs.write("""\
refine:
  exte_files:
  - "exte.json"
""")
            
        sys.argv = ["", "refine_geom", "--model", xyzin,
                    "--config", "config.yaml"]
        main()
        with open("1e8a_refined_stats.json") as f:
            stats = json.load(f)
        
        self.assertLess(stats[-1]["geom"]["summary"]["r.m.s.d."]["Centroid distances"], 0.3)
        self.assertLess(stats[-1]["geom"]["summary"]["r.m.s.d."]["Centroid angles"], 0.5)

    def test_xtal_grad_and_fisher_multiplicity(self):
        from servalcat.refine import xtal as refine_xtal_mod
        from servalcat.xtal import sigmaa

        def make_st(sg_name, cell_pars, pos_frac=(0.17, 0.29, 0.41), b_iso=45.0, occ=0.85):
            st = gemmi.Structure()
            st.spacegroup_hm = sg_name
            st.cell = gemmi.UnitCell(*cell_pars)
            model = gemmi.Model(1)
            chain = gemmi.Chain("A")
            res = gemmi.Residue()
            res.name = "HOH"
            res.seqid = gemmi.SeqId(1, " ")
            atom = gemmi.Atom()
            atom.name = "O"
            atom.element = gemmi.Element("O")
            atom.pos = st.cell.orthogonalize(gemmi.Fractional(*pos_frac))
            atom.b_iso = b_iso
            atom.occ = occ
            res.add_atom(atom)
            chain.add_residue(res)
            model.add_chain(chain)
            st.add_model(model)
            st.assign_serial_numbers()
            st.setup_entities()
            return st

        def make_hkldata(st, d_min, seed=42):
            rng = numpy.random.default_rng(seed)
            sg = st.find_spacegroup()
            hkls = gemmi.make_miller_array(st.cell, sg, d_min)
            df = pandas.DataFrame(hkls, columns=["H", "K", "L"])
            hkldata = utils.hkl.HklData(st.cell, sg, df)
            hkldata.calc_centric()
            hkldata.calc_epsilon()
            n = len(hkldata.df)
            hkldata.df["FP"] = rng.uniform(5.0, 40.0, size=n)
            hkldata.df["SIGFP"] = rng.uniform(0.5, 2.0, size=n)
            hkldata.df["I"] = rng.uniform(-5.0, 800.0, size=n)
            hkldata.df["SIGI"] = rng.uniform(5.0, 30.0, size=n)
            hkldata.df["FREE"] = 0
            hkldata.df["llweight"] = rng.uniform(0.5, 1.5, size=n)
            hkldata.df["robustweight"] = rng.uniform(0.3, 1.0, size=n)
            hkldata.df["FC0"] = numpy.zeros(n, dtype=numpy.complex128)
            hkldata.df["FC"] = numpy.zeros(n, dtype=numpy.complex128)
            hkldata.df["D0"] = 0.9
            hkldata.df["S"] = 50.0
            hkldata.setup_binning(min(2, max(1, n // 4)), "ml")
            hkldata.setup_centric_and_selections("ml", "FP", 0)
            hkldata.binned_df["ml"]["D0"] = 0.9
            hkldata.binned_df["ml"]["S"] = 50.0
            return hkldata

        # 1) Check mlf/mli and D/S derivatives respect llweight * robustweight
        st_ds = make_st("P 1 21 1", (16.0, 18.0, 17.0, 90.0, 102.0, 90.0))
        hkld_ds = make_hkldata(st_ds, d_min=3.0, seed=7)
        ll_ds = refine_xtal_mod.LL_Xtal(hkld_ds, 0, st_ds, gemmi.MonLib(), source="xray",
                                        use_solvent=0, use_in_target="all", is_int=False)
        ll_ds.update_fc()
        idxes = numpy.arange(len(hkld_ds.df))
        k_ani = numpy.ones(len(hkld_ds.df))
        for f_val, f_der in ((sigmaa.mlf, sigmaa.deriv_mlf_wrt_D_S),
                             (sigmaa.mli, sigmaa.deriv_mli_wrt_D_S)):
            g_ana = f_der(hkld_ds.df, ["FC0"], numpy.array([0.9]), 50.0, k_ani, idxes)
            eps_d = 1e-6
            fd_D = (f_val(hkld_ds.df, ["FC0"], numpy.array([0.9 + eps_d]), 50.0, k_ani, idxes) -
                    f_val(hkld_ds.df, ["FC0"], numpy.array([0.9 - eps_d]), 50.0, k_ani, idxes)) / (2 * eps_d)
            fd_S = (f_val(hkld_ds.df, ["FC0"], numpy.array([0.9]), 50.0 + eps_d, k_ani, idxes) -
                    f_val(hkld_ds.df, ["FC0"], numpy.array([0.9]), 50.0 - eps_d, k_ani, idxes)) / (2 * eps_d)
            self.assertAlmostEqual(g_ana[0], fd_D, delta=max(abs(fd_D) * 1e-5, 1e-7))
            self.assertAlmostEqual(g_ana[1], fd_S, delta=max(abs(fd_S) * 1e-5, 1e-7))

        # 2) Check atomic gradient vn vs FD of calc_target across space groups & reflection classes
        sg_cases = [
            ("P 1", (20.0, 21.0, 22.0, 85.0, 95.0, 105.0)),
            ("P -1", (20.0, 21.0, 22.0, 85.0, 95.0, 105.0)),
            ("P 1 21 1", (20.0, 22.0, 21.0, 90.0, 102.0, 90.0)),
            ("P 4", (20.0, 20.0, 22.0, 90.0, 90.0, 90.0)),
            ("I 2 2 2", (20.0, 22.0, 24.0, 90.0, 90.0, 90.0)),
        ]
        subsets = ("all", "acentric_gen", "centric_gen", "axial_acentric", "axial_centric")
        for sg_name, cell_pars in sg_cases:
            st_base = make_st(sg_name, cell_pars)
            hkldata = make_hkldata(st_base, d_min=3.0)
            orig_llw = hkldata.df["llweight"].to_numpy().copy()
            c_arr = hkldata.df.centric.to_numpy() + 1
            eps_arr = hkldata.df.epsilon.to_numpy()
            for is_int in (False, True):
                for subset in subsets:
                    if subset == "acentric_gen":
                        mask = (c_arr == 1) & (eps_arr == 1)
                    elif subset == "centric_gen":
                        mask = (c_arr == 2) & (eps_arr == 1)
                    elif subset == "axial_acentric":
                        mask = (c_arr == 1) & (eps_arr > 1)
                    elif subset == "axial_centric":
                        mask = (c_arr == 2) & (eps_arr > 1)
                    else:
                        mask = numpy.ones(len(c_arr), dtype=bool)
                    if not numpy.any(mask):
                        continue
                    st = make_st(sg_name, cell_pars)
                    hkldata.df["llweight"] = numpy.where(mask, orig_llw, 0.0)
                    ll_obj = refine_xtal_mod.LL_Xtal(hkldata, 0, st, gemmi.MonLib(), source="xray",
                                                     use_solvent=0, use_in_target="all", is_int=is_int)
                    params = RefineParams(st, refine_xyz=True, adp_mode=1, refine_occ=True, use_q_b_mixed=True)
                    ll_obj.update_fc()
                    ll_obj.calc_grad(params)
                    vn = numpy.array(ll_obj.ll.vn, copy=True)

                    atom = st[0][0][0][0]
                    eps_fd = 1e-4
                    fd_grad = numpy.zeros(5)
                    for k in range(3):
                        orig = [atom.pos.x, atom.pos.y, atom.pos.z]
                        p = orig[:]; p[k] += eps_fd; atom.pos = gemmi.Position(*p)
                        ll_obj.update_fc(); fp = ll_obj.calc_target()
                        p = orig[:]; p[k] -= eps_fd; atom.pos = gemmi.Position(*p)
                        ll_obj.update_fc(); fm = ll_obj.calc_target()
                        atom.pos = gemmi.Position(*orig)
                        fd_grad[k] = (fp - fm) / (2 * eps_fd)
                    orig_b = atom.b_iso
                    atom.b_iso = orig_b + eps_fd; ll_obj.update_fc(); fp = ll_obj.calc_target()
                    atom.b_iso = orig_b - eps_fd; ll_obj.update_fc(); fm = ll_obj.calc_target()
                    atom.b_iso = orig_b; fd_grad[3] = (fp - fm) / (2 * eps_fd)
                    orig_q = atom.occ
                    atom.occ = orig_q + eps_fd; ll_obj.update_fc(); fp = ll_obj.calc_target()
                    atom.occ = orig_q - eps_fd; ll_obj.update_fc(); fm = ll_obj.calc_target()
                    atom.occ = orig_q; fd_grad[4] = (fp - fm) / (2 * eps_fd)

                    rel_err = numpy.linalg.norm(vn - fd_grad) / max(numpy.linalg.norm(fd_grad), 1e-12)
                    self.assertLess(rel_err, 0.03, msg=f"{sg_name} is_int={is_int} subset={subset}")

        # 3) Check Fisher diagonal multiplicity vs exact cell-averaged d2L/dq2 at FP -> 0
        # On a 5x5x5 fractional lattice with |h|,|k|,|l| <= 2, all non-zero inter-mate
        # Fourier cross-terms integrate to zero identically.
        fisher_sgs = [
            ("P 1", (10.0, 10.5, 11.0, 85.0, 95.0, 105.0)),
            ("P -1", (10.0, 10.5, 11.0, 85.0, 95.0, 105.0)),
            ("P 1 21 1", (10.0, 11.0, 10.5, 90.0, 102.0, 90.0)),
            ("P 4", (10.5, 10.5, 11.5, 90.0, 90.0, 90.0)),
            ("I 2 2 2", (10.5, 11.5, 12.5, 90.0, 90.0, 90.0)),
        ]
        grid_1d = numpy.arange(5, dtype=float) / 5.0
        frac_pts = [(u, v, w) for u in grid_1d for v in grid_1d for w in grid_1d]
        for sg_name, cell_pars in fisher_sgs:
            st0 = make_st(sg_name, cell_pars, b_iso=30.0, occ=1.0)
            hkldata = make_hkldata(st0, d_min=4.5, seed=99)
            hkldata.df["FP"] = 1e-12
            hkldata.df["SIGFP"] = 1.0
            orig_llw = hkldata.df["llweight"].to_numpy().copy()
            c_arr = hkldata.df.centric.to_numpy() + 1
            eps_arr = hkldata.df.epsilon.to_numpy()
            for subset in ("acentric_gen", "centric_gen", "axial_acentric", "axial_centric"):
                if subset == "acentric_gen":
                    mask = (c_arr == 1) & (eps_arr == 1)
                elif subset == "centric_gen":
                    mask = (c_arr == 2) & (eps_arr == 1)
                elif subset == "axial_acentric":
                    mask = (c_arr == 1) & (eps_arr > 1)
                else:
                    mask = (c_arr == 2) & (eps_arr > 1)
                if not numpy.any(mask):
                    continue
                st = make_st(sg_name, cell_pars, b_iso=30.0, occ=1.0)
                hkldata.df["llweight"] = numpy.where(mask, orig_llw, 0.0)
                ll_obj = refine_xtal_mod.LL_Xtal(hkldata, 0, st, gemmi.MonLib(), source="xray",
                                                 use_solvent=0, use_in_target="all", is_int=False,
                                                 fisher="diagonal")
                params = RefineParams(st, refine_xyz=False, adp_mode=0, refine_occ=True, use_q_b_mixed=False)
                ll_obj.update_fc()
                ll_obj.calc_grad(params)
                self.assertEqual(len(ll_obj.ll.pp1), 1)
                h_qq_ana = float(ll_obj.ll.fisher_spmat.diagonal()[0])

                # At FP -> 0, L(q) = L(0) + 0.5 * H_qq * q^2 exactly
                hkldata.df["FC0"] = 0j
                l0 = ll_obj.calc_target()
                atom = st[0][0][0][0]
                atom.occ = 1.0
                h_qq_vals = []
                for frac in frac_pts:
                    atom.pos = st.cell.orthogonalize(gemmi.Fractional(*frac))
                    ll_obj.update_fc()
                    h_qq_vals.append(2.0 * (ll_obj.calc_target() - l0))
                h_qq_exact = float(numpy.mean(h_qq_vals))
                self.assertAlmostEqual(h_qq_ana / h_qq_exact, 1.0, delta=0.03,
                                       msg=f"{sg_name} subset={subset}")

    def test_fisher_nondiagonal(self):
        from servalcat.refine import xtal as refine_xtal_mod

        def make_hkldata_zero_fo(st, d_min=2.4):
            sg = st.find_spacegroup()
            hkls = gemmi.make_miller_array(st.cell, sg, d_min)
            df = pandas.DataFrame(hkls, columns=["H", "K", "L"])
            hkldata = utils.hkl.HklData(st.cell, sg, df)
            hkldata.calc_centric()
            hkldata.calc_epsilon()
            n = len(hkldata.df)
            hkldata.df["FP"] = 1e-12
            hkldata.df["SIGFP"] = 1.0
            hkldata.df["FREE"] = 0
            hkldata.df["llweight"] = 1.0
            hkldata.df["robustweight"] = 1.0
            hkldata.df["FC0"] = numpy.zeros(n, dtype=numpy.complex128)
            hkldata.df["FC"] = numpy.zeros(n, dtype=numpy.complex128)
            hkldata.df["D0"] = 0.9
            hkldata.df["S"] = 50.0
            hkldata.setup_binning(2, "ml")
            hkldata.setup_centric_and_selections("ml", "FP", 0)
            hkldata.binned_df["ml"]["D0"] = 0.9
            hkldata.binned_df["ml"]["S"] = 50.0
            return hkldata

        def avg_fd_hessian(ll_obj, params, st, r_target, use_sym_mate=False, n_samples=25, seed=77, eps_aniso_b=None):
            rng = numpy.random.default_rng(seed)
            n_p = params.n_params()
            h_acc = numpy.zeros((n_p, n_p))
            h_ana = None
            valid = 0
            for _ in range(n_samples * 5):
                if valid >= n_samples:
                    break
                f1 = rng.uniform(0.18, 0.82, size=3)
                x1 = st.cell.orthogonalize(gemmi.Fractional(*f1))
                x2_near = gemmi.Position(x1.x - r_target[0], x1.y - r_target[1], x1.z - r_target[2])
                if use_sym_mate:
                    f2 = gemmi.Fractional(st.cell.images[0].inverse().apply(st.cell.fractionalize(x2_near)))
                    x2 = st.cell.orthogonalize(f2)
                else:
                    x2 = x2_near
                st[0][0][0][0].pos = x1
                st[0][0][1][0].pos = x2
                im = st.cell.find_nearest_image(x1, x2, gemmi.Asu.Any)
                if abs(im.dist() - numpy.linalg.norm(r_target)) > 1e-4:
                    continue
                if st.find_spacegroup().number > 1:
                    s1 = st.cell.find_nearest_image(x1, x1, gemmi.Asu.Different).dist()
                    s2 = st.cell.find_nearest_image(x2, x2, gemmi.Asu.Different).dist()
                    if min(s1, s2) < 5.5:
                        continue
                ll_obj.update_fc()
                ll_obj.calc_grad(params)
                if h_ana is None:
                    h_ana = ll_obj.ll.fisher_spmat.toarray()
                x0 = numpy.array(params.get_x(), dtype=numpy.float64)
                h_loc = numpy.zeros((n_p, n_p))
                for k in range(n_p):
                    # gemmi.Atom.aniso is SMat33f (float32), so use larger step for B_aniso FD
                    eps = eps_aniso_b if (eps_aniso_b is not None and 6 <= k < 18) else 1e-4
                    xp = x0.copy(); xp[k] += eps
                    params.set_x(xp.tolist(), min_b=0.1); ll_obj.update_fc(); ll_obj.calc_grad(params)
                    gp = numpy.array(ll_obj.ll.vn, copy=True)
                    xm = x0.copy(); xm[k] -= eps
                    params.set_x(xm.tolist(), min_b=0.1); ll_obj.update_fc(); ll_obj.calc_grad(params)
                    gm = numpy.array(ll_obj.ll.vn, copy=True)
                    h_loc[:, k] = (gp - gm) / (2.0 * eps)
                params.set_x(x0.tolist(), min_b=0.1)
                h_acc += h_loc
                valid += 1
            self.assertGreaterEqual(valid, 10)
            return h_ana, h_acc / valid

        # 1) X-ray symmetry-related atom pairs: isotropic ADPs in P21 and anisotropic ADPs in P3
        r_vec = numpy.array([0.65, -0.82, 0.91])
        for adp_mode, sg_hm, cell_pars in [
            (1, "P 1 21 1", (19.0, 21.0, 20.0, 90.0, 103.0, 90.0)),
            (2, "P 3", (22.0, 22.0, 20.0, 90.0, 90.0, 120.0)),
        ]:
            st = gemmi.Structure()
            st.spacegroup_hm = sg_hm
            st.cell = gemmi.UnitCell(*cell_pars)
            st.setup_cell_images()
            model = gemmi.Model(1)
            chain = gemmi.Chain("A")
            for idx, (el_name, b_iso, occ) in enumerate([("C", 24.0, 0.9), ("O", 28.0, 0.8)]):
                res = gemmi.Residue()
                res.name = "HOH"
                res.seqid = gemmi.SeqId(idx + 1, " ")
                atom = gemmi.Atom()
                atom.name = el_name
                atom.element = gemmi.Element(el_name)
                atom.b_iso = b_iso
                if adp_mode == 2:
                    u = b_iso * utils.model.b_to_u
                    atom.aniso = gemmi.SMat33f(u, u, u, 0, 0, 0)
                atom.occ = occ
                atom.pos = gemmi.Position(2.0, 3.0, 4.0 + 1.4 * idx)
                res.add_atom(atom)
                chain.add_residue(res)
            model.add_chain(chain)
            st.add_model(model)
            st.assign_serial_numbers()
            st.setup_entities()

            hkldata = make_hkldata_zero_fo(st, d_min=2.4)
            params = RefineParams(st, refine_xyz=True, adp_mode=adp_mode, refine_occ=True, use_q_b_mixed=True)
            ll_obj = refine_xtal_mod.LL_Xtal(hkldata, 0, st, gemmi.MonLib(), source="xray",
                                             use_solvent=0, use_in_target="all", is_int=False,
                                             fisher="nondiag_all")
            h_ana, h_fd = avg_fd_hessian(ll_obj, params, st, r_vec, use_sym_mate=True, n_samples=20,
                                         eps_aniso_b=(1e-2 if adp_mode == 2 else None))
            nb = 6 if adp_mode == 2 else 1
            q0 = 6 + 2 * nb
            slices = [
                ("XX", slice(0, 3), slice(3, 6)),
                ("BB", slice(6, 6 + nb), slice(6 + nb, 6 + 2 * nb)),
                ("QQ", slice(q0, q0 + 1), slice(q0 + 1, q0 + 2)),
                ("B1Q2", slice(6, 6 + nb), slice(q0 + 1, q0 + 2)),
                ("Q1B2", slice(q0, q0 + 1), slice(6 + nb, 6 + 2 * nb)),
                ("X1B2", slice(0, 3), slice(6 + nb, 6 + 2 * nb)),
                ("B1X2", slice(6, 6 + nb), slice(3, 6)),
                ("X1Q2", slice(0, 3), slice(q0 + 1, q0 + 2)),
                ("Q1X2", slice(q0, q0 + 1), slice(3, 6)),
            ]
            for name, s1, s2 in slices:
                d_min_eff = float(hkldata.d_spacings().min())
                d_max_cap = min(6.2, max(5.0, 2.1 * d_min_eff))
                u = min(1.0, float(numpy.linalg.norm(r_vec)) / d_max_cap)
                w_taper = ((1.0 - u) ** 4) * (4.0 * u + 1.0)
                a_blk, e_blk = h_ana[s1, s2], w_taper * h_fd[s1, s2]
                denom = max(numpy.linalg.norm(e_blk), 0.1 * w_taper)
                self.assertLess(numpy.linalg.norm(a_blk - e_blk) / denom, 0.06,
                                msg=f"adp_mode={adp_mode} block={name}")

        # 2) Neutron C + H/D (deuterium fraction Type.D, negative b_eff)
        st_n = gemmi.Structure()
        st_n.spacegroup_hm = "P 1"
        st_n.cell = gemmi.UnitCell(16.0, 17.0, 18.0, 86.0, 94.0, 102.0)
        st_n.setup_cell_images()
        st_n.has_d_fraction = True
        model_n = gemmi.Model(1)
        chain_n = gemmi.Chain("A")
        for idx, (el_name, b_iso, occ, dfrac) in enumerate([("C", 20.0, 0.9, 0.0), ("H", 24.0, 0.85, 0.15)]):
            res = gemmi.Residue()
            res.name = "HOH"
            res.seqid = gemmi.SeqId(idx + 1, " ")
            atom = gemmi.Atom()
            atom.name = el_name
            atom.element = gemmi.Element(el_name)
            atom.b_iso = b_iso
            atom.occ = occ
            atom.fraction = dfrac
            atom.pos = gemmi.Position(2.0, 3.0, 4.0 + 1.08 * idx)
            res.add_atom(atom)
            chain_n.add_residue(res)
        model_n.add_chain(chain_n)
        st_n.add_model(model_n)
        st_n.assign_serial_numbers()
        st_n.setup_entities()

        hkldata_n = make_hkldata_zero_fo(st_n, d_min=2.2)
        params_n = RefineParams(st_n, refine_xyz=True, adp_mode=1, refine_occ=True,
                                refine_dfrac=True, use_q_b_mixed=True, exclude_h_ll=False)
        ll_n = refine_xtal_mod.LL_Xtal(hkldata_n, 0, st_n, gemmi.MonLib(), source="neutron",
                                       use_solvent=0, use_in_target="all", is_int=False,
                                       fisher="nondiag_all")
        r_vec_n = numpy.array([0.55, -0.62, 0.70])
        h_ana_n, h_fd_n = avg_fd_hessian(ll_n, params_n, st_n, r_vec_n,
                                         use_sym_mate=False, n_samples=20)
        d_min_eff_n = float(hkldata_n.d_spacings().min())
        d_max_cap_n = min(6.2, max(5.0, 2.1 * d_min_eff_n))
        u_n = min(1.0, float(numpy.linalg.norm(r_vec_n)) / d_max_cap_n)
        w_taper_n = ((1.0 - u_n) ** 4) * (4.0 * u_n + 1.0)
        # Parameter layout: X(0..6), B(6..8), Q(8..10), D(10..11 for H atom)
        for name, s1, s2 in [
            ("XX", slice(0, 3), slice(3, 6)),
            ("QQ", slice(8, 9), slice(9, 10)),
            ("Q1D2", slice(8, 9), slice(10, 11)),
            ("B1D2", slice(6, 7), slice(10, 11)),
            ("X1D2", slice(0, 3), slice(10, 11)),
        ]:
            a_blk, e_blk = h_ana_n[s1, s2], w_taper_n * h_fd_n[s1, s2]
            self.assertLess(numpy.linalg.norm(a_blk - e_blk) / max(numpy.linalg.norm(e_blk), 1e-3 * w_taper_n), 0.05,
                            msg=f"neutron block={name}")

        # Verify untapered mode (taper=False) ratio against tapered mode (taper=True)
        s_arr_n = 1.0 / hkldata_n.d_spacings().to_numpy()
        ll_n.ll.make_fisher_table_nondiag_n92(s_arr_n, numpy.ones_like(s_arr_n), include_x_b_q=True, taper=True)
        ll_n.ll.fisher_nondiag_from_table_n92(include_x_b_q=True)
        nd_tap = ll_n.ll.fisher_spmat.toarray()[0:3, 3:6]
        ll_n.ll.make_fisher_table_nondiag_n92(s_arr_n, numpy.ones_like(s_arr_n), include_x_b_q=True, taper=False)
        ll_n.ll.fisher_nondiag_from_table_n92(include_x_b_q=True)
        nd_untap = ll_n.ll.fisher_spmat.toarray()[0:3, 3:6]
        self.assertTrue(numpy.allclose(nd_tap, w_taper_n * nd_untap, rtol=2e-3, atol=1e-6))

        ll_n.calc_grad(params_n)
        h_internal_ns = ll_n.ll.fisher_spmat.toarray()
        ns_ext = gemmi.NeighborSearch(st_n, 4.).populate()
        ll_n.calc_grad(params_n, ns=ns_ext)
        h_external_ns = ll_n.ll.fisher_spmat.toarray()
        self.assertTrue(numpy.allclose(h_internal_ns, h_external_ns, rtol=1e-12, atol=1e-12))

        # 2b) Bochner-PSD guarantee on dense low-B cluster at 2.8 A (untapered becomes indefinite, tapered stays PD)
        st_c = gemmi.Structure()
        st_c.spacegroup_hm = "P 1"
        st_c.cell = gemmi.UnitCell(30.0, 30.0, 30.0, 90.0, 90.0, 90.0)
        st_c.setup_cell_images()
        mod_c = gemmi.Model(1)
        ch_c = gemmi.Chain("A")
        seq_c = 1
        for ix in range(3):
            for iy in range(3):
                for iz in range(3):
                    res = gemmi.Residue()
                    res.name = "HOH"
                    res.seqid = gemmi.SeqId(seq_c, " ")
                    seq_c += 1
                    at = gemmi.Atom()
                    at.name = "C"
                    at.element = gemmi.Element("C")
                    at.b_iso = 20.0
                    at.occ = 1.0
                    at.pos = gemmi.Position(10.0 + 1.85 * ix, 10.0 + 1.85 * iy, 10.0 + 1.85 * iz)
                    res.add_atom(at)
                    ch_c.add_residue(res)
        mod_c.add_chain(ch_c)
        st_c.add_model(mod_c)
        st_c.assign_serial_numbers()
        st_c.setup_entities()
        params_c = RefineParams(st_c, refine_xyz=True, adp_mode=1)
        hkls_c = gemmi.make_miller_array(st_c.cell, st_c.find_spacegroup(), 2.8)
        s_c = numpy.array([1.0 / st_c.cell.calculate_d(h) for h in hkls_c], dtype=numpy.float64)
        y_c = numpy.ones_like(s_c)
        from servalcat import ext
        ll_c = ext.LL(st_c, params_c, True)
        ll_c.make_fisher_table_diag_direct_it92(s_c, y_c)
        ll_c.fisher_diag_from_table_it92()
        ll_c.make_fisher_table_nondiag_it92(s_c, y_c, taper=False)
        ll_c.fisher_nondiag_from_table_it92()
        eigs_untap = numpy.linalg.eigvalsh(ll_c.fisher_spmat.toarray())
        self.assertLess(float(eigs_untap.min()), 0.0)
        ll_c.make_fisher_table_nondiag_it92(s_c, y_c, taper=True)
        ll_c.fisher_nondiag_from_table_it92()
        eigs_tap = numpy.linalg.eigvalsh(ll_c.fisher_spmat.toarray())
        self.assertGreater(float(eigs_tap.min()), 0.0)

        # 3) YAML config check (refine.fisher: diagonal vs nondiag vs nondiag_all)
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        for fmode in ("diagonal", "nondiag", "nondiag_all"):
            cfg_yaml = f"chk_{fmode}.yaml"
            with open(cfg_yaml, "w") as f:
                f.write(f"refine:\n  fisher: {fmode}\n")
            sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin, "--hklin", mtzin,
                        "-s", "xray", "--labin", "I,SIGI,FREE", "--nbins", "5",
                        "--ncycle", "2", "--config", cfg_yaml, "-o", f"chk_{fmode}"]
            main()
            with open(f"chk_{fmode}_stats.json") as f:
                st_f = json.load(f)
            self.assertGreater(st_f[-1]["data"]["summary"]["CCIworkavg"], 0.90)
            self.assertIn("step", st_f[-1])
            self.assertIn("cg", st_f[-1])
            json.dumps(st_f[-1]["step"], allow_nan=False)
            json.dumps(st_f[-1]["cg"], allow_nan=False)
            self.assertEqual(st_f[-1]["cg"]["fisher_mode"], fmode)
            if fmode == "diagonal":
                self.assertEqual(st_f[-1]["cg"]["nnz_ll_nondiag"], 0)
            else:
                self.assertGreater(st_f[-1]["cg"]["nnz_ll_nondiag"], 0)
            if fmode in ("diagonal", "nondiag"):
                self.assertEqual(st_f[-1]["cg"]["n_blocks"], 2)
                self.assertEqual(st_f[-1]["cg"]["block_names"], ["xyz", "adp"])
            else:
                self.assertEqual(st_f[-1]["cg"]["n_blocks"], 1)
                self.assertEqual(st_f[-1]["cg"]["block_names"], ["xyz+adp"])

    def test_scale_shifts_and_cycle_table(self):
        from servalcat.refine.refine import Refine, RefineConfig, OccGroupItem, OccGroupConstItem
        import omegaconf

        st = gemmi.Structure()
        st.spacegroup_hm = "P 1"
        st.cell = gemmi.UnitCell(20.0, 20.0, 20.0, 90.0, 90.0, 90.0)
        st.setup_cell_images()
        model = gemmi.Model(1)
        chain = gemmi.Chain("A")
        for idx in range(3):
            res = gemmi.Residue()
            res.name = "HOH"
            res.seqid = gemmi.SeqId(idx + 1, " ")
            atom = gemmi.Atom()
            atom.name = "O"
            atom.element = gemmi.Element("O")
            atom.b_iso = 20.0
            atom.aniso = gemmi.SMat33f(0.25, 0.25, 0.25, 0.0, 0.0, 0.0)
            atom.occ = 0.5
            atom.pos = gemmi.Position(3.0 * idx, 2.0, 2.0)
            res.add_atom(atom)
            chain.add_residue(res)
        model.add_chain(chain)
        st.add_model(model)
        st.assign_serial_numbers()
        st.setup_entities()

        cfg = omegaconf.OmegaConf.structured(RefineConfig())
        cfg.atom_selection["xyz"].include = ["*"]
        cfg.atom_selection["adp"].include = ["*"]
        cfg.atom_selection["occ"].include = ["*"]
        cfg.occ_groups = [
            OccGroupItem(id=1, selections=["//A/1/O"]),
            OccGroupItem(id=2, selections=["//A/2/O"]),
        ]
        cfg.occ_group_constraints = [OccGroupConstItem(ids=[1, 2], complete=True)]

        monlib = gemmi.MonLib()
        topo = gemmi.prepare_topology(st, monlib)
        params = RefineParams(st, refine_xyz=True, adp_mode=2, refine_occ=True, cfg=cfg)
        geom = Geom(st, topo, monlib, params, cfg, unrestrained=True)
        refiner = Refine(st, geom, cfg, params, unrestrained=True)

        dx = numpy.zeros(params.n_params())
        # Atom 0 xyz: [1, 1, 1] -> norm sqrt(3) > 0.8; Atom 1 xyz: [0.1, 0.2, 0.2] -> norm 0.3
        dx[0:3] = [1.0, 1.0, 1.0]
        dx[3:6] = [0.1, 0.2, 0.2]
        # Atom 0 aniso B: traceless [60, -30, -30, 15, -10, 5]; Atom 1 aniso B: isotropic [45, 45, 45, 0, 0, 0]
        b0 = numpy.array([60.0, -30.0, -30.0, 15.0, -10.0, 5.0])
        dx[9:15] = b0
        dx[15:21] = [45.0, 45.0, 45.0, 0.0, 0.0, 0.0]
        # Coupled occ groups (atoms 0 & 1): +0.8, -0.8; uncoupled atom 2: +0.9
        dx[27:30] = [0.8, -0.8, 0.9]

        dx_cap = refiner.scale_shifts(dx, 1.0)
        dx_half = refiner.scale_shifts(dx, 0.5)
        self.assertTrue(numpy.allclose(dx_half, 0.5 * dx_cap))

        # 1) 3D xyz direction preserved and norm == max_shift_xyz
        self.assertAlmostEqual(numpy.linalg.norm(dx_cap[0:3]), refiner.max_shift_xyz, places=12)
        self.assertTrue(numpy.allclose(dx_cap[0:3] / dx_cap[0], [1.0, 1.0, 1.0]))
        self.assertTrue(numpy.allclose(dx_cap[3:6], [0.1, 0.2, 0.2]))

        # 2) Aniso B tensor direction & zero-trace preserved, RMS principal shift == max_shift_b
        b0_cap = dx_cap[9:15]
        s0_cap = numpy.sqrt((b0_cap[0]**2 + b0_cap[1]**2 + b0_cap[2]**2 + 2 * (b0_cap[3]**2 + b0_cap[4]**2 + b0_cap[5]**2)) / 3.0)
        self.assertAlmostEqual(s0_cap, refiner.max_shift_b, places=12)
        self.assertAlmostEqual(b0_cap[0] + b0_cap[1] + b0_cap[2], 0.0, places=12)
        self.assertTrue(numpy.allclose(b0_cap / numpy.linalg.norm(b0_cap), b0 / numpy.linalg.norm(b0)))
        # Isotropic-like aniso tensor [45, 45, 45, 0, 0, 0] scales to [30, 30, 30, 0, 0, 0]
        self.assertTrue(numpy.allclose(dx_cap[15:21], [30.0, 30.0, 30.0, 0.0, 0.0, 0.0]))

        # 3) Coupled occ group sum preserved (dq_0 + dq_1 == 0) and capped at 0.5
        self.assertAlmostEqual(dx_cap[27], 0.5, places=12)
        self.assertAlmostEqual(dx_cap[28], -0.5, places=12)
        self.assertAlmostEqual(dx_cap[29], 0.5, places=12)

        # 4) Verify stats vs cycle table includes weight, max_xyz, max_B
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin, "--hklin", mtzin,
                    "-s", "xray", "--labin", "I,SIGI,FREE", "--nbins", "5",
                    "--ncycle", "2", "-o", "tbl_chk"]
        main()
        with open("tbl_chk.log") as f:
            log_txt = f.read()
        tbl_pos = log_txt.index("$TABLE: stats vs cycle :")
        tbl_txt = log_txt[tbl_pos:]
        self.assertIn(": Weight :", tbl_txt)
        self.assertIn(": Max xyz shift :", tbl_txt)
        self.assertIn(": Max B shift :", tbl_txt)
        self.assertIn("weight", tbl_txt)
        self.assertIn("max_dxyz", tbl_txt)
        self.assertIn("max_dB", tbl_txt)
        self.assertNotIn("min(dx)", log_txt)
        with open("tbl_chk_stats.json") as f:
            st_tbl = json.load(f)
        json.dumps(st_tbl[-1]["step"], allow_nan=False)
        for k in ("rms_dxyz", "max_dxyz", "rms_dB", "max_dB",
                  "dg0_raw", "dg0_ll_full", "dg0_geom_full", "dg0_dxyz_full", "dg0_dB_full",
                  "cos_cap_raw", "p99_dxyz_raw", "p99_dB_raw", "n_b_hit_min_full", "n_b_hit_min",
                  "n_vdws_0", "n_vdws_full", "n_vdws_1"):
            self.assertIn(k, st_tbl[-1]["step"])
        self.assertAlmostEqual(
            st_tbl[-1]["step"]["dg0_ll_full"] + st_tbl[-1]["step"]["dg0_geom_full"],
            st_tbl[-1]["step"]["dg0_full"],
            places=8,
        )
        self.assertLessEqual(st_tbl[-1]["step"]["rms_dxyz"], st_tbl[-1]["step"]["max_dxyz"] + 1e-12)
        self.assertLessEqual(st_tbl[-1]["step"]["rms_dB"], st_tbl[-1]["step"]["max_dB"] + 1e-12)

    def test_vdw_14_and_weight_adjust_floor(self):
        from servalcat.refine.refine import Geom, RefineParams, load_config
        from servalcat import utils

        # 1) Build an ideal chair 6-ring + acyclic tail (GLC: C1-C2-C3-C4-C5-O5 chair ring + exocyclic C6-O6)
        st_glc = gemmi.Structure()
        st_glc.cell = gemmi.UnitCell(20.0, 20.0, 20.0, 90.0, 90.0, 90.0)
        st_glc.spacegroup_hm = "P 1"
        model = gemmi.Model(1)
        chain = gemmi.Chain("A")
        res = gemmi.Residue()
        res.name = "GLC"
        res.seqid = gemmi.SeqId("1")
        # Standard chair coordinates for beta-D-glucose heavy atoms
        glc_coords = [
            ("C1",  "C", ( 1.40,  0.00,  0.25)),
            ("C2",  "C", ( 0.70,  1.25, -0.25)),
            ("C3",  "C", (-0.75,  1.25,  0.25)),
            ("C4",  "C", (-1.45,  0.00, -0.25)),
            ("C5",  "C", (-0.70, -1.20,  0.25)),
            ("O5",  "O", ( 0.70, -1.15, -0.25)),
            ("O1",  "O", ( 2.75,  0.00, -0.15)),
            ("O2",  "O", ( 1.35,  2.40,  0.20)),
            ("O3",  "O", (-1.40,  2.40, -0.20)),
            ("O4",  "O", (-2.80,  0.00,  0.15)),
            ("C6",  "C", (-1.35, -2.50, -0.20)),
            ("O6",  "O", (-0.65, -3.60,  0.30)),
        ]
        for aname, el, pos in glc_coords:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(el)
            a.pos = gemmi.Position(*pos)
            a.occ = 1.0
            a.b_iso = 20.0
            res.add_atom(a)
        # Add second distant-in-graph GLC residue ~3.6 A away to test >=1-5 nonbonded vdw vs vdwh
        res2 = gemmi.Residue()
        res2.name = "GLC"
        res2.seqid = gemmi.SeqId("2")
        for aname, el, (x, y, z) in glc_coords:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(el)
            a.pos = gemmi.Position(x, y, z + 3.6)
            a.occ = 1.0
            a.b_iso = 20.0
            res2.add_atom(a)
        chain.add_residue(res)
        chain.add_residue(res2)
        model.add_chain(chain)
        st_glc.add_model(model)
        monlib = utils.restraints.load_monomer_library(st_glc)

        cfg = load_config(None, None, None)
        self.assertEqual(cfg.geom_weights.vdw.weight, 2.0)
        cfg_vdwr2 = load_config(None, None, utils.restraints.refmac_keywords.RefmacKeywords([["vdwr 2"]]))
        self.assertEqual(cfg_vdwr2.geom_weights.vdw.weight, 2.0)
        cfg_vdwr1 = load_config(None, None, utils.restraints.refmac_keywords.RefmacKeywords([["vdwr 1"]]))
        self.assertEqual(cfg_vdwr1.geom_weights.vdw.weight, 1.0)
        # (a) Without hydrogens: >=1-5 uses vdwh_radius, 1-4 uses vdw_radius, intra-6-ring 1-4 skipped
        st_noh = st_glc.clone()
        topo_noh = gemmi.prepare_topology(st_noh, monlib, h_change=gemmi.HydrogenChange.Remove, warnings=None)
        params_noh = RefineParams(st_noh, refine_xyz=True)
        geom_noh = Geom(st_noh, topo_noh, monlib, params_noh, cfg)
        self.assertEqual(geom_noh.calc_kwds["wvdw"], 2.0)
        self.assertAlmostEqual(geom_noh.geom.vdw_sdi_vdw, 0.2)
        geom_noh.setup_nonbonded()

        ring_atoms = {"C1", "C2", "C3", "C4", "C5", "O5"}
        tors_pairs_noh = {}
        nonb_c2_c2_noh = None
        for v in geom_noh.geom.vdws:
            a1, a2 = v.atoms[0], v.atoms[1]
            c1 = geom_noh.lookup[a1]
            c2 = geom_noh.lookup[a2]
            if v.type == 2 and c1.residue.seqid == c2.residue.seqid:
                pair = tuple(sorted((a1.name, a2.name)))
                tors_pairs_noh[pair] = v.value
                # Intra-6-ring antipodal pairs (C1-C4, C2-C5, C3-O5) must be excluded!
                self.assertFalse(a1.name in ring_atoms and a2.name in ring_atoms,
                                 f"Intra-6-ring 1-4 pair {pair} should have been skipped")
            if v.type == 1 and c1.residue.seqid != c2.residue.seqid and a1.name == "C2" and a2.name == "C2":
                nonb_c2_c2_noh = v.value

        # Exocyclic 1-4 pair O5-C5-C6-O6 -> (O5, O6): bare vdw (1.52 + 1.52) + (-0.15 - 0.15) = 2.74
        self.assertIn(("O5", "O6"), tors_pairs_noh)
        self.assertAlmostEqual(tors_pairs_noh[("O5", "O6")], 1.52 + 1.52 - 0.30, places=5)
        # Exocyclic 1-4 pair C4-C5-C6-O6 -> (C4, O6): bare vdw (1.70 + 1.52) + (-0.20 - 0.15) = 2.87 (NOT vdwh 1.95!)
        self.assertIn(("C4", "O6"), tors_pairs_noh)
        self.assertAlmostEqual(tors_pairs_noh[("C4", "O6")], 1.70 + 1.52 - 0.35, places=5)
        # Inter-residue >=1-5 CH1..CH1 without H uses vdwh_radius (1.95 + 1.95 = 3.90)
        self.assertIsNotNone(nonb_c2_c2_noh)
        self.assertAlmostEqual(nonb_c2_c2_noh, 1.95 + 1.95, places=5)

        # (b) With hydrogens: >=1-5 switches to bare vdw_radius (1.70 + 1.70 = 3.40), 1-4 stays identical
        st_h = st_glc.clone()
        topo_h = gemmi.prepare_topology(st_h, monlib, h_change=gemmi.HydrogenChange.ReAddKnown, warnings=None)
        params_h = RefineParams(st_h, refine_xyz=True)
        geom_h = Geom(st_h, topo_h, monlib, params_h, cfg)
        geom_h.setup_nonbonded()
        nonb_c2_c2_h = None
        tors_c4_o6_h = None
        for v in geom_h.geom.vdws:
            a1, a2 = v.atoms[0], v.atoms[1]
            c1 = geom_h.lookup[a1]
            c2 = geom_h.lookup[a2]
            if v.type == 1 and c1.residue.seqid != c2.residue.seqid and a1.name == "C2" and a2.name == "C2":
                nonb_c2_c2_h = v.value
            if v.type == 2 and c1.residue.seqid == c2.residue.seqid and {a1.name, a2.name} == {"C4", "O6"}:
                tors_c4_o6_h = v.value
        self.assertIsNotNone(nonb_c2_c2_h)
        self.assertAlmostEqual(nonb_c2_c2_h, 1.70 + 1.70, places=5)
        self.assertAlmostEqual(tors_c4_o6_h, 1.70 + 1.52 - 0.35, places=5)

        # 2) Verify weight_adjust halts runaway weight collapse when geometry has an internal bond_rmsZ floor
        # Use overly stiff VDW (vdwr 20) + tight target z_high (0.20) so pure-geometry bond_rmsZ floor > z_high
        mtzin = os.path.join(root, "5e5z", "5e5z.mtz.gz")
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        with open("stiff_vdw.txt", "w") as f:
            f.write("vdwr 20\n")
        sys.argv = ["", "refine_xtal_norefmac", "--model", pdbin, "--hklin", mtzin,
                    "-s", "xray", "--labin", "I,SIGI,FREE", "--nbins", "5",
                    "--ncycle", "9", "--weight", "4.0",
                    "--target_bond_rmsz_range", "0.10", "0.20",
                    "--keyword_file", "stiff_vdw.txt", "-o", "floor_guard"]
        main()
        with open("floor_guard_stats.json") as f:
            stats_fl = json.load(f)
        weights_fl = [s["weight"] for s in stats_fl[1:]]
        # Without floor protection, 6 consecutive 0.5x cuts would drive weight from 4.0 -> 0.0625;
        # with elasticity floor estimation, weight must stabilize well above 0.5.
        self.assertGreater(weights_fl[-1], 0.5)
        self.assertEqual(weights_fl[-1], weights_fl[-2])

    def test_small_molecule_cod_fixes(self):
        from servalcat.refine import xtal as refine_xtal_mod
        from servalcat.refine.refine import Geom, Refine, RefineConfig, RefineParams
        from servalcat.xtal import french_wilson, sigmaa
        import omegaconf

        # 1) Cold sub-atomic crystal (B ~ 0.14 A^2 < old 0.50 floor): bit-exact set_x roundtrip & zero-step FC continuity
        rng = numpy.random.default_rng(11)
        st = gemmi.Structure()
        st.spacegroup_hm = "P -1"
        st.cell = gemmi.UnitCell(7.5, 8.2, 9.1, 85.0, 94.0, 102.0)
        st.setup_cell_images()
        model = gemmi.Model(1)
        chain = gemmi.Chain("A")
        res = gemmi.Residue()
        res.name = "00"
        res.seqid = gemmi.SeqId(1, " ")
        for name, el, pos in [
            ("C1", "C", (1.40, 2.10, 2.80)),
            ("N2", "N", (2.78, 2.22, 2.95)),
            ("O3", "O", (3.45, 3.35, 2.75)),
            ("C4", "C", (0.65, 3.28, 3.05)),
        ]:
            a = gemmi.Atom()
            a.name = name
            a.element = gemmi.Element(el)
            a.pos = gemmi.Position(*pos)
            u = 0.14 * utils.model.b_to_u
            a.aniso = gemmi.SMat33f(u * 0.88, u * 1.00, u * 1.12, u * 0.03, -u * 0.02, u * 0.01)
            a.b_iso = a.aniso.trace() / 3.0 * utils.model.u_to_b
            a.occ = 1.0
            res.add_atom(a)
        chain.add_residue(res)
        model.add_chain(chain)
        st.add_model(model)
        st.assign_serial_numbers()

        cfg = omegaconf.OmegaConf.structured(RefineConfig())
        self.assertAlmostEqual(cfg.min_b, 0.05)
        params = RefineParams(st, refine_xyz=True, adp_mode=2, cfg=cfg, exclude_h_ll=False)
        aniso_before = [tuple(a.aniso.elements_pdb()) for a in params.atoms]
        params.set_x(params.get_x(), min_b=cfg.min_b)
        self.assertEqual(aniso_before, [tuple(a.aniso.elements_pdb()) for a in params.atoms])

        sg = st.find_spacegroup()
        hkls = gemmi.make_miller_array(st.cell, sg, 0.60)
        hkldata = utils.hkl.HklData(st.cell, sg, pandas.DataFrame(hkls, columns=["H", "K", "L"]))
        hkldata.calc_centric()
        hkldata.calc_epsilon()
        fc_true = utils.model.calc_fc_fft(st, 0.60 - 1e-6, source="xray", mott_bethe=False, miller_array=hkls)
        i_true = numpy.abs(fc_true) ** 2
        sig_i = numpy.maximum(0.05, 0.01 * i_true)
        hkldata.df["I"] = i_true + rng.normal(0, sig_i)
        hkldata.df["SIGI"] = sig_i
        hkldata.df["llweight"] = 1.0
        hkldata.df["robustweight"] = 1.0
        hkldata.setup_binning(5, "ml")
        hkldata.setup_binning(5, "stat")
        hkldata.setup_centric_and_selections("ml", "I", 0)
        hkldata.setup_centric_and_selections("stat", "I", 0)

        geom = Geom(st, None, gemmi.MonLib(), params, cfg, unrestrained=True)
        ll_obj = refine_xtal_mod.LL_Xtal(
            hkldata, 0, st, gemmi.MonLib(), source="xray",
            use_solvent=1, use_in_est="all", use_in_target="all", is_int=True, fisher="nondiag"
        )
        refiner = Refine(st, geom, cfg, params, ll=ll_obj, unrestrained=True)
        refiner.update_neighbor_search()
        geom.setup_nonbonded(ns=refiner.ns)
        geom.setup_target()
        ll_obj.update_fc()
        ll_obj.overall_scale(min_b=cfg.min_b)
        ll_obj.update_ml_params()
        ll_obj.prepare_target()
        f0 = refiner.calc_target(1.0, target_only=True)
        refiner.set_x(refiner.get_x())
        self.assertAlmostEqual(f0, refiner.calc_target(1.0, target_only=True), delta=max(0.1, 1e-8 * abs(f0)))

        # 2) Superstructure S0 Parseval floor & missing-wedge b_aniso exponent bound
        is_main = rng.random(len(hkldata.df)) < 0.15
        hkl_sup = hkldata.copy()
        i_sup = numpy.where(is_main, rng.exponential(12000.0, len(hkl_sup.df)), rng.exponential(1.0, len(hkl_sup.df)))
        s_sup = numpy.where(is_main, 150.0, 0.2)
        hkl_sup.df["I"] = i_sup + rng.normal(0, s_sup)
        hkl_sup.df["SIGI"] = s_sup
        hkl_sup.setup_binning(5, "ml")
        B_sup = french_wilson.determine_Sigma_and_aniso(hkl_sup)
        self.assertTrue(numpy.all(hkl_sup.binned_df["ml"]["S0"].to_numpy() > 250.0))
        french_wilson.french_wilson(hkl_sup, B_sup, labout=["FP", "SIGFP"])
        sel_str = is_main & (i_sup > 3000)
        self.assertLess(
            numpy.median(numpy.abs(hkl_sup.df["FP"].to_numpy()[sel_str] - numpy.sqrt(hkl_sup.df["I"].to_numpy()[sel_str]))
                         / numpy.sqrt(hkl_sup.df["I"].to_numpy()[sel_str])),
            0.05,
        )

        # 3) smCIF (0,0,0) removal & cx_to_mx disorder_group -> altloc + missing spacegroup guard
        with open("sm_000.cif", "w") as f:
            f.write("data_t\n_cell_length_a 10\n_cell_length_b 10\n_cell_length_c 10\n"
                    "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
                    "loop_\n_space_group_symop_operation_xyz\n'x,y,z'\n'-x,-y,-z'\n"
                    "loop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n"
                    "_refln_F_squared_meas\n_refln_F_squared_sigma\n"
                    "0 0 0 99999 10\n1 0 0 120 2\n0 1 0 95 2\n1 1 1 80 1.5\n")
        mtz_sm = utils.fileio.read_smcif_hkl("sm_000.cif")
        self.assertFalse(numpy.any(numpy.all(mtz_sm.make_miller_array() == 0, axis=1)))

        ss_bad = gemmi.SmallStructure()
        ss_bad.cell = gemmi.UnitCell(10, 10, 10, 90, 90, 90)
        with self.assertRaises(RuntimeError):
            utils.model.cx_to_mx(ss_bad)

        ss = gemmi.SmallStructure()
        ss.cell = gemmi.UnitCell(10, 10, 10, 90, 90, 90)
        ss.spacegroup_hm = "P -1"
        ss.determine_and_set_spacegroup("2")
        for label, dg, frac in [("C0", 0, (0.2, 0.2, 0.2)), ("C1A", 1, (0.33, 0.2, 0.2)), ("C1B", 2, (0.33, 0.24, 0.2))]:
            site = gemmi.SmallStructure.Site()
            site.label = label
            site.element = gemmi.Element("C")
            site.disorder_group = dg
            site.fract = gemmi.Fractional(*frac)
            site.occ = 1.0 if dg == 0 else 0.5
            site.u_iso = 0.03
            ss.add_site(site)
        st_mx = utils.model.cx_to_mx(ss)
        self.assertEqual([a.altloc for a in st_mx[0][0][0]], ["\0", "A", "B"])
        st_mx.setup_cell_images()
        st_mx.assign_serial_numbers()
        p_mx = RefineParams(st_mx, refine_xyz=True, adp_mode=1, cfg=cfg)
        g_mx = Geom(st_mx, None, gemmi.MonLib(), p_mx, cfg, unrestrained=True)
        g_mx.setup_nonbonded()
        pairs = {tuple(sorted((v.atoms[0].name, v.atoms[1].name))) for v in g_mx.geom.vdws if v.same_asu()}
        self.assertIn(("C0", "C1A"), pairs)
        self.assertIn(("C0", "C1B"), pairs)
        self.assertNotIn(("C1A", "C1B"), pairs)

        # 4) Small-molecule file reading: hklin must never be overwritten by embedded HKL in xyzin
        cif_biotin = os.path.join(root, "biotin", "biotin_talos.cif")
        hkl_biotin = os.path.join(root, "biotin", "biotin_talos.hkl")
        with open(hkl_biotin) as fh:
            hkl_lines = [l for l in fh if l.strip() and not l.startswith(";")][:12]
        with open("sub_12.hkl", "w") as fh:
            fh.writelines(hkl_lines)
        hkldata_sub, st_sub, *_ = sigmaa.process_input(
            hklin="sub_12.hkl", labin=None, n_bins_ml=1, free=None, xyzin=cif_biotin
        )
        self.assertLessEqual(int(hkldata_sub.df["I"].notna().sum()), 12)
        self.assertGreater(st_sub[0].count_atom_sites(), 10)
        for pair in (["sub_12.hkl", cif_biotin], [cif_biotin, "sub_12.hkl"]):
            _, mtz_pair = utils.fileio.read_small_molecule_files(pair)
            self.assertLessEqual(len(mtz_pair.array), 12)

        cif_header = (
            "_cell_length_a 10\n_cell_length_b 10\n_cell_length_c 10\n"
            "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
            "loop_\n_space_group_symop_operation_xyz\n'x,y,z'\n'-x,-y,-z'\n"
        )
        with open("model_with_hkl.cif", "w") as f:
            f.write(
                "data_a\n" + cif_header +
                "_diffrn_radiation_wavelength 0.71073\n"
                "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
                "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_U_iso_or_equiv\n"
                "C1 C 0.1 0.2 0.3 0.03\nO1 O 0.4 0.2 0.3 0.03\n"
                "loop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n"
                "_refln_F_squared_meas\n_refln_F_squared_sigma\n"
                "1 0 0 100 2\n0 1 0 110 2\n0 0 1 120 2\n"
            )
        with open("data_with_coords.cif", "w") as f:
            f.write(
                "data_b\n" + cif_header +
                "_diffrn_radiation_wavelength 1.54178\n"
                "_shelx_res_file ?\n_shelx_hkl_file ?\n"
                "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
                "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_U_iso_or_equiv\n"
                "S1 S 0.5 0.5 0.5 0.04\n"
                "loop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n"
                "_refln_F_squared_meas\n_refln_F_squared_sigma\n"
                "1 0 0 5000 10\n0 1 0 5100 10\n0 0 1 5200 10\n1 1 1 5300 10\n"
            )
        with open("coord_only.cif", "w") as f:
            f.write(
                "data_c\n" + cif_header +
                "loop_\n_atom_site_label\n_atom_site_type_symbol\n"
                "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_U_iso_or_equiv\n"
                "C1 C 0.1 0.2 0.3 0.03\n"
            )
        hkldata_ab, st_ab, *_ = sigmaa.process_input(
            hklin="data_with_coords.cif", labin=None, n_bins_ml=1, free=None, xyzin="model_with_hkl.cif"
        )
        self.assertEqual([a.name for a in st_ab[0][0][0]], ["C1", "O1"])
        self.assertEqual(int(hkldata_ab.df["I"].notna().sum()), 4)
        self.assertGreater(float(hkldata_ab.df["I"].dropna().mean()), 4000.0)
        self.assertAlmostEqual(hkldata_ab.wavelength, 1.54178, places=5)
        with self.assertRaises(RuntimeError):
            sigmaa.process_input(
                hklin="coord_only.cif", labin=None, n_bins_ml=1, free=None, xyzin=cif_biotin
            )

    def test_html_report_occ_groups(self):
        import omegaconf
        from servalcat.refine.refine import RefineConfig, OccGroupItem, OccGroupConstItem
        from servalcat.refine.html_report import write_html_report
        cfg = omegaconf.OmegaConf.structured(RefineConfig())
        cfg.occ_groups = [
            OccGroupItem(id=1, selections=["//P"]),
            OccGroupItem(id=2, selections=["//F"]),
            OccGroupItem(id=3, selections=["//O"]),
        ]
        cfg.occ_group_constraints = [
            OccGroupConstItem(ids=[1, 2], complete=True),
            OccGroupConstItem(ids=[1, 3], complete=False),
        ]
        stats = [
            {"Ncyc": 0, "occ_const": {"lambda": [0.0, 0.0], "mu": [10.0, 10.0], "violation": [0.0, 0.0], "occ": [[0.5, 0.5], [0.5, 0.3]]}},
            {"Ncyc": 1, "occ_const": {"lambda": [0.1, 0.0], "mu": [11.0, 10.0], "violation": [1e-4, 0.0], "occ": [[0.6, 0.4], [0.6, 0.25]]}},
            {"Ncyc": 2, "occ_const": {"lambda": [0.2, 0.0], "mu": [12.1, 10.0], "violation": [-2e-5, 0.0], "occ": [[0.7, 0.3], [0.7, 0.2]]}},
        ]
        sys.argv = ["/path/to/servalcat/__main__.py", "refine_xtal_norefmac", "--model", "m.pdb"]
        write_html_report(stats, "occ_test_report.html", mode="xtal", cfg=cfg)
        rep = self._load_report_data("occ_test_report.html")
        self.assertEqual(rep["meta"]["command"], "servalcat refine_xtal_norefmac --model m.pdb")
        self.assertEqual(rep["occGroups"]["cycles"], [0, 1, 2])
        self.assertEqual([t["name"] for t in rep["occGroups"]["traces"]],
                         ["Group 1 (//P)", "Group 2 (//F)", "Group 3 (//O)"])
        self.assertEqual(rep["occGroups"]["traces"][0]["values"], [0.5, 0.6, 0.7])

    def test_subatomic_fisher_bstep_and_special_pos_shake(self):
        from servalcat.refine import xtal as refine_xtal_mod
        from servalcat.refine.refine import RefineParams

        # 1) Sub-atomic (0.35 A) low-B (1.0 A^2) Fisher accuracy vs exact quadratic target curvature
        st = gemmi.Structure()
        st.spacegroup_hm = "P 1"
        st.cell = gemmi.UnitCell(5.0, 5.2, 5.4, 90.0, 90.0, 90.0)
        mod = gemmi.Model(1)
        ch = gemmi.Chain("A")
        res = gemmi.Residue()
        res.name = "00"
        res.seqid = gemmi.SeqId("1")
        at = gemmi.Atom()
        at.name = "C1"
        at.element = gemmi.Element("C")
        at.pos = gemmi.Position(1.1, 1.3, 1.7)
        at.occ = 1.0
        at.b_iso = 1.0
        res.add_atom(at)
        ch.add_residue(res)
        mod.add_chain(ch)
        st.add_model(mod)
        st.assign_serial_numbers()
        st.setup_entities()

        hkls = gemmi.make_miller_array(st.cell, st.find_spacegroup(), 0.35)
        df = pandas.DataFrame(hkls, columns=["H", "K", "L"])
        hkldata = utils.hkl.HklData(st.cell, st.find_spacegroup(), df)
        hkldata.calc_centric()
        hkldata.calc_epsilon()
        n = len(hkldata.df)
        hkldata.df["FP"] = 1e-12
        hkldata.df["SIGFP"] = 1.0
        hkldata.df["FREE"] = 0
        hkldata.df["llweight"] = 1.0
        hkldata.df["robustweight"] = 1.0
        hkldata.df["FC0"] = numpy.zeros(n, dtype=numpy.complex128)
        hkldata.df["FC"] = numpy.zeros(n, dtype=numpy.complex128)
        hkldata.df["D0"] = 1.0
        hkldata.df["S"] = 1.0
        hkldata.setup_binning(2, "ml")
        hkldata.setup_centric_and_selections("ml", "FP", 0)
        hkldata.binned_df["ml"]["D0"] = 1.0
        hkldata.binned_df["ml"]["S"] = 1.0

        ll_obj = refine_xtal_mod.LL_Xtal(hkldata, 0, st, gemmi.MonLib(), source="xray",
                                         use_solvent=0, use_in_target="all", is_int=False,
                                         fisher="diagonal")
        params = RefineParams(st, refine_xyz=True, adp_mode=1, refine_occ=True, use_q_b_mixed=False)
        ll_obj.update_fc()
        ll_obj.calc_grad(params)
        diag_ana = ll_obj.ll.fisher_spmat.diagonal()
        self.assertLess(ll_obj.ll.table_bs[1] - ll_obj.ll.table_bs[0], 0.25)

        # Exact direct reflection sum for Carbon IT92 at B = 1.0 A^2 to 0.35 A (no b-grid interpolation)
        s_arr = 1.0 / hkldata.d_spacings().to_numpy()
        s2_arr = s_arr**2
        w_arr = (2.0 / (2.0 * hkldata.df["SIGFP"].to_numpy()**2 + hkldata.df["S"].to_numpy())).astype(numpy.float64)
        it92_c = gemmi.Element("C").it92
        f_c = numpy.array([it92_c.calculate_sf(s2 / 4.0) for s2 in s2_arr]) * numpy.exp(-at.b_iso * s2_arr / 4.0)
        fac_sg = len(st.find_spacegroup().operations()) * 2.0
        h_xx_exact = float(fac_sg * numpy.sum(w_arr * (4.0 * numpy.pi**2 / 3.0) * s2_arr * f_c**2))
        h_bb_exact = float(fac_sg * numpy.sum(w_arr * (1.0 / 16.0) * (s2_arr**2) * f_c**2))
        h_qq_exact = float(fac_sg * numpy.sum(w_arr * f_c**2))
        self.assertAlmostEqual(float(diag_ana[0]) / h_xx_exact, 1.0, delta=0.005)
        self.assertAlmostEqual(float(diag_ana[3]) / h_bb_exact, 1.0, delta=0.01)
        self.assertAlmostEqual(float(diag_ana[4]) / h_qq_exact, 1.0, delta=0.005)

        # Explicitly confirm old coarse b_step=5.0 would have inflated H_xx and H_bb by >3.5x and >6x on 0.35 A data
        from servalcat import ext
        ll_coarse = ext.LL(st, params, False)
        ll_coarse.make_fisher_table_diag_direct_it92(s_arr, w_arr, b_step=5.0)
        ll_coarse.fisher_diag_from_table_it92()
        self.assertGreater(float(ll_coarse.fisher_spmat.diagonal()[0]) / h_xx_exact, 3.5)
        self.assertGreater(float(ll_coarse.fisher_spmat.diagonal()[3]) / h_bb_exact, 6.0)

        # 2) Special-position preservation during shake_structure (0-D inversion, 1-D axis, 2-D mirror)
        for sg_hm, fpos, free_axes in [
            ("P -1", (0.0, 0.5, 0.5), ()),
            ("P 1 2 1", (0.0, 0.27, 0.5), (1,)),
            ("P 1 m 1", (0.23, 0.0, 0.37), (0, 2)),
        ]:
            st_s = gemmi.Structure()
            st_s.spacegroup_hm = sg_hm
            st_s.cell = gemmi.UnitCell(10.0, 11.0, 12.0, 90.0, 102.0, 90.0)
            st_s.setup_cell_images()
            m_s = gemmi.Model(1)
            c_s = gemmi.Chain("A")
            for k, fp in enumerate((fpos, (0.21, 0.33, 0.44)), start=1):
                r_s = gemmi.Residue()
                r_s.name = "00"
                r_s.seqid = gemmi.SeqId(str(k))
                a_s = gemmi.Atom()
                a_s.name = f"X{k}"
                a_s.element = gemmi.Element("ZN" if k == 1 else "C")
                a_s.pos = st_s.cell.orthogonalize(gemmi.Fractional(*fp))
                a_s.occ = 0.5 if k == 1 else 1.0
                a_s.b_iso = 5.0
                r_s.add_atom(a_s)
                c_s.add_residue(r_s)
            m_s.add_chain(c_s)
            st_s.add_model(m_s)
            specs = utils.model.find_special_positions(st_s)
            self.assertEqual(len(specs), 1, msg=sg_hm)
            p0_frac = numpy.array(st_s.cell.fractionalize(st_s[0][0][0][0].pos).tolist())
            g0_pos = numpy.array(st_s[0][0][1][0].pos.tolist())
            numpy.random.seed(42)
            utils.model.shake_structure(st_s, 0.5, copy=False, specs=specs)
            p1_frac = numpy.array(st_s.cell.fractionalize(st_s[0][0][0][0].pos).tolist())
            g1_pos = numpy.array(st_s[0][0][1][0].pos.tolist())
            df_spec = p1_frac - p0_frac
            for ax in range(3):
                if ax in free_axes:
                    self.assertGreater(abs(df_spec[ax]), 1e-4, msg=f"{sg_hm} free ax={ax}")
                else:
                    self.assertAlmostEqual(df_spec[ax], 0.0, places=12, msg=f"{sg_hm} fixed ax={ax}")
            self.assertGreater(float(numpy.linalg.norm(g1_pos - g0_pos)), 0.05)

if __name__ == '__main__':
    unittest.main()

