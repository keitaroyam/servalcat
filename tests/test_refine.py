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

    def test_refine_geom(self):
        pdbin = os.path.join(root, "5e5z", "5e5z.pdb.gz")
        sys.argv = ["", "refine_geom", "--model", pdbin, "--rand", "0.5"]
        main()
        with open("5e5z_refined_stats.json") as f:
            stats = json.load(f)
        self.assertLess(stats[-1]["geom"]["summary"]["r.m.s.d."]["Bond distances, non H"], 0.01)
        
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
        self.assertLess(stats[-1]["data"]["summary"]["Rfree"], 0.22)
        self.assertLess(stats[-1]["data"]["summary"]["Rwork"], 0.20)

    def test_refine_small_hkl(self):
        hklin = os.path.join(root, "biotin", "biotin_talos.hkl")
        xyzin = os.path.join(root, "biotin", "biotin_talos.ins")
        sys.argv = ["", "refine_xtal_norefmac", "--model", xyzin,
                    "--hklin", hklin, "-s", "electron", "--unrestrained"]
        main()
        with open("biotin_talos_refined_stats.json") as f:
            stats = json.load(f)
        self.assertGreater(stats[-1]["data"]["summary"]["CCIavg"], 0.64)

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
                                                 use_solvent=0, use_in_target="all", is_int=False)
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

if __name__ == '__main__':
    unittest.main()

