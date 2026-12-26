"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology
    
This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import os
import time
import re
import gemmi
import numpy
import json
import pandas
import scipy.sparse
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict
import omegaconf
import servalcat # for version
from servalcat.utils import logger
from servalcat import utils
from servalcat.refine import exte
from servalcat.refmac import refmac_keywords
from servalcat import ext
from . import cgsolve
u_to_b = utils.model.u_to_b
b_to_u = utils.model.b_to_u
Type = ext.RefineParams.Type
#import line_profiler
#import atexit
#profile = line_profiler.LineProfiler()
#atexit.register(profile.print_stats)

"""
atom_selection:
  xyz:
    include: []
    exclude: []
    exclude_restraint: []
  adp:
    include: []
    exclude: []
    exclude_restraint: []
  occ:
    include: []
    exclude: []
    exclude_restraint: []
  dfrac:
    include: []
    exclude: []

occ_groups:
  - id: 1
    selections:
      - sel_1
      - sel_2
occ_group_constraints:
  - ids: [1, 2]
    complete: true
restraint_weights:
  - bond:
    weight: 1
    adaptive_weight: 0
local_geom_weights:
  - sel: ..
    w: 1
local_adpr_weights:
  - sel: ..
    w: 1
vdw_exclusion:
  selections: []
  pair_selections: []
initialisation:
  adp:
    '*': 50
  occ: {}
  dfrac:
    '[H]': 1.0
fisher: nondiag
"""

@dataclass
class SelectionConfig:
    include: List[str] = field(default_factory=list, metadata={"help": "List of gemmi Selection to include"})
    exclude: List[str] = field(default_factory=list, metadata={"help": "List of gemmi Selection to exclude"})
    exclude_restraint: List[str] = field(default_factory=list, metadata={"help": "List of gemmi Selection to exclude from restraints"})
@dataclass
class OccGroupItem:
    id: int
    selections: List[str] = field(default_factory=list)
@dataclass
class OccGroupConstItem:
    ids: List[int] = field(default_factory=list)
    complete: bool = True
@dataclass
class SelectionAndWeightItem:
    sel: str = omegaconf.MISSING
    w: float = 1.
@dataclass
class RestraintWeight:
    weight: float = 1.0
@dataclass
class RestraintWeightAdaptive(RestraintWeight):
    adaptive_weight: float = 0.0
@dataclass
class RestraintWeights:
    bond: RestraintWeightAdaptive = field(default_factory=RestraintWeightAdaptive)
    angle: RestraintWeightAdaptive = field(default_factory=RestraintWeightAdaptive)
    tors: RestraintWeightAdaptive = field(default_factory=RestraintWeightAdaptive)
    chir: RestraintWeightAdaptive = field(default_factory=RestraintWeightAdaptive)
    plane: RestraintWeightAdaptive = field(default_factory=RestraintWeightAdaptive)
    vdw: RestraintWeightAdaptive = field(default_factory=lambda: RestraintWeightAdaptive(weight=2.0))
    ncs: RestraintWeight = field(default_factory=RestraintWeight)
    stack: RestraintWeight = field(default_factory=RestraintWeight)
@dataclass
class PairSelection:
    sel1: List[str] = field(default_factory=list)
    sel2: List[str] = field(default_factory=list)
@dataclass
class VdwExclusion:
    selections: List[str] = field(default_factory=list)
    pair_selections: List[PairSelection] = field(default_factory=list)
class FisherMode(str, Enum):
    diagonal = "diagonal"
    nondiag = "nondiag"
    nondiag_all = "nondiag_all"

@dataclass
class RefineConfig:
    atom_selection: Dict[str, SelectionConfig] = field(
        default_factory=lambda: {
            "xyz": SelectionConfig(include=["*"]),
            "adp": SelectionConfig(include=["*"]),
            "occ": SelectionConfig(),
            "dfrac": SelectionConfig(),
        },
        metadata={"help": "Configuration for atom selection during refinement"}
    )
    vdw_exclusion: VdwExclusion = field(default_factory=VdwExclusion)
    occ_groups: List[OccGroupItem] = field(default_factory=list)
    occ_group_constraints: List[OccGroupConstItem] = field(default_factory=list)
    occ_group_const_mu: float = 10
    occ_group_const_mu_update_factor: float = 1.1
    occ_group_const_mu_update_tol_rel: float = 0.25
    occ_group_const_mu_update_tol_abs: float = 0.01
    geom_weights: RestraintWeights = field(default_factory=RestraintWeights)
    local_geom_weights: List[SelectionAndWeightItem] = field(default_factory=list)
    local_adpr_weights: List[SelectionAndWeightItem] = field(default_factory=list)
    initialisation: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {
            "adp": {},
            "occ": {},
            "dfrac": {}
        },
        metadata={"help": ""}
    )
    fisher: FisherMode = FisherMode.nondiag
    min_b: float = 0.05
    write_trajectory: bool = False
    exte_files: List[str] = field(default_factory=list)

def load_config(yaml_file, args, refmackwds):
    cfg = omegaconf.OmegaConf.create({"refine": RefineConfig()})
    if yaml_file:
        conf = omegaconf.OmegaConf.load(yaml_file)
        try:
            cfg = omegaconf.OmegaConf.merge(cfg, conf)
        except omegaconf.errors.ValidationError as e:
            raise SystemExit(f"Error while parsing {yaml_file}.\n{e.msg}")
            
    # load from args
    rcfg = cfg.refine
    if getattr(args, "write_trajectory", False):
        rcfg.write_trajectory = True
    if getattr(args, "fix_xyz", False):
        rcfg.atom_selection.xyz.include = []
        rcfg.atom_selection.xyz.exclude = []
    if getattr(args, "adp", None) == "fix":
        rcfg.atom_selection.adp.include = []
        rcfg.atom_selection.adp.exclude = []
    if getattr(args, "refine_all_occ", False):
        rcfg.atom_selection.occ.include = ["*"]
        rcfg.atom_selection.occ.exclude = []
    if getattr(args, "refine_dfrac", False):
        rcfg.atom_selection.dfrac.include = ["*"] # or H?
        rcfg.atom_selection.dfrac.exclude = []
    if getattr(args, "adaptive_restraint", None) is not None:
        for name, coeffs in rcfg.geom_weights.items():
            if "adaptive_weight" in coeffs:
                coeffs.adaptive_weight = args.adaptive_restraint

    # load Refmac params (unfinished)
    if refmackwds is None:
        refmackwds = refmac_keywords.RefmacKeywords()

    if refmackwds.params.get("occu", {}).get("groups"):
        rgroups = refmackwds.params["occu"]["groups"]
        rconst = refmackwds.params["occu"].get("const", [])
        occ_grs = rcfg.occ_groups
        occ_cnst = rcfg.occ_group_constraints
        occ_incl = rcfg.atom_selection.occ.include
        for igr in rgroups:
            occ_grs.append(OccGroupItem(igr))
            for sel in rgroups[igr]:
                for chain in sel.get("chains", ["*"]):
                    if "resi_from" in sel and "resi_to" in sel:
                        resi = f"{sel['resi_from']}-{sel['resi_to']}"
                    else:
                        resi = sel.get("resi", "")
                    atom = sel.get("atom", "*")
                    alt = sel.get("alt", "")
                    if alt: alt = ":" + alt
                    selstr = f"//{chain}/{resi}/{atom}{alt}"
                    occ_grs[-1]["selections"].append(selstr)
                    #occ_incl.append(selstr) # to do this, GroupOccupancy needs to be removed
        for cmpl, ids in rconst:
            occ_cnst.append(OccGroupConstItem(ids, cmpl))
    for k in ("wbond", "wangle", "wtors", "wplane", "wchir", "wstack", "wvdw", "wncs"):
        if k in refmackwds.params:
            rcfg.geom_weights[k[1:]].weight = refmackwds.params[k]

    for exte_f in rcfg.exte_files:
        with open(exte_f, "r") as fp:
            # TODO validate json
            refmackwds.params["exte_blocks"][exte_f] = json.load(fp)
    
    logger.writeln("Config loaded")
    logger.writeln("--")
    logger.write(omegaconf.OmegaConf.to_yaml(cfg))
    logger.writeln("--")
    return cfg.refine
# load_config()

def iterate_selection(sel_str, st):
    sel = gemmi.Selection(sel_str)
    for model in sel.models(st):
        for chain in sel.chains(model):
            for residue in sel.residues(chain):
                for atom in sel.atoms(residue):
                    yield (model, chain, residue, atom)
# iterate_selection()

def RefineParams(st, refine_xyz=False, adp_mode=0, refine_occ=False,
                 refine_dfrac=False, use_q_b_mixed=True, cfg=None,
                 exclude_h_ll=True): # FIXME refine_dfrac/exclude_h_ll and cfg
    assert adp_mode in (0, 1, 2) # 0=fix, 1=iso, 2=aniso
    if refine_dfrac and not st[0].has_hydrogen():
        raise RuntimeError("Hydrogen must be present when deuterium fraction refinement is requested")
    ret = ext.RefineParams(use_aniso=(adp_mode == 2), use_q_b_mixed=use_q_b_mixed)
    ret.set_model(st[0])
    if cfg:
        # occupancy groups
        occ_groups = []
        group_ids = {}
        for occ_gr in cfg.occ_groups:
            occ_groups.append([])
            group_ids[occ_gr.id] = len(occ_groups) - 1
            for s in occ_gr.selections:
                nsel = 0
                for _, _, _, atom in iterate_selection(s, st):
                    occ_groups[-1].append(atom)
                    nsel += 1
                if nsel == 0:
                    logger.writeln(f"Warning: no atom found for the selection (group {occ_gr.id}): {s}")
        if any(len(x) == 0 for x in occ_groups):
            raise LookupError("The occ_groups field contains empty group(s). See above")
        ret.set_occ_groups(occ_groups)
        for o in cfg.occ_group_constraints:
            ret.occ_group_constraints.append((o.complete, [group_ids[x] for x in o.ids]))

        # selections
        sele = cfg.atom_selection
        ext.set_refine_flags(st[0],
                             sele.xyz.include, sele.xyz.exclude,
                             sele.adp.include, sele.adp.exclude,
                             sele.occ.include, sele.occ.exclude,
                             sele.dfrac.include, sele.dfrac.exclude)
        ret.set_params_from_flags()

        for t, p in ((Type.X, sele.xyz), (Type.B, sele.adp), (Type.Q, sele.occ)):
            for ex_sel in p.exclude_restraint:
                for _, _, _, atom in iterate_selection(ex_sel, st):
                    ret.add_geom_exclusion(atom.serial-1, t)

        for specs, weights in ((cfg.local_geom_weights, ret.geom_weights),
                               (cfg.local_adpr_weights, ret.adpr_weights)):
            for spec in specs:
                for _, _, _, atom in iterate_selection(spec.sel, st):
                    weights[atom.serial-1] = spec.w
        
        # vdw exclusion
        ret.set_vdw_exclusion([a.serial-1 for sel in cfg.vdw_exclusion.selections
                               for *_,a in iterate_selection(sel, st)],
                              [[[a.serial-1 for sel in psel.sel1 for *_,a in iterate_selection(sel, st)],
                                [a.serial-1 for sel in psel.sel2 for *_,a in iterate_selection(sel, st)]]
                               for psel in cfg.vdw_exclusion.pair_selections])
    else:
        ret.set_params(refine_xyz=refine_xyz, refine_adp=adp_mode > 0,
                       refine_occ=refine_occ, refine_dfrac=refine_dfrac)
    if exclude_h_ll:
        if refine_dfrac:
            for t in (Type.X, Type.B, Type.Q):
                if ret.is_refined(t):
                    ret.exclude_h_ll(t)
        else:
            ret.exclude_h_ll()

    logger.writeln("Number of refinement parameters:")
    df = pandas.DataFrame(ret.params_summary())
    logger.writeln(df.to_string() + "\n")
    return ret

class Geom:
    def __init__(self, st, topo, monlib, refine_params, cfg, adpr_w=1, occr_w=1, shake_rms=0,
                 refmackwds=None, unrestrained=False, use_nucleus=False,
                 ncslist=None):
        self.st = st
        self.params = refine_params
        self.lookup = {x.atom: x for x in self.st[0].all()}
        try:
            self.geom = ext.Geometry(self.st, self.params, monlib.ener_lib)
        except TypeError as e:
            raise SystemExit(f"An error occurred while creating the Geometry object:\n{e}\n\n"
                             "This likely indicates an installation issue. "
                             "Please verify that you have the correct version of gemmi installed and that both gemmi and servalcat were compiled in the same environment.")
        self.specs = utils.model.find_special_positions(self.st)
        #cs_count = len(self.st.find_spacegroup().operations())
        for atom, images, matp, mata in self.specs:
            #n_sym = len([x for x in images if x < cs_count]) + 1
            n_sym = len(images) + 1
            self.geom.specials.append(ext.Geometry.Special(atom, matp, mata, n_sym))
        self.adpr_w = adpr_w
        self.occr_w = occr_w
        self.unrestrained = unrestrained
        if shake_rms > 0:
            numpy.random.seed(0)
            utils.model.shake_structure(self.st, shake_rms, copy=False, specs=self.specs)
            #utils.fileio.write_model(self.st, "shaken", pdb=True, cif=True)
        self.use_nucleus = use_nucleus
        self.calc_kwds = {"use_nucleus": self.use_nucleus}
        if refmackwds is None:
            refmackwds = refmac_keywords.RefmacKeywords()
        for k in ("wbond", "wangle", "wtors", "wplane", "wchir", "wstack", "wvdw", "wncs"):
            if self.unrestrained:
                self.calc_kwds[k] = 0
            else:
                cfg_par = cfg.geom_weights[k[1:]]
                self.calc_kwds[k] = cfg_par.weight
                logger.writeln("setting geometry weight {}= {}".format(k, self.calc_kwds[k]))
                if "adaptive_weight" in cfg_par:
                    self.calc_kwds[f"{k}2"] = cfg_par.adaptive_weight
                    logger.writeln(f"setting geometry adaptive weight {k}={cfg_par.adaptive_weight}")
        inc_tors, exc_tors = utils.restraints.make_torsion_rules(refmackwds.params.get("restr", {}))
        rtors = utils.restraints.select_restrained_torsions(monlib, inc_tors, exc_tors)
        self.geom.mon_tors_names = rtors["monomer"]
        self.geom.link_tors_names = rtors["link"]
        self.group_occ = GroupOccupancy(self.st, refmackwds.params.get("occu"))
        if not self.unrestrained:
            self.geom.load_topo(topo)
        exte.read_external_restraints(refmackwds.params.get("exte_blocks", []), self.st, self.geom)
        self.geom.finalize_restraints()
        self.outlier_sigmas = dict(bond=5, cbond=5, angle=5, cangle=5,torsion=5, vdw=5, ncs=5, chir=5,
                                   plane=5, staca=5, stacd=5, per_atom=5, interval=5)
        self.parents = {}
        self.ncslist = ncslist
        self.const_ls, self.const_u = [], []
    # __init__()

    def set_h_parents(self):
        self.parents = {}
        for bond in self.geom.bonds:
            if bond.atoms[0].is_hydrogen():
                self.parents[bond.atoms[0]] = bond.atoms[1]
            elif bond.atoms[1].is_hydrogen():
                self.parents[bond.atoms[1]] = bond.atoms[0]
    # set_h_parents()

    def setup_target(self):
        self.geom.setup_target(self.params.is_refined(Type.Q))
    def setup_nonbonded(self, ns=None):
        skip_critical_dist = not self.params.is_refined(Type.X) or self.unrestrained
        self.geom.setup_nonbonded(skip_critical_dist=skip_critical_dist, ns=ns)
        if self.ncslist:
            self.geom.setup_ncsr(self.ncslist)
    def setup_occ_constraint(self, lambda_ini=0., u_ini=100.):
        self.const_ls = [lambda_ini for _ in self.params.occ_group_constraints]
        self.const_u = [u_ini for _ in self.params.occ_group_constraints]
    def calc(self, target_only):
        if self.params.is_refined(Type.X):
            return self.geom.calc(check_only=target_only, **self.calc_kwds)
        return 0
    def calc_adp_restraint(self, target_only):
        if self.params.is_refined(Type.B):
            return self.geom.calc_adp_restraint(target_only, self.adpr_w)
        return 0
    def calc_occ_restraint(self, target_only):
        if self.params.is_refined(Type.Q):
            return self.geom.calc_occ_restraint(target_only, self.occr_w)
        return 0
    def update_occ_consts(self, consts_prev, alpha=1.1, eta=0.25, tol=0.01):
        consts = self.params.occ_constraints()
        self.const_ls = [self.const_ls[i] - self.const_u[i] * consts[i]
                         for i in range(len(consts))]
        self.const_u = [u * (1 if abs(c) < max(tol, eta * abs(c_prev)) else alpha)
                        for u, c, c_prev in zip(self.const_u, consts, consts_prev)]
        return consts
    def calc_target(self, target_only):
        self.geom.clear_target()
        geom_x = self.calc(target_only) 
        geom_a = self.calc_adp_restraint(target_only)
        geom_q = self.calc_occ_restraint(target_only)
        geom_c = self.geom.calc_occ_constraint(target_only, self.const_ls, self.const_u)
        logger.writeln(" geom_x = {}".format(geom_x))
        logger.writeln(" geom_a = {}".format(geom_a))
        logger.writeln(" geom_q = {}".format(geom_q))
        logger.writeln(" geom_c = {}".format(geom_c))
        geom = geom_x + geom_a + geom_q + geom_c
        if not target_only:
            self.geom.spec_correction()
        return geom
        
    def show_model_stats(self, show_outliers=True):
        self.calc(True)
        self.calc_adp_restraint(True)
        self.calc_occ_restraint(True)
        ret = {"outliers": {}}
        if show_outliers:
            get_table = dict(bond=self.geom.reporting.get_bond_outliers,
                             cbond=self.geom.reporting.get_cbond_outliers,
                             angle=self.geom.reporting.get_angle_outliers,
                             cangle=self.geom.reporting.get_cangle_outliers,
                             torsion=self.geom.reporting.get_torsion_outliers,
                             chir=self.geom.reporting.get_chiral_outliers,
                             plane=self.geom.reporting.get_plane_outliers,
                             staca=self.geom.reporting.get_stacking_angle_outliers,
                             stacd=self.geom.reporting.get_stacking_dist_outliers,
                             vdw=self.geom.reporting.get_vdw_outliers,
                             interval=self.geom.reporting.get_interval_outliers,
                             #ncs=self.geom.reporting.get_ncsr_outliers, # not useful?
                             )
            labs = dict(bond="Bond distances",
                        cbond="Centroid distances",
                        angle="Bond angles",
                        cangle="Centroid angles",
                        torsion="Torsion angles",
                        chir="Chiral centres",
                        plane="Planar groups",
                        staca="Stacking plane angles",
                        stacd="Stacking plane distances",
                        vdw="VDW repulsions",
                        interval="Interval",
                        ncs="Local NCS restraints")

            def atomlabel(r, i):
                symstr = lambda idx, s: f" ({idx+1};{s[0]},{s[1]},{s[2]})"
                if type(r) in (ext.Geometry.CentroidBond, ext.Geometry.CentroidAngle):
                    ret = []
                    for ca in r.catoms[i]:
                        ret.append(str(self.lookup[ca.atom]))
                        if ca.sym:
                            ret[-1] += symstr(ca.sym.sym_idx, ca.sym.pbc_shift)
                    return ret

                ret = str(self.lookup[r.atoms[i]])
                if type(r) in (ext.Geometry.Bond, ext.Geometry.Interval, ext.Geometry.Vdw) and i > 0 and not r.same_asu():
                    return ret + symstr(r.sym_idx, r.pbc_shift)
                if type(r) is ext.Geometry.Angle and not r.same_asu(i): # always true if i==1
                    return ret + symstr(r.sym_idx_1 if i == 0 else r.sym_idx_2,
                                        r.pbc_shift_1 if i == 0 else r.pbc_shift_2)
                return ret
            
            for k in get_table:
                kwgs = {"min_z": self.outlier_sigmas[k]}
                if k == "bond": kwgs["use_nucleus"] = self.use_nucleus
                table = get_table[k](**kwgs)
                if table["z"]:
                    if "restr" in table:
                        tmp = {}
                        for i in range(3 if k in ("angle", "cangle") else 2): # only bond/angle/interval/vdw return restr
                            tmp[f"atom{i+1}"] = [atomlabel(r, i) for r in table["restr"]]
                        del table["restr"]
                        table = {**tmp, **table}
                    else:
                        for kk in table:
                            if kk.startswith(("atom", "plane", "1_atom", "2_atom")):
                                table[kk] = [str(self.lookup[x]) for x in table[kk]]
                    df = pandas.DataFrame(table)
                    df = df.reindex(df.z.abs().sort_values(ascending=False).index)
                    ret["outliers"][k] = df
                    if k == "bond":
                        df0 = df[df.type < 2].drop(columns=["type", "alpha"])
                        if len(df0.index) > 0:
                            logger.writeln(" *** {} outliers (Z >= {}) ***\n".format(labs[k], self.outlier_sigmas[k]))
                            logger.writeln(df0.to_string(float_format="{:.3f}".format, index=False) + "\n")
                        df0 = df[df.type == 2].drop(columns=["type"])
                        if len(df0.index) > 0:
                            logger.writeln(" *** External bond outliers (Z >= {}) ***\n".format(self.outlier_sigmas[k]))
                            logger.writeln(df0.to_string(float_format="{:.3f}".format, index=False) + "\n")
                    else:
                        logger.writeln(" *** {} outliers (Z >= {}) ***\n".format(labs[k], self.outlier_sigmas[k]))
                        logger.writeln(df.to_string(float_format="{:.3f}".format, index=False) + "\n")

        # Per-atom score
        if 0:
            peratom = self.geom.reporting.per_atom_score(len(self.atoms), self.use_nucleus, "mean")
            df = pandas.DataFrame(peratom)
            df.insert(0, "atom", [str(self.lookup[x]) for x in self.atoms])
            df = df[df["total"] >= self.outlier_sigmas["per_atom"]]
            if show_outliers and len(df.index) > 0:
                df.sort_values("total", ascending=False, inplace=True)
                ret["outliers"]["per_atom"] = df
                logger.writeln(" *** Per-atom violations (Z >= {}) ***\n".format(self.outlier_sigmas["per_atom"]))
                logger.writeln(df.to_string(float_format="{:.2f}".format, index=False) + "\n")

        df = pandas.DataFrame(self.geom.reporting.get_summary_table(self.use_nucleus))
        df["type"] = [format_restr_name(x) for x in df["type"]]
        df = df.rename(columns=GEOM_COLS).set_index("type").rename_axis(index=None)
        ret["summary"] = df
        logger.writeln(df.to_string(float_format="{:.3f}".format) + "\n")
        return ret

def show_binstats(df, cycle_number):
    forplot = []
    datalabs = [x for x in ("Mn(Io)", "Mn(Ic)", "Mn(Fo)", "Mn(Fc)") if x in df]
    rlabs = [x for x in df if x.startswith("R")]
    fsclabs = [x for x in df if x.startswith("fsc")]
    cclabs = [x for x in df if x.startswith("CC")]
    dlabs = [x for x in df if re.search("^D[0-9]*", x)]
    if datalabs: forplot.append(["Mean I/F vs. Resolution", datalabs])
    if "fsc_model" in df: forplot.append(["FSC", ["fsc_model"]])
    if rlabs: forplot.append(["R", rlabs])
    if fsclabs: forplot.append(["FSC", fsclabs])
    if cclabs: forplot.append(["CC", cclabs])
    if dlabs: forplot.append(["ML parameters - D", dlabs])
    if "S" in df: forplot.append(["ML parameters - Sigma", ["S"]])
    if "Cmpl" in df: forplot.append(["Data completeness", ["Cmpl"]])
    lstr = utils.make_loggraph_str(df, "Data stats in cycle {}".format(cycle_number), forplot,
                                   s2=1/df["d_min"]**2,
                                   float_format="{:.4f}".format)
    logger.writeln(lstr)
# show_binstats()

GEOM_COLS = {
    "n": "N restraints",
    "rmsd": "r.m.s.d.",
    "rmsz": "r.m.s.Z",
    "sigma": "Mn(sigma)",
}

RESTR_NAMES = {
    "bond": "Bond distances, non H",
    "bond_h": "Bond distances, H",
    "ext_dist": "External distances",
    "cbond": "Centroid distances",
    "angle": "Bond angles, non H",
    "angle_h": "Bond angles, H",
    "cangle": "Centroid angles",
    "chir": "Chiral centres",
    "plane": "Planar groups",
    "staca": "Stacking angles",
    "stacd": "Stacking distances",
    "vdw_angle": "VDW angle",
    "vdw_nbd": "VDW nonbonded",
    "vdw_tor": "VDW torsion",
    "vdw_hbond": "VDW hbond",
    "vdw_metal": "VDW metal",
    "vdw_dummy": "VDW dummy",
    "vdw_dumdum": "VDW dummy-dummy",
    "vdw_angle_sym": "VDW angle, symmetry",
    "vdw_nbd_sym": "VDW nonbonded, symmetry",
    "vdw_tor_sym": "VDW torsion, symmetry",
    "vdw_hbond_sym": "VDW hbond, symmetry",
    "vdw_metal_sym": "VDW metal, symmetry",
    "vdw_dummy_sym": "VDW dummy, symmetry",
    "vdw_dumdum_sym": "VDW dummy-dummy, symmetry",
    "interval": "Interval",
    "adp_bond": "B values (bond)",
    "adp_angle": "B values (angle)",
    "adp_other": "B values (others)",
    "occ_bond": "Occupancies (bond)",
    "occ_angle": "Occupancies (angle)",
    "occ_other": "Occupancies (others)",
}

def format_restr_name(key):
    if key in RESTR_NAMES:
        return RESTR_NAMES[key]
    if key.startswith("torsion_"):
        return "Torsion angles, period " + key[8:]
    if key.startswith("ncsr_"):
        return "ncsr local: group " + key[5:]
    return key
# format_restr_name()

def get_geom_stat(step_stats, col, restr, default=None):
    gsum = step_stats.get("geom", {}).get("summary")
    if gsum is None:
        return default
    col_key = GEOM_COLS.get(col, col)
    row_key = format_restr_name(restr)
    if col_key not in gsum:
        return default
    return gsum[col_key].get(row_key, default)
# get_geom_stat()

def convert_stats_to_dicts(stats):
    tmp = []
    for s in stats: # stats must be a list of dict
        tmp.append({})
        for k in s:
            if k == "geom":
                tmp[-1]["geom"] = {"summary": s["geom"]["summary"].to_dict()}
                for kk in s["geom"]["outliers"]:
                    tmp[-1]["geom"].setdefault("outliers", {})[kk] = s["geom"]["outliers"][kk].to_dict(orient="records")
            else:
                tmp[-1][k] = s[k]
    return tmp
# convert_stats_to_dicts()

def write_stats_json_safe(stats, json_out):
    tmp = convert_stats_to_dicts(stats)
    out_tmp = json_out + ".part"
    with open(out_tmp, "w") as ofs:
        json.dump(tmp, ofs, indent=2)
    for i in range(10):
        try:
            # On Windows, this fails when another process open the file
            os.replace(out_tmp, json_out)
            break
        except PermissionError:
            logger.writeln(f"{json_out} locked. retrying..")
            time.sleep(0.5)
    else:
        raise RuntimeError(f"Cannot write {json_out}")
    logger.writeln(f"Refinement statistics saved: {json_out}")
# write_stats_json_safe()

def print_h_options(h_change, h_present, refine_h, hout, geom_only):
    if not h_present:
        h_change = gemmi.HydrogenChange.Remove
    logger.writeln("Hydrogen related options")
    logger.write(" use in refinement{}: hydrogen atoms ".format("" if geom_only else "/map calculation"))
    logger.writeln({gemmi.HydrogenChange.ReAddButWater: "have been (re)generated",
                    gemmi.HydrogenChange.ReAdd:         "(including water) have been (re)generated",
                    gemmi.HydrogenChange.ReAddKnown:    "(except for rotatable) have been (re) generated",
                    gemmi.HydrogenChange.NoChange:      "from the input model have been retained",
                    gemmi.HydrogenChange.Remove:        "have either been removed or were not present"}[h_change])
    if h_present:
        logger.write(" target: hydrogen atoms will be ")
        if geom_only or not refine_h:
            logger.writeln("just optimized according to geometric restraints")
        else:
            logger.writeln("refined against experimental data")
    logger.writeln(" in output model: " + ("written" if hout and h_present else "not written"))
    logger.writeln("")
# print_hydrogen_options()

class GroupOccupancy:
    # TODO max may not be one. should check multiplicity
    def __init__(self, st, params):
        self.groups = []
        self.consts = []
        self.group_idxes = [0 for _ in range(st[0].count_atom_sites())]
        self.ncycle = 0
        if not params or not params.get("groups"):
            return
        logger.writeln("Occupancy groups:")
        atom_idxes = []
        for igr in params["groups"]:
            self.groups.append([]) # list of atoms
            n_curr = len(atom_idxes)
            for sel in params["groups"][igr]:
                sel_chains = sel.get("chains")
                sel_from = sel.get("resi_from")
                sel_to = sel.get("resi_to")
                sel_seq = sel.get("resi")
                sel_atom = sel.get("atom")
                sel_alt = sel.get("alt")
                for chain in st[0]:
                    if sel_chains and chain.name not in sel_chains:
                        continue
                    flag = False
                    for res in chain:
                        if sel_seq and res.seqid != sel_seq:
                            continue
                        if sel_from and res.seqid == sel_from:
                            flag = True
                        if sel_from and not flag:
                            continue
                        for atom in res:
                            if sel_atom and atom.name != sel_atom:
                                continue
                            if sel_alt and atom.altloc != sel_alt:
                                continue
                            atom_idxes.append(atom.serial-1)
                            self.groups[-1].append(atom)
                            self.group_idxes[atom.serial-1] = len(self.groups)
                        if sel_to and res.seqid == sel_to:
                            flag = False
            logger.writeln(" id= {} atoms= {}".format(igr, len(atom_idxes) - n_curr))

        igr_idxes = {igr:i for i, igr in enumerate(params["groups"])}
        self.consts = [(is_comp, [igr_idxes[g] for g in gids])
                       for is_comp, gids in params["const"]]
        self.ncycle = params.get("ncycle", 5)
        self.params = ext.RefineParams()
        self.params.set_model(st[0])
        self.params.set_params_selected(atom_idxes, refine_occ=True)
        self.params.exclude_h_ll() # should be reasonable
    # __init__()
    
    def constraint(self, x):
        # x: occupancy parameters
        ret = []
        for is_comp, ids in self.consts:
            x_sum = numpy.sum(x[ids])
            if is_comp or x_sum > 1:
                ret.append(x_sum - 1)
            else:
                ret.append(0.)
        return numpy.array(ret)
        
    def ensure_constraints(self):
        vals = []
        for atoms in self.groups:
            occ = numpy.mean([a.occ for a in atoms])
            occ = min(1, max(1e-3, occ))
            vals.append(occ)
        for is_comp, idxes in self.consts:
            sum_occ = sum(vals[i] for i in idxes)
            if not is_comp and sum_occ < 1:
                sum_occ = 1. # do nothing
            for i in idxes:
                logger.writeln("Imposing constraints: {} {}".format(vals[i], vals[i]/sum_occ))
                vals[i] /= sum_occ
        for occ, atoms in zip(vals, self.groups):
            for a in atoms: a.occ = occ
        
    def get_x(self):
        return numpy.array([atoms[0].occ for atoms in self.groups])

    def set_x(self, x):
        for p, atoms in zip(x, self.groups):
            for a in atoms:
                a.occ = p
                #a.occ = max(1, min(1e-3, p))

    def target(self, x, ll, ls, u):
        self.set_x(x)
        ll.update_fc()
        c = self.constraint(x)
        f = ll.calc_target() - numpy.dot(ls, c) + 0.5 * u * numpy.sum(c**2)
        return f
    
    def grad(self, x, ll, ls, u, ns=None):
        c = self.constraint(x)
        ll.calc_grad(self.params, specs=None, ns=ns)
        #print("grad=", ll.ll.vn)
        #print("diag=", ll.ll.am)
        assert len(ll.ll.vn) == len(ll.ll.am)
        vn = []
        diag = []
        atom_to_param = self.params.atom_to_param(Type.Q)
        for atoms in self.groups: # idxes
            idxes = [atom_to_param[a.serial-1] for a in atoms if not self.params.is_excluded_ll(a.serial-1, Type.Q)]
            vn.append(numpy.sum(numpy.array(ll.ll.vn)[idxes]))
            diag.append(numpy.sum(numpy.array(ll.ll.am)[idxes]))
        vn, diag = numpy.array(vn), numpy.array(diag)
        for i, (is_comp, idxes) in enumerate(self.consts):
            dcdx = numpy.zeros(len(self.groups))
            dcdx[idxes] = 1.
            if is_comp or c[i] != 0:
                vn -= (ls[i] - u * c[i]) * dcdx
            diag += u * dcdx**2

        return vn, diag
        
    def refine(self, ll, alpha=1.1, ns=None):
        # Refinement of grouped occupancies using augmented Lagrangian
        # f(x) = LL(x) - sum_j (lambda_j c_j(x)) + u/2 sum_j (c_j(x))^2
        # with c_j(x) = 0 constraints
        if not self.groups:
            return
        logger.writeln("\n== Group occupancy refinement ==")
        self.ensure_constraints() # make sure constrained groups have the same occupancies.
        ls = 0 * numpy.ones(len(self.consts)) # Lagrange multiplier
        u = 10000. # penalty parameter. in Refmac 1/0.01**2
        x0 = self.get_x()
        #logger.writeln("  parameters: {}".format(len(x0)))
        f0 = self.target(x0, ll, ls, u)
        ret = []
        for cyc in range(self.ncycle):
            ret.append({"Ncyc": cyc+1, "f0": f0})
            logger.writeln("occ_{}_f0= {:.4e}".format(cyc, f0))
            vn, diag = self.grad(x0, ll, ls, u, ns=ns)
            #diag0 = diag.copy()
            diag[diag < 1e-6] = 1.
            dx = -vn / diag
            #logger.writeln(f"debug {cyc=} {dx=} {vn=} {diag=} {diag0=}")
            if 0:
                ofs = open("debug.dat", "w")
                for scale in (-1, -0.5, 0, 0.1, 0.2, 0.3, 0.4, 0.5, 1, 2):
                    self.set_x(x0 + scale * dx)
                    ll.update_fc()
                    c = self.constraint(x0 + dx)
                    f = ll.calc_target() + numpy.dot(ls, c) + 0.5 * u * numpy.sum(c**2)
                    ofs.write("{} {}\n".format(scale, f))
                ofs.close()
                import scipy.optimize
                print(scipy.optimize.line_search(f=lambda x: self.target(x, ll, ls, u),
                                                 myfprime= lambda x: self.grad(ll, ls, u)[0],
                                                 xk= x0,
                                                 pk= dx))
                quit()

            scale = 1
            for i in range(3):
                scale = 1/2**i
                f1 = self.target(x0 + dx * scale, ll, ls, u)
                logger.writeln("occ_{}_f1, {}= {:.4e}".format(cyc, i, f1))
                if f1 < f0: break
            else:
                logger.writeln("WARNING: function not minimised")
                #self.set_x(x0) # Refmac accepts it even when function increases
            c = self.constraint(x0 + dx * scale)
            ret[-1]["f1"] = f1
            ret[-1]["shift_scale"] = scale
            f0 = f1
            x0 = x0 + dx * scale
            ls -= u * c
            u = alpha * u
            ret[-1]["const_viol"] = list(c)
            ret[-1]["lambda_new"] = list(ls)
        self.ensure_constraints()
        ll.update_fc()
        f = ll.calc_target()
        logger.writeln("final -LL= {}".format(f))
        return ret


class Refine:
    max_shift_xyz = 0.8
    max_shift_b = 30.0
    max_shift_occ = 0.5
    max_shift_dfrac = 0.5

    def __init__(self, st, geom, cfg, refine_params, ll=None, unrestrained=False):
        assert geom is not None
        self.st = st # clone()?
        self.st_traj = None
        self.params = refine_params
        self.geom = geom
        self.ll = ll
        self.ns = None
        self.gamma = 0
        self.unrestrained = unrestrained
        self.prev_shift = None
        self._last_target_parts = (0.0, 0.0)
        self._last_shift_stats = {}
        self._last_cycle_stats = {}
        self.target_bond_rmsz_range = None
        #self.h_inherit_parent_adp = self.params.is_refined(Type.B) and not self.refine_h and self.st[0].has_hydrogen()
        #if self.h_inherit_parent_adp:
        #    self.geom.set_h_parents()
        self.cfg = cfg
        self._occ_const_clusters = self._build_occ_const_clusters()
        if self.cfg.write_trajectory:
            self.st_traj = self.st.clone()
            self.st_traj[-1].num = 0
        assert self.geom.group_occ.groups or self.params.n_params() > 0
    # __init__()

    def _build_occ_const_clusters(self):
        if not self.params.is_refined(Type.Q) or not self.params.occ_group_constraints:
            return []
        clusters = []
        if self.cfg is not None and getattr(self.cfg, "occ_group_constraints", None):
            atp_q = self.params.atom_to_param(Type.Q)
            group_to_param = {}
            for occ_gr in self.cfg.occ_groups:
                p_idx = -1
                for s in occ_gr.selections:
                    for _, _, _, atom in iterate_selection(s, self.st):
                        p = atp_q[atom.serial - 1]
                        if p >= 0:
                            p_idx = p
                            break
                    if p_idx >= 0:
                        break
                if p_idx >= 0:
                    group_to_param[occ_gr.id] = p_idx
            adj = {}
            for con in self.cfg.occ_group_constraints:
                ps = [group_to_param[gid] for gid in con.ids if gid in group_to_param]
                for p in ps:
                    adj.setdefault(p, set()).update(ps)
            visited = set()
            for p in adj:
                if p in visited:
                    continue
                comp = []
                stack = [p]
                visited.add(p)
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nxt in adj[cur]:
                        if nxt not in visited:
                            visited.add(nxt)
                            stack.append(nxt)
                if len(comp) > 1:
                    clusters.append(numpy.array(sorted(comp), dtype=int))
        if not clusters and self.params.n_refined_atoms(Type.Q) > 1:
            clusters.append(numpy.arange(self.params.n_refined_atoms(Type.Q), dtype=int))
        return clusters
    
    def print_weights(self): # TODO unfinished
        logger.writeln("Geometry weights")
        g = self.geom.geom
        if self.params.is_refined(Type.B):
            logger.writeln(" ADP restraints")
            logger.writeln("  weight: {}".format(self.geom.adpr_w))
            logger.writeln("  mode: {}".format(g.adpr_mode))
            if g.adpr_mode == "diff":
                logger.writeln("  sigmas: {}".format(" ".join("{:.2f}".format(x) for x in g.adpr_diff_sigs)))
            elif g.adpr_mode == "kldiv":
                logger.writeln("  sigmas: {}".format(" ".join("{:.2f}".format(x) for x in g.adpr_kl_sigs)))
            else:
                raise LookupError("unknown adpr_mode")
        if self.params.is_refined(Type.Q):
            logger.writeln(" Occupancy restraints")
            logger.writeln("  weight: {}".format(self.geom.occr_w))

    def shift_stats(self, dx):
        def _fin(v):
            return float(v) if v is not None and numpy.isfinite(v) else None
        out = {}
        dxx = dx[self.params.vec_selection(Type.X)]
        if len(dxx) > 0:
            r = numpy.linalg.norm(dxx.reshape(-1, 3), axis=1)
            out["rms_dxyz"] = _fin(numpy.sqrt(numpy.mean(r**2)))
            out["max_dxyz"] = _fin(numpy.max(r))
        dxb = dx[self.params.vec_selection(Type.B)]
        if len(dxb) > 0:
            if self.params.aniso:
                b6 = dxb.reshape(-1, 6)
                s = numpy.sqrt((b6[:, 0]**2 + b6[:, 1]**2 + b6[:, 2]**2
                                + 2.0 * (b6[:, 3]**2 + b6[:, 4]**2 + b6[:, 5]**2)) / 3.0)
            else:
                s = numpy.abs(dxb)
            out["rms_dB"] = _fin(numpy.sqrt(numpy.mean(s**2)))
            out["max_dB"] = _fin(numpy.max(s))
        dxq = dx[self.params.vec_selection(Type.Q)]
        if len(dxq) > 0:
            q = numpy.abs(dxq)
            out["rms_docc"] = _fin(numpy.sqrt(numpy.mean(q**2)))
            out["max_docc"] = _fin(numpy.max(q))
        dxd = dx[self.params.vec_selection(Type.D)]
        if len(dxd) > 0:
            d = numpy.abs(dxd)
            out["rms_ddfrac"] = _fin(numpy.sqrt(numpy.mean(d**2)))
            out["max_ddfrac"] = _fin(numpy.max(d))
        return out

    def scale_shifts(self, dx, scale=1.0):
        def _fin(v):
            return float(v) if v is not None and numpy.isfinite(v) else None
        dx = numpy.array(dx, dtype=numpy.float64, copy=True)
        raw = self.shift_stats(dx)
        sstats = {f"{k}_raw": v for k, v in raw.items()}

        dxx = dx[self.params.vec_selection(Type.X)]
        if len(dxx) > 0:
            dxx_3 = dxx.reshape(-1, 3)
            r = numpy.linalg.norm(dxx_3, axis=1)
            sstats["p99_dxyz_raw"] = _fin(numpy.percentile(r, 99))
            imax_x = int(numpy.argmax(r))
            atom_x = self.params.atoms[self.params.param_to_atom(Type.X)[imax_x]]
            cra_x = self.geom.lookup.get(atom_x)
            sstats["max_dxyz_atom_b"] = _fin(atom_x.b_iso)
            sstats["max_dxyz_atom_occ"] = _fin(atom_x.occ)
            sstats["max_dxyz_is_water"] = bool(cra_x.residue.is_water()) if cra_x is not None else False
            over = r > self.max_shift_xyz
            sstats["n_capped_dxyz"] = int(numpy.sum(over))
            if sstats["n_capped_dxyz"] > 0:
                dxx_3[over] *= (self.max_shift_xyz / r[over])[:, None]

        dxb = dx[self.params.vec_selection(Type.B)]
        if len(dxb) > 0:
            if self.params.aniso:
                b6 = dxb.reshape(-1, 6)
                s = numpy.sqrt((b6[:, 0]**2 + b6[:, 1]**2 + b6[:, 2]**2
                                + 2.0 * (b6[:, 3]**2 + b6[:, 4]**2 + b6[:, 5]**2)) / 3.0)
                over = s > self.max_shift_b
                sstats["n_capped_dB"] = int(numpy.sum(over))
                if sstats["n_capped_dB"] > 0:
                    b6[over] *= (self.max_shift_b / s[over])[:, None]
            else:
                s = numpy.abs(dxb)
                over = s > self.max_shift_b
                sstats["n_capped_dB"] = int(numpy.sum(over))
                if sstats["n_capped_dB"] > 0:
                    dxb[over] *= self.max_shift_b / s[over]
            sstats["p99_dB_raw"] = _fin(numpy.percentile(s, 99))
            imax_b = int(numpy.argmax(s))
            atom_b = self.params.atoms[self.params.param_to_atom(Type.B)[imax_b]]
            cra_b = self.geom.lookup.get(atom_b)
            sstats["max_dB_atom_b"] = _fin(atom_b.b_iso)
            sstats["max_dB_atom_occ"] = _fin(atom_b.occ)
            sstats["max_dB_is_water"] = bool(cra_b.residue.is_water()) if cra_b is not None else False

        dxq = dx[self.params.vec_selection(Type.Q)]
        if len(dxq) > 0:
            n_cap_q = 0
            in_cluster = numpy.zeros(len(dxq), dtype=bool)
            for cl in self._occ_const_clusters:
                in_cluster[cl] = True
                q_cl = numpy.abs(dxq[cl])
                m = float(numpy.max(q_cl))
                if m > self.max_shift_occ:
                    n_cap_q += int(numpy.sum(q_cl > self.max_shift_occ))
                    dxq[cl] *= self.max_shift_occ / m
            q_rem = numpy.abs(dxq)
            over = (~in_cluster) & (q_rem > self.max_shift_occ)
            n_cap_q += int(numpy.sum(over))
            if numpy.any(over):
                dxq[over] *= self.max_shift_occ / q_rem[over]
            sstats["n_capped_docc"] = n_cap_q

        dxd = dx[self.params.vec_selection(Type.D)]
        if len(dxd) > 0:
            d = numpy.abs(dxd)
            over = d > self.max_shift_dfrac
            sstats["n_capped_ddfrac"] = int(numpy.sum(over))
            if sstats["n_capped_ddfrac"] > 0:
                dxd[over] *= self.max_shift_dfrac / d[over]

        if scale != 1.0:
            dx *= scale
        self._last_shift_stats = sstats
        return dx

    def update_neighbor_search(self):
        self.ns = gemmi.NeighborSearch(self.st, 4.).populate()

    def set_x(self, x):
        self.params.set_x(x, min_b=self.cfg.min_b)
        max_occ = {}
        if self.params.is_refined(Type.Q) and self.geom.specs:
            max_occ = {atom: 1./(len(images)+1) for atom, images, _, _ in self.geom.specs}
        for a in self.params.atoms:
            a.occ = min(max_occ.get(a, 1), max(0, a.occ))
        # Copy B of hydrogen from parent
        #if self.h_inherit_parent_adp:
        #    for h in self.geom.parents:
        #        p = self.geom.parents[h]
        #        h.b_iso = p.b_iso
        #        h.aniso = p.aniso

        if self.ll is not None:
            self.ll.update_fc()

        need_ns = self.ns is None or self.params.is_refined(Type.X)
        need_nonbonded = need_ns or self.params.is_refined(Type.Q)
        if need_ns:
            self.update_neighbor_search()
        if need_nonbonded:
            self.geom.setup_nonbonded(ns=self.ns)
            self.geom.setup_target()
            logger.writeln("vdws = {}".format(len(self.geom.geom.vdws)))
            logger.writeln(f"atoms = {len(self.params.atoms)}")
            logger.writeln(f"pairs = {self.geom.geom.target.n_pairs()}")

    def get_x(self):
        return numpy.array(self.params.get_x())
    
    #@profile
    def calc_target(self, w=1, target_only=False):
        geom = self.geom.calc_target(target_only)
        if self.ll is not None:
            ll = self.ll.calc_target()
            logger.writeln(" ll= {}".format(ll))
            if not target_only:
                if self.ns is None:
                    self.update_neighbor_search()
                self.ll.calc_grad(self.params, self.geom.geom.specials, ns=self.ns)
        else:
            ll = 0

        self._last_target_parts = (float(ll), float(geom))
        f =  w * ll + geom
        return f

    #@profile
    def run_cycle(self, weight=1):
        if 0: # test of grad
            self.ll.update_fc()
            x0 = self.get_x()
            f0,ader,_ = self.calc_target(weight)
            i = 1
            for e in 1e-1,1e-2,1e-3, 1e-4, 1e-5:
                x1 = numpy.copy(x0)
                x1[i] += e
                self.set_x(x1)
                self.ll.update_fc()
                f1,_,_ = self.calc_target(weight, target_only=True)
                nder = (f1 - f0) / e
                print("e=", e)
                print("NUM DER=", nder)
                print("ANA DER=", ader[i])
                print("ratio=", nder/ader[i])
            quit()

        def _fin(v):
            return float(v) if v is not None and numpy.isfinite(v) else None

        t_t0 = time.perf_counter()
        f0 = self.calc_target(weight)
        ll0, geom0 = self._last_target_parts
        t_grad_fisher = time.perf_counter() - t_t0
        x0 = self.get_x()
        logger.writeln("f0= {:.4e}".format(f0))
        if 0:
            logger.writeln(f"geom_vec=\n{self.geom.geom.target.vn}")
            logger.writeln(f"geom_mat=\n{self.geom.geom.target.am_spmat}")
            logger.writeln(f"  ll_vec=\n{self.ll.ll.vn}")
            logger.writeln(f"  ll_mat=\n{self.ll.ll.fisher_spmat}")
        t_cg0 = time.perf_counter()
        cg_info = {}
        if 1:
            cgsolver = ext.CgSolve(self.geom.geom.target, None if self.ll is None else self.ll.ll)
            cgsolver.gamma = self.gamma
            dx = cgsolver.solve(weight, logger, False)
            self.gamma = cgsolver.gamma
            cg_info = dict(cgsolver.stats)
        else:
            logger.writeln("using cgsolve in py")
            am = self.geom.geom.target.am_spmat
            vn = numpy.array(self.geom.geom.target.vn)
            if self.ll is not None:
                am += self.ll.ll.fisher_spmat * weight
                vn += numpy.array(self.ll.ll.vn) * weight
            diag = am.diagonal()
            diag[diag<=0] = 1.
            diag = numpy.sqrt(diag)
            rdiag = 1./diag # sk
            M = scipy.sparse.diags(rdiag)
            gamma_in = float(self.gamma)
            dx, self.gamma = cgsolve.cgsolve_rm(A=am, v=vn, M=M, gamma=self.gamma)
            cg_info = {"gamma_in": gamma_in, "gamma_out": float(self.gamma)}
        t_cg = time.perf_counter() - t_cg0
        f_mode = getattr(self.ll, "fisher", None) if self.ll is not None else None
        cg_info["fisher_mode"] = f_mode.value if isinstance(f_mode, Enum) else f_mode
        cg_info["d_max_active"] = float(self.ll.ll.d_max_active) if (self.ll is not None and self.ll.ll is not None) else 0.0
        cg_info["time_grad_fisher_sec"] = round(t_grad_fisher, 6)
        cg_info["time_cg_sec"] = round(t_cg, 6)

        if 0: # to check hessian scale
            with open("minimise_line.dat", "w") as ofs:
                ofs.write("s f\n")
                for s in numpy.arange(-2, 2, 0.1):
                    dx2 = self.scale_shifts(dx, s)
                    self.set_x(x0 + dx2)
                    fval = self.calc_target(weight, target_only=True)
                    ofs.write("{} {}\n".format(s, fval))
            quit()

        n_vdws_0 = len(self.geom.geom.vdws)
        grad_geom = numpy.array(self.geom.geom.target.vn, copy=True)
        grad_ll = weight * numpy.array(self.ll.ll.vn) if self.ll is not None else None
        grad0 = grad_geom + grad_ll if grad_ll is not None else grad_geom

        dx_arr = numpy.asarray(dx, dtype=numpy.float64)
        dg0_raw = _fin(-numpy.dot(grad0, dx_arr))
        dx_capped = self.scale_shifts(dx_arr, 1.0)
        raw_shift_stats = dict(self._last_shift_stats)
        dg0_base = -float(numpy.dot(grad0, dx_capped))
        fallback_uniform_cap = False
        if dg0_base >= 0.0 and float(numpy.dot(grad0, dx_arr)) > 0.0:
            fallback_uniform_cap = True
            ratios = [1.0]
            for rk, lim in (("max_dxyz_raw", self.max_shift_xyz),
                            ("max_dB_raw", self.max_shift_b),
                            ("max_docc_raw", self.max_shift_occ),
                            ("max_ddfrac_raw", self.max_shift_dfrac)):
                if raw_shift_stats.get(rk) and raw_shift_stats[rk] > lim:
                    ratios.append(raw_shift_stats[rk] / lim)
            dx_capped = dx_arr / max(ratios)
            dg0_base = -float(numpy.dot(grad0, dx_capped))

        ndx_raw = float(numpy.linalg.norm(dx_arr))
        ndx_cap = float(numpy.linalg.norm(dx_capped))
        cos_cap_raw = _fin(numpy.dot(dx_arr, dx_capped) / (ndx_raw * ndx_cap)) if (ndx_raw > 0 and ndx_cap > 0) else None
        dg0_geom_full = _fin(-numpy.dot(grad_geom, dx_capped))
        dg0_ll_full = _fin(-numpy.dot(grad_ll, dx_capped)) if grad_ll is not None else None
        sel_x = self.params.vec_selection(Type.X)
        sel_b = self.params.vec_selection(Type.B)
        dg0_dxyz_full = _fin(-numpy.dot(grad0[sel_x], dx_capped[sel_x])) if len(dx_capped[sel_x]) > 0 else None
        dg0_dB_full = _fin(-numpy.dot(grad0[sel_b], dx_capped[sel_b])) if len(dx_capped[sel_b]) > 0 else None

        t_ls0 = time.perf_counter()
        ret = True # success
        shift_scale = 1.0
        n_backtrack = 0
        n_target_evals = 0
        quad_interp_tried = False
        quad_interp_accepted = False
        alpha_q_val = None
        fq_val = None
        f1_full = None
        ll1_full = None
        geom1_full = None
        n_vdws_full = None
        dg0_full = _fin(dg0_base)

        for i in range(3):
            shift_scale = 1 / 2**i
            dx2 = shift_scale * dx_capped
            dg0 = shift_scale * dg0_base
            self.set_x(x0 - dx2)
            f1 = self.calc_target(weight, target_only=True)
            ll1, geom1 = self._last_target_parts
            n_target_evals += 1
            if i == 0:
                f1_full = _fin(f1)
                ll1_full = _fin(ll1)
                geom1_full = _fin(geom1)
                n_vdws_full = int(len(self.geom.geom.vdws))
            logger.writeln("f1, {}= {:.4e}".format(i, f1))
            if i == 0 and self.ll is not None and dg0 < 0 and f1 < f0 and (f1 - f0) > 0.30 * dg0:
                denom = 2.0 * (f1 - f0 - dg0)
                if denom > 0:
                    quad_interp_tried = True
                    alpha_q = float(numpy.clip(-dg0 / denom, 0.25, 0.75))
                    alpha_q_val = _fin(alpha_q)
                    dx_q = alpha_q * dx_capped
                    self.set_x(x0 - dx_q)
                    fq = self.calc_target(weight, target_only=True)
                    ll_q, geom_q = self._last_target_parts
                    n_target_evals += 1
                    fq_val = _fin(fq)
                    logger.writeln("f1, q({:.2f})= {:.4e}".format(alpha_q, fq))
                    if fq < f1:
                        quad_interp_accepted = True
                        shift_scale = alpha_q
                        dx2 = dx_q
                        f1 = fq
                        ll1, geom1 = ll_q, geom_q
                    else:
                        self.set_x(x0 - dx2)
            if f1 < f0:
                n_backtrack = i
                break
        else:
            ret = False
            n_backtrack = 3
            logger.writeln("WARNING: function not minimised")
            #self.set_x(x0) # Refmac accepts it even when function increases

        cg_info["time_linesearch_sec"] = round(time.perf_counter() - t_ls0, 6)
        acc_shift_stats = self.shift_stats(dx2)
        prev_cc_stats = {}
        if len(dx2[sel_x]) > 0:
            if self.prev_shift is not None:
                u, v = self.prev_shift[sel_x], dx2[sel_x]
                nu, nv = numpy.linalg.norm(u), numpy.linalg.norm(v)
                prev_cc_stats["cc_prev_dxyz"] = _fin(numpy.dot(u, v) / (nu * nv)) if (nu > 0 and nv > 0) else None
            else:
                prev_cc_stats["cc_prev_dxyz"] = None
        min_b_stats = {}
        if len(dx2[sel_b]) > 0:
            def _count_min_b(b_new_vec, min_b=self.cfg.min_b):
                if self.params.aniso:
                    b6 = b_new_vec.reshape(-1, 6)
                    m = numpy.empty((len(b6), 3, 3), dtype=numpy.float64)
                    m[:, 0, 0], m[:, 1, 1], m[:, 2, 2] = b6[:, 0], b6[:, 1], b6[:, 2]
                    m[:, 0, 1] = m[:, 1, 0] = b6[:, 3]
                    m[:, 0, 2] = m[:, 2, 0] = b6[:, 4]
                    m[:, 1, 2] = m[:, 2, 1] = b6[:, 5]
                    return int(numpy.sum(numpy.linalg.eigvalsh(m)[:, 0] < min_b))
                return int(numpy.sum(b_new_vec < min_b))
            min_b_stats["n_b_hit_min_full"] = _count_min_b(x0[sel_b] - dx_capped[sel_b])
            min_b_stats["n_b_hit_min"] = _count_min_b(x0[sel_b] - dx2[sel_b])
            if self.prev_shift is not None:
                u, v = self.prev_shift[sel_b], dx2[sel_b]
                if self.params.aniso:
                    w6 = numpy.tile([1.0, 1.0, 1.0, 2.0, 2.0, 2.0], len(u) // 6)
                    nu = numpy.sqrt(numpy.sum(w6 * u * u))
                    nv = numpy.sqrt(numpy.sum(w6 * v * v))
                    prev_cc_stats["cc_prev_dB"] = _fin(numpy.sum(w6 * u * v) / (nu * nv)) if (nu > 0 and nv > 0) else None
                else:
                    nu, nv = numpy.linalg.norm(u), numpy.linalg.norm(v)
                    prev_cc_stats["cc_prev_dB"] = _fin(numpy.dot(u, v) / (nu * nv)) if (nu > 0 and nv > 0) else None
            else:
                prev_cc_stats["cc_prev_dB"] = None

        for tag in ("dxyz", "dB", "docc", "ddfrac"):
            if f"rms_{tag}" in acc_shift_stats:
                ncap = raw_shift_stats.get(f"n_capped_{tag}", 0)
                extra = f" (raw max= {raw_shift_stats[f'max_{tag}_raw']:.4f}, capped= {ncap})" if ncap > 0 else ""
                logger.writeln(
                    f"shift {tag:6s}: rms= {acc_shift_stats[f'rms_{tag}']:.4f} "
                    f"max= {acc_shift_stats[f'max_{tag}']:.4f}{extra}"
                )

        actual_over_pred_full = (
            _fin((f1_full - f0) / dg0_full)
            if (f1_full is not None and dg0_full is not None and dg0_full != 0.0)
            else None
        )
        step_info = {
            "f0": _fin(f0),
            "f1_full": f1_full,
            "fval": _fin(f1),
            "ll0": _fin(ll0),
            "ll1_full": ll1_full,
            "ll1": _fin(ll1),
            "geom0": _fin(geom0),
            "geom1_full": geom1_full,
            "geom1": _fin(geom1),
            "dg0_raw": dg0_raw,
            "dg0_full": dg0_full,
            "dg0_ll_full": dg0_ll_full,
            "dg0_geom_full": dg0_geom_full,
            "dg0_dxyz_full": dg0_dxyz_full,
            "dg0_dB_full": dg0_dB_full,
            "cos_cap_raw": cos_cap_raw,
            "fallback_uniform_cap": bool(fallback_uniform_cap),
            "actual_over_pred_full": actual_over_pred_full,
            "n_vdws_0": int(n_vdws_0),
            "n_vdws_full": n_vdws_full,
            "n_vdws_1": int(len(self.geom.geom.vdws)),
            "shift_scale": float(shift_scale),
            "backtracked": bool(shift_scale < 1.0 or not ret),
            "n_backtrack": int(n_backtrack),
            "quad_interp_tried": bool(quad_interp_tried),
            "quad_interp_accepted": bool(quad_interp_accepted),
            "alpha_q": alpha_q_val,
            "fq": fq_val,
            "n_target_evals": int(n_target_evals),
            **acc_shift_stats,
            **raw_shift_stats,
            **min_b_stats,
            **prev_cc_stats,
        }
        self._last_cycle_stats = {"step": step_info, "cg": cg_info}
        self.prev_shift = dx2
        return ret, shift_scale, f1

    def run_cycles(self, ncycles, weight=1, weight_adjust=False, debug=False,
                   weight_adjust_bond_rmsz_range=(0.5, 1.), stats_json_out=None,
                   weight_adjust_max_angle_rmsz=1.2):
        self.print_weights()
        stats = [{"Ncyc": 0}]
        self.params.ensure_occ_constraints()
        self.update_neighbor_search()
        self.geom.setup_nonbonded(ns=self.ns)
        self.geom.setup_target()
        self.geom.setup_occ_constraint(u_ini=self.cfg.occ_group_const_mu)
        logger.writeln("vdws = {}".format(len(self.geom.geom.vdws)))
        logger.writeln(f"atoms = {len(self.params.atoms)}")
        logger.writeln(f"pairs = {self.geom.geom.target.n_pairs()}")
        stats[-1]["geom"] = self.geom.show_model_stats(show_outliers=True)
        if self.params.occ_group_constraints:
            stats[-1]["occ_const"] = {"lambda": self.geom.const_ls,
                                      "mu": self.geom.const_u,
                                      "violation": self.params.occ_constraints(),
                                      "occ": self.params.constrained_occ_values()
                                      }
        if self.ll is not None:
            self.ll.update_fc()
            self.ll.overall_scale(min_b=self.cfg.min_b)
            if callable(weight_adjust_bond_rmsz_range):
                weight_adjust_bond_rmsz_range = weight_adjust_bond_rmsz_range()
            self.ll.update_ml_params()
            self.ll.prepare_target()
            llstats = self.ll.calc_stats(bin_stats=True)
            stats[-1]["data"] = {"summary": llstats["summary"],
                                 "binned": llstats["bin_stats"].to_dict(orient="records"),
                                 "ml": llstats["ml"].to_dict(orient="records")}
            if "twin_alpha" in llstats:
                stats[-1]["twin_alpha"] = llstats["twin_alpha"]
            show_binstats(llstats["bin_stats"], 0)
        elif callable(weight_adjust_bond_rmsz_range):
            weight_adjust_bond_rmsz_range = weight_adjust_bond_rmsz_range()
        self.target_bond_rmsz_range = weight_adjust_bond_rmsz_range
        if self.params.is_refined(Type.B):
            utils.model.adp_analysis(self.st)
        if stats_json_out:
            write_stats_json_safe(stats, stats_json_out)
        occ_refine_flag = self.ll is not None and self.geom.group_occ.groups and self.geom.group_occ.ncycle > 0
        z_bond_floor_est = 0.0
        z_ang_floor_est = 0.0
        z_bond_ceil_est = float("inf")

        for i in range(ncycles):
            logger.writeln("\n====== CYCLE {:2d} ======\n".format(i+1))
            logger.writeln(f" weight = {weight:.4e}")
            if self.params.is_refined_any():
                is_ok, shift_scale, fval = self.run_cycle(weight=weight)
                stats.append({"Ncyc": len(stats), "shift_scale": shift_scale, "fval": fval, "fval_decreased": is_ok,
                              "weight": weight, **self._last_cycle_stats})
            elif occ_refine_flag:
                stats.append({"Ncyc": len(stats)})
            if occ_refine_flag:
                stats[-1]["occ_refine"] = self.geom.group_occ.refine(self.ll, ns=self.ns)
                self.geom.setup_nonbonded(ns=self.ns)
                self.geom.setup_target()
            if debug: utils.fileio.write_model(self.st, "refined_{:02d}".format(i+1), pdb=True)#, cif=True)
            stats[-1]["geom"] = self.geom.show_model_stats(show_outliers=(i==ncycles-1))
            if self.params.occ_group_constraints:
                viols = self.geom.update_occ_consts(consts_prev=stats[-2]["occ_const"]["violation"],
                                                    alpha=self.cfg.occ_group_const_mu_update_factor,
                                                    eta=self.cfg.occ_group_const_mu_update_tol_rel,
                                                    tol=self.cfg.occ_group_const_mu_update_tol_abs)
                stats[-1]["occ_const"] = {"lambda": self.geom.const_ls,
                                          "mu": self.geom.const_u,
                                          "violation": viols,
                                          "occ": self.params.constrained_occ_values()
                                          }
            # TODO add stats[-1]["occ_constraints"] and hide stdout
            if self.ll is not None:
                if i == ncycles - 1: # last cycle
                    self.params.ensure_occ_constraints()
                self.ll.overall_scale(min_b=self.cfg.min_b)
                f0 = self.ll.calc_target()
                self.ll.update_ml_params()
                self.ll.prepare_target()
                llstats = self.ll.calc_stats(bin_stats=True)#(i==ncycles-1))
                if llstats["summary"]["-LL"] > f0:
                    logger.writeln("WARNING: -LL has increased after ML parameter optimization:"
                                   "{} to {}".format(f0, llstats["summary"]["-LL"]))
                stats[-1]["data"] = {"summary": llstats["summary"],
                                     "binned": llstats["bin_stats"].to_dict(orient="records"),
                                     "ml": llstats["ml"].to_dict(orient="records")}
                if "twin_alpha" in llstats:
                    stats[-1]["twin_alpha"] = llstats["twin_alpha"]
                show_binstats(llstats["bin_stats"], i+1)
            if self.params.is_refined(Type.B):
                utils.model.adp_analysis(self.st)
            rmsz = get_geom_stat(stats[-1], "rmsz", "bond")
            rmsz0 = get_geom_stat(stats[-2], "rmsz", "bond") if len(stats) > 2 else None
            if (weight_adjust and self.params.is_refined(Type.X) and not self.unrestrained and self.ll is not None and
                len(stats) > 2 and rmsz is not None and rmsz0 is not None):
                rmsz = float(rmsz)
                rmsz0 = float(rmsz0)
                w_prev = weight
                z_low, z_high = float(weight_adjust_bond_rmsz_range[0]), float(weight_adjust_bond_rmsz_range[1])
                rmsz_ang = None
                rmsz_ang0 = None
                ang1 = get_geom_stat(stats[-1], "rmsz", "angle")
                ang0 = get_geom_stat(stats[-2], "rmsz", "angle")
                if (weight_adjust_max_angle_rmsz is not None and weight_adjust_max_angle_rmsz > 0 and
                    ang1 is not None and ang0 is not None):
                    rmsz_ang = float(ang1)
                    rmsz_ang0 = float(ang0)

                # Estimate geometry floor / data ceiling from the two-point response to the preceding weight change
                w_prev_cyc = stats[-2].get("weight")
                step_scale = float(stats[-1].get("shift_scale", 1.0))
                if w_prev_cyc is not None and w_prev_cyc > 0 and weight > 0 and step_scale >= 0.25:
                    eff_exp = min(1.0, step_scale)
                    if weight < 0.98 * w_prev_cyc:
                        r_pow = float((weight / w_prev_cyc) ** (0.80 * eff_exp))
                        if r_pow < 0.995:
                            num = rmsz * rmsz - r_pow * (rmsz0 * rmsz0)
                            if num > 0.0:
                                z_fl = float(numpy.sqrt(num / (1.0 - r_pow)))
                                z_bond_floor_est = min(z_fl, rmsz, rmsz0)
                            else:
                                z_bond_floor_est = 0.0
                        if rmsz_ang is not None:
                            r_pow_a = float((weight / w_prev_cyc) ** (0.50 * eff_exp))
                            if r_pow_a < 0.995:
                                num_a = rmsz_ang * rmsz_ang - r_pow_a * (rmsz_ang0 * rmsz_ang0)
                                if num_a > 0.0:
                                    za_fl = float(numpy.sqrt(num_a / (1.0 - r_pow_a)))
                                    z_ang_floor_est = min(za_fl, rmsz_ang, rmsz_ang0)
                                else:
                                    z_ang_floor_est = 0.0
                    elif weight > 1.02 * w_prev_cyc and rmsz < z_low:
                        r_up = float((weight / w_prev_cyc) ** (0.08 * eff_exp))
                        if rmsz <= rmsz0 * r_up:
                            z_bond_ceil_est = min(z_bond_ceil_est, max(rmsz, rmsz0))

                z_high_cap = max(2.5, 1.5 * z_high) if z_high > 0 else 0.0
                z_high_eff = max(z_high, min(z_high_cap, 1.15 * z_bond_floor_est)) if z_high > 0 else 0.0
                z_low_eff = min(z_low, max(0.05, 0.95 * z_bond_ceil_est))
                if z_high_eff > 0 and z_low_eff >= z_high_eff:
                    z_low_eff = max(0.05, 0.75 * z_high_eff)
                z_mid_eff = 0.5 * (z_low_eff + z_high_eff) if z_high_eff > 0 else z_low_eff

                over_ang = 0.0
                over_ang0 = 0.0
                if rmsz_ang is not None:
                    ang_max_base = float(weight_adjust_max_angle_rmsz)
                    ang_max_eff = max(ang_max_base, min(max(2.5, 1.5 * ang_max_base), 1.15 * z_ang_floor_est))
                    over_ang = rmsz_ang / ang_max_eff
                    over_ang0 = rmsz_ang0 / ang_max_eff

                if (z_high_eff > 0 and rmsz > z_high_eff) or over_ang > 1.0:
                    # Skip cutting weight if geometry is already relaxing rapidly (>15%/cycle, e.g. from --randomize),
                    # or if the current cycle barely moved after an immediately preceding weight cut.
                    recently_cut_stalled = (w_prev_cyc is not None and weight < 0.98 * w_prev_cyc and step_scale < 0.25)
                    fac = 1.0
                    if not recently_cut_stalled:
                        if z_high_eff > 0 and rmsz > z_high_eff and rmsz >= 0.85 * rmsz0:
                            z_goal_hi = max(0.5 * (z_mid_eff + z_high_eff), 0.5 * (z_bond_floor_est + z_high_eff))
                            fac = min(fac, float((z_goal_hi / rmsz) ** 1.15))
                        if over_ang > 1.0 and over_ang >= 0.85 * over_ang0:
                            fac = min(fac, float((0.95 / over_ang) ** 1.30))
                    if fac < 1.0:
                        weight *= float(numpy.clip(fac, 0.50, 1.0 / 1.08))
                elif rmsz > 1.5 * rmsz0 and (z_high_eff <= 0 or rmsz > z_mid_eff):
                    weight /= 1.1
                elif rmsz < z_low_eff and rmsz0 < z_low_eff and over_ang <= 0.90:
                    recently_up_stalled = (w_prev_cyc is not None and weight > 1.02 * w_prev_cyc and step_scale < 0.25)
                    if not recently_up_stalled:
                        z_goal_lo = 0.5 * (z_mid_eff + z_low_eff)
                        if rmsz * (rmsz / max(rmsz0, 0.05)) < z_goal_lo:
                            fac = float(numpy.clip((z_goal_lo / max(rmsz, 0.05)) ** 1.15, 1.08, 1.75))
                            weight *= fac
                if weight != w_prev:
                    ang_msg = f", angle_rmsZ= {rmsz_ang:.3f}" if rmsz_ang is not None else ""
                    floor_msg = f", bond_floor_est= {z_bond_floor_est:.3f}" if z_bond_floor_est > 0 else ""
                    logger.writeln(
                        f"Adjusting weight: {w_prev:.4e} -> {weight:.4e} "
                        f"(bond_rmsZ= {rmsz:.3f}{ang_msg}{floor_msg})"
                    )
            if self.st_traj is not None:
                self.st_traj.add_model(self.st[0])
                self.st_traj[-1].num = len(self.st_traj) - 1
            if stats_json_out:
                write_stats_json_safe(stats, stats_json_out)

            logger.writeln("")

        # Make tables
        if self.params.occ_group_constraints:
            tmp = []
            for icyc, s in enumerate(stats):
                con = s["occ_const"]
                d = {"Ncyc": icyc}
                d.update({f"lambda_{i+1}":l for i,l in enumerate(con["lambda"])})
                d.update({f"mu_{i+1}":l for i,l in enumerate(con["mu"])})
                d.update({f"violation_{i+1}":l for i,l in enumerate(con["violation"])})
                d.update({f"occ_{i+1}_{j+1}":q for i, l in enumerate(con["occ"])
                          for j, q in enumerate(l)})
                tmp.append(d)
            df = pandas.DataFrame(tmp)
            forplot = [
                ["Lagrange multiplier", 
                 ["Ncyc"] + [x for x in df if x.startswith("lambda_")]],
                ["Penalty parameter mu",
                 ["Ncyc"] + [x for x in df if x.startswith("mu")]],
                ["Group constrained occupancies",
                 ["Ncyc"] + [x for x in df if x.startswith("occ_")]],
                ["Constraint violations",
                 ["Ncyc"] + [x for x in df if x.startswith("violation_")]],
            ]
            lstr = utils.make_loggraph_str(df, "group occupancies vs cycle", forplot,
                                           float_format="{:.4f}".format)
            logger.writeln(lstr)
            
        data_keys, geom_keys, shift_keys = {}, {}, {} # use dict to preserve order
        has_weight = False
        tmp = []
        for d in stats:
            x = {"Ncyc": d["Ncyc"]}
            if "data" in d and "summary" in d["data"]:
                x.update(d["data"]["summary"])
                data_keys.update(dict.fromkeys(d["data"]["summary"]))
            if "geom" in d:
                for col, restr, l in (("rmsd", "bond", "rmsBOND"),
                                      ("rmsz", "bond", "zBOND"),
                                      ("rmsd", "angle", "rmsANGL"),
                                      ("rmsz", "angle", "zANGL")):
                    val = get_geom_stat(d, col, restr)
                    if val is not None:
                        x[l] = val
                        geom_keys[l] = None
            if self.ll is not None and "weight" in d:
                x["weight"] = d["weight"]
                has_weight = True
            if "step" in d:
                for k in ("max_dxyz", "max_dB", "max_docc", "max_ddfrac"):
                    if k in d["step"]:
                        x[k] = d["step"][k]
                        shift_keys[k] = None
            tmp.append(x)
        df = pandas.DataFrame(tmp)
        forplot = []
        if "FSCaverage" in data_keys:
            forplot.append(["FSC", ["Ncyc", "FSCaverage"]])
        r_keys = [x for x in data_keys if x.startswith("R")]
        if r_keys:
            forplot.append(["R", ["Ncyc"] + r_keys])
        cc_keys = [x for x in data_keys if x.startswith("CC")]
        if cc_keys:
            forplot.append(["CC", ["Ncyc"] + cc_keys])
        if "FOM" in data_keys:
            forplot.append(["FOM", ["Ncyc", "FOM"]])
        if "-LL" in data_keys:
            forplot.append(["-LL", ["Ncyc", "-LL"]])
        rms_keys = [x for x in geom_keys if x.startswith("rms")]
        if rms_keys:
            forplot.append(["Geometry", ["Ncyc"] + rms_keys])
        z_keys = [x for x in geom_keys if x.startswith("z")]
        if z_keys:
            forplot.append(["Geometry Z", ["Ncyc"] + z_keys])
        if has_weight:
            forplot.append(["Weight", ["Ncyc", "weight"]])
        if "max_dxyz" in shift_keys:
            forplot.append(["Max xyz shift", ["Ncyc", "max_dxyz"]])
        if "max_dB" in shift_keys:
            forplot.append(["Max B shift", ["Ncyc", "max_dB"]])
        occ_dfrac_keys = [k for k in ("max_docc", "max_ddfrac") if k in shift_keys]
        if len(occ_dfrac_keys) == 2:
            forplot.append(["Max occ/dfrac shift", ["Ncyc"] + occ_dfrac_keys])
        elif occ_dfrac_keys:
            forplot.append([f"Max {occ_dfrac_keys[0][5:]} shift", ["Ncyc"] + occ_dfrac_keys])

        lstr = utils.make_loggraph_str(df, "stats vs cycle", forplot,
                                       float_format="{:.4f}".format)
        logger.writeln(lstr)
        return stats

# class Refine

def update_meta(st, stats, ll=None):
    # TODO write stats. probably geom.reporting.get_summary_table should return with _refine_ls_restr.type names
    # should remove st.mod_residues?
    st.helices.clear()
    st.sheets.clear()
    raw_remarks = [f'REMARK   3',
                   f'REMARK   3 REFINEMENT.',
                   f'REMARK   3   PROGRAM     : SERVALCAT {servalcat.__version__}',
                   f'REMARK   3   AUTHORS     : YAMASHITA,MURSHUDOV',
                   f'REMARK   3',
                   ]
    si = gemmi.SoftwareItem()
    si.classification = gemmi.SoftwareItem.Classification.Refinement
    si.name = "Servalcat"
    si.version = servalcat.__version__
    si.date = servalcat.__date__
    st.meta.software = [si]

    ri = gemmi.RefinementInfo()
    if "geom" in stats:
        restr_stats = []
        raw_remarks.append("REMARK   3  RMS DEVIATIONS FROM IDEAL VALUES        COUNT    RMS    WEIGHT")
        for restr, l, pl in (("bond",          "s_bond_nonh_d",          "BOND LENGTHS REFINED ATOMS        (A)"),
                             ("angle",         "s_angle_nonh_deg",       "BOND ANGLES REFINED ATOMS   (DEGREES)"),
                             ("torsion_1",     "s_dihedral_angle_1_deg", "TORSION ANGLES, PERIOD 1    (DEGREES)"),
                             ("torsion_2",     "s_dihedral_angle_2_deg", "TORSION ANGLES, PERIOD 2    (DEGREES)"),
                             ("torsion_3",     "s_dihedral_angle_3_deg", "TORSION ANGLES, PERIOD 3    (DEGREES)"),
                             ("torsion_6",     "s_dihedral_angle_6_deg", "TORSION ANGLES, PERIOD 6    (DEGREES)"),
                             ("chir",          "s_chiral_restr",         "CHIRAL-CENTER RESTRAINTS       (A**3)"),
                             ("plane",         "s_planes",               "GENERAL PLANES REFINED ATOMS      (A)"),
                             ("vdw_nbd",       "s_nbd",                  ""),
                             ("vdw_tor",       "s_nbtor",                ""),
                             ("vdw_hbond",     "s_hbond_nbd",            ""),
                             ("vdw_metal",     "s_metal_ion",            ""),
                             ("vdw_dummy",     "s_dummy_nbd",            ""),
                             ("vdw_nbd_sym",   "s_symmetry_nbd",         ""),
                             ("vdw_tor_sym",   "s_symmetry_nbtor",       ""),
                             ("vdw_hbond_sym", "s_symmetry_hbond_nbd",   ""),
                             ("vdw_metal_sym", "s_symmetry_metal_ion",   ""),
                             ("vdw_dummy_sym", "s_symmetry_dummy_nbd",   "")):
            dev = get_geom_stat(stats, "rmsd", restr)
            if dev is not None:
                rr = gemmi.RefinementInfo.Restr(l)
                rr.dev_ideal = round(dev, 4)
                rr.count = get_geom_stat(stats, "n", restr)
                rr.weight = round(get_geom_stat(stats, "sigma", restr), 4)
                restr_stats.append(rr)
                if pl:
                    raw_remarks.append(f"REMARK   3   {pl}:{rr.count:6d} ;{rr.dev_ideal:6.3f} ;{rr.weight:6.3f}")
        ri.restr_stats = restr_stats
        raw_remarks.append("REMARK   3")
    if ll is not None:
        ri.id = ll.refine_id()
        ri.mean_b = round(numpy.mean([cra.atom.b_iso for cra in st[0].all()]), 2)
        if ll.b_aniso is not None:
            ri.aniso_b = ll.b_aniso
        for k, kd, nd in (("Rwork", "r_work", 4), ("Rfree", "r_free", 4), ("R", "r_all", 4),
                          ("FSCaverage", "fsc_work", 4),
                          ("FSCaverage_half1", "fsc_work", 4), ("FSCaverage_half2", "fsc_free", 4)):
            if k in stats["data"]["summary"]:
                setattr(ri, kd, round(stats["data"]["summary"][k], nd))
        bins = []
        n_all = 0
        for b in stats["data"]["binned"]:
            bri = gemmi.BasicRefinementInfo()
            bri.resolution_high = round(b["d_min"], 3)
            bri.resolution_low = round(b["d_max"], 3)
            for k, kd, nd in (("Rwork", "r_work", 4), ("Rfree", "r_free", 4),
                              ("R1work", "r_work", 4), ("R1free", "r_free", 4),
                              ("R", "r_all", 4), ("R1", "r_all", 4),
                              ("CCI", "cc_intensity_work", 4), ("CCF", "cc_fo_fc_work", 4),
                              ("CCIwork", "cc_intensity_work", 4), ("CCIfree", "cc_intensity_free", 4),
                              ("CCFwork", "cc_fo_fc_work", 4), ("CCFfree", "cc_fo_fc_free", 4),
                              ("fsc_FC_full", "fsc_work", 4), ("fsc_model", "fsc_work", 4),
                              ("fsc_model_half1", "fsc_work", 4), ("fsc_model_half2", "fsc_free", 4),
                              ("n_work", "work_set_count", 0), ("n_free", "rfree_set_count", 0),
                              ("n_obs", "reflection_count", 0), ("ncoeffs", "reflection_count", 0)):
                if k in b: setattr(bri, kd, round(b[k], nd))
            if "n_all" in b and "n_obs" in b:
                bri.completeness = round(b["n_obs"] / b["n_all"] * 100, 2)
                n_all += b["n_all"]
            bins.append(bri)
        ri.rfree_set_count = max(-1, sum(b.rfree_set_count for b in bins))
        ri.work_set_count = max(-1, sum(b.work_set_count for b in bins))
        ri.reflection_count = max(-1, sum(b.reflection_count for b in bins))
        ri.resolution_high = round(min(b.resolution_high for b in bins), 3)
        ri.resolution_low = round(max(b.resolution_low for b in bins), 3)
        if ri.reflection_count > 0 and n_all > 0:
            ri.completeness = round(ri.reflection_count / n_all * 100, 2)
        ri.bins = bins
        if ri.rfree_set_count > 0:
            ri.cross_validation_method = "THROUGHOUT"
    st.meta.refinement = [ri]
    st.raw_remarks = raw_remarks
# update_meta()

def locate_hydrogen_in_map(st, geom, topo, grid):
    """
    Determine hydrogen positions using a density map
    Find best torsion angles that maximise the density and minimise the clash
    Limitations:
    - For HIS HD1/HE2, we need to decide whether each of them should be deleted, which is not implemented
    - multiple rotatable H from the same parent (like H1/H2 of HSM) not accounted for now
    """
    lookup = geom.lookup
    # find hydrogen to be located
    h_tors = [] # list of gemmi.Topo for hydrogen
    for t in topo.torsions:
        if t.atoms[3].is_hydrogen() and t.atoms[3].occ == 0:
            t.atoms[3].occ = 1
            h_tors.append(t)

    vdws = geom.geom.nonbonded_for_hydrogen_placement([lookup[t.atoms[3]] for t in h_tors])
    hs = {t.atoms[3] for t in h_tors}

    def choose_best(ignore_other_h=False):
        ret, log_str, tocheck = [], "", []
        # find best rotations
        for t in h_tors:
            h = t.atoms[3]
            angles = [t.restr.value + i * 360. / t.restr.period for i in range(max(1, t.restr.period))]
            log_str += f"{lookup[h]}\n"
            res = []
            for ang in angles:
                ext.set_torsion(t, ang)
                val = grid.interpolate_value(t.atoms[3].pos)
                clashes = {}
                for vdw in vdws[h]:
                    cl = vdw.calc(st.cell)
                    oth = vdw.atoms[1 if vdw.atoms[0] == h else 0]
                    if cl > 0:
                        clashes.setdefault(vdw.type, []).append((cl, lookup[oth], vdw.sym_idx))
                cl = sum(c for t in clashes for c,*_ in clashes[t])
                cl_h = sum(c for t in clashes for c,o,_ in clashes[t] if o.atom in hs)
                if ignore_other_h:
                    cl -= cl_h
                res.append((val, -cl, -cl_h))
            argmax = numpy.argmax(res, axis=0)
            if argmax[0] == argmax[1]: # map maximum and clash minimum coincide
                chosen = argmax[0]
                scores = [numpy.nan for _ in res]
            else:
                scores = [val + 0.05 * ncl for val, ncl, _ in res] # arbitrary weight, assuming map is sigma-scaled
                chosen = numpy.argmax(scores)
                if chosen != argmax[0] and res[argmax[0]][0] > 1:
                    tocheck.append(h)
            ext.set_torsion(t, angles[chosen])
            ret.append(chosen)
            for i, ang in enumerate(angles):
                lab = '*' if chosen == i else ' '
                log_str += f" {lab}tor={ang:-6.1f} map={res[i][0]:-4.1f} cl={-res[i][1]:.1f} cl_other_h={-res[i][2]:.1f}"
                if not numpy.isnan(scores[i]):
                    log_str += f" score={scores[i]:.2f}"
                log_str += "\n"
            log_str += "\n"
        if tocheck:
            log_str += "Inspect the following hydrogen atoms; high density positions rejected because of clashes.\n"
            log_str += "\n".join(f" {lookup[x]}" for x in tocheck)
            log_str += "\n\n"
        return numpy.array(ret), log_str

    chosen0, _ = choose_best(True)
    for cyc in range(10):
        chosen, log_str = choose_best()
        eq = chosen == chosen0
        if eq.all():
            logger.writeln(f"Converged in cycle {cyc}")
            break
        else:
            changed = ", ".join(str(lookup[h_tors[i].atoms[3]]) for i in numpy.where(~eq)[0])
            logger.writeln(f"cycle {cyc+2}: assignment changed in {changed}")
        chosen0 = chosen
    else:
        logger.writeln(f"Not converged. Check unresolved hydrogen!")
    logger.writeln(log_str)
# locate_hydrogen_in_map()
