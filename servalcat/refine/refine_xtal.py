"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology
    
This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import gemmi
import numpy
import pandas
import os
import shutil
import argparse
from servalcat.utils import logger
from servalcat import utils
from servalcat.xtal.sigmaa import decide_mtz_labels, process_input
from servalcat.refine.xtal import LL_Xtal
from servalcat.refine.refine import Geom, Refine, RefineParams, update_meta, print_h_options, load_config
from servalcat.refine.html_report import write_html_report
from servalcat.refmac import refmac_keywords
from servalcat import ext
b_to_u = utils.model.b_to_u

def add_arguments(parser):
    parser.description = "program to refine crystallographic structures"
    parser.add_argument("--hklin", required=True)
    parser.add_argument('--hklin_free',
                        help='Input MTZ file for test flags')
    parser.add_argument("-d", '--d_min', type=float)
    parser.add_argument('--d_max', type=float)
    parser.add_argument('--nbins', type=int,
                        help="Number of bins for statistics (default: auto)")
    parser.add_argument('--nbins_ml', type=int,
                        help="Number of bins for ML parameters (default: auto)")
    parser.add_argument("--labin", help="F,SIGF,FREE input")
    parser.add_argument('--labin_free',
                        help='MTZ column of --hklin_free')
    parser.add_argument('--labin_llweight',
                        help=argparse.SUPPRESS) # testing
    parser.add_argument('--free', type=int,
                        help='flag number for test set')
    parser.add_argument('--model', required=True,
                        help='Input atomic model file')
    parser.add_argument("--monlib",
                        help="Monomer library path. Default: $CLIBD_MON")
    parser.add_argument('--ligand', nargs="*", action="append",
                        help="restraint dictionary cif file(s)")
    parser.add_argument('--newligand_continue', action='store_true',
                        help="Make ad-hoc restraints for unknown ligands (not recommended)")
    parser.add_argument('--hydrogen', default="all", choices=["all", "yes", "no"],
                        help="all: add riding hydrogen atoms, yes: use hydrogen atoms if present, no: remove hydrogen atoms in input. "
                        "Default: %(default)s")
    parser.add_argument('--hout', action='store_true', help="write hydrogen atoms in the output model")
    parser.add_argument('--jellybody', action='store_true',
                        help="Use jelly body restraints")
    parser.add_argument('--jellybody_params', nargs=2, type=float,
                        metavar=("sigma", "dmax"), default=[0.01, 4.2],
                        help="Jelly body sigma and dmax (default: %(default)s)")
    parser.add_argument('--jellyonly', action='store_true',
                        help="Jelly body only (experimental, may not be useful)")
    parser.add_argument('--find_links', action='store_true', 
                        help='Automatically add links')
    parser.add_argument('--keywords', nargs='+', action="append",
                        help="refmac keyword(s)")
    parser.add_argument('--keyword_file', nargs='+', action="append",
                        help="refmac keyword file(s)")
    parser.add_argument('--randomize', type=float, default=0,
                        help='Shake coordinates with specified rmsd')
    parser.add_argument('--ncycle', type=int, default=10,
                        help="number of CG cycles (default: %(default)d)")
    parser.add_argument('--weight', type=float,
                        help="refinement weight (default: auto)")
    parser.add_argument('--no_weight_adjust', action='store_true', 
                        help='Do not adjust weight during refinement')
    parser.add_argument('--target_bond_rmsz_range', nargs=2, type=float, default=None,
                        help='Bond rmsz range for weight adjustment (default: resolution-dependent)')
    parser.add_argument('--ncsr', action='store_true', 
                        help='Use local NCS restraints')
    parser.add_argument('--adpr_weight', type=float, default=1.,
                        help="ADP restraint weight (default: %(default)f)")
    parser.add_argument('--occr_weight', type=float, default=0.,
                        help="Occupancy restraint weight (default: %(default)f)")
    parser.add_argument('--adaptive_restraint', type=float, metavar="ALPHA",
                        help='Scale target by (1 + ALPHA * z^2). Only applies to bond, angle, plane, torsion, and vdw.')
    parser.add_argument('--bfactor', type=float,
                        help="reset all atomic B values to specified value")
    parser.add_argument('--fix_xyz', action="store_true")
    parser.add_argument('--adp',  choices=["fix", "iso", "aniso"], default="iso")
    parser.add_argument('--refine_all_occ', action="store_true")
    parser.add_argument('--max_dist_for_adp_restraint', type=float, default=4.)
    parser.add_argument('--adp_restraint_power', type=float)
    parser.add_argument('--adp_restraint_exp_fac', type=float)
    parser.add_argument('--adp_restraint_no_long_range', action='store_true')
    parser.add_argument('--adp_restraint_mode', choices=["diff", "kldiv"], default="kldiv")
    parser.add_argument('--unrestrained',  action='store_true', help="No positional restraints")
    parser.add_argument('--refine_h', action="store_true", help="Refine hydrogen (default: restraints only)")
    parser.add_argument('--refine_dfrac', action="store_true", help="Refine deuterium fraction (neutron only)")
    parser.add_argument('--twin', action="store_true", help="Turn on twin refinement")
    parser.add_argument('--twin_mlalpha', action="store_true", help="Use ML optimisation for twin fractions")
    parser.add_argument("-s", "--source", choices=["electron", "xray", "neutron", "custom"], required=True)
    parser.add_argument("--wavelength", type=float, help="For f_prime")
    parser.add_argument('--no_solvent',  action='store_true',
                        help="Do not consider bulk solvent contribution")
    parser.add_argument("--non_binary_solvent_mask", action='store_true',
                        help=argparse.SUPPRESS) # experimental
    parser.add_argument('--use_in_est', choices=["all", "work", "test"],
                        help="Which set of reflections to use for the ML parameter estimation. Default: 'work' if --twin is set; otherwise 'test'.")
    parser.add_argument('--keep_charges',  action='store_true',
                        help="Use scattering factor for charged atoms. Use it with care.")
    parser.add_argument("--keep_entities", action='store_true',
                        help="Do not override entities")
    parser.add_argument('--allow_unusual_occupancies', action="store_true", help="Allow negative or more than one occupancies")
    parser.add_argument('-o','--output_prefix')
    parser.add_argument("--write_trajectory", action='store_true',
                        help="Write all output from cycles")
    parser.add_argument("--vonmises", action='store_true',
                        help="Experimental: von Mises type restraint for angles")
    parser.add_argument("--prefer_intensity", action='store_true')
    parser.add_argument("--prefer_anomalous", action='store_true')
    parser.add_argument("--use_fw", action='store_true',
                        help="For debugging purpose; use F&W-converted amplitudes but use intensity for stats")
    parser.add_argument('--robust_function', help=argparse.SUPPRESS) # testing
    parser.add_argument("--config",
                        help="Config file (.yaml)")
# add_arguments()

def parse_args(arg_list):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    return parser.parse_args(arg_list)
# parse_args()

def default_target_bond_rmsz_range(d_min):
    z_target = float(numpy.clip(1.25 - 0.30 * float(d_min), 0.50, 0.90))
    return [round(max(0.30, z_target - 0.20), 4), round(min(1.10, z_target + 0.20), 4)]
# default_target_bond_rmsz_range()

def calc_opa_weight(n_obs, n_atoms_xyz):
    opa = max(float(n_obs) / max(1, int(n_atoms_xyz)), 1e-3)
    w_raw = float(numpy.exp(2.0761 - 0.3820 * numpy.log(opa)))
    return float(numpy.clip(w_raw, 0.2, 25.0))
# calc_opa_weight()

def set_prefix(args):
    if not args.output_prefix:
        args.output_prefix = utils.fileio.splitext(os.path.basename(args.model))[0] + "_refined"
# set_prefix()

def main(args):
    if args.refine_dfrac and args.source != "neutron": # TODO should check params.is_refined()
        raise SystemExit("--refine_dfrac can only be used for the neutron source")
    if args.labin_llweight and args.twin:
        raise SystemExit("--labin_llweight not supported for twin refinement")
    if args.wavelength is not None and args.source != "xray":
        raise SystemExit("Error: Wavelength is only available for X-ray source")
    if args.ligand: args.ligand = sum(args.ligand, [])
    set_prefix(args)
    # This could be confusing. Twinning may not be detected.
    if not args.use_in_est:
        args.use_in_est = "work" if args.twin else "test"
    refmackwds = refmac_keywords.RefmacKeywords(args.keywords, args.keyword_file)
    refine_cfg = load_config(args.config, args, refmackwds)
    refmackwds.dump_exte_blocks(args.output_prefix + "_exte.json")
    hklin = args.hklin
    labin = args.labin
    if labin is not None:
        labin = labin.split(",")
    elif utils.fileio.is_mmhkl_file(hklin):
        hklin = utils.fileio.read_mmhkl(hklin)
        labin = decide_mtz_labels(hklin, prefer_intensity=args.prefer_intensity,
                                  prefer_anomalous=args.prefer_anomalous)
    software_items = utils.fileio.software_items_from_mtz(hklin)
    try:
        hkldata, st, fc_labs, args.free, use_in_est = process_input(
            hklin=hklin,
            labin=labin,
            n_bins_ml=args.nbins_ml,
            n_bins_stat=args.nbins,
            free=args.free,
            xyzin=args.model,
            d_max=args.d_max,
            d_min=args.d_min,
            use=args.use_in_est,
            max_mlbins=30,
            keep_charges=args.keep_charges,
            allow_unusual_occupancies=args.allow_unusual_occupancies,
            hklin_free=args.hklin_free,
            labin_free=args.labin_free,
            labin_llweight=args.labin_llweight)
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
    
    if "FREE" in hkldata.df:
        use_in_target = "work"
    else:
        use_in_target = "all"

    is_int = "I" in hkldata.df
    if args.use_fw:
        if not is_int:
            raise SystemExit("Error: need intensity input when -use_fw")
        logger.writeln("Converting intensities to amplitudes with the French & Wilson algorithm")
        from servalcat.xtal import french_wilson
        B_aniso = french_wilson.determine_Sigma_and_aniso(hkldata)
        french_wilson.french_wilson(hkldata, B_aniso, labout=["FP", "SIGFP"]) # TODO when anomalous
        is_int = False
        
    utils.model.fix_deuterium_residues(st)
    use_nucleus = args.source in ("neutron", "electron")
    if args.unrestrained:
        monlib = gemmi.MonLib()
        topo = None
        link_info = None
        if args.hydrogen == "yes":
            h_change = gemmi.HydrogenChange.NoChange
        else:
            h_change = gemmi.HydrogenChange.Remove
            st.remove_hydrogens()
            if args.hydrogen == "all":
                logger.writeln("\nWARNING: in unrestrained refinement hydrogen atoms are not generated.\n")
        for i, cra in enumerate(st[0].all()):
            cra.atom.serial = i + 1
    else:
        try:
            monlib = utils.restraints.load_monomer_library(st, monomer_dir=args.monlib, cif_files=args.ligand,
                                                           stop_for_unknowns=not args.newligand_continue,
                                                           refmackwds=refmackwds)
        except RuntimeError as e:
            raise SystemExit("Error: {}".format(e))
        if not args.keep_entities:
            utils.model.setup_entities(st, clear=True, force_subchain_names=True, overwrite_entity_type=True,
                                       fix_sequences=True)
        link_info = utils.restraints.find_and_fix_links(st, monlib, find_metal_links=args.find_links,
                                                        add_found=args.find_links)
        h_change = {"all":gemmi.HydrogenChange.ReAddKnown,
                    "yes":gemmi.HydrogenChange.NoChange,
                    "no":gemmi.HydrogenChange.Remove}[args.hydrogen]
        try:
            topo, _ = utils.restraints.prepare_topology(st, monlib, h_change=h_change,
                                                        check_hydrogen=(args.hydrogen=="yes"),
                                                        refmackwds=refmackwds)
        except RuntimeError as e:
            raise SystemExit("Error: {}".format(e))

        if h_change == gemmi.HydrogenChange.ReAddKnown and use_nucleus:
            topo.adjust_hydrogen_distances(gemmi.Restraints.DistanceOf.Nucleus,
                                           default_scale=utils.restraints.default_proton_scale)

    print_h_options(h_change, st[0].has_hydrogen(), args.refine_h, args.hout, geom_only=False)
    
    ccu = utils.model.CustomCoefUtil()
    if args.source == "custom":
        ccu.read_from_cif(st, args.model)
        ccu.show_info()
        addends, addends2 = None, None
    else:
        addends, addends2 = utils.model.check_atomsf(st, args.source, mott_bethe=(args.source=="electron"), wavelength=hkldata.wavelength)

    # initialize values
    utils.model.reset_adp(st[0], args.bfactor, args.adp)
    utils.model.initialize_values(st[0], refine_cfg.initialisation)

    if args.ncsr:
        ncslist = utils.restraints.prepare_ncs_restraints(st)
    else:
        ncslist = False
    if args.refine_dfrac:
        # needed to make Fc calculation expand H/D (ugh)
        st.has_d_fraction = True
    refine_params = RefineParams(st, refine_xyz=not args.fix_xyz,
                                 adp_mode=dict(fix=0, iso=1, aniso=2)[args.adp],
                                 refine_occ=args.refine_all_occ,
                                 refine_dfrac=args.refine_dfrac, cfg=refine_cfg,
                                 exclude_h_ll=not args.refine_h)

    obs_lab = "I" if is_int else "FP"
    reso = float(hkldata.d_min_max(labs=[obs_lab])[0])
    if args.target_bond_rmsz_range is not None:
        bond_rmsz_range = list(args.target_bond_rmsz_range)
    elif args.no_weight_adjust or args.unrestrained:
        bond_rmsz_range = default_target_bond_rmsz_range(reso)
    else:
        bond_rmsz_range = None

    # auto weight
    if args.weight is None:
        logger.writeln("Estimating weight using observations-per-atom ratio")
        n_obs = int(numpy.sum(numpy.isfinite(hkldata.df[obs_lab].to_numpy())))
        t_x = ext.RefineParams.Type.X
        n_atoms_ll = sum(
            1 for idx in refine_params.param_to_atom(t_x)
            if not refine_params.is_excluded_ll(idx, t_x)
        )
        if n_atoms_ll <= 0:
            n_atoms_ll = sum(
                1 for cra in st[0].all()
                if args.refine_h or not cra.atom.is_hydrogen()
            )
        n_atoms_eff = max(1, n_atoms_ll)
        args.weight = calc_opa_weight(n_obs, n_atoms_eff)
        logger.writeln(
            " n_obs= {}, n_atoms= {}, obs/atom= {:.2f} -> Will use weight= {:.2f}".format(
                n_obs, n_atoms_eff, float(n_obs) / n_atoms_eff, args.weight
            )
        )
    geom = Geom(st, topo, monlib, refine_params, refine_cfg,
                shake_rms=args.randomize, adpr_w=args.adpr_weight, occr_w=args.occr_weight, refmackwds=refmackwds,
                unrestrained=args.unrestrained or args.jellyonly, use_nucleus=use_nucleus,
                ncslist=ncslist)
    geom.geom.angle_von_mises = args.vonmises
    geom.geom.adpr_max_dist = args.max_dist_for_adp_restraint
    if args.adp_restraint_power is not None: geom.geom.adpr_d_power = args.adp_restraint_power
    if args.adp_restraint_exp_fac is not None: geom.geom.adpr_exp_fac = args.adp_restraint_exp_fac
    if args.adp_restraint_no_long_range: geom.geom.adpr_long_range = False
    geom.geom.adpr_mode = args.adp_restraint_mode
    if args.jellybody or args.jellyonly:
        geom.geom.ridge_sigma, geom.geom.ridge_dmax = args.jellybody_params
    if args.jellyonly: geom.geom.ridge_exclude_short_dist = False
    if args.source == "custom":
        ccu.set_coeffs(st)
    if args.robust_function:
        assert is_int and not args.twin
        ft, p = args.robust_function.split(",")
        p = float(p)
        if ft == "huber":
            #p = 1.345
            robust_func = lambda r: numpy.where(r < p, 1, p / r)
            logger.writeln(f"Will use Huber (cH= {p})")
        elif ft == "tukey":
            #p = 4.685
            robust_func = lambda r: numpy.where(r < p, (1-(r/p)**2)**2, 0)
            logger.writeln(f"Will use Tukey (cT= {p})")
        else:
            raise ValueError("unknown function type")
    else:
        robust_func = None
    ll = LL_Xtal(hkldata, args.free, st, monlib, source=args.source,
                 use_solvent=0 if args.no_solvent else 2 if args.non_binary_solvent_mask else 1,
                 use_in_est=use_in_est, use_in_target=use_in_target,
                 twin=args.twin, twin_mlalpha=args.twin_mlalpha,
                 addends=addends, addends2=addends2, is_int=is_int,
                 robust_func=robust_func, fisher=refine_cfg.fisher)
    if bond_rmsz_range is None:
        def bond_rmsz_range():
            b_tot = gemmi.SMat33d(*ll.b_aniso.elements_pdb())
            aniso_rem = [cra.atom.aniso.added_kI(-cra.atom.aniso.trace() / 3).elements_pdb()
                         for m in st for cra in m.all() if cra.atom.aniso.nonzero()]
            if aniso_rem:
                adpdirs = utils.model.adp_constraints(st.find_spacegroup().operations(), st.cell, tr0=True)
                if adpdirs.size > 0:
                    med_b = numpy.median(numpy.array(aniso_rem), axis=0) * utils.model.u_to_b
                    b_tot += gemmi.SMat33d(*adpdirs.dot(med_b).dot(adpdirs))
            _, d_eff = utils.hkl.estimate_sigfree_effective_obs(
                hkldata, obs_col="I" if "I" in hkldata.df else "FP", b_aniso=b_tot
            )
            rng = default_target_bond_rmsz_range(d_eff)
            if d_eff > reso + 0.05:
                logger.writeln(
                    "Target bond rmsZ range for d_min= {:.2f} A (effective {:.2f} A): [{:.2f}, {:.2f}]".format(
                        reso, d_eff, rng[0], rng[1]
                    )
                )
            else:
                logger.writeln(
                    "Target bond rmsZ range for d_min= {:.2f} A: [{:.2f}, {:.2f}]".format(
                        reso, rng[0], rng[1]
                    )
                )
            return rng
    refiner = Refine(st, geom, refine_cfg, refine_params, ll=ll,
                     unrestrained=args.unrestrained)

    stats = refiner.run_cycles(args.ncycle, weight=args.weight,
                               weight_adjust=not args.no_weight_adjust,
                               weight_adjust_bond_rmsz_range=bond_rmsz_range,
                               stats_json_out=args.output_prefix + "_stats.json")
    update_meta(st, stats[-1], ll)
    st.meta.software = software_items + st.meta.software
    refiner.st.name = args.output_prefix
    utils.fileio.write_model(refiner.st, args.output_prefix, pdb=True, cif=True, hout=args.hout)
    if st.has_d_fraction: # XXX make hout when neutron
        st_hd_expand = refiner.st.clone()
        st_hd_expand.store_deuterium_as_fraction(False)
        utils.fileio.write_model(st_hd_expand, args.output_prefix + "_hd_expand", pdb=True, cif=True, hout=True)
    if refine_cfg.write_trajectory:
        utils.fileio.write_model(refiner.st_traj, args.output_prefix + "_traj", cif=True)

    # Write mtz file
    if ll.twin_data:
        labs = ["F_est", "F_exp"]
    elif is_int:
        labs = ["I", "SIGI", "F_est"]
    else:
        labs = ["FP", "SIGFP"]
    labs.extend(["FOM", "FWT", "FWT_nofill", "DELFWT", "FC"])
    if "FAN" in hkldata.df:
        labs.append("FAN")
    if "DELFAN" in hkldata.df:
        labs.append("DELFAN")
    if not args.no_solvent:
        labs.append("FCbulk")
    if "FREE" in hkldata.df:
        labs.append("FREE")
    if args.labin_llweight:
        labs.append("llweight")
    labs += ll.D_labs + ["S"] # for debugging, for now
    if args.robust_function:
        labs += ["robustweight", "intensity_z"]
    mtz_out = args.output_prefix+".mtz"
    hkldata.write_mtz(mtz_out, labs=labs, types={"FOM": "W", "FP":"F", "SIGFP":"Q", "I":"J", "SIGI":"Q", "F_est": "F", "F_exp": "F", "llweight": "R"})
    write_html_report(stats, args.output_prefix + "_report.html", mode="xtal",
                      st=refiner.st, args=args, ll=ll, cfg=refine_cfg,
                      topo=topo, link_info=link_info,
                      target_bond_rmsz_range=refiner.target_bond_rmsz_range)

# main()

if __name__ == "__main__":
    import sys
    args = parse_args(sys.argv[1:])
    main(args)
