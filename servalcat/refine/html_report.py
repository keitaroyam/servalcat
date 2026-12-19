"""
Author: "Keitaro Yamashita, Garib N. Murshudov"
MRC Laboratory of Molecular Biology

This software is released under the
Mozilla Public License, version 2.0; see LICENSE.
"""
from __future__ import absolute_import, division, print_function, generators
import json
import math
import os
import shlex
import sys
import numpy
import servalcat
from servalcat import utils
from servalcat.utils import logger
from servalcat.refine.refine import convert_stats_to_dicts, GEOM_COLS, get_geom_stat


OUTLIER_LABELS = {
    "bond": "Bond distance",
    "cbond": "Centroid bond",
    "angle": "Bond angle",
    "cangle": "Centroid angle",
    "torsion": "Torsion",
    "chir": "Chiral volume",
    "plane": "Planar group",
    "staca": "Stacking angle",
    "stacd": "Stacking distance",
    "vdw": "VDW contact",
    "interval": "Interval",
}

VDW_TYPES = {
    "angle": "VDW angle",
    "vdw": "VDW nonbonded",
    "tors": "VDW torsion",
    "hbond": "VDW (hbond)",
    "metal": "VDW metal",
    "dummy": "VDW dummy",
    "angle_sym": "VDW angle, symm",
    "vdw_sym": "VDW nonbonded, symm",
    "tors_sym": "VDW torsion, symm",
    "hbond_sym": "VDW (hbond, symm)",
    "metal_sym": "VDW metal, symm",
    "dummy_sym": "VDW dummy, symm",
    0: "VDW angle",
    1: "VDW nonbonded",
    2: "VDW torsion",
    3: "VDW (hbond)",
    4: "VDW metal",
    5: "VDW dummy",
    6: "VDW nonbonded, symm",
    7: "VDW (hbond, symm)",
}


def _fin(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _clean_for_json(obj):
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, numpy.integer)):
        return int(obj)
    if isinstance(obj, (float, numpy.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, dict):
        return {str(k): _clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, numpy.ndarray)):
        return [_clean_for_json(v) for v in obj]
    return str(obj)


_REFINE_SUBCMDS = ("refine_xtal_norefmac", "refine_spa_norefmac", "refine_geom")
_DEFAULT_PROGS = {
    "xtal": "servalcat_refine_xtal",
    "spa": "servalcat_refine_spa",
    "geom": "servalcat_refine_geom",
}


def _find_subcmd(argv):
    return next(
        (a for i, a in enumerate(argv[1:]) if a in _REFINE_SUBCMDS and (i == 0 or argv[i] != "--logfile")),
        None,
    )


def _format_cli(mode="xtal"):
    if not sys.argv:
        return _DEFAULT_PROGS.get(mode, "servalcat")
    prog0 = os.path.basename(sys.argv[0])
    if prog0.startswith("servalcat_refine_"):
        cmd0 = prog0
    elif _find_subcmd(sys.argv) is not None or prog0 == "servalcat":
        cmd0 = "servalcat"
    elif not prog0 or prog0 in ("__main__.py", "-c", "-m", "refine_xtal.py", "refine_spa.py", "refine_geom.py"):
        cmd0 = _DEFAULT_PROGS.get(mode, "servalcat")
    else:
        cmd0 = prog0
    argv = [cmd0] + list(sys.argv[1:])
    try:
        return shlex.join(argv)
    except AttributeError:
        return " ".join(shlex.quote(a) for a in argv)


def _detect_program(mode):
    prog0 = os.path.basename(sys.argv[0]) if sys.argv else ""
    if prog0.startswith("servalcat_refine_"):
        return prog0
    subcmd = _find_subcmd(sys.argv) if sys.argv else None
    if subcmd is not None:
        return "servalcat " + subcmd
    return _DEFAULT_PROGS.get(mode, "servalcat")


def _extract_outliers(final_stats):
    outliers_by_type = final_stats.get("geom", {}).get("outliers", {})
    rows_out = []
    for kind, rows in outliers_by_type.items():
        if kind == "per_atom" or not rows:
            continue
        for r in rows:
            z = _fin(r.get("z"))
            if z is None:
                continue
            label = OUTLIER_LABELS.get(kind, kind)
            if kind == "vdw" and "type" in r:
                vt = r["type"]
                label = VDW_TYPES.get(vt, VDW_TYPES.get(str(vt), label))
            elif kind == "bond" and r.get("type") == 2:
                label = "External bond"

            atom_parts = []
            for k, v in r.items():
                if k.startswith(("atom", "plane", "1_atom", "2_atom")):
                    if isinstance(v, list):
                        atom_parts.append("[" + ", ".join(str(x) for x in v) + "]")
                    else:
                        atom_parts.append(str(v))
            atoms_str = " — ".join(atom_parts)
            if kind == "torsion" and r.get("label"):
                atoms_str += f" ({r['label']})"
            elif kind == "plane" and r.get("label"):
                atoms_str += f" ({r['label']})"

            val = _fin(r.get("value", r.get("dev")))
            ideal = _fin(r.get("ideal"))
            sigma = _fin(r.get("sigma"))
            unit = "°" if kind in ("angle", "cangle", "torsion", "staca") else (" Å³" if kind == "chir" else " Å")
            if kind == "plane":
                obs_str = f"{val:+.3f} Å" if val is not None else "—"
                ideal_str = "0.000 Å"
            else:
                fmt = "{:.2f}" if unit == "°" else "{:.3f}"
                obs_str = (fmt.format(val) + unit) if val is not None else "—"
                ideal_str = (fmt.format(ideal) + unit) if ideal is not None else "—"
            sig_str = f"{sigma:.3f}" if sigma is not None else "—"
            rows_out.append({
                "type": label,
                "atoms": atoms_str,
                "obs": obs_str,
                "ideal": ideal_str,
                "sigma": sig_str,
                "z": round(z, 2),
            })
    rows_out.sort(key=lambda x: abs(x["z"]), reverse=True)
    return rows_out


def _extract_restraints(s0, s1):
    g0 = s0.get("geom", {}).get("summary", {})
    g1 = s1.get("geom", {}).get("summary", {})
    counts = g1.get(GEOM_COLS["n"], {})
    rmsd0_map = g0.get(GEOM_COLS["rmsd"], {})
    rmsd1_map = g1.get(GEOM_COLS["rmsd"], {})
    z0_map = g0.get(GEOM_COLS["rmsz"], {})
    z1_map = g1.get(GEOM_COLS["rmsz"], {})
    sig_map = g1.get(GEOM_COLS["sigma"], {})
    out = []
    for name, n in counts.items():
        if not n:
            continue
        rmsd1 = _fin(rmsd1_map.get(name))
        z1 = _fin(z1_map.get(name))
        if rmsd1 is None or z1 is None:
            continue
        rmsd0 = _fin(rmsd0_map.get(name))
        z0 = _fin(z0_map.get(name))
        sig = _fin(sig_map.get(name))
        out.append({
            "name": name,
            "n": int(n),
            "rmsd0": rmsd0 if rmsd0 is not None else rmsd1,
            "rmsd": rmsd1,
            "z0": z0 if z0 is not None else z1,
            "z": z1,
            "sigma": sig if sig is not None else 0.0,
        })
    return out


def _extract_adp_chains(st):
    if st is None or len(st) == 0:
        return []
    adp_stats = utils.model.adp_stats_per_chain(st[0])
    out = []
    for chain, natoms, qs in adp_stats:
        atom_word = "atom" if natoms == 1 else "atoms"
        label = f"All ({natoms} {atom_word})" if chain == "*" else f"Chain {chain} ({natoms} {atom_word})"
        out.append({
            "chain": label,
            "min": float(qs[0]),
            "q1": float(qs[1]),
            "med": float(qs[2]),
            "q3": float(qs[3]),
            "max": float(qs[4]),
        })
    return out


def _extract_chain_info(topo):
    if topo is None:
        return []
    info = utils.restraints.collect_chain_info(topo)
    out = []
    for chain, d in info.items():
        poly_str = None
        gaps = []
        if "polymer" in d:
            ptype, s0_id, s1_id, n_res, gap_list = d["polymer"]
            poly_str = f"{ptype}: {s0_id}..{s1_id} ({n_res} residue{'s' if n_res != 1 else ''})"
            gaps = [f"gap between {g0} and {g1}" for g0, g1 in gap_list]
        lig_str = None
        if "nonpolymer" in d:
            n_res = len(d["nonpolymer"])
            uniq = dict.fromkeys(d["nonpolymer"])
            lig_str = f"{' '.join(uniq)} ({n_res} residue{'s' if n_res != 1 else ''})"
        out.append({
            "chain": str(chain),
            "polymer": poly_str,
            "gaps": gaps,
            "ligands": lig_str,
        })
    return out


def _extract_occ_groups(stats_dicts, cfg=None):
    s1 = stats_dicts[-1]
    if "occ_const" not in s1 or "occ" not in s1["occ_const"]:
        return None

    grp_sel_map = {}
    grp_order = []
    if cfg is not None and getattr(cfg, "occ_groups", None):
        for g in cfg.occ_groups:
            sels = ", ".join(str(x) for x in g.selections)
            if len(sels) > 28:
                sels = sels[:25] + "..."
            grp_sel_map[g.id] = f"Group {g.id} ({sels})" if sels else f"Group {g.id}"
            grp_order.append(g.id)

    const_cfg = getattr(cfg, "occ_group_constraints", None) if cfg is not None else None
    cycles = [int(s["Ncyc"]) for s in stats_dicts if "occ_const" in s]
    traces = []

    if const_cfg and len(const_cfg) == len(s1["occ_const"]["occ"]):
        seen_gids = {}
        for ci, citem in enumerate(const_cfg):
            for gj, gid in enumerate(citem.ids):
                if gid not in seen_gids:
                    seen_gids[gid] = (ci, gj)
        ordered_gids = [g for g in grp_order if g in seen_gids] + [g for g in seen_gids if g not in grp_order]
        for gid in ordered_gids:
            ci, gj = seen_gids[gid]
            vals = [_fin(s["occ_const"]["occ"][ci][gj]) for s in stats_dicts if "occ_const" in s]
            traces.append({
                "name": grp_sel_map.get(gid, f"Group {gid}"),
                "values": vals,
            })
    else:
        for ci, l in enumerate(s1["occ_const"]["occ"]):
            for gj in range(len(l)):
                vals = [_fin(s["occ_const"]["occ"][ci][gj]) for s in stats_dicts if "occ_const" in s]
                traces.append({
                    "name": f"Group {ci + 1}.{gj + 1}",
                    "values": vals,
                })

    c1 = s1["occ_const"]
    constraints = []
    for ci, occ_list in enumerate(c1.get("occ", [])):
        occ_sum = sum(float(x) for x in occ_list)
        viol = float(c1.get("violation", [0.0] * (ci + 1))[ci])
        mu = float(c1.get("mu", [0.0] * (ci + 1))[ci])
        if const_cfg and ci < len(const_cfg):
            citem = const_cfg[ci]
            op_str = "Σocc = 1.0" if citem.complete else "Σocc ≤ 1.0"
            g_str = " + ".join(f"Group {gid}" for gid in citem.ids)
            desc = f"Constraint {ci + 1} ({op_str} · {g_str})"
        else:
            desc = f"Constraint {ci + 1}"
        constraints.append({
            "desc": desc,
            "sum": f"{occ_sum:.4f}",
            "viol": f"{viol:+.2e}",
            "mu": f"{mu:.2e}",
        })

    return {
        "cycles": cycles,
        "traces": traces,
        "constraints": constraints,
    }


def _interp_by_s2(s2_target, ml_rows, key):
    pts = []
    for m in ml_rows:
        dmax, dmin, val = _fin(m.get("d_max")), _fin(m.get("d_min")), _fin(m.get(key))
        if dmax and dmin and val is not None:
            pts.append((0.5 * (1.0 / (dmax * dmax) + 1.0 / (dmin * dmin)), val))
    if not pts:
        return None
    if s2_target <= pts[0][0]:
        return pts[0][1]
    if s2_target >= pts[-1][0]:
        return pts[-1][1]
    for j in range(len(pts) - 1):
        x0, y0 = pts[j]
        x1, y1 = pts[j + 1]
        if x0 <= s2_target <= x1:
            t = (s2_target - x0) / max(1e-12, x1 - x0)
            return (1.0 - t) * y0 + t * y1
    return pts[-1][1]


def _compute_xtal_shell_signals(ll, binned_final, ml_final):
    """Return per-stat-bin (obs_pwr, calc_pwr, dfc_pwr, sigma_pwr) and obsLabels on [F^2] scale."""
    has_int = ("Mn(Io)" in binned_final[0]) if binned_final else True
    obs_labels = [
        "Mn(Io)" if has_int else "Mn(|Fo|²)",
        "Mn(Ic)" if has_int else "Mn(|Fc|²)",
        "Mn(|∑DFc|²)",
        "Σ",
    ]
    n_bins = len(binned_final)
    if ll is not None and getattr(ll, "hkldata", None) is not None and "stat" in ll.hkldata.binned_df:
        hkldata = ll.hkldata
        df = hkldata.df
        k_ani = df["k_aniso"].to_numpy() if "k_aniso" in df else numpy.ones(len(df.index))
        eps = df["epsilon"].to_numpy() if "epsilon" in df else numpy.ones(len(df.index))
        has_int_df = ll.twin_data.is_input_i if ll.twin_data else ("I" in df)

        if has_int_df:
            if not ll.twin_data and "I(+)" in df and "I(-)" in df:
                obs_pwr = df[["I(+)", "I(-)"]].to_numpy()
            else:
                obs_pwr = df["I"].to_numpy()
        else:
            if not ll.twin_data and "F(+)" in df and "F(-)" in df:
                obs_pwr = df[["F(+)", "F(-)"]].to_numpy() ** 2
            else:
                obs_pwr = df["FP"].to_numpy() ** 2

        if ll.twin_data:
            calc_pwr = ll.twin_data.i_calc_twin() * (k_ani ** 2)
        elif "FC''" in df and (("I(+)" in df) if has_int_df else ("F(+)" in df)):
            fcpp = df["FC''"].to_numpy()[:, None] * numpy.array([1j, -1j])
            calc_pwr = (numpy.abs(df["FC"].to_numpy()[:, None] + fcpp) * k_ani[:, None]) ** 2
        else:
            calc_pwr = (numpy.abs(df["FC"].to_numpy()) * k_ani) ** 2

        dfc_arr = df["DFC"].to_numpy() if "DFC" in df else df["FC"].to_numpy()
        dfc_pwr = (numpy.abs(dfc_arr) * k_ani) ** 2
        s_arr = df["S"].to_numpy() if "S" in df else numpy.zeros(len(df.index))
        sig_pwr = eps * (k_ani ** 2) * s_arr

        per_bin = {}
        for i_bin, idxes in hkldata.binned("stat"):
            o_slice = obs_pwr[idxes]
            c_slice = calc_pwr[idxes]
            o_val = _fin(numpy.nanmean(o_slice)) if numpy.any(numpy.isfinite(o_slice)) else None
            c_val = _fin(numpy.nanmean(c_slice)) if numpy.any(numpy.isfinite(c_slice)) else None
            d_val = _fin(numpy.nanmean(dfc_pwr[idxes]))
            s_val = _fin(numpy.nanmean(sig_pwr[idxes]))
            per_bin[int(i_bin)] = (o_val, c_val, d_val, s_val)
        if len(per_bin) == n_bins:
            return [per_bin[i] for i in sorted(per_bin)], obs_labels

    # Fallback from stats_dicts alone
    out = []
    for b in binned_final:
        s2 = 0.5 * (1.0 / (b["d_max"] ** 2) + 1.0 / (b["d_min"] ** 2))
        if has_int:
            o_val = _fin(b.get("Mn(Io)"))
            c_val = _fin(b.get("Mn(Ic)"))
        else:
            fo = _fin(b.get("Mn(Fo)"))
            fc = _fin(b.get("Mn(Fc)"))
            o_val = (fo * fo) if fo is not None else None
            c_val = (fc * fc) if fc is not None else None
        d0 = _interp_by_s2(s2, ml_final, "D0")
        s_val = _interp_by_s2(s2, ml_final, "S")
        d_val = (d0 * d0 * c_val) if (d0 is not None and c_val is not None) else None
        out.append((o_val, c_val, _fin(d_val), _fin(s_val)))
    return out, obs_labels


def _build_factual_summary(stats_dicts, is_spa=False, is_geom=False, fsc_post=None, outliers=None, adp_chains=None):
    s0, s1 = stats_dicts[0], stats_dicts[-1]
    ncyc = int(s1["Ncyc"])
    d0 = s0.get("data", {}).get("summary", {})
    d1 = s1.get("data", {}).get("summary", {})
    bullets = []
    has_warn = False

    if is_geom:
        b0 = _fin(get_geom_stat(s0, "rmsd", "bond"))
        b1 = _fin(get_geom_stat(s1, "rmsd", "bond"))
        a0 = _fin(get_geom_stat(s0, "rmsd", "angle"))
        a1 = _fin(get_geom_stat(s1, "rmsd", "angle"))
        head = f"Geometry optimization finished ({ncyc} cycles)"
        if b0 is not None and b1 is not None:
            head += f": Bond RMSD {b0:.4f} → {b1:.4f} Å"
            msg = f"Bond RMSD {b0:.4f} → {b1:.4f} Å"
            if a0 is not None and a1 is not None:
                msg += f"; Angle RMSD {a0:.2f}° → {a1:.2f}°"
            bullets.append({"type": "ok", "text": msg + "."})
    elif is_spa:
        f0 = _fin(d0.get("FSCaverage"))
        fpost = fsc_post.get("summary", {}) if fsc_post else {}
        f1 = _fin(fpost.get("FSCaverage", d1.get("FSCaverage")))
        head = f"Refinement finished ({ncyc} cycles)"
        if f1 is not None:
            if f0 is not None and not fpost:
                head += f": FSCaverage {f0:.4f} → {f1:.4f} ({f1 - f0:+.4f})"
            else:
                head += f": FSCaverage = {f1:.4f}"
        if "FSCaverage_half1" in fpost and "FSCaverage_half2" in fpost:
            h1 = float(fpost["FSCaverage_half1"])
            h2 = float(fpost["FSCaverage_half2"])
            bullets.append({
                "type": "ok",
                "text": f"Cross-validated map–model FSCaverage: half-map 1 (work) = {h1:.4f}, half-map 2 (validation) = {h2:.4f}.",
            })
    else:
        r_work_key = next((k for k in ("Rwork", "R1work", "R", "R1") if k in d1), None)
        r_free_key = next((k for k in ("Rfree", "R1free") if k in d1), None)
        cc_work_avg = next((k for k in ("CCIworkavg", "CCFworkavg", "CCIavg", "CCFavg") if k in d1), None)
        cc_free_avg = next((k for k in ("CCIfreeavg", "CCFfreeavg") if k in d1), None)
        cc_work_bin = cc_work_avg[:-3] if (cc_work_avg and cc_work_avg.endswith("avg")) else cc_work_avg
        cc_free_bin = cc_free_avg[:-3] if (cc_free_avg and cc_free_avg.endswith("avg")) else cc_free_avg

        head = f"Refinement finished ({ncyc} cycles)"
        if r_work_key and r_work_key in d0:
            rw0, rw1 = float(d0[r_work_key]), float(d1[r_work_key])
            head += f": {r_work_key} {rw0:.4f} → {rw1:.4f} ({rw1 - rw0:+.4f})"
            if r_free_key and r_free_key in d0:
                rf0, rf1 = float(d0[r_free_key]), float(d1[r_free_key])
                head += f", {r_free_key} {rf0:.4f} → {rf1:.4f} ({rf1 - rf0:+.4f})"
                if rf1 > rf0 + 1e-4:
                    has_warn = True

        parts = []
        if r_free_key and r_free_key in d0 and float(d1[r_free_key]) > float(d0[r_free_key]) + 1e-4:
            rf0, rf1 = float(d0[r_free_key]), float(d1[r_free_key])
            parts.append(f"{r_free_key} increased by {rf1 - rf0:+.4f} ({rf0:.4f} → {rf1:.4f})")
        if cc_free_avg and cc_free_avg in d0:
            cf0, cf1 = float(d0[cc_free_avg]), float(d1[cc_free_avg])
            lbl = cc_free_bin or cc_free_avg
            parts.append(f"{lbl} {cf0:.4f} → {cf1:.4f} ({cf1 - cf0:+.4f})")
        elif cc_work_avg and cc_work_avg in d0:
            cw0, cw1 = float(d0[cc_work_avg]), float(d1[cc_work_avg])
            lbl = cc_work_bin or cc_work_avg
            parts.append(f"{lbl} {cw0:.4f} → {cw1:.4f} ({cw1 - cw0:+.4f})")
        weights = [float(s["weight"]) for s in stats_dicts if _fin(s.get("weight")) is not None]
        if len(weights) >= 2 and abs(weights[-1] - weights[0]) > 1e-6:
            parts.append(f"weight adjusted {weights[0]:.3g} → {weights[-1]:.3g}")
        if parts:
            btype = "warn" if has_warn else "ok"
            msg = "; ".join(parts) + "."
            bullets.append({"type": btype, "text": msg[0].upper() + msg[1:]})

        bins = s1.get("data", {}).get("binned", [])
        if bins:
            b = bins[-1]
            shell_items = [
                f"{k} = {float(b[k]):.4f}"
                for k in (r_work_key, r_free_key, cc_work_bin, cc_free_bin)
                if k and _fin(b.get(k)) is not None
            ]
            if shell_items:
                bullets.append({
                    "type": "info",
                    "text": f"Outer shell ({b['d_max']:.2f}–{b['d_min']:.2f} Å): " + ", ".join(shell_items) + ".",
                })

        if "twin_alpha" in s1 and s1["twin_alpha"]:
            tw_str = ", ".join(f"{op}: {float(a):.3f}" for op, a in s1["twin_alpha"].items())
            bullets.append({"type": "info", "text": f"Twin domain fractions: {tw_str}."})

    if "occ_const" in s1 and "occ" in s1["occ_const"]:
        max_viol = max((abs(float(v)) for v in s1["occ_const"].get("violation", [0.0])), default=0.0)
        n_const = len(s1["occ_const"]["occ"])
        bullets.append({
            "type": "ok",
            "text": f"Group occupancy constraints active ({n_const} constraint{'s' if n_const != 1 else ''}, max violation = {max_viol:.2e}).",
            "jump": "sec-occ",
        })

    outliers = outliers or []
    if outliers:
        w = outliers[0]
        bullets.append({
            "type": "warn",
            "text": f"{len(outliers)} geometry outlier{'s' if len(outliers) != 1 else ''} in final model — "
                    f"largest |Z| is {w['type']} {w['atoms']} ({w['obs']} vs {w['ideal']} ideal, Z = {w['z']:+.2f}).",
            "jump": "sec-outliers",
        })
    else:
        bullets.append({"type": "ok", "text": "0 geometry outliers in final model."})

    if adp_chains:
        c_all = adp_chains[-1]
        bullets.append({
            "type": "info",
            "text": f"Overall B-values: median = {c_all['med']:.1f} Å² (min = {c_all['min']:.1f}, max = {c_all['max']:.1f} Å²).",
            "jump": "sec-restraints",
        })

    return {
        "level": "warning" if (has_warn or len(outliers) > 0) else "success",
        "headline": head,
        "bullets": bullets,
    }


def build_report_payload(stats, mode="xtal", st=None, args=None, ll=None,
                         cfg=None, topo=None, link_info=None,
                         target_bond_rmsz_range=None, extra_meta=None):
    extra_meta = extra_meta or {}
    if stats and "geom" in stats[0] and hasattr(stats[0]["geom"].get("summary"), "to_dict"):
        stats_dicts = convert_stats_to_dicts(stats)
    else:
        stats_dicts = stats

    s0, s1 = stats_dicts[0], stats_dicts[-1]
    is_spa = (mode == "spa")
    is_geom = (mode == "geom")
    prefix = getattr(args, "output_prefix", None) or extra_meta.get("prefix") or "refined"
    program = _detect_program(mode)
    ncyc = int(s1["Ncyc"])

    outliers0 = _extract_outliers(s0)
    outliers = _extract_outliers(s1)
    restraints = _extract_restraints(s0, s1)
    adp_chains = [] if is_geom else _extract_adp_chains(st)
    chain_info = _extract_chain_info(topo)
    occ_groups = _extract_occ_groups(stats_dicts, cfg=cfg)

    # Metadata
    model_raw = getattr(args, "model", None) or extra_meta.get("model_in") or ""
    model_in = os.path.basename(model_raw) or (st.name if st is not None else "model")
    adp_arg = getattr(args, "adp", "fix" if is_geom else "iso")
    adp_label = {"fix": "Fixed", "iso": "Isotropic", "aniso": "Anisotropic (6 params/atom)"}.get(adp_arg, str(adp_arg))

    if is_geom:
        source_str = "Geometry restraints only"
        reso_str = "N/A"
        sym_str = (st.spacegroup_hm.strip() if (st is not None and st.spacegroup_hm) else "") or "P 1"
        if st is not None and st.cell.is_crystal():
            c = st.cell
            cell_str = f"{c.a:.2f}, {c.b:.2f}, {c.c:.2f} Å · {c.alpha:.2f}°, {c.beta:.2f}°, {c.gamma:.2f}°"
        else:
            cell_str = "N/A"
        data_in = "None (geometry restraints only)"
        solvent_str = "N/A"
        scaling_str = "N/A"
        title = f"{prefix} — Coordinate Geometry Optimization"
    elif is_spa:
        src_name = {"electron": "Electron", "xray": "X-ray", "neutron": "Neutron", "custom": "Custom"}.get(
            getattr(args, "source", "electron"), "Electron"
        )
        if getattr(args, "halfmaps", None):
            source_str = f"{src_name} (Half-maps)"
            data_in = ", ".join(os.path.basename(p) for p in args.halfmaps)
        elif getattr(args, "map", None):
            source_str = f"{src_name} (Single map)"
            data_in = os.path.basename(args.map)
        elif getattr(args, "hklin", None):
            source_str = f"{src_name} (MTZ)"
            data_in = os.path.basename(args.hklin)
        else:
            source_str = src_name
            data_in = "Map"
        d_res = getattr(args, "resolution", None)
        fsc_post = extra_meta.get("fsc_post")
        fsc_full_bins = extra_meta.get("fsc_full_bins")
        if not fsc_full_bins and extra_meta.get("fsc_json") and os.path.isfile(extra_meta["fsc_json"]):
            with open(extra_meta["fsc_json"], "r", encoding="utf-8") as f:
                fsc_full_bins = json.load(f)
        if not fsc_full_bins:
            fsc_full_bins = fsc_post.get("binned", []) if fsc_post else []
        nyq = _fin(extra_meta.get("nyquist"))
        if nyq is None and fsc_full_bins and not getattr(args, "fsc_resolution", None):
            nyq = _fin(fsc_full_bins[-1].get("d_min"))
        if d_res and nyq:
            reso_str = f"{float(d_res):.2f} Å (Nyquist {nyq:.2f} Å)"
        elif d_res:
            reso_str = f"{float(d_res):.2f} Å"
        else:
            reso_str = "N/A"
        pg = getattr(args, "pg", None) or "C1"
        if getattr(args, "twist", None) is not None and getattr(args, "rise", None) is not None:
            sym_str = f"{pg} (helical twist {args.twist}°, rise {args.rise} Å)"
        else:
            sym_str = pg
        if st is not None and st.cell.a > 0:
            c = st.cell
            box_parts = [f"{c.a:.1f} × {c.b:.1f} × {c.c:.1f} Å"]
        else:
            box_parts = []
        if getattr(args, "pixel_size", None):
            box_parts.append(f"Pixel size {args.pixel_size:.3f} Å")
        if not getattr(args, "no_mask", False) and getattr(args, "mask_radius", None):
            box_parts.append(f"Mask radius {args.mask_radius:.1f} Å")
        cell_str = " · ".join(box_parts) or "N/A"
        cv_txt = "cross-validation: throughout" if getattr(args, "cross_validation", False) else "no cross-validation"
        solvent_str = f"Map masking ({cv_txt})"
        scaling_str = f"Mask for Fo−Fc: {os.path.basename(args.mask_for_fofc)}" if getattr(args, "mask_for_fofc", None) else "Unmasked / radius-masked Fo−Fc"
        title = f"{prefix} — Cryo-EM SPA Refinement"
    else:
        src_name = {"electron": "Electron", "xray": "X-ray", "neutron": "Neutron", "custom": "Custom"}.get(
            getattr(args, "source", "xray"), "X-ray"
        )
        bins_final = s1.get("data", {}).get("binned", [])
        has_int = ("Mn(Io)" in bins_final[0]) if bins_final else bool(getattr(ll, "is_int", False))
        obs_kind = "Intensities" if has_int else "Amplitudes"
        twin_tag = ", Twinned" if (ll is not None and getattr(ll, "twin_data", None)) or ("twin_alpha" in s1) else ""
        source_str = f"{src_name} ({obs_kind}{twin_tag})"
        if bins_final:
            reso_str = f"{bins_final[0]['d_max']:.2f} – {bins_final[-1]['d_min']:.2f} Å"
        else:
            reso_str = "N/A"
        if ll is not None and getattr(ll, "hkldata", None) is not None and ll.hkldata.sg is not None:
            sym_str = ll.hkldata.sg.xhm()
            c = ll.hkldata.cell
        elif st is not None:
            sym_str = st.spacegroup_hm.strip() or "P 1"
            c = st.cell
        else:
            sym_str = "P 1"
            c = None
        cell_str = f"{c.a:.2f}, {c.b:.2f}, {c.c:.2f} Å · {c.alpha:.2f}°, {c.beta:.2f}°, {c.gamma:.2f}°" if c else "N/A"
        hklin_name = os.path.basename(getattr(args, "hklin", "") or "") or "reflections"
        labin_str = getattr(args, "labin", None)
        data_in = f"{hklin_name} ({labin_str})" if labin_str else hklin_name

        if ll is not None and getattr(ll, "use_solvent", 0):
            mask_kind = "Non-binary solvent mask" if getattr(ll, "use_non_binary_mask", False) else "Binary solvent mask"
            k_sol = getattr(ll.scaling, "k_sol", None)
            b_sol = getattr(ll.scaling, "b_sol", None)
            if k_sol is not None and b_sol is not None:
                solvent_str = f"{mask_kind} (k_sol = {float(k_sol):.2f}, B_sol = {float(b_sol):.1f} Å²)"
            else:
                solvent_str = mask_kind
        else:
            solvent_str = "No bulk solvent"

        if ll is not None and getattr(ll, "b_aniso", None) is not None:
            b_el = ll.b_aniso.elements_pdb()
            scaling_str = "B_aniso = ({:+.2f}, {:+.2f}, {:+.2f}, {:+.2f}, {:+.2f}, {:+.2f}) Å²".format(*b_el)
        else:
            scaling_str = "Isotropic overall scaling"
        title = f"{prefix} — {src_name} Crystallographic Refinement"

    # Cycles series
    d0_sum = s0.get("data", {}).get("summary", {})
    d1_sum = s1.get("data", {}).get("summary", {})
    r_work_key = next((k for k in ("Rwork", "R1work", "R", "R1") if k in d1_sum), None)
    r_free_key = next((k for k in ("Rfree", "R1free") if k in d1_sum), None)
    cc_work_avg = next((k for k in ("CCIworkavg", "CCFworkavg", "CCIavg", "CCFavg") if k in d1_sum), None)
    cc_free_avg = next((k for k in ("CCIfreeavg", "CCFfreeavg") if k in d1_sum), None)
    cc_work_lbl = cc_work_avg[:-3] if (cc_work_avg and cc_work_avg.endswith("avg")) else (cc_work_avg or "CCwork")
    cc_free_lbl = cc_free_avg[:-3] if (cc_free_avg and cc_free_avg.endswith("avg")) else cc_free_avg

    def _geom_cyc(s, col, restr):
        return _fin(get_geom_stat(s, col, restr))

    def _data_cyc(s, key):
        return _fin(s.get("data", {}).get("summary", {}).get(key))

    def _step_cyc(s, key):
        return _fin(s.get("step", {}).get(key))

    cyc_obj = {
        "Ncyc": [int(s["Ncyc"]) for s in stats_dicts],
        "Rwork": [_data_cyc(s, r_work_key) for s in stats_dicts] if r_work_key else [],
        "Rfree": [_data_cyc(s, r_free_key) for s in stats_dicts] if r_free_key else [],
        "rLabel": [r_work_key or "Rwork", r_free_key],
        "CCwork": [_data_cyc(s, "FSCaverage" if is_spa else cc_work_avg) for s in stats_dicts] if (is_spa or cc_work_avg) else [],
        "CCfree": [_data_cyc(s, cc_free_avg) for s in stats_dicts] if cc_free_avg else [],
        "ccLabel": ["FSCaverage" if is_spa else cc_work_lbl, None if is_spa else cc_free_lbl],
        "zBOND": [_geom_cyc(s, "rmsz", "bond") for s in stats_dicts],
        "zANGL": [_geom_cyc(s, "rmsz", "angle") for s in stats_dicts],
        "rmsBOND": [_geom_cyc(s, "rmsd", "bond") for s in stats_dicts],
        "rmsANGL": [_geom_cyc(s, "rmsd", "angle") for s in stats_dicts],
        "negLL": [
            _fin(s.get("fval", _geom_cyc(s, "rmsz", "bond"))) if is_geom
            else _data_cyc(s, "-LL")
            for s in stats_dicts
        ],
        "weight": [_fin(s.get("weight")) for s in stats_dicts],
        "rms_dxyz": [0.0 if i == 0 else (_step_cyc(s, "rms_dxyz") or 0.0) for i, s in enumerate(stats_dicts)],
        "max_dxyz": [0.0 if i == 0 else (_step_cyc(s, "max_dxyz") or 0.0) for i, s in enumerate(stats_dicts)],
        "rms_dB": [0.0 if i == 0 else (_step_cyc(s, "rms_dB") or 0.0) for i, s in enumerate(stats_dicts)],
        "max_dB": [0.0 if i == 0 else (_step_cyc(s, "max_dB") or 0.0) for i, s in enumerate(stats_dicts)],
        "rms_docc": [0.0 if i == 0 else (_step_cyc(s, "rms_docc") or 0.0) for i, s in enumerate(stats_dicts)],
        "max_docc": [0.0 if i == 0 else (_step_cyc(s, "max_docc") or 0.0) for i, s in enumerate(stats_dicts)],
    }
    if is_geom and stats_dicts:
        # For cycle 0 in geom-only, step is absent; use cycle 1's f0 if available
        f0_cyc1 = _fin(stats_dicts[1].get("step", {}).get("f0")) if len(stats_dicts) > 1 else None
        if f0_cyc1 is not None:
            cyc_obj["negLL"][0] = f0_cyc1

    # Resolution shells & ML params
    shells = []
    spa_refine_shells = []
    has_post_fsc = False
    spa_cv_half1 = False
    ml_rows = []
    obs_labels = ["Mn(Io)", "Mn(Ic)", "Mn(|∑DFc|²)", "Σ"]

    if is_spa:
        obs_labels = ["Mn(|Fo|²)", "Mn(|Fc|²)", "Mn(|DFc|²)", "Σ"]
        spa_cv_half1 = bool(
            (ll is not None and getattr(ll, "lab_obs", "") == "F_map1")
            or getattr(args, "cross_validation", False)
        )
        bins0 = s0.get("data", {}).get("binned", [])
        bins_last = s1.get("data", {}).get("binned", [])
        has_post_fsc = bool(fsc_full_bins)
        bins1_raw = fsc_full_bins or bins_last
        ml1_raw = s1.get("data", {}).get("ml", [])
        if ll is not None and getattr(ll, "hkldata", None) is not None and "ml" in ll.hkldata.binned_df:
            ml1_raw = ll.hkldata.binned_df["ml"].to_dict(orient="records")

        for m in ml1_raw:
            dmin = _fin(m.get("d_min"))
            dval = _fin(m.get("D"))
            sval = _fin(m.get("S"))
            if dmin is not None and dval is not None:
                ml_rows.append({"d_min": dmin, "D0": dval, "D1": None, "S": sval or 0.0, "FOM": None})

        bins0_by_dmin = [(_fin(b.get("d_min")), b) for b in bins0 if _fin(b.get("d_min")) is not None]
        for i, b in enumerate(bins_last):
            dmax, dmin = _fin(b.get("d_max")), _fin(b.get("d_min"))
            if not dmax or not dmin:
                continue
            if i < len(bins0) and abs((_fin(bins0[i].get("d_min")) or 0.0) - dmin) < 1e-3:
                b0_m = bins0[i]
            else:
                b0_m = next(( cand for dm0, cand in bins0_by_dmin if abs(dm0 - dmin) < 1e-3 ), {})
            spa_refine_shells.append({
                "d_max": dmax,
                "d_min": dmin,
                "ncoeffs": int(b.get("ncoeffs", 0)),
                "fsc0": _fin(b0_m.get("fsc_model", b0_m.get("fsc_FC_full"))),
                "fsc1": _fin(b.get("fsc_model", b.get("fsc_FC_full"))),
            })

        for b in bins1_raw:
            dmax, dmin = _fin(b.get("d_max")), _fin(b.get("d_min"))
            if not dmax or not dmin:
                continue
            s2 = 0.5 * (1.0 / (dmax * dmax) + 1.0 / (dmin * dmin))
            obs_p = _fin(b.get("power_FP", b.get("power_F_map1")))
            calc_p = _fin(b.get("power_FC"))
            d_interp = _interp_by_s2(s2, ml1_raw, "D")
            s_interp = _interp_by_s2(s2, ml1_raw, "S")
            dfc_p = (d_interp * d_interp * calc_p) if (d_interp is not None and calc_p is not None) else None
            fsc_mod = _fin(b.get("fsc_model", b.get("fsc_FC_full")))
            fsc_half = _fin(b.get("fsc_half", b.get("fsc_half_masked_corrected")))
            fsc_sqrt = _fin(b.get("fsc_full_sqrt"))
            if fsc_sqrt is None and fsc_half is not None and fsc_half > 0:
                fsc_sqrt = math.sqrt(2.0 * fsc_half / (1.0 + fsc_half))
            shells.append({
                "d_max": dmax,
                "d_min": dmin,
                "n_work": int(b.get("ncoeffs", 0)),
                "n_free": 0,
                "cmpl": 100.0,
                "obs": obs_p,
                "calc": calc_p,
                "dfc": _fin(dfc_p),
                "sigma": _fin(s_interp),
                "ccw": fsc_mod,
                "ccf": fsc_sqrt,
                "fsc_half": fsc_half,
                "fsc_h1": _fin(b.get("fsc_model_half1", b.get("fsc_FC_half1"))),
                "fsc_h2": _fin(b.get("fsc_model_half2", b.get("fsc_FC_half2"))),
            })
    elif not is_geom:
        bins0 = s0.get("data", {}).get("binned", [])
        bins1 = s1.get("data", {}).get("binned", [])
        ml1 = s1.get("data", {}).get("ml", [])
        sig_tuples, obs_labels = _compute_xtal_shell_signals(ll, bins1, ml1)

        for i, b in enumerate(bins1):
            b0_match = bins0[i] if i < len(bins0) else {}
            o_val, c_val, d_val, s_val = sig_tuples[i] if i < len(sig_tuples) else (None, None, None, None)
            shells.append({
                "d_max": _fin(b.get("d_max")),
                "d_min": _fin(b.get("d_min")),
                "n_work": int(b.get("n_work", b.get("n_obs", 0))),
                "n_free": int(b.get("n_free", 0)),
                "cmpl": _fin(b.get("Cmpl")) or 0.0,
                "obs": o_val,
                "calc": c_val,
                "dfc": d_val,
                "sigma": s_val,
                "rw": _fin(b.get(r_work_key)) if r_work_key else None,
                "rf": _fin(b.get(r_free_key)) if r_free_key else None,
                "rw0": _fin(b0_match.get(r_work_key)) if r_work_key else None,
                "rf0": _fin(b0_match.get(r_free_key)) if r_free_key else None,
                "ccw": _fin(b.get(cc_work_lbl)) if cc_work_lbl else None,
                "ccf": _fin(b.get(cc_free_lbl)) if cc_free_lbl else None,
                "ccw0": _fin(b0_match.get(cc_work_lbl)) if cc_work_lbl else None,
                "ccf0": _fin(b0_match.get(cc_free_lbl)) if cc_free_lbl else None,
            })

        for m in ml1:
            dmin = _fin(m.get("d_min"))
            if dmin is None:
                continue
            fom = _fin(m.get("FOM_a"))
            if fom is None:
                fom = _fin(m.get("FOM_c"))
            ml_rows.append({
                "d_min": dmin,
                "D0": _fin(m.get("D0")),
                "D1": _fin(m.get("D1")),
                "S": _fin(m.get("S")) or 0.0,
                "FOM": fom,
            })

    # KPI cards
    kpis = []
    zb0, zb1 = cyc_obj["zBOND"][0], cyc_obj["zBOND"][-1]
    rb0, rb1 = cyc_obj["rmsBOND"][0], cyc_obj["rmsBOND"][-1]
    za0, za1 = cyc_obj["zANGL"][0], cyc_obj["zANGL"][-1]
    ra0, ra1 = cyc_obj["rmsANGL"][0], cyc_obj["rmsANGL"][-1]
    n_out0 = len(outliers0)
    n_out1 = len(outliers)

    tband = None
    if target_bond_rmsz_range and not callable(target_bond_rmsz_range) and len(target_bond_rmsz_range) == 2:
        tband = [float(target_bond_rmsz_range[0]), float(target_bond_rmsz_range[1])]

    if is_geom:
        f0_v, f1_v = cyc_obj["negLL"][0], cyc_obj["negLL"][-1]
        kpis.append({
            "label": "Geometry Target",
            "main": f"{f1_v:,.1f}" if f1_v is not None else "—",
            "start": f"{f0_v:,.1f}" if f0_v is not None else "—",
            "delta": f"{f1_v - f0_v:+,.1f}" if (f0_v is not None and f1_v is not None) else "",
            "good": True,
            "sub": "Restraint residual",
        })
    elif is_spa:
        fpost = (extra_meta.get("fsc_post") or {}).get("summary", {})
        f0_v = _fin(d0_sum.get("FSCaverage"))
        f1_v = _fin(fpost.get("FSCaverage", d1_sum.get("FSCaverage")))
        kpis.append({
            "label": "FSCaverage",
            "main": f"{f1_v:.4f}" if f1_v is not None else "—",
            "start": f"{f0_v:.4f}" if f0_v is not None else "—",
            "delta": f"{f1_v - f0_v:+.4f}" if (f0_v is not None and f1_v is not None and not fpost) else "",
            "good": True,
            "sub": f"d_min = {float(args.resolution):.2f} Å" if getattr(args, "resolution", None) else "Map–model FSC",
        })
        if "FSCaverage_half1" in fpost and "FSCaverage_half2" in fpost:
            h1, h2 = float(fpost["FSCaverage_half1"]), float(fpost["FSCaverage_half2"])
            kpis.append({
                "label": "FSCavg (half1 / half2)",
                "main": f"{h1:.4f} / {h2:.4f}",
                "start": "work / validation",
                "delta": f"Δ = {h1 - h2:+.4f}",
                "good": abs(h1 - h2) < 0.05,
                "sub": "Cross-validated half-maps",
            })
    else:
        if r_work_key and r_free_key:
            rw0, rw1 = float(d0_sum[r_work_key]), float(d1_sum[r_work_key])
            rf0, rf1 = float(d0_sum[r_free_key]), float(d1_sum[r_free_key])
            kpis.append({
                "label": f"{r_work_key} / {r_free_key}",
                "main": f"{rw1:.4f} / {rf1:.4f}",
                "start": f"{rw0:.4f} / {rf0:.4f}",
                "delta": f"{rw1 - rw0:+.4f} / {rf1 - rf0:+.4f}",
                "good": rf1 <= rf0 + 1e-4,
                "sub": f"{r_free_key} − {r_work_key} = {rf1 - rw1:.4f}",
            })
        elif r_work_key:
            rw0, rw1 = float(d0_sum[r_work_key]), float(d1_sum[r_work_key])
            kpis.append({
                "label": r_work_key,
                "main": f"{rw1:.4f}",
                "start": f"{rw0:.4f}",
                "delta": f"{rw1 - rw0:+.4f}",
                "good": rw1 <= rw0 + 1e-4,
                "sub": "All reflections (no free set)",
            })
        if cc_work_avg and cc_free_avg:
            cw0, cw1 = float(d0_sum[cc_work_avg]), float(d1_sum[cc_work_avg])
            cf0, cf1 = float(d0_sum[cc_free_avg]), float(d1_sum[cc_free_avg])
            outer_cc = shells[-1]["ccf"] if shells else None
            kpis.append({
                "label": f"{cc_work_lbl} / {cc_free_lbl}",
                "main": f"{cw1:.4f} / {cf1:.4f}",
                "start": f"{cw0:.4f} / {cf0:.4f}",
                "delta": f"{cw1 - cw0:+.4f} / {cf1 - cf0:+.4f}",
                "good": cf1 >= cf0 - 1e-4,
                "sub": f"Outer shell {cc_free_lbl} = {outer_cc:.3f}" if outer_cc is not None else "",
            })
        elif cc_work_avg:
            cw0, cw1 = float(d0_sum[cc_work_avg]), float(d1_sum[cc_work_avg])
            outer_cc = shells[-1]["ccw"] if shells else None
            kpis.append({
                "label": cc_work_lbl,
                "main": f"{cw1:.4f}",
                "start": f"{cw0:.4f}",
                "delta": f"{cw1 - cw0:+.4f}",
                "good": cw1 >= cw0 - 1e-4,
                "sub": f"Outer shell {cc_work_lbl} = {outer_cc:.3f}" if outer_cc is not None else "",
            })

    has_bond_kpi = rb1 is not None and zb1 is not None
    has_angl_kpi = ra1 is not None and za1 is not None
    if has_bond_kpi or has_angl_kpi:
        w_last = cyc_obj["weight"][-1]
        geom_rows = []
        start_parts = []
        if has_bond_kpi:
            geom_rows.append({"name": "Bond", "val": f"{rb1:.4f} Å ({zb1:.2f})"})
            if rb0 is not None and zb0 is not None:
                start_parts.append(f"{rb0:.4f} Å ({zb0:.2f})")
        if has_angl_kpi:
            geom_rows.append({"name": "Angle", "val": f"{ra1:.2f}° ({za1:.2f})"})
            if ra0 is not None and za0 is not None:
                start_parts.append(f"{ra0:.2f}° ({za0:.2f})")
        kpis.append({
            "label": "Bond & Angle RMSD (rmsZ)",
            "main": " / ".join(r["val"] for r in geom_rows),
            "rows": geom_rows,
            "start": " | ".join(start_parts) if start_parts else "—",
            "delta": "",
            "good": True,
            "sub": f"Final weight = {w_last:.3g}" if (not is_geom and w_last is not None) else "",
            "jump": "sec-restraints",
        })
    max_z_out = max((abs(o["z"]) for o in outliers), default=0.0)
    kpis.append({
        "label": "Geometry Outliers",
        "main": str(n_out1),
        "start": f"{n_out0} at Cycle 0",
        "delta": "0 violations" if n_out1 == 0 else f"Max |Z| = {max_z_out:.2f}",
        "good": n_out1 == 0,
        "sub": "Click to inspect" if n_out1 > 0 else "No outlier violations",
        "jump": "sec-outliers",
    })

    # Next-step quick actions
    actions = []
    if is_geom:
        actions.append({"label": "Open in Coot", "cmd": f"coot --pdb {prefix}.pdb"})
    elif is_spa:
        if os.path.isfile(f"{prefix}_coot.py") or not getattr(args, "hklin", None):
            actions.append({"label": "Open in Coot", "cmd": f"coot --script {prefix}_coot.py"})
            actions.append({"label": "Open in ChimeraX / ISOLDE", "cmd": f"chimerax {prefix}_chimerax.cxc"})
            actions.append({
                "label": "List Fo−Fc peaks in ASU",
                "cmd": f"servalcat util map_peaks --map {prefix}_normalized_fofc.mrc --model {prefix}.pdb --abs_level 4.0",
            })
        else:
            actions.append({"label": "Open in Coot", "cmd": f"coot --pdb {prefix}.pdb"})
    else:
        actions.append({"label": "Open in Coot", "cmd": f"coot --pdb {prefix}.pdb --auto {prefix}.mtz"})
        actions.append({
            "label": "List Fo−Fc peaks (≥4.5σ)",
            "cmd": f"servalcat util map_peaks --mtz {prefix}.mtz --model {prefix}.mmcif --sigma_level 4.5",
        })

    verdict = _build_factual_summary(
        stats_dicts, is_spa=is_spa, is_geom=is_geom,
        fsc_post=extra_meta.get("fsc_post"), outliers=outliers, adp_chains=adp_chains,
    )

    payload = {
        "program": program,
        "version": servalcat.__version__,
        "prefix": os.path.basename(prefix),
        "title": title,
        "isSpa": is_spa,
        "isGeomOnly": is_geom,
        "spaResolution": _fin(getattr(args, "resolution", None)) if is_spa else None,
        "hasPostFsc": has_post_fsc,
        "spaCvHalf1": spa_cv_half1,
        "meta": {
            "source": source_str,
            "resolution": reso_str,
            "spacegroup": sym_str,
            "cell": cell_str,
            "adp_mode": adp_label,
            "cycles": ncyc,
            "solvent": solvent_str,
            "aniso_b": scaling_str,
            "model_in": model_in,
            "data_in": data_in,
            "command": _format_cli(mode),
        },
        "verdict": verdict,
        "kpis": kpis[:5],
        "targetBand": tband,
        "cycles": cyc_obj,
        "shells": shells,
        "spaRefineShells": spa_refine_shells,
        "obsLabels": obs_labels,
        "ml": ml_rows,
        "outliers0": outliers0,
        "outliers": outliers,
        "restraints": restraints,
        "adpChains": adp_chains,
        "chainInfo": chain_info,
        "linkInfo": link_info,
        "occGroups": occ_groups,
        "actions": actions,
    }
    return _clean_for_json(payload)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>__PAGE_TITLE__</title>
  <style>
    :root {
      --background: #f8fafc; --card: #ffffff; --border: #e2e8f0; --card-border: #f1f5f9;
      --foreground: #0f172a; --muted-foreground: #64748b; --code-foreground: #0f172a;
      --primary: #2563eb; --primary-foreground: #ffffff;
      --secondary: #e2e8f0; --secondary-foreground: #1e293b;
      --link: #2563eb; --success: #16a34a; --warning: #d97706; --error: #dc2626;
      --chart-1: #2563eb; --chart-2: #ea580c; --chart-3: #16a34a;
      --chart-4: #9333ea; --chart-5: #0891b2; --chart-6: #dc2626;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --background: #0b1120; --card: #111827; --border: #1f2937; --card-border: #1e293b;
        --foreground: #f1f5f9; --muted-foreground: #94a3b8; --code-foreground: #e2e8f0;
        --primary: #3b82f6; --primary-foreground: #ffffff;
        --secondary: #1e293b; --secondary-foreground: #e2e8f0;
        --link: #60a5fa; --success: #22c55e; --warning: #f59e0b; --error: #ef4444;
        --chart-1: #60a5fa; --chart-2: #fb923c; --chart-3: #4ade80;
        --chart-4: #c084fc; --chart-5: #22d3ee; --chart-6: #f87171;
      }
    }
    *, *::before, *::after { box-sizing: border-box; }
    body {
      margin: 0; padding: 0;
      background: var(--background); color: var(--foreground);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 14px; line-height: 1.45;
      -webkit-font-smoothing: antialiased;
    }
    code, pre, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
    .tabular { font-variant-numeric: tabular-nums; }
    .container { max-width: 1280px; margin: 0 auto; padding: 20px 24px 36px; display: flex; flex-direction: column; gap: 16px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }
    .kpi-card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px; display: flex; flex-direction: column; justify-content: space-between; gap: 6px; transition: border-color 0.15s; }
    .kpi-card.clickable { cursor: pointer; }
    .kpi-card.clickable:hover { border-color: var(--muted-foreground); }
    .plots-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
    .plots-grid.single { grid-template-columns: minmax(0, 1fr); }
    .two-col { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
    @media (max-width: 960px) {
      .plots-grid, .two-col { grid-template-columns: minmax(0, 1fr); }
      .container { padding: 14px; }
    }
    .row-between { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
    .row-wrap { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
    .muted { color: var(--muted-foreground); }
    .xs { font-size: 12px; }
    .sm { font-size: 13px; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 5px; font-size: 12px; font-weight: 600; }
    .badge-sec { background: var(--secondary); color: var(--secondary-foreground); }
    .meta-pill { padding: 4px 10px; border-radius: 6px; background: var(--background); border: 1px solid var(--border); font-size: 12px; color: var(--muted-foreground); }
    .meta-pill strong { color: var(--foreground); }
    .btn {
      padding: 3px 9px; border-radius: 5px; border: 1px solid var(--border);
      background: var(--card); color: var(--foreground); font-size: 12px; cursor: pointer;
    }
    .btn:hover { opacity: 0.85; }
    .btn-tab {
      padding: 4px 9px; border-radius: 5px; border: none; background: transparent;
      color: var(--muted-foreground); font-size: 12px; font-weight: 500; cursor: pointer;
    }
    .btn-tab:hover { color: var(--foreground); }
    .btn-tab.active { background: var(--secondary); color: var(--secondary-foreground); }
    .btn-pill {
      display: inline-flex; align-items: center; gap: 6px; padding: 2px 8px;
      border-radius: 5px; border: 1px solid var(--border); background: transparent;
      color: var(--foreground); font-size: 12px; cursor: pointer;
    }
    .btn-pill.dim { opacity: 0.42; text-decoration: line-through; }
    .link-btn { background: none; border: none; padding: 0; margin-left: 4px; color: var(--link); text-decoration: underline; font-size: 12px; font-weight: 500; cursor: pointer; }
    h1 { margin: 4px 0 0; font-size: 19px; font-weight: 650; letter-spacing: -0.01em; }
    h2 { margin: 0; font-size: 15px; font-weight: 600; }
    h3 { margin: 0; font-size: 14px; font-weight: 600; }
    p { margin: 0; }
    ul.verdict-list { list-style: none; margin: 10px 0 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
    ul.verdict-list li { display: flex; align-items: flex-start; gap: 8px; font-size: 12.5px; line-height: 1.45; }
    .dot { width: 8px; height: 8px; border-radius: 99px; margin-top: 5px; flex-shrink: 0; }
    details.acc { background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
    details.acc > summary { list-style: none; cursor: pointer; padding: 12px 16px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; user-select: none; }
    details.acc > summary::-webkit-details-marker { display: none; }
    details.acc[open] .chev { transform: rotate(90deg); }
    .chev { transition: transform 0.15s ease; color: var(--muted-foreground); }
    .acc-body { padding: 8px 16px 16px; border-top: 1px solid var(--card-border); }
    .table-wrap { overflow-x: auto; }
    .scroll-box { overflow: auto; }
    .scroll-box th { position: sticky; top: 0; background: var(--card); z-index: 1; box-shadow: 0 1px 0 var(--border); }
    table { width: 100%; border-collapse: collapse; font-size: 12px; text-align: left; }
    th { padding: 5px 10px 5px 0; color: var(--muted-foreground); font-weight: 600; white-space: nowrap; }
    td { padding: 5px 10px 5px 0; border-top: 1px solid var(--card-border); white-space: nowrap; }
    th.num, td.num { text-align: right; }
    th:last-child, td:last-child { padding-right: 0; }
    .action-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 8px; margin-top: 8px; }
    .action-item { display: flex; align-items: flex-start; justify-content: space-between; gap: 8px; background: var(--background); border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 12px; }
    .action-item .cmd-wrap { white-space: normal; overflow-wrap: anywhere; word-break: break-word; line-height: 1.45; }
    pre.cli-box { margin: 4px 0 0; padding: 10px 12px; border-radius: 8px; background: var(--background); border: 1px solid var(--border); color: var(--code-foreground); font-size: 12px; line-height: 1.5; white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; }
    input.search-in { padding: 4px 9px; border-radius: 5px; border: 1px solid var(--border); background: var(--background); color: var(--foreground); font-size: 12px; width: 190px; }
    .chart-svg { user-select: none; -webkit-user-select: none; touch-action: none; display: block; overflow: visible; }
    .tooltip {
      position: fixed; z-index: 50; pointer-events: none;
      padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
      background: var(--card); color: var(--foreground); font-size: 12px;
      box-shadow: 0 6px 18px rgba(0, 0, 0, 0.16); min-width: 175px;
    }
    .hidden { display: none !important; }
  </style>
</head>
<body>
  <div class="container">
    <header id="report-header" class="card"></header>
    <section id="verdict-banner"></section>
    <section id="kpi-grid" class="kpi-grid"></section>
    <section id="chains-links-top" class="hidden"></section>
    <section id="plots-grid" class="plots-grid"></section>
    <section id="quick-actions" class="card" style="padding: 12px 16px"></section>
    <section style="display:flex;flex-direction:column;gap:10px">
      <div class="row-between" style="padding:0 2px">
        <span class="xs muted" style="font-weight:600;text-transform:uppercase;letter-spacing:0.05em">Detailed Diagnostics (Expand / Collapse)</span>
        <div class="row-wrap">
          <button id="btn-expand-all" class="btn">Expand all</button>
          <button id="btn-collapse-all" class="btn">Collapse all</button>
        </div>
      </div>
      <div id="details-container" style="display:flex;flex-direction:column;gap:10px"></div>
    </section>
  </div>

<script>
const REPORT_DATA = __REPORT_JSON__;

function getThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  const v = (name, fb) => (cs.getPropertyValue(name) || "").trim() || fb;
  return {
    fg: v("--foreground", "#0f172a"),
    muted: v("--muted-foreground", "#64748b"),
    border: v("--border", "#e2e8f0"),
    card: v("--card", "#ffffff"),
    c1: v("--chart-1", "#2563eb"),
    c2: v("--chart-2", "#ea580c"),
    c3: v("--chart-3", "#16a34a"),
    c4: v("--chart-4", "#9333ea"),
    c5: v("--chart-5", "#0891b2"),
    c6: v("--chart-6", "#dc2626"),
    ok: v("--success", "#16a34a"),
    warn: v("--warning", "#d97706"),
    err: v("--error", "#dc2626")
  };
}

function escHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

const ChartRegistry = [];

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 500);
}

function downloadChartCsv(config) {
  const headers = [config.xTitle || "x", ...config.series.map(s => s.name)];
  const rows = [headers.join(",")];
  if (config.series.some(s => Array.isArray(s.xValues))) {
    const xSet = new Set();
    const maps = config.series.map(s => {
      const m = new Map();
      const sxs = s.xValues || config.xValues;
      sxs.forEach((xv, i) => {
        if (xv != null && Number.isFinite(xv)) {
          xSet.add(xv);
          if (s.values[i] != null) m.set(xv, s.values[i]);
        }
      });
      return m;
    });
    Array.from(xSet).sort((a, b) => a - b).forEach(xv => {
      rows.push([xv, ...maps.map(m => (m.has(xv) ? m.get(xv) : ""))].join(","));
    });
  } else {
    config.xValues.forEach((xv, i) => {
      const cols = [xv, ...config.series.map(s => (s.values[i] == null ? "" : s.values[i]))];
      rows.push(cols.join(","));
    });
  }
  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
  triggerDownload(blob, (config.filename || "servalcat_data") + ".csv");
}

function createInteractiveChart(container, config) {
  const validSeries = config.series.filter(s => Array.isArray(s.values) && s.values.some(v => v !== null && v !== undefined && !Number.isNaN(v)));
  const state = {
    hidden: new Set(validSeries.filter(s => s.hidden).map(s => s.name)),
    zoom: null,
    logY: !!config.logY
  };

  container.innerHTML = "";
  const wrap = document.createElement("div");
  wrap.style.display = "flex";
  wrap.style.flexDirection = "column";
  wrap.style.gap = "8px";

  const topBar = document.createElement("div");
  topBar.className = "row-between xs";

  const legendEl = document.createElement("div");
  legendEl.className = "row-wrap";

  const toolsEl = document.createElement("div");
  toolsEl.className = "row-wrap";

  const btnReset = document.createElement("button");
  btnReset.className = "btn hidden";
  btnReset.textContent = "Reset zoom";
  btnReset.onclick = () => { state.zoom = null; btnReset.classList.add("hidden"); render(); };
  toolsEl.appendChild(btnReset);

  if (config.allowLogY) {
    const btnLog = document.createElement("button");
    const syncLogLabel = () => {
      btnLog.textContent = state.logY ? "Log Y" : "Linear Y";
      btnLog.className = "btn";
      if (state.logY) {
        btnLog.style.background = "var(--primary)";
        btnLog.style.color = "var(--primary-foreground)";
      } else {
        btnLog.style.background = "";
        btnLog.style.color = "";
      }
    };
    syncLogLabel();
    btnLog.onclick = () => { state.logY = !state.logY; state.zoom = null; btnReset.classList.add("hidden"); syncLogLabel(); render(); };
    toolsEl.appendChild(btnLog);
  }

  const btnCsv = document.createElement("button");
  btnCsv.className = "btn";
  btnCsv.title = "Download plot data as CSV";
  btnCsv.textContent = "CSV";
  btnCsv.onclick = () => downloadChartCsv({ ...config, series: validSeries });
  toolsEl.appendChild(btnCsv);

  const btnSvg = document.createElement("button");
  btnSvg.className = "btn";
  btnSvg.title = "Download plot as SVG";
  btnSvg.textContent = "SVG";
  toolsEl.appendChild(btnSvg);

  topBar.appendChild(legendEl);
  topBar.appendChild(toolsEl);
  wrap.appendChild(topBar);

  const svgWrap = document.createElement("div");
  svgWrap.style.position = "relative";
  svgWrap.style.width = "100%";
  wrap.appendChild(svgWrap);

  const tooltip = document.createElement("div");
  tooltip.className = "tooltip tabular hidden";
  wrap.appendChild(tooltip);
  container.appendChild(wrap);

  function buildLegend(colors) {
    legendEl.innerHTML = "";
    validSeries.forEach((s, idx) => {
      const col = colors[s.colorKey] || colors["c" + ((idx % 6) + 1)];
      const isOff = state.hidden.has(s.name);
      const pill = document.createElement("button");
      pill.className = "btn-pill" + (isOff ? " dim" : "");
      const swatch = document.createElement("span");
      swatch.style.width = "10px";
      swatch.style.height = s.dash ? "0px" : "3px";
      if (s.dash) swatch.style.borderTop = `2px dashed ${col}`;
      else swatch.style.background = col;
      pill.appendChild(swatch);
      const txt = document.createElement("span");
      txt.textContent = s.name;
      pill.appendChild(txt);
      pill.onclick = () => {
        if (state.hidden.has(s.name)) state.hidden.delete(s.name);
        else if (state.hidden.size < validSeries.length - 1) state.hidden.add(s.name);
        render();
      };
      legendEl.appendChild(pill);
    });
  }

  function yTransform(v) {
    if (!state.logY) return v;
    return v > 0 ? Math.log10(v) : null;
  }

  function formatNum(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    const av = Math.abs(v);
    if (av >= 10000) return v.toLocaleString(undefined, { maximumFractionDigits: 0 });
    if (av >= 100) return v.toFixed(1);
    if (av >= 10) return v.toFixed(2);
    if (av >= 1) return v.toFixed(3);
    if (av === 0) return "0";
    if (av < 0.001) return v.toExponential(2);
    return v.toFixed(4);
  }

  function render() {
    const colors = getThemeColors();
    buildLegend(colors);

    const activeSeries = validSeries.filter(s => !state.hidden.has(s.name));
    const activeY1 = activeSeries.filter(s => s.axis !== "y2");
    const activeY2 = activeSeries.filter(s => s.axis === "y2");
    const hasY2 = activeY2.length > 0;

    const W = Math.max(340, svgWrap.clientWidth || 520);
    const H = config.height || 248;
    const pad = { l: 58, r: hasY2 ? 54 : 18, t: 14, b: 36 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const xs = config.xValues;
    let allXs = [];
    activeSeries.forEach(s => {
      const sxs = s.xValues || xs;
      s.values.forEach((v, i) => {
        if (v !== null && v !== undefined && !Number.isNaN(v) && i < sxs.length && Number.isFinite(sxs[i])) {
          allXs.push(sxs[i]);
        }
      });
    });
    if (!allXs.length) allXs = xs.filter(Number.isFinite);
    let xMin = state.zoom ? state.zoom.xMin : Math.min(...allXs);
    let xMax = state.zoom ? state.zoom.xMax : Math.max(...allXs);
    if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) { xMin = 0; xMax = 1; }
    if (xMin === xMax) { xMin -= 1; xMax += 1; }

    function computeYScale(list, zMin, zMax, withBand) {
      let vals = [];
      list.forEach(s => {
        const sxs = s.xValues || xs;
        s.values.forEach((v, i) => {
          if (v === null || v === undefined || Number.isNaN(v) || i >= sxs.length) return;
          if (sxs[i] < xMin - 1e-9 || sxs[i] > xMax + 1e-9) return;
          const tv = yTransform(v);
          if (tv !== null) vals.push(tv);
        });
      });
      if (withBand && config.band && !state.logY) {
        vals.push(config.band[0], config.band[1]);
      }
      if (withBand && Array.isArray(config.yInclude) && !state.logY) {
        config.yInclude.forEach(v => { if (Number.isFinite(v)) vals.push(v); });
      }
      if (!vals.length) vals = [0, 1];
      let mn = zMin != null ? zMin : Math.min(...vals);
      let mx = zMax != null ? zMax : Math.max(...vals);
      if (zMin == null || zMax == null) {
        const span = (mx - mn) || Math.abs(mx) * 0.1 || 1;
        mn -= span * 0.08;
        mx += span * 0.10;
        if (config.clampZero && !state.logY && Math.min(...vals) >= 0) mn = Math.max(0, mn);
      }
      if (mn === mx) { mn -= 0.5; mx += 0.5; }
      return { min: mn, max: mx, sy: y => pad.t + ph - ((y - mn) / (mx - mn)) * ph };
    }

    const y1Scale = computeYScale(activeY1.length ? activeY1 : activeY2, state.zoom?.yMin, state.zoom?.yMax, true);
    const y2Scale = hasY2 ? computeYScale(activeY2, state.zoom?.y2Min, state.zoom?.y2Max, false) : y1Scale;
    const yMin = y1Scale.min;
    const yMax = y1Scale.max;
    const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
    const sy = y1Scale.sy;
    const syFor = s => (s.axis === "y2" ? y2Scale.sy : y1Scale.sy);

    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", H);
    svg.setAttribute("class", "chart-svg");

    const clipId = "clip-" + Math.random().toString(36).slice(2, 9);
    const defs = document.createElementNS(NS, "defs");
    const clip = document.createElementNS(NS, "clipPath");
    clip.setAttribute("id", clipId);
    const clipRect = document.createElementNS(NS, "rect");
    clipRect.setAttribute("x", pad.l);
    clipRect.setAttribute("y", pad.t);
    clipRect.setAttribute("width", pw);
    clipRect.setAttribute("height", ph);
    clip.appendChild(clipRect);
    defs.appendChild(clip);
    svg.appendChild(defs);

    const nYTicks = 5;
    const y1TickColor = (hasY2 && activeY1.length) ? (colors[activeY1[0].colorKey] || colors.muted) : colors.muted;
    const y2TickColor = hasY2 ? (colors[activeY2[0].colorKey] || colors.muted) : colors.muted;
    for (let i = 0; i <= nYTicks; i++) {
      const yv = yMin + (i / nYTicks) * (yMax - yMin);
      const py = sy(yv);
      const gl = document.createElementNS(NS, "line");
      gl.setAttribute("x1", pad.l);
      gl.setAttribute("x2", pad.l + pw);
      gl.setAttribute("y1", py);
      gl.setAttribute("y2", py);
      gl.setAttribute("stroke", colors.border);
      gl.setAttribute("stroke-dasharray", i === 0 ? "" : "3,3");
      svg.appendChild(gl);

      if (!hasY2 || activeY1.length) {
        const lbl = document.createElementNS(NS, "text");
        lbl.setAttribute("x", pad.l - 7);
        lbl.setAttribute("y", py + 3.5);
        lbl.setAttribute("text-anchor", "end");
        lbl.setAttribute("fill", y1TickColor);
        lbl.setAttribute("font-size", "10.5");
        const rawVal = state.logY ? Math.pow(10, yv) : yv;
        lbl.textContent = formatNum(rawVal) + (hasY2 && config.y1Unit ? config.y1Unit : "");
        svg.appendChild(lbl);
      }

      if (hasY2) {
        const yv2 = y2Scale.min + (i / nYTicks) * (y2Scale.max - y2Scale.min);
        const py2 = y2Scale.sy(yv2);
        const lbl2 = document.createElementNS(NS, "text");
        lbl2.setAttribute("x", pad.l + pw + 7);
        lbl2.setAttribute("y", py2 + 3.5);
        lbl2.setAttribute("text-anchor", "start");
        lbl2.setAttribute("fill", y2TickColor);
        lbl2.setAttribute("font-size", "10.5");
        const rawVal2 = state.logY ? Math.pow(10, yv2) : yv2;
        lbl2.textContent = formatNum(rawVal2) + (config.y2Unit || "");
        svg.appendChild(lbl2);
      }
    }

    if (config.isResolutionS2) {
      const nXT = 6;
      for (let i = 0; i <= nXT; i++) {
        const s2 = xMin + (i / nXT) * (xMax - xMin);
        const px = sx(s2);
        const tick = document.createElementNS(NS, "line");
        tick.setAttribute("x1", px); tick.setAttribute("x2", px);
        tick.setAttribute("y1", pad.t + ph); tick.setAttribute("y2", pad.t + ph + 4);
        tick.setAttribute("stroke", colors.muted);
        svg.appendChild(tick);

        const lbl = document.createElementNS(NS, "text");
        lbl.setAttribute("x", px);
        lbl.setAttribute("y", pad.t + ph + 16);
        lbl.setAttribute("text-anchor", "middle");
        lbl.setAttribute("fill", colors.muted);
        lbl.setAttribute("font-size", "10.5");
        lbl.textContent = s2 <= 0.002 ? "∞" : (1 / Math.sqrt(s2)).toFixed(2) + " Å";
        svg.appendChild(lbl);
      }
    } else {
      const nXT = Math.min(8, Math.max(1, xs.length - 1));
      const seenTicks = new Set();
      for (let i = 0; i <= nXT; i++) {
        const xv = xMin + (i / nXT) * (xMax - xMin);
        const disp = Number.isInteger(xMin) && Number.isInteger(xMax) ? Math.round(xv) : xv;
        const key = Number.isInteger(disp) ? String(disp) : disp.toFixed(1);
        if (seenTicks.has(key)) continue;
        seenTicks.add(key);
        const px = sx(disp);
        if (px < pad.l - 1 || px > pad.l + pw + 1) continue;
        const lbl = document.createElementNS(NS, "text");
        lbl.setAttribute("x", px);
        lbl.setAttribute("y", pad.t + ph + 16);
        lbl.setAttribute("text-anchor", "middle");
        lbl.setAttribute("fill", colors.muted);
        lbl.setAttribute("font-size", "10.5");
        lbl.textContent = key;
        svg.appendChild(lbl);
      }
    }

    if (config.xTitle) {
      const xt = document.createElementNS(NS, "text");
      xt.setAttribute("x", pad.l + pw / 2);
      xt.setAttribute("y", H - 4);
      xt.setAttribute("text-anchor", "middle");
      xt.setAttribute("fill", colors.muted);
      xt.setAttribute("font-size", "10.5");
      xt.textContent = config.xTitle;
      svg.appendChild(xt);
    }

    const plotG = document.createElementNS(NS, "g");
    plotG.setAttribute("clip-path", `url(#${clipId})`);

    if (config.band && !state.logY) {
      const by1 = sy(config.band[1]);
      const by0 = sy(config.band[0]);
      const rect = document.createElementNS(NS, "rect");
      rect.setAttribute("x", pad.l);
      rect.setAttribute("y", Math.min(by0, by1));
      rect.setAttribute("width", pw);
      rect.setAttribute("height", Math.abs(by0 - by1));
      rect.setAttribute("fill", colors.ok);
      rect.setAttribute("fill-opacity", "0.11");
      plotG.appendChild(rect);

      const bandLbl = document.createElementNS(NS, "text");
      bandLbl.setAttribute("x", pad.l + pw - 6);
      bandLbl.setAttribute("y", Math.min(by0, by1) + 12);
      bandLbl.setAttribute("text-anchor", "end");
      bandLbl.setAttribute("fill", colors.ok);
      bandLbl.setAttribute("font-size", "10");
      bandLbl.textContent = `Target band [${config.band[0].toFixed(2)}, ${config.band[1].toFixed(2)}]`;
      plotG.appendChild(bandLbl);
    }

    (config.hLines || []).forEach(hl => {
      if (state.logY) return;
      const py = sy(hl.y);
      const ln = document.createElementNS(NS, "line");
      ln.setAttribute("x1", pad.l); ln.setAttribute("x2", pad.l + pw);
      ln.setAttribute("y1", py); ln.setAttribute("y2", py);
      ln.setAttribute("stroke", colors.muted);
      ln.setAttribute("stroke-opacity", "0.5");
      ln.setAttribute("stroke-dasharray", "4,4");
      plotG.appendChild(ln);
      if (hl.label) {
        const t = document.createElementNS(NS, "text");
        t.setAttribute("x", pad.l + 5); t.setAttribute("y", py - 4);
        t.setAttribute("fill", colors.muted); t.setAttribute("font-size", "9.5");
        t.textContent = hl.label;
        plotG.appendChild(t);
      }
    });

    (config.vLines || []).forEach(vl => {
      const px = sx(vl.x);
      const ln = document.createElementNS(NS, "line");
      ln.setAttribute("x1", px); ln.setAttribute("x2", px);
      ln.setAttribute("y1", pad.t); ln.setAttribute("y2", pad.t + ph);
      ln.setAttribute("stroke", colors.warn);
      ln.setAttribute("stroke-opacity", "0.55");
      ln.setAttribute("stroke-dasharray", "3,3");
      plotG.appendChild(ln);
      if (vl.label) {
        const t = document.createElementNS(NS, "text");
        t.setAttribute("x", px - 4); t.setAttribute("y", pad.t + 11);
        t.setAttribute("text-anchor", "end");
        t.setAttribute("fill", colors.warn); t.setAttribute("font-size", "9.5");
        t.textContent = vl.label;
        plotG.appendChild(t);
      }
    });

    validSeries.forEach((s, idx) => {
      if (state.hidden.has(s.name)) return;
      const col = colors[s.colorKey] || colors["c" + ((idx % 6) + 1)];
      const sxs = s.xValues || xs;
      const syFn = syFor(s);
      let d = "";
      const pts = [];
      s.values.forEach((v, i) => {
        if (v === null || v === undefined || Number.isNaN(v) || i >= sxs.length) return;
        const tv = yTransform(v);
        if (tv === null) return;
        const px = sx(sxs[i]);
        const py = syFn(tv);
        d += (pts.length === 0 ? "M" : "L") + px.toFixed(1) + "," + py.toFixed(1);
        pts.push({ px, py, i });
      });
      if (d) {
        const path = document.createElementNS(NS, "path");
        path.setAttribute("d", d);
        path.setAttribute("fill", "none");
        path.setAttribute("stroke", col);
        path.setAttribute("stroke-width", s.dash ? "1.6" : "2.1");
        if (s.dash) path.setAttribute("stroke-dasharray", "5,4");
        if (s.dash) path.setAttribute("stroke-opacity", "0.75");
        plotG.appendChild(path);
      }
      if (!s.dash && pts.length <= 36) {
        pts.forEach(p => {
          const c = document.createElementNS(NS, "circle");
          c.setAttribute("cx", p.px);
          c.setAttribute("cy", p.py);
          c.setAttribute("r", "2.6");
          c.setAttribute("fill", col);
          plotG.appendChild(c);
        });
      }
    });

    svg.appendChild(plotG);

    const crossLine = document.createElementNS(NS, "line");
    crossLine.setAttribute("y1", pad.t);
    crossLine.setAttribute("y2", pad.t + ph);
    crossLine.setAttribute("stroke", colors.muted);
    crossLine.setAttribute("stroke-dasharray", "2,2");
    crossLine.setAttribute("visibility", "hidden");
    svg.appendChild(crossLine);

    const hoverDotsG = document.createElementNS(NS, "g");
    svg.appendChild(hoverDotsG);

    const zoomBox = document.createElementNS(NS, "rect");
    zoomBox.setAttribute("fill", colors.c1);
    zoomBox.setAttribute("fill-opacity", "0.14");
    zoomBox.setAttribute("stroke", colors.c1);
    zoomBox.setAttribute("stroke-width", "1");
    zoomBox.setAttribute("visibility", "hidden");
    svg.appendChild(zoomBox);

    const hit = document.createElementNS(NS, "rect");
    hit.setAttribute("x", pad.l);
    hit.setAttribute("y", pad.t);
    hit.setAttribute("width", pw);
    hit.setAttribute("height", ph);
    hit.setAttribute("fill", "transparent");
    hit.style.cursor = "crosshair";
    svg.appendChild(hit);

    let dragStart = null;

    function svgCoords(evt) {
      const r = svg.getBoundingClientRect();
      return {
        x: ((evt.clientX - r.left) / (r.width || 1)) * W,
        y: ((evt.clientY - r.top) / (r.height || 1)) * H
      };
    }

    function clampPlotRect(a, b) {
      const px0 = Math.max(pad.l, Math.min(pad.l + pw, Math.min(a.x, b.x)));
      const px1 = Math.max(pad.l, Math.min(pad.l + pw, Math.max(a.x, b.x)));
      const py0 = Math.max(pad.t, Math.min(pad.t + ph, Math.min(a.y, b.y)));
      const py1 = Math.max(pad.t, Math.min(pad.t + ph, Math.max(a.y, b.y)));
      return { px0, px1, py0, py1 };
    }

    hit.addEventListener("mousemove", (evt) => {
      const primary = activeSeries.find(s => !s.xValues) || activeSeries[0];
      const pXs = primary ? (primary.xValues || xs) : xs;
      if (dragStart || !pXs.length) return;
      const pt = svgCoords(evt);
      const xData = xMin + ((pt.x - pad.l) / pw) * (xMax - xMin);
      let bestIdx = 0;
      let bestDist = Infinity;
      pXs.forEach((xv, i) => {
        const dist = Math.abs(xv - xData);
        if (dist < bestDist) { bestDist = dist; bestIdx = i; }
      });

      const refX = pXs[bestIdx];
      const cx = sx(refX);
      crossLine.setAttribute("x1", cx);
      crossLine.setAttribute("x2", cx);
      crossLine.setAttribute("visibility", "visible");

      hoverDotsG.innerHTML = "";
      let rowsHtml = "";
      validSeries.forEach((s, idx) => {
        if (state.hidden.has(s.name)) return;
        const sxs = s.xValues || xs;
        if (!sxs.length) return;
        let j = bestIdx;
        if (sxs !== pXs) {
          let sMin = Infinity, sMax = -Infinity, maxStep = 0;
          j = 0;
          let dBest = Infinity;
          for (let k = 0; k < sxs.length; k++) {
            const xv = sxs[k];
            if (xv < sMin) sMin = xv;
            if (xv > sMax) sMax = xv;
            if (k > 0) maxStep = Math.max(maxStep, Math.abs(xv - sxs[k - 1]));
            const d = Math.abs(xv - refX);
            if (d < dBest) { dBest = d; j = k; }
          }
          const tol = maxStep > 0 ? 0.65 * maxStep : (xMax - xMin) * 0.04;
          if (refX < sMin - tol || refX > sMax + tol) return;
        }
        const val = s.values[j];
        if (val === null || val === undefined || Number.isNaN(val)) return;
        const col = colors[s.colorKey] || colors["c" + ((idx % 6) + 1)];
        const tv = yTransform(val);
        const ptX = sx(sxs[j]);
        const syFn = syFor(s);
        if (tv !== null) {
          const py = syFn(tv);
          if (py >= pad.t && py <= pad.t + ph && ptX >= pad.l && ptX <= pad.l + pw) {
            const dot = document.createElementNS(NS, "circle");
            dot.setAttribute("cx", ptX);
            dot.setAttribute("cy", py);
            dot.setAttribute("r", "4.2");
            dot.setAttribute("fill", col);
            dot.setAttribute("stroke", colors.card);
            dot.setAttribute("stroke-width", "1.5");
            hoverDotsG.appendChild(dot);
          }
        }
        const subLbl = (sxs !== pXs && s.xPointLabels && s.xPointLabels[j])
          ? ` <span class="muted" style="font-size:11px">[${escHtml(s.xPointLabels[j])}]</span>`
          : "";
        rowsHtml += `<div style="display:flex;align-items:center;justify-content:space-between;gap:16px">
          <span style="display:flex;align-items:center;gap:6px"><span style="background:${col};width:8px;height:8px;border-radius:99px;display:inline-block"></span><span>${escHtml(s.name)}${subLbl}</span></span>
          <span style="font-weight:600">${formatNum(val)}</span>
        </div>`;
      });

      const pHover = (primary && primary.xValues && primary.xHoverLabels)
        ? primary.xHoverLabels
        : (pXs === xs ? config.xHoverLabels : (primary && primary.xPointLabels));
      const headLabel = pHover && pHover[bestIdx] ? pHover[bestIdx] : `${config.xTitle || "x"}: ${refX}`;
      tooltip.innerHTML = `<div style="font-weight:600;padding-bottom:4px;margin-bottom:4px;border-bottom:1px solid var(--border)">${escHtml(headLabel)}</div><div style="display:flex;flex-direction:column;gap:2px">${rowsHtml}</div>`;
      tooltip.classList.remove("hidden");

      const tx = Math.min(window.innerWidth - 260, evt.clientX + 14);
      const ty = Math.max(12, evt.clientY - 28);
      tooltip.style.left = tx + "px";
      tooltip.style.top = ty + "px";
    });

    hit.addEventListener("mouseleave", () => {
      crossLine.setAttribute("visibility", "hidden");
      hoverDotsG.innerHTML = "";
      tooltip.classList.add("hidden");
    });

    hit.addEventListener("mousedown", (evt) => {
      if (evt.button !== 0) return;
      evt.preventDefault();
      dragStart = svgCoords(evt);
      crossLine.setAttribute("visibility", "hidden");
      hoverDotsG.innerHTML = "";
      tooltip.classList.add("hidden");

      const onWindowMove = (moveEvt) => {
        if (!dragStart) return;
        const { px0, px1, py0, py1 } = clampPlotRect(dragStart, svgCoords(moveEvt));
        zoomBox.setAttribute("x", px0);
        zoomBox.setAttribute("y", py0);
        zoomBox.setAttribute("width", Math.max(0, px1 - px0));
        zoomBox.setAttribute("height", Math.max(0, py1 - py0));
        zoomBox.setAttribute("visibility", "visible");
      };

      const onWindowUp = (upEvt) => {
        window.removeEventListener("mousemove", onWindowMove);
        window.removeEventListener("mouseup", onWindowUp);
        if (!dragStart) return;
        const { px0, px1, py0, py1 } = clampPlotRect(dragStart, svgCoords(upEvt));
        dragStart = null;
        zoomBox.setAttribute("visibility", "hidden");
        if (px1 - px0 > 8 && py1 - py0 > 8) {
          const fTop = (py0 - pad.t) / ph;
          const fBot = (py1 - pad.t) / ph;
          state.zoom = {
            xMin: xMin + ((px0 - pad.l) / pw) * (xMax - xMin),
            xMax: xMin + ((px1 - pad.l) / pw) * (xMax - xMin),
            yMin: y1Scale.max - fBot * (y1Scale.max - y1Scale.min),
            yMax: y1Scale.max - fTop * (y1Scale.max - y1Scale.min),
            y2Min: y2Scale.max - fBot * (y2Scale.max - y2Scale.min),
            y2Max: y2Scale.max - fTop * (y2Scale.max - y2Scale.min)
          };
          btnReset.classList.remove("hidden");
          render();
        }
      };

      window.addEventListener("mousemove", onWindowMove);
      window.addEventListener("mouseup", onWindowUp);
    });

    hit.addEventListener("dblclick", () => {
      if (state.zoom) {
        state.zoom = null;
        btnReset.classList.add("hidden");
        render();
      }
    });

    btnSvg.onclick = () => {
      const xml = new XMLSerializer().serializeToString(svg);
      const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
      triggerDownload(blob, (config.filename || "servalcat_plot") + ".svg");
    };

    svgWrap.innerHTML = "";
    svgWrap.appendChild(svg);
  }

  render();
  ChartRegistry.push(render);
}

let leftPlotTab = REPORT_DATA.isGeomOnly ? "geom" : "fit";
let rightPlotTab = "cc";
let showCycle0Overlay = true;

function copyText(text, btn) {
  navigator.clipboard?.writeText(text);
  if (btn) {
    const orig = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = orig; }, 1200);
  }
}

function jumpToSection(id) {
  const el = document.getElementById(id);
  if (!el) return;
  if (el.tagName === "DETAILS") {
    el.open = true;
    el.dispatchEvent(new Event("toggle"));
  }
  el.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderHeader(sc) {
  const el = document.getElementById("report-header");
  const symLabel = sc.isSpa ? "Point Group:" : "Space Group:";
  const resPill = sc.isGeomOnly ? "" : `<span class="meta-pill"><strong>Resolution:</strong> ${escHtml(sc.meta.resolution)}</span>`;
  el.innerHTML = `
    <div class="row-between" style="align-items:flex-start">
      <div>
        <div class="row-wrap">
          <span class="badge badge-sec mono">${escHtml(sc.program)}</span>
          <span class="xs muted">Servalcat ${escHtml(sc.version)}</span>
          <span class="xs muted">·</span>
          <span class="xs muted mono">${escHtml(sc.prefix)}_report.html</span>
        </div>
        <h1>${escHtml(sc.title)}</h1>
      </div>
      <div class="row-wrap tabular">
        <span class="meta-pill"><strong>Source:</strong> ${escHtml(sc.meta.source)}</span>
        ${resPill}
        <span class="meta-pill"><strong>Cycles:</strong> ${escHtml(sc.meta.cycles)}</span>
      </div>
    </div>
    <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--card-border);display:flex;flex-wrap:wrap;gap:6px 24px" class="xs muted">
      <span><strong style="color:var(--foreground)">Model:</strong> <code class="mono">${escHtml(sc.meta.model_in)}</code></span>
      ${sc.isGeomOnly ? "" : `<span><strong style="color:var(--foreground)">Data:</strong> <code class="mono">${escHtml(sc.meta.data_in)}</code></span>`}
      <span><strong style="color:var(--foreground)">${symLabel}</strong> ${escHtml(sc.meta.spacegroup)}</span>
      ${sc.isGeomOnly ? "" : `<span><strong style="color:var(--foreground)">ADP:</strong> ${escHtml(sc.meta.adp_mode)}</span>`}
    </div>
  `;
}

function renderVerdict(sc) {
  const el = document.getElementById("verdict-banner");
  const isOk = sc.verdict.level === "success";
  const accentVar = isOk ? "var(--success)" : "var(--warning)";
  const badgeText = isOk ? "SUMMARY" : "ATTENTION";

  const bulletsHtml = sc.verdict.bullets.map(b => {
    const dotCol = b.type === "ok" ? "var(--success)" : b.type === "warn" ? "var(--warning)" : "var(--primary)";
    const jumpBtn = b.jump
      ? `<button onclick="jumpToSection('${b.jump}')" class="link-btn">Inspect details →</button>`
      : "";
    return `<li><span class="dot" style="background:${dotCol}"></span><span>${escHtml(b.text)}${jumpBtn}</span></li>`;
  }).join("");

  el.innerHTML = `
    <div class="card" style="border-left: 4px solid ${accentVar}">
      <div class="row-wrap">
        <span class="badge" style="background:${accentVar};color:#fff">${badgeText}</span>
        <h2>${escHtml(sc.verdict.headline)}</h2>
      </div>
      <ul class="verdict-list">${bulletsHtml}</ul>
    </div>
  `;
}

function renderKpis(sc) {
  const el = document.getElementById("kpi-grid");
  el.innerHTML = sc.kpis.map(k => {
    const pillColor = k.good ? "var(--success)" : "var(--warning)";
    const clickAttr = k.jump ? `onclick="jumpToSection('${k.jump}')"` : "";
    const mainHtml = (k.rows && k.rows.length)
      ? `<div style="display:flex;flex-direction:column;gap:1px">${k.rows.map(r => `
          <div style="display:flex;align-items:baseline;gap:8px">
            <span class="xs muted" style="font-weight:500;min-width:38px">${escHtml(r.name)}</span>
            <span style="font-size:15.5px;font-weight:700;letter-spacing:-0.01em">${escHtml(r.val)}</span>
          </div>`).join("")}</div>`
      : `<div style="font-size:18px;font-weight:700;letter-spacing:-0.01em">${escHtml(k.main)}</div>`;
    return `
      <div ${clickAttr} class="kpi-card tabular ${k.jump ? "clickable" : ""}">
        <div class="row-between">
          <span class="xs muted" style="font-weight:500">${escHtml(k.label)}</span>
          <span class="xs" style="font-weight:600;color:${pillColor}">${escHtml(k.delta)}</span>
        </div>
        ${mainHtml}
        <div class="xs muted" style="display:flex;flex-direction:column">
          <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">Start: ${escHtml(k.start)}</span>
          ${k.sub ? `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escHtml(k.sub)}</span>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

function renderPlots(sc) {
  ChartRegistry.length = 0;
  const grid = document.getElementById("plots-grid");
  const hasShells = !sc.isGeomOnly && sc.shells && sc.shells.length > 0;
  grid.className = hasShells ? "plots-grid" : "plots-grid single";
  grid.innerHTML = "";

  const cyc = sc.cycles;
  const hasGeomZ = cyc.zBOND.some(v => v != null) || cyc.zANGL.some(v => v != null);
  const hasGeomRmsd = cyc.rmsBOND.some(v => v != null) || cyc.rmsANGL.some(v => v != null);
  const hasXyzShifts = cyc.max_dxyz.some(v => v > 0);
  const hasBShifts = cyc.max_dB.some(v => v > 0);
  const hasOccShifts = cyc.max_docc && cyc.max_docc.some(v => v > 0);

  const leftTabs = [];
  if (sc.isGeomOnly) {
    if (hasGeomZ) leftTabs.push({ id: "geom", label: "rmsZ" });
    if (hasGeomRmsd) leftTabs.push({ id: "rmsd", label: "RMSD" });
    if (hasXyzShifts) leftTabs.push({ id: "dxyz", label: "Δxyz" });
    if (cyc.negLL.some(v => v != null)) leftTabs.push({ id: "ll", label: "Target Residual" });
  } else {
    leftTabs.push({ id: "fit", label: sc.isSpa ? "FSC" : "R-factors" });
    leftTabs.push({ id: "cc", label: sc.isSpa ? "−LL" : "CC" });
    if (hasGeomZ) leftTabs.push({ id: "geom", label: "rmsZ" });
    if (hasGeomRmsd) leftTabs.push({ id: "rmsd", label: "RMSD" });
    if (hasXyzShifts) leftTabs.push({ id: "dxyz", label: "Δxyz" });
    if (hasBShifts) leftTabs.push({ id: "db", label: "ΔB" });
    if (hasOccShifts) leftTabs.push({ id: "docc", label: "Δocc" });
  }
  if (!leftTabs.length) leftTabs.push({ id: "ll", label: "Target" });
  if (!leftTabs.some(t => t.id === leftPlotTab)) leftPlotTab = leftTabs[0].id;

  const leftCard = document.createElement("div");
  leftCard.className = "card";
  leftCard.style.display = "flex";
  leftCard.style.flexDirection = "column";
  leftCard.style.gap = "12px";

  const leftHeader = document.createElement("div");
  leftHeader.className = "row-between";
  leftHeader.style.paddingBottom = "8px";
  leftHeader.style.borderBottom = "1px solid var(--card-border)";
  leftHeader.innerHTML = `
    <div>
      <h3>Statistics vs. Cycle</h3>
      <p class="xs muted">Drag on plot to zoom · Click legend pills to toggle traces</p>
    </div>
    <div id="left-tab-btns" style="display:flex;flex-wrap:wrap;gap:4px"></div>
  `;
  leftCard.appendChild(leftHeader);

  const leftPlotMount = document.createElement("div");
  leftCard.appendChild(leftPlotMount);
  grid.appendChild(leftCard);

  const leftBtnsWrap = leftHeader.querySelector("#left-tab-btns");
  leftTabs.forEach(t => {
    const b = document.createElement("button");
    b.className = "btn-tab" + (t.id === leftPlotTab ? " active" : "");
    b.textContent = t.label;
    b.onclick = () => { leftPlotTab = t.id; renderPlots(sc); };
    leftBtnsWrap.appendChild(b);
  });

  const weightChangeLines = [];
  for (let i = 2; i < cyc.Ncyc.length; i++) {
    if (cyc.weight[i] && cyc.weight[i - 1] && Math.abs(cyc.weight[i] - cyc.weight[i - 1]) > 1e-4) {
      weightChangeLines.push({ x: cyc.Ncyc[i], label: `w=${cyc.weight[i].toFixed(2)}` });
    }
  }
  const cycHover = cyc.Ncyc.map((n, i) => `Cycle ${n}` + (cyc.weight[i] != null ? ` · weight = ${cyc.weight[i].toFixed(3)}` : ""));

  if (leftPlotTab === "fit") {
    if (sc.isSpa) {
      createInteractiveChart(leftPlotMount, {
        xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
        filename: `${sc.prefix}_fsc_vs_cycle`,
        series: [{ name: cyc.ccLabel[0] || "FSCaverage", values: cyc.CCwork, colorKey: "c1" }]
      });
    } else {
      const ser = [{ name: cyc.rLabel[0], values: cyc.Rwork, colorKey: "c1" }];
      if (cyc.rLabel[1] && cyc.Rfree.length) ser.push({ name: cyc.rLabel[1], values: cyc.Rfree, colorKey: "c2" });
      createInteractiveChart(leftPlotMount, {
        xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
        filename: `${sc.prefix}_rfactor_vs_cycle`,
        vLines: weightChangeLines,
        series: ser
      });
    }
  } else if (leftPlotTab === "cc") {
    if (sc.isSpa) {
      createInteractiveChart(leftPlotMount, {
        xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
        filename: `${sc.prefix}_ll_vs_cycle`,
        series: [{ name: "−LL target", values: cyc.negLL, colorKey: "c4" }]
      });
    } else {
      const ser = [{ name: cyc.ccLabel[0], values: cyc.CCwork, colorKey: "c1" }];
      if (cyc.ccLabel[1] && cyc.CCfree.length) ser.push({ name: cyc.ccLabel[1], values: cyc.CCfree, colorKey: "c2" });
      createInteractiveChart(leftPlotMount, {
        xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
        filename: `${sc.prefix}_cc_vs_cycle`,
        vLines: weightChangeLines,
        series: ser
      });
    }
  } else if (leftPlotTab === "geom") {
    createInteractiveChart(leftPlotMount, {
      xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
      filename: `${sc.prefix}_geom_rmsz_vs_cycle`,
      band: sc.targetBand,
      vLines: weightChangeLines,
      clampZero: true,
      series: [
        { name: "Bond rmsZ (non-H)", values: cyc.zBOND, colorKey: "c3" },
        { name: "Angle rmsZ (non-H)", values: cyc.zANGL, colorKey: "c4" }
      ]
    });
  } else if (leftPlotTab === "rmsd") {
    createInteractiveChart(leftPlotMount, {
      xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
      filename: `${sc.prefix}_rmsd_vs_cycle`,
      vLines: weightChangeLines,
      clampZero: true,
      y2Unit: "°",
      series: [
        { name: "Bond RMSD (Å)", values: cyc.rmsBOND, colorKey: "c3", axis: "y1" },
        { name: "Angle RMSD (°)", values: cyc.rmsANGL, colorKey: "c4", axis: "y2" }
      ]
    });
  } else if (leftPlotTab === "dxyz") {
    createInteractiveChart(leftPlotMount, {
      xValues: cyc.Ncyc.slice(1), xHoverLabels: cycHover.slice(1), xTitle: "Cycle",
      filename: `${sc.prefix}_dxyz_vs_cycle`,
      allowLogY: true, logY: false, clampZero: true,
      series: [
        { name: "RMS Δxyz (Å)", values: cyc.rms_dxyz.slice(1), colorKey: "c1" },
        { name: "Max Δxyz (Å)", values: cyc.max_dxyz.slice(1), colorKey: "c2" }
      ]
    });
  } else if (leftPlotTab === "db") {
    createInteractiveChart(leftPlotMount, {
      xValues: cyc.Ncyc.slice(1), xHoverLabels: cycHover.slice(1), xTitle: "Cycle",
      filename: `${sc.prefix}_dB_vs_cycle`,
      allowLogY: true, logY: false, clampZero: true,
      series: [
        { name: "RMS ΔB (Å²)", values: cyc.rms_dB.slice(1), colorKey: "c1" },
        { name: "Max ΔB (Å²)", values: cyc.max_dB.slice(1), colorKey: "c5" }
      ]
    });
  } else if (leftPlotTab === "docc") {
    createInteractiveChart(leftPlotMount, {
      xValues: cyc.Ncyc.slice(1), xHoverLabels: cycHover.slice(1), xTitle: "Cycle",
      filename: `${sc.prefix}_docc_vs_cycle`,
      allowLogY: true, logY: false, clampZero: true,
      series: [
        { name: "RMS Δocc", values: cyc.rms_docc.slice(1), colorKey: "c3" },
        { name: "Max Δocc", values: cyc.max_docc.slice(1), colorKey: "c2" }
      ]
    });
  } else if (leftPlotTab === "ll") {
    createInteractiveChart(leftPlotMount, {
      xValues: cyc.Ncyc, xHoverLabels: cycHover, xTitle: "Cycle",
      filename: `${sc.prefix}_target_vs_cycle`,
      allowLogY: true, logY: sc.isGeomOnly,
      series: [{ name: sc.isGeomOnly ? "Geometry target" : "−LL target", values: cyc.negLL, colorKey: "c4" }]
    });
  }

  if (hasShells) {
    const rightCard = document.createElement("div");
    rightCard.className = "card";
    rightCard.style.display = "flex";
    rightCard.style.flexDirection = "column";
    rightCard.style.gap = "12px";

    const hasMl = sc.ml && sc.ml.length > 0;
    const rightTabs = sc.isSpa
      ? [
          { id: "cc", label: "Map–Model FSC" },
          { id: "sig", label: "Mean Signal" },
          ...(hasMl ? [{ id: "ml", label: "ML Params" }] : [])
        ]
      : [
          { id: "cc", label: "CC vs Resolution" },
          { id: "rfac", label: "R vs Resolution" },
          { id: "sig", label: "Mean Signal" },
          ...(hasMl ? [{ id: "ml", label: "ML Params" }] : [])
        ];
    if (!rightTabs.some(t => t.id === rightPlotTab)) rightPlotTab = rightTabs[0].id;

    const rightHeader = document.createElement("div");
    rightHeader.className = "row-between";
    rightHeader.style.paddingBottom = "8px";
    rightHeader.style.borderBottom = "1px solid var(--card-border)";
    rightHeader.innerHTML = `
      <div>
        <h3>Resolution Shell Profiles (1/d²)</h3>
        <p class="xs muted">Hover any shell for exact d-spacing &amp; statistics</p>
      </div>
      <div class="row-wrap">
        <label id="cyc0-toggle-wrap" class="xs muted" style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;margin-right:4px">
          <input id="chk-cyc0" type="checkbox" ${showCycle0Overlay ? "checked" : ""} />
          Cycle 0 dashed
        </label>
        <div id="right-tab-btns" style="display:flex;flex-wrap:wrap;gap:4px"></div>
      </div>
    `;
    rightCard.appendChild(rightHeader);

    const rightPlotMount = document.createElement("div");
    rightCard.appendChild(rightPlotMount);
    grid.appendChild(rightCard);

    rightHeader.querySelector("#chk-cyc0").onchange = (e) => {
      showCycle0Overlay = e.target.checked;
      renderPlots(sc);
    };
    if (rightPlotTab === "sig" || rightPlotTab === "ml") {
      rightHeader.querySelector("#cyc0-toggle-wrap").classList.add("hidden");
    }

    const rightBtnsWrap = rightHeader.querySelector("#right-tab-btns");
    rightTabs.forEach(t => {
      const b = document.createElement("button");
      b.className = "btn-tab" + (t.id === rightPlotTab ? " active" : "");
      b.textContent = t.label;
      b.onclick = () => { rightPlotTab = t.id; renderPlots(sc); };
      rightBtnsWrap.appendChild(b);
    });

    const s2 = sc.shells.map(b => +(1 / (b.d_min * b.d_min)).toFixed(5));
    const shellHover = sc.shells.map(b => `Shell ${b.d_max.toFixed(2)} – ${b.d_min.toFixed(2)} Å (1/d² = ${(1 / (b.d_min * b.d_min)).toFixed(3)})`);

    if (rightPlotTab === "cc") {
      if (sc.isSpa) {
        const ser = [];
        const refShells = sc.spaRefineShells || [];
        const refS2 = refShells.map(b => +(1 / (b.d_min * b.d_min)).toFixed(5));
        const refHover = refShells.map(b => `${b.d_max.toFixed(2)}–${b.d_min.toFixed(2)} Å`);
        const refFullHover = refShells.map(b => `Shell ${b.d_max.toFixed(2)} – ${b.d_min.toFixed(2)} Å (1/d² = ${(1 / (b.d_min * b.d_min)).toFixed(3)})`);
        const lastCyc = sc.meta.cycles;
        const cycPrefix = sc.spaCvHalf1 ? "FSC_model (half1, " : "FSC_model (";

        if (sc.hasPostFsc) {
          ser.push({ name: "FSC_model (post-refine)", values: sc.shells.map(b => b.ccw), colorKey: "c1" });
          if (refShells.some(b => b.fsc1 != null)) {
            ser.push({
              name: `${cycPrefix}Cycle ${lastCyc})`,
              values: refShells.map(b => b.fsc1),
              xValues: refS2,
              xPointLabels: refHover,
              xHoverLabels: refFullHover,
              colorKey: "c4"
            });
          }
          if (showCycle0Overlay && refShells.some(b => b.fsc0 != null)) {
            ser.push({
              name: `${cycPrefix}Cycle 0)`,
              values: refShells.map(b => b.fsc0),
              xValues: refS2,
              xPointLabels: refHover,
              xHoverLabels: refFullHover,
              colorKey: "c4",
              dash: true
            });
          }
        } else if (refShells.length) {
          ser.push({
            name: `${cycPrefix}Cycle ${lastCyc})`,
            values: refShells.map(b => b.fsc1),
            xValues: refS2,
            xPointLabels: refHover,
            xHoverLabels: refFullHover,
            colorKey: "c1"
          });
          if (showCycle0Overlay && refShells.some(b => b.fsc0 != null)) {
            ser.push({
              name: `${cycPrefix}Cycle 0)`,
              values: refShells.map(b => b.fsc0),
              xValues: refS2,
              xPointLabels: refHover,
              xHoverLabels: refFullHover,
              colorKey: "c1",
              dash: true
            });
          }
        } else {
          ser.push({ name: "FSC_model", values: sc.shells.map(b => b.ccw), colorKey: "c1" });
        }
        if (sc.shells.some(b => b.ccf != null)) ser.push({ name: "√(2·FSChalf/(1+FSChalf))", values: sc.shells.map(b => b.ccf), colorKey: "c3" });
        if (sc.shells.some(b => b.fsc_half != null)) ser.push({ name: "FSC_half", values: sc.shells.map(b => b.fsc_half), colorKey: "c5", hidden: true });
        if (sc.shells.some(b => b.fsc_h1 != null)) ser.push({ name: "FSC_model (half1, post)", values: sc.shells.map(b => b.fsc_h1), colorKey: "c6", hidden: true });
        if (sc.shells.some(b => b.fsc_h2 != null)) ser.push({ name: "FSC_model (half2, post)", values: sc.shells.map(b => b.fsc_h2), colorKey: "c2" });
        const vLines = sc.spaResolution ? [{ x: +(1 / (sc.spaResolution * sc.spaResolution)).toFixed(5), label: `d_refine = ${sc.spaResolution.toFixed(2)} Å` }] : [];
        createInteractiveChart(rightPlotMount, {
          xValues: s2, xHoverLabels: shellHover, xTitle: "Resolution (1/d² scale)",
          isResolutionS2: true, filename: `${sc.prefix}_fsc_vs_resol`,
          yInclude: [0],
          hLines: [{ y: 0.5, label: "FSC = 0.5" }, { y: 0.143, label: "FSC = 0.143" }, { y: 0, label: "FSC = 0" }],
          vLines,
          series: ser
        });
      } else {
        const cwName = cyc.ccLabel[0] || "CCwork";
        const cfName = cyc.ccLabel[1];
        const ser = [{ name: `${cwName} (final)`, values: sc.shells.map(b => b.ccw), colorKey: "c1" }];
        if (cfName && sc.shells.some(b => b.ccf != null)) {
          ser.push({ name: `${cfName} (final)`, values: sc.shells.map(b => b.ccf), colorKey: "c2" });
        }
        if (showCycle0Overlay) {
          if (sc.shells.some(b => b.ccw0 != null)) ser.push({ name: `${cwName} (Cycle 0)`, values: sc.shells.map(b => b.ccw0), colorKey: "c1", dash: true });
          if (cfName && sc.shells.some(b => b.ccf0 != null)) ser.push({ name: `${cfName} (Cycle 0)`, values: sc.shells.map(b => b.ccf0), colorKey: "c2", dash: true });
        }
        createInteractiveChart(rightPlotMount, {
          xValues: s2, xHoverLabels: shellHover, xTitle: "Resolution (1/d² scale)",
          isResolutionS2: true, filename: `${sc.prefix}_cc_vs_resol`,
          series: ser
        });
      }
    } else if (rightPlotTab === "rfac") {
      const rwName = cyc.rLabel[0] || "Rwork";
      const rfName = cyc.rLabel[1];
      const ser = [{ name: `${rwName} (final)`, values: sc.shells.map(b => b.rw), colorKey: "c1" }];
      if (rfName && sc.shells.some(b => b.rf != null)) {
        ser.push({ name: `${rfName} (final)`, values: sc.shells.map(b => b.rf), colorKey: "c2" });
      }
      if (showCycle0Overlay) {
        if (sc.shells.some(b => b.rw0 != null)) ser.push({ name: `${rwName} (Cycle 0)`, values: sc.shells.map(b => b.rw0), colorKey: "c1", dash: true });
        if (rfName && sc.shells.some(b => b.rf0 != null)) ser.push({ name: `${rfName} (Cycle 0)`, values: sc.shells.map(b => b.rf0), colorKey: "c2", dash: true });
      }
      createInteractiveChart(rightPlotMount, {
        xValues: s2, xHoverLabels: shellHover, xTitle: "Resolution (1/d² scale)",
        isResolutionS2: true, clampZero: true, filename: `${sc.prefix}_rfactor_vs_resol`,
        series: ser
      });
    } else if (rightPlotTab === "sig") {
      createInteractiveChart(rightPlotMount, {
        xValues: s2, xHoverLabels: shellHover, xTitle: "Resolution (1/d² scale)",
        isResolutionS2: true, allowLogY: true, logY: true, filename: `${sc.prefix}_signal_vs_resol`,
        series: [
          { name: sc.obsLabels[0], values: sc.shells.map(b => b.obs), colorKey: "c1" },
          { name: sc.obsLabels[1], values: sc.shells.map(b => b.calc), colorKey: "c2" },
          { name: sc.obsLabels[2], values: sc.shells.map(b => b.dfc), colorKey: "c3" },
          { name: sc.obsLabels[3], values: sc.shells.map(b => b.sigma), colorKey: "c4", dash: true }
        ]
      });
    } else if (rightPlotTab === "ml") {
      const mlS2 = sc.ml.map(m => +(1 / (m.d_min * m.d_min)).toFixed(5));
      const mlHover = sc.ml.map(m => `d_min = ${m.d_min.toFixed(2)} Å · Σ = ${(m.S || 0).toFixed(1)}`);
      const ser = [{ name: sc.isSpa ? "D" : "D0 (atomic model)", values: sc.ml.map(m => m.D0), colorKey: "c1" }];
      if (!sc.isSpa && sc.ml.some(m => m.D1 != null)) {
        ser.push({ name: "D1 (bulk solvent)", values: sc.ml.map(m => m.D1), colorKey: "c5" });
      }
      if (sc.ml.some(m => m.FOM != null)) {
        ser.push({ name: "FOM", values: sc.ml.map(m => m.FOM), colorKey: "c3" });
      }
      createInteractiveChart(rightPlotMount, {
        xValues: mlS2, xHoverLabels: mlHover, xTitle: "Resolution (1/d² scale)",
        isResolutionS2: true, clampZero: true, filename: `${sc.prefix}_ml_params_vs_resol`,
        series: ser
      });
    }
  }
}

function renderQuickActions(sc) {
  const el = document.getElementById("quick-actions");
  if (!sc.actions || !sc.actions.length) {
    el.classList.add("hidden");
    return;
  }
  const items = sc.actions.map((a, idx) => `
    <div class="action-item">
      <div class="cmd-wrap">
        <span class="muted" style="font-weight:500;margin-right:6px">${escHtml(a.label)}:</span>
        <code class="mono">${escHtml(a.cmd)}</code>
      </div>
      <button data-copy-idx="${idx}" class="btn" style="flex-shrink:0">Copy</button>
    </div>
  `).join("");
  el.innerHTML = `
    <div class="xs muted" style="font-weight:600">Next Steps &amp; Inspection Commands</div>
    <div class="action-grid">${items}</div>
  `;
  el.querySelectorAll("[data-copy-idx]").forEach(btn => {
    const idx = +btn.getAttribute("data-copy-idx");
    btn.onclick = () => copyText(sc.actions[idx].cmd, btn);
  });
}

function makeAccordion({ id, title, badgeText, badgeColor, open, bodyHtml }) {
  const det = document.createElement("details");
  det.id = id;
  det.className = "acc";
  if (open) det.open = true;

  const badgeStyle = badgeColor
    ? `background:${badgeColor};color:#fff`
    : `background:var(--secondary);color:var(--secondary-foreground)`;

  det.innerHTML = `
    <summary>
      <div class="row-wrap">
        <svg class="chev" width="14" height="14" viewBox="0 0 20 20" fill="currentColor"><path d="M7.293 14.707a1 1 0 010-1.414L10.586 10 7.293 6.707a1 1 0 011.414-1.414l4 4a1 1 0 010 1.414l-4 4a1 1 0 01-1.414 0z"/></svg>
        <span class="sm" style="font-weight:600">${escHtml(title)}</span>
      </div>
      <span class="badge tabular" style="${badgeStyle}">${escHtml(badgeText)}</span>
    </summary>
    <div class="acc-body">${bodyHtml}</div>
  `;
  return det;
}

function renderDetails(sc) {
  const container = document.getElementById("details-container");
  container.innerHTML = "";

  // 1. GEOMETRY OUTLIERS (FINAL & INPUT CYCLE 0)
  function appendOutlierSection({ id, title, list, emptyMsg, open, useStatusBadge }) {
    const n = list.length;
    const maxZ = n > 0 ? Math.max(...list.map(o => Math.abs(o.z))).toFixed(2) : "0";
    const sec = makeAccordion({
      id,
      title,
      badgeText: n === 0 ? "0 outliers" : `${n} outlier${n > 1 ? "s" : ""} · max |Z| = ${maxZ}`,
      badgeColor: useStatusBadge ? (n === 0 ? "var(--success)" : "var(--warning)") : undefined,
      open,
      bodyHtml: `<div class="outlier-mount"></div>`
    });
    container.appendChild(sec);

    const mount = sec.querySelector(".outlier-mount");
    let curFilter = "ALL";
    let curSearch = "";

    function updateTable(refocusPos) {
      if (n === 0) {
        mount.innerHTML = `<p class="xs muted" style="padding-top:6px">${escHtml(emptyMsg)}</p>`;
        return;
      }
      const types = ["ALL", ...Array.from(new Set(list.map(o => o.type)))];
      if (!types.includes(curFilter)) curFilter = "ALL";
      const q = curSearch.toLowerCase();
      const filtered = list.filter(o =>
        (curFilter === "ALL" || o.type === curFilter) &&
        (!q || (o.atoms + " " + o.type).toLowerCase().includes(q))
      );
      const filterPills = types.map(t => {
        const cnt = t === "ALL" ? n : list.filter(o => o.type === t).length;
        const act = curFilter === t;
        const st = act ? "background:var(--foreground);color:var(--background);border-color:var(--foreground)" : "";
        return `<button data-otype="${escHtml(t)}" class="btn" style="${st}">${escHtml(t)} (${cnt})</button>`;
      }).join("");

      const rows = filtered.map(o => {
        const az = Math.abs(o.z);
        const zCol = az >= 6.0 ? "var(--error)" : "var(--warning)";
        return `<tr>
          <td style="font-weight:500">${escHtml(o.type)}</td>
          <td class="mono">${escHtml(o.atoms)}</td>
          <td class="num">${escHtml(o.obs)}</td>
          <td class="num muted">${escHtml(o.ideal)}</td>
          <td class="num muted">${escHtml(o.sigma)}</td>
          <td class="num" style="font-weight:700;color:${zCol}">${o.z > 0 ? "+" : ""}${o.z.toFixed(2)}</td>
        </tr>`;
      }).join("");

      mount.innerHTML = `
        <div style="display:flex;flex-direction:column;gap:10px;padding-top:4px">
          <div class="row-between">
            <div class="row-wrap">${filterPills}</div>
            <input class="search-in" type="text" value="${escHtml(curSearch)}" placeholder="Filter chain / residue..." />
          </div>
          <div class="scroll-box" style="max-height:340px">
            <table class="tabular">
              <thead>
                <tr>
                  <th>Type</th>
                  <th>Atoms</th>
                  <th class="num">Observed</th>
                  <th class="num">Ideal</th>
                  <th class="num">σ</th>
                  <th class="num">Z-score</th>
                </tr>
              </thead>
              <tbody>${rows || `<tr><td colspan="6" style="text-align:center;padding:12px" class="muted">No matching outliers</td></tr>`}</tbody>
            </table>
          </div>
        </div>
      `;

      mount.querySelectorAll("[data-otype]").forEach(b => {
        b.onclick = () => { curFilter = b.getAttribute("data-otype"); updateTable(null); };
      });
      const sin = mount.querySelector("input.search-in");
      if (sin) {
        sin.oninput = (e) => {
          curSearch = e.target.value;
          updateTable(e.target.selectionStart);
        };
        if (refocusPos != null) {
          sin.focus();
          sin.setSelectionRange(refocusPos, refocusPos);
        }
      }
    }

    updateTable(null);
  }

  appendOutlierSection({
    id: "sec-outliers",
    title: "Geometry Outliers (Final Model)",
    list: sc.outliers || [],
    emptyMsg: "No geometry outliers recorded in the final model.",
    open: (sc.outliers || []).length > 0,
    useStatusBadge: true
  });

  appendOutlierSection({
    id: "sec-outliers-0",
    title: "Geometry Outliers (Input Model, Cycle 0)",
    list: sc.outliers0 || [],
    emptyMsg: "No geometry outliers recorded in the input model (Cycle 0).",
    open: false,
    useStatusBadge: false
  });

  // 2. RESTRAINT SUMMARY & ADP DISTRIBUTION
  const hasAdpChains = !sc.isGeomOnly && sc.adpChains && sc.adpChains.length > 0;
  if (sc.restraints.length > 0 || hasAdpChains) {
    const restrRows = sc.restraints.map(r => {
      const zPct = Math.min(100, (r.z / 1.5) * 100);
      const zCol = r.z > 1.15 ? "var(--warning)" : "var(--success)";
      return `<tr>
        <td style="font-weight:500">${escHtml(r.name)}</td>
        <td class="num muted">${r.n.toLocaleString()}</td>
        <td class="num muted">${r.rmsd0.toFixed(4)} → <strong style="color:var(--foreground)">${r.rmsd.toFixed(4)}</strong></td>
        <td class="num muted">${r.sigma.toFixed(4)}</td>
        <td class="num">
          <div style="display:inline-flex;align-items:center;gap:8px">
            <span class="muted">${r.z0.toFixed(2)} →</span>
            <strong style="color:${zCol}">${r.z.toFixed(3)}</strong>
            <div style="width:60px;height:6px;border-radius:3px;background:var(--border);overflow:hidden">
              <div style="height:100%;width:${zPct}%;background:${zCol};border-radius:3px"></div>
            </div>
          </div>
        </td>
      </tr>`;
    }).join("");

    const restrTableHtml = `
      <div class="table-wrap">
        <div class="xs muted" style="font-weight:600;margin-bottom:6px">${sc.isGeomOnly ? "Geometry Restraints (Cycle 0 → Final)" : "Geometry &amp; ADP Restraints (Cycle 0 → Final)"}</div>
        ${sc.restraints.length ? `<table class="tabular">
          <thead>
            <tr>
              <th>Restraint type</th>
              <th class="num">Count</th>
              <th class="num">r.m.s.d.</th>
              <th class="num">Mn(σ)</th>
              <th class="num">r.m.s.Z</th>
            </tr>
          </thead>
          <tbody>${restrRows}</tbody>
        </table>` : `<p class="xs muted">Unrestrained refinement.</p>`}
      </div>
    `;

    let secTitle = "Restraint RMSD / rmsZ Summary";
    let secBadge = `${sc.restraints.length} restraint type${sc.restraints.length !== 1 ? "s" : ""}`;
    let secBody = `<div style="padding-top:4px">${restrTableHtml}</div>`;

    if (hasAdpChains) {
      const maxB = Math.max(...sc.adpChains.map(c => c.max), 1);
      const adpRows = sc.adpChains.map(c => {
        const pMin = (c.min / maxB) * 100;
        const pQ1 = (c.q1 / maxB) * 100;
        const pMed = (c.med / maxB) * 100;
        const pQ3 = (c.q3 / maxB) * 100;
        const pMax = (c.max / maxB) * 100;
        return `<tr>
          <td style="font-weight:500">${escHtml(c.chain)}</td>
          <td class="num">${c.min.toFixed(1)}</td>
          <td class="num">${c.q1.toFixed(1)}</td>
          <td class="num" style="font-weight:600">${c.med.toFixed(1)}</td>
          <td class="num">${c.q3.toFixed(1)}</td>
          <td class="num">${c.max.toFixed(1)}</td>
          <td style="width:150px">
            <div style="position:relative;height:12px;display:flex;align-items:center">
              <div style="position:absolute;height:2px;background:var(--muted-foreground);opacity:0.5;left:${pMin}%;width:${Math.max(1, pMax - pMin)}%"></div>
              <div style="position:absolute;height:10px;border-radius:2px;background:var(--primary);opacity:0.35;left:${pQ1}%;width:${Math.max(2, pQ3 - pQ1)}%"></div>
              <div style="position:absolute;width:2px;height:12px;background:var(--foreground);left:${pMed}%"></div>
            </div>
          </td>
        </tr>`;
      }).join("");

      const medAll = sc.adpChains[sc.adpChains.length - 1].med.toFixed(1);
      secTitle = "Restraint RMSD / rmsZ & Per-Chain B-Factor Summary";
      secBadge += ` · Median B = ${medAll} Å²`;
      secBody = `
        <div class="two-col" style="padding-top:4px">
          ${restrTableHtml}
          <div class="table-wrap">
            <div class="xs muted" style="font-weight:600;margin-bottom:6px">Isotropic / Equivalent B-Factor Quartiles (Å²)</div>
            <table class="tabular">
              <thead>
                <tr>
                  <th>Chain</th>
                  <th class="num">Min</th>
                  <th class="num">Q1</th>
                  <th class="num">Med</th>
                  <th class="num">Q3</th>
                  <th class="num">Max</th>
                  <th>Distribution</th>
                </tr>
              </thead>
              <tbody>${adpRows}</tbody>
            </table>
            <div class="xs muted" style="margin-top:10px;display:flex;flex-direction:column;gap:2px">
              <div><strong style="color:var(--foreground)">Solvent / Mask:</strong> ${escHtml(sc.meta.solvent)}</div>
              <div><strong style="color:var(--foreground)">Overall Scaling:</strong> ${escHtml(sc.meta.aniso_b)}</div>
            </div>
          </div>
        </div>
      `;
    }

    container.appendChild(makeAccordion({
      id: "sec-restraints",
      title: secTitle,
      badgeText: secBadge,
      open: false,
      bodyHtml: secBody
    }));
  }

  // 3. GROUP OCCUPANCY CONSTRAINTS
  if (sc.occGroups && sc.occGroups.traces.length > 0) {
    const occRows = sc.occGroups.constraints.map(c => `
      <tr>
        <td>${escHtml(c.desc)}</td>
        <td class="num" style="font-weight:600">${escHtml(c.sum)}</td>
        <td class="num mono">${escHtml(c.viol)}</td>
        <td class="num muted">${escHtml(c.mu)}</td>
      </tr>
    `).join("");

    const occSec = makeAccordion({
      id: "sec-occ",
      title: "Group Occupancies vs. Cycle",
      badgeText: `${sc.occGroups.traces.length} groups · Cycles 0–${sc.occGroups.cycles[sc.occGroups.cycles.length - 1]}`,
      open: false,
      bodyHtml: `
        <div class="two-col" style="padding-top:6px;align-items:start">
          <div id="occ-chart-mount"></div>
          <div class="table-wrap">
            <div class="xs muted" style="font-weight:600;margin-bottom:6px">Final Cycle Occupancy Constraint Values</div>
            <table class="tabular">
              <thead>
                <tr>
                  <th>Constraint</th>
                  <th class="num">Final Σocc</th>
                  <th class="num">Violation</th>
                  <th class="num">Penalty μ</th>
                </tr>
              </thead>
              <tbody>${occRows}</tbody>
            </table>
          </div>
        </div>
      `
    });
    container.appendChild(occSec);

    const mountOccChart = () => {
      const m = occSec.querySelector("#occ-chart-mount");
      if (!m || !occSec.open) return;
      createInteractiveChart(m, {
        xValues: sc.occGroups.cycles,
        xHoverLabels: sc.occGroups.cycles.map(c => `Cycle ${c}`),
        xTitle: "Cycle",
        height: 210,
        clampZero: true,
        filename: `${sc.prefix}_occupancies_vs_cycle`,
        series: sc.occGroups.traces.map((t, i) => ({ name: t.name, values: t.values, colorKey: "c" + ((i % 6) + 1) }))
      });
    };
    occSec.addEventListener("toggle", () => { if (occSec.open) mountOccChart(); });
  }

  // 4. BINNED RESOLUTION SHELL TABLE
  if (!sc.isGeomOnly && sc.shells.length > 0) {
    const fmtF = (v, d) => (v == null ? "—" : Number(v).toFixed(d));
    const hasFreeCol = !sc.isSpa && sc.cycles.rLabel[1];
    const shellRows = sc.shells.map((b, i) => `
      <tr>
        <td class="muted">${i + 1}</td>
        <td>${fmtF(b.d_max, 2)} – ${fmtF(b.d_min, 2)}</td>
        <td class="num">${b.n_work.toLocaleString()}${b.n_free ? " / " + b.n_free : ""}</td>
        <td class="num">${fmtF(b.cmpl, 1)}%</td>
        <td class="num">${fmtF(b.obs, 1)}</td>
        <td class="num">${fmtF(b.calc, 1)}</td>
        <td class="num">${fmtF(b.dfc, 1)}</td>
        <td class="num">${fmtF(b.sigma, 1)}</td>
        ${sc.isSpa
          ? `<td class="num" style="font-weight:600">${fmtF(b.ccw, 4)}</td>
             <td class="num">${b.fsc_h1 != null ? fmtF(b.fsc_h1, 4) + " / " + fmtF(b.fsc_h2, 4) : "—"}</td>
             <td class="num muted">${fmtF(b.ccf, 4)}</td>`
          : `<td class="num" style="font-weight:600">${fmtF(b.rw, 4)}</td>
             ${hasFreeCol ? `<td class="num" style="font-weight:600">${fmtF(b.rf, 4)}</td>` : ""}
             <td class="num">${fmtF(b.ccw, 4)}</td>
             ${hasFreeCol ? `<td class="num">${fmtF(b.ccf, 4)}</td>` : ""}`
        }
      </tr>
    `).join("");

    container.appendChild(makeAccordion({
      id: "sec-shells",
      title: (sc.isSpa && sc.hasPostFsc) ? "Resolution Shell Statistics Table (Post-Refinement FSC)" : "Resolution Shell Statistics Table (Final Cycle)",
      badgeText: `${sc.shells.length} resolution shells`,
      open: false,
      bodyHtml: `
        <div class="table-wrap" style="padding-top:4px">
          <table class="tabular">
            <thead>
              <tr>
                <th>#</th>
                <th>Resolution (Å)</th>
                <th class="num">${sc.isSpa ? "N coeffs" : (hasFreeCol ? "Work / Free" : "N obs")}</th>
                <th class="num">Cmpl</th>
                <th class="num">${escHtml(sc.obsLabels[0])}</th>
                <th class="num">${escHtml(sc.obsLabels[1])}</th>
                <th class="num">${escHtml(sc.obsLabels[2])}</th>
                <th class="num">${escHtml(sc.obsLabels[3])}</th>
                ${sc.isSpa
                  ? `<th class="num">FSC_model</th><th class="num">Half1 / Half2</th><th class="num">FSC_full_sqrt</th>`
                  : `<th class="num">${escHtml(sc.cycles.rLabel[0] || "R")}</th>` +
                    (hasFreeCol ? `<th class="num">${escHtml(sc.cycles.rLabel[1])}</th>` : "") +
                    `<th class="num">${escHtml(sc.cycles.ccLabel[0] || "CC")}</th>` +
                    (hasFreeCol ? `<th class="num">${escHtml(sc.cycles.ccLabel[1])}</th>` : "")
                }
              </tr>
            </thead>
            <tbody>${shellRows}</tbody>
          </table>
        </div>
      `
    }));
  }

  // 5. CYCLE-BY-CYCLE STATISTICS
  const c = sc.cycles;
  const hasB = c.max_dB.some(v => v > 0);
  const hasFreeR = !sc.isSpa && c.rLabel[1] && c.Rfree.length > 0;
  const fmtC = (v, d) => (v == null ? "—" : Number(v).toFixed(d));
  const cycRows = c.Ncyc.map((nc, i) => `
    <tr>
      <td style="font-weight:500">${nc}</td>
      ${!sc.isGeomOnly ? `<td class="num">${c.weight[i] != null ? c.weight[i].toFixed(3) : "—"}</td>` : ""}
      ${!sc.isGeomOnly ? `<td class="num">${sc.isSpa ? fmtC(c.CCwork[i], 4) : (hasFreeR ? fmtC(c.Rwork[i], 4) + " / " + fmtC(c.Rfree[i], 4) : fmtC(c.Rwork[i], 4))}</td>` : ""}
      <td class="num">${c.negLL[i] != null ? c.negLL[i].toLocaleString(undefined, { maximumFractionDigits: 1 }) : "—"}</td>
      <td class="num">${c.rmsBOND[i] != null ? `${fmtC(c.rmsBOND[i], 4)} (${fmtC(c.zBOND[i], 2)})` : "—"}</td>
      <td class="num">${c.rmsANGL[i] != null ? `${fmtC(c.rmsANGL[i], 2)}° (${fmtC(c.zANGL[i], 2)})` : "—"}</td>
      <td class="num">${i === 0 ? "—" : fmtC(c.rms_dxyz[i], 4) + " / " + fmtC(c.max_dxyz[i], 3)}</td>
      ${hasB ? `<td class="num">${i === 0 ? "—" : fmtC(c.rms_dB[i], 2) + " / " + fmtC(c.max_dB[i], 2)}</td>` : ""}
    </tr>
  `).join("");

  container.appendChild(makeAccordion({
    id: "sec-cycles",
    title: "Cycle-by-Cycle Statistics",
    badgeText: `${sc.meta.cycles} cycles`,
    open: false,
    bodyHtml: `
      <div class="table-wrap" style="padding-top:4px">
        <table class="tabular">
          <thead>
            <tr>
              <th>Cycle</th>
              ${!sc.isGeomOnly ? `<th class="num">Weight</th>` : ""}
              ${!sc.isGeomOnly ? `<th class="num">${sc.isSpa ? "FSCavg" : (hasFreeR ? `${escHtml(c.rLabel[0])} / ${escHtml(c.rLabel[1])}` : escHtml(c.rLabel[0] || "R"))}</th>` : ""}
              <th class="num">${sc.isGeomOnly ? "Target" : "−LL"}</th>
              <th class="num">Bond RMSD (Z)</th>
              <th class="num">Angle RMSD (Z)</th>
              <th class="num">RMS / Max Δxyz (Å)</th>
              ${hasB ? `<th class="num">RMS / Max ΔB (Å²)</th>` : ""}
            </tr>
          </thead>
          <tbody>${cycRows}</tbody>
        </table>
      </div>
    `
  }));

  // 6. COMMAND LINE & CONFIGURATION
  container.appendChild(makeAccordion({
    id: "sec-config",
    title: sc.isSpa ? "Command Line, Map Box & Output Files" : "Command Line, Unit Cell & Output Files",
    badgeText: sc.program,
    open: false,
    bodyHtml: `
      <div class="xs" style="display:flex;flex-direction:column;gap:12px;padding-top:4px">
        <div>
          <div class="row-between" style="margin-bottom:4px">
            <span class="muted" style="font-weight:600">Command Line</span>
            <button id="btn-copy-cli" class="btn">Copy command</button>
          </div>
          <pre class="cli-box mono">${escHtml(sc.meta.command)}</pre>
        </div>
        <div class="two-col muted" style="gap:8px 20px">
          <div><strong style="color:var(--foreground)">${sc.isSpa ? "Point Group:" : "Space Group:"}</strong> ${escHtml(sc.meta.spacegroup)}</div>
          <div><strong style="color:var(--foreground)">${sc.isSpa ? "Map Box:" : "Unit Cell:"}</strong> ${escHtml(sc.meta.cell)}</div>
          <div><strong style="color:var(--foreground)">Output Files:</strong> <code class="mono">${escHtml(sc.prefix)}.mmcif</code>, <code class="mono">${escHtml(sc.prefix)}.pdb</code>, <code class="mono">${escHtml(sc.prefix)}_stats.json</code>, <code class="mono">${escHtml(sc.prefix)}_report.html</code>${sc.isGeomOnly ? "" : `, <code class="mono">${escHtml(sc.isSpa ? sc.prefix + "_maps.mtz" : sc.prefix + ".mtz")}</code>`}</div>
          <div><strong style="color:var(--foreground)">Log File:</strong> <code class="mono">${escHtml(sc.prefix)}.log</code></div>
        </div>
      </div>
    `
  }));

  const copyCliBtn = container.querySelector("#btn-copy-cli");
  if (copyCliBtn) copyCliBtn.onclick = () => copyText(sc.meta.command, copyCliBtn);
}

function renderChainsAndLinks(sc) {
  const wrap = document.getElementById("chains-links-top");
  wrap.innerHTML = "";
  const chains = sc.chainInfo || [];
  const linfo = sc.linkInfo || null;
  if (!chains.length && linfo == null) {
    wrap.classList.add("hidden");
    return;
  }
  wrap.classList.remove("hidden");

  const defLinks = (linfo && linfo.defined) || [];
  const newLinks = (linfo && linfo.found) || [];
  const nLinkWarn = defLinks.filter(l => l.status === "warning").length;
  const nAdded = newLinks.filter(l => l.added).length;
  const nGaps = chains.reduce((acc, c) => acc + ((c.gaps && c.gaps.length) || 0), 0);

  const badgeParts = [];
  if (chains.length > 0) badgeParts.push(`${chains.length} chain${chains.length !== 1 ? "s" : ""}`);
  if (nGaps > 0) badgeParts.push(`${nGaps} gap${nGaps !== 1 ? "s" : ""}`);
  if (linfo) {
    badgeParts.push(`${defLinks.length} defined · ${newLinks.length} new link${newLinks.length !== 1 ? "s" : ""}${nAdded > 0 ? ` (${nAdded} added)` : ""}`);
  }

  const chainRows = chains.map(c => {
    const gapHtml = (c.gaps || []).map(g => `<div class="xs" style="color:var(--warning);margin-top:2px">${escHtml(g)}</div>`).join("");
    return `<tr>
      <td style="font-weight:600;vertical-align:top">chain ${escHtml(c.chain)}</td>
      <td style="white-space:normal;vertical-align:top">${c.polymer ? escHtml(c.polymer) : '<span class="muted">—</span>'}${gapHtml}</td>
      <td style="white-space:normal;vertical-align:top">${c.ligands ? escHtml(c.ligands) : '<span class="muted">—</span>'}</td>
    </tr>`;
  }).join("");

  const fmtDistIdeal = (dist, ideal, isMax) => {
    const dStr = dist != null ? Number(dist).toFixed(2) : "—";
    if (ideal == null) return dStr;
    return `${dStr} / ${isMax ? "≤" : ""}${Number(ideal).toFixed(2)}`;
  };

  const defRows = defLinks.map(l => {
    const stCol = l.status === "warning" ? "var(--warning)" : (l.status === "confirmed" ? "var(--success)" : "var(--foreground)");
    return `<tr>
      <td style="color:${stCol};font-weight:600">${escHtml(l.label)}</td>
      <td class="mono">${escHtml(l.id || "—")}</td>
      <td class="mono">${escHtml(l.atom1)}</td>
      <td class="mono">${escHtml(l.atom2)}</td>
      <td class="num">${escHtml(l.image || "—")}</td>
      <td class="num">${fmtDistIdeal(l.dist, l.ideal, false)}</td>
    </tr>`;
  }).join("");

  const newRows = newLinks.map(l => `<tr>
    <td style="font-weight:700;color:${l.added ? "var(--success)" : "var(--muted-foreground)"}">${l.added ? "*" : ""}</td>
    <td class="mono">${escHtml(l.id || "—")}</td>
    <td class="mono">${escHtml(l.atom1)}</td>
    <td class="mono">${escHtml(l.atom2)}</td>
    <td class="num">${escHtml(l.image || "—")}</td>
    <td class="num">${fmtDistIdeal(l.dist, l.ideal, l.ideal_is_max)}</td>
  </tr>`).join("");

  const dupNote = (linfo && linfo.n_duplicated_removed > 0)
    ? `<div class="xs" style="color:var(--warning);margin-bottom:4px">${linfo.n_duplicated_removed} duplicated link${linfo.n_duplicated_removed !== 1 ? "s were" : " was"} removed.</div>`
    : "";

  const linkMaxH = (defLinks.length > 0 && newLinks.length > 0) ? 155 : 220;

  wrap.appendChild(makeAccordion({
    id: "sec-chains-links",
    title: "Chain Info & Link Checks",
    badgeText: badgeParts.join(" · "),
    badgeColor: nLinkWarn > 0 ? "var(--warning)" : undefined,
    open: true,
    bodyHtml: `
      <div class="two-col" style="padding-top:4px;align-items:start">
        <div style="min-width:0">
          <div class="xs muted" style="font-weight:600;margin-bottom:6px">Chain Info</div>
          ${chains.length ? `<div class="scroll-box" style="max-height:240px"><table class="tabular">
            <thead>
              <tr>
                <th>Chain</th>
                <th>Polymer</th>
                <th>Ligands</th>
              </tr>
            </thead>
            <tbody>${chainRows}</tbody>
          </table></div>` : `<p class="xs muted">No chain topology information.</p>`}
        </div>
        <div style="display:flex;flex-direction:column;gap:14px;min-width:0">
          <div>
            <div class="xs muted" style="font-weight:600;margin-bottom:6px">Checking links defined in the model</div>
            ${dupNote}
            ${defLinks.length ? `<div class="scroll-box" style="max-height:${linkMaxH}px"><table class="tabular">
              <thead>
                <tr>
                  <th>Status</th>
                  <th>ID</th>
                  <th>Atom 1</th>
                  <th>Atom 2</th>
                  <th class="num">Img</th>
                  <th class="num">Dist / Ideal (Å)</th>
                </tr>
              </thead>
              <tbody>${defRows}</tbody>
            </table></div>` : `<p class="xs muted">No links defined in the model.</p>`}
          </div>
          <div>
            <div class="xs muted" style="font-weight:600;margin-bottom:6px">Finding new links <span style="font-weight:400">(added if marked by *)</span></div>
            ${newLinks.length ? `<div class="scroll-box" style="max-height:${linkMaxH}px"><table class="tabular">
              <thead>
                <tr>
                  <th>*</th>
                  <th>ID</th>
                  <th>Atom 1</th>
                  <th>Atom 2</th>
                  <th class="num">Img</th>
                  <th class="num">Dist / Ideal (Å)</th>
                </tr>
              </thead>
              <tbody>${newRows}</tbody>
            </table></div>` : `<p class="xs muted">No new links found.</p>`}
          </div>
        </div>
      </div>
    `
  }));
}

function renderAll() {
  renderHeader(REPORT_DATA);
  renderVerdict(REPORT_DATA);
  renderKpis(REPORT_DATA);
  renderChainsAndLinks(REPORT_DATA);
  renderPlots(REPORT_DATA);
  renderQuickActions(REPORT_DATA);
  renderDetails(REPORT_DATA);
}

document.getElementById("btn-expand-all").onclick = () => {
  document.querySelectorAll("#details-container details").forEach(d => {
    d.open = true;
    d.dispatchEvent(new Event("toggle"));
  });
};
document.getElementById("btn-collapse-all").onclick = () => {
  document.querySelectorAll("#details-container details").forEach(d => { d.open = false; });
};

window.addEventListener("resize", () => ChartRegistry.forEach(fn => fn()));
renderAll();
</script>
</body>
</html>
"""


def render_html_report(payload):
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page_title = (payload.get("title") or "Servalcat Refinement Report").replace("<", "&lt;").replace(">", "&gt;")
    return HTML_TEMPLATE.replace("__PAGE_TITLE__", page_title, 1).replace("__REPORT_JSON__", json_str, 1)


def write_html_report(stats, html_out, mode="xtal", st=None, args=None, ll=None,
                      cfg=None, topo=None, link_info=None,
                      target_bond_rmsz_range=None, extra_meta=None):
    if not stats:
        return
    try:
        payload = build_report_payload(
            stats, mode=mode, st=st, args=args, ll=ll, cfg=cfg,
            topo=topo, link_info=link_info,
            target_bond_rmsz_range=target_bond_rmsz_range, extra_meta=extra_meta,
        )
        html_text = render_html_report(payload)
        out_tmp = html_out + ".part"
        with open(out_tmp, "w", encoding="utf-8") as ofs:
            ofs.write(html_text)
        os.replace(out_tmp, html_out)
        logger.writeln("HTML report saved: {}".format(html_out))
    except Exception as e:
        logger.writeln("WARNING: failed to generate HTML report ({})".format(e))
