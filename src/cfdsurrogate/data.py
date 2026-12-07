"""Assemble the training data set from finished cases (or build the demo set).

Every target vector has the layout
    [Cl, Cd, Cp_upper(stations), Cp_lower(stations)]
for three fidelity levels:
    hf     fine mesh RANS (the truth we want to predict)
    lf     coarse mesh RANS (cheap CFD solution, input to the residual model)
    panel  inviscid panel method plus a flat plate drag estimate (almost free)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import naca, panel
from .design import PARAMS
from .foamio import cp_on_stations, cp_stations, extract_case


def target_names(n_st):
    return (["Cl", "Cd"] + [f"cp_u{i:02d}" for i in range(n_st)]
            + [f"cp_l{i:02d}" for i in range(n_st)])


def panel_targets(m, p, t, alpha, re, stations, n_panels):
    r = panel.airfoil(m, p, t, alpha, n_panels)
    cp = cp_on_stations(r["x"], r["y"], r["cp"], m, p, stations)
    cd = panel.flat_plate_cf(re) * (1.0 + 2.0 * t + 60.0 * t**4)
    return np.concatenate([[r["Cl"], cd], cp])


def geometry_matrix(df):
    return np.stack([naca.shape_signature(r.m, r.p, r.t) for r in df.itertuples()])


def build_dataset(cfg, design_csv, cases_root, out_path):
    df = pd.read_csv(design_csv)
    n_st = cfg["targets"]["n_cp_stations"]
    st = cp_stations(n_st)
    s = cfg["solver"]
    n_t = 2 + 2 * n_st
    Y = {k: np.full((len(df), n_t), np.nan) for k in ("hf", "lf", "panel")}
    flags = {k: np.zeros(len(df), bool) for k in ("hf", "lf")}
    rows = []
    for i, r in enumerate(df.itertuples()):
        Y["panel"][i] = panel_targets(r.m, r.p, r.t, r.alpha_deg, r.re, st, cfg["targets"]["panel_n"])
        row = {"case_id": r.case_id}
        for key, level in (("hf", "fine"), ("lf", "coarse")):
            cdir = Path(cases_root) / level / r.case_id
            if not (cdir / "case.json").exists():
                row[f"{key}_status"] = "missing"
                continue
            tol = s.get(f"converged_tol_{key}", s.get("converged_tol", 0.002))
            res = extract_case(cdir, n_st, s["average_last"], tol)
            if res.get("ok"):
                Y[key][i] = np.concatenate([[res["Cl"], res["Cd"]], res["cp"]])
                # physical plausibility: catches diverged runs that happen to
                # look steady. Thick, highly cambered airfoils at high angle lose up to
                # 0.6 of the inviscid Cl to viscous effects, so the Cl band is wide;
                # broken runs show up as negative or huge drag.
                plausible = (0.004 < res["Cd"] < 0.1) and abs(res["Cl"] - Y["panel"][i, 0]) < 1.0
                flags[key][i] = res["converged"] and plausible
                if not plausible:
                    row[f"{key}_status"] = "implausible"
                else:
                    row[f"{key}_status"] = "converged" if res["converged"] else "not_converged"
                row[f"{key}_Cl_std"] = res.get("Cl_std")
                row[f"{key}_Cl"], row[f"{key}_Cd"] = res["Cl"], res["Cd"]
                row[f"{key}_iter"] = res["iterations"]
                row[f"{key}_source"] = res["source"]
            else:
                row[f"{key}_status"] = res.get("error", "failed")
        rows.append(row)
    report = pd.DataFrame(rows)
    np.savez_compressed(
        out_path,
        case_id=df["case_id"].to_numpy(str), X=df[PARAMS].to_numpy(float), params=np.array(PARAMS),
        Y_hf=Y["hf"], Y_lf=Y["lf"], Y_panel=Y["panel"], ok_hf=flags["hf"], ok_lf=flags["lf"],
        stations=st, geom=geometry_matrix(df), targets=np.array(target_names(n_st)),
        demo=False,
    )
    return report


def make_demo_dataset(cfg, design_df, out_path):
    """Synthetic data from the panel method only, to test the ML code without CFD.

    "hf": 200 panels with a crude viscous model (reduced effective camber and
          incidence, empirical drag). "lf": 24 panels, simpler drag.
    The numbers are NOT CFD results; they only exercise the pipeline.
    """
    n_st = cfg["targets"]["n_cp_stations"]
    st = cp_stations(n_st)
    n = len(design_df)
    n_t = 2 + 2 * n_st
    Y_hf, Y_lf, Y_pa = (np.zeros((n, n_t)) for _ in range(3))
    for i, r in enumerate(design_df.itertuples()):
        cf = panel.flat_plate_cf(r.re)
        hf = panel.airfoil(0.85 * r.m, r.p, r.t, 0.9 * r.alpha_deg - 0.4 * r.t * 10, 200)
        cp_hf = cp_on_stations(hf["x"], hf["y"], hf["cp"], r.m, r.p, st)
        cd_hf = cf * (1 + 2 * r.t + 60 * r.t**4) + 0.004 * hf["Cl"] ** 2 + 0.0004 * max(r.alpha_deg - 4, 0) ** 2
        Y_hf[i] = np.concatenate([[hf["Cl"], cd_hf], cp_hf])
        lf = panel.airfoil(r.m, r.p, r.t, r.alpha_deg, 24)
        cp_lf = cp_on_stations(lf["x"], lf["y"], lf["cp"], r.m, r.p, st)
        Y_lf[i] = np.concatenate([[lf["Cl"], 1.3 * cf * (1 + 2 * r.t)], cp_lf])
        Y_pa[i] = panel_targets(r.m, r.p, r.t, r.alpha_deg, r.re, st, cfg["targets"]["panel_n"])
    np.savez_compressed(
        out_path,
        case_id=design_df["case_id"].to_numpy(str), X=design_df[PARAMS].to_numpy(float),
        params=np.array(PARAMS), Y_hf=Y_hf, Y_lf=Y_lf, Y_panel=Y_pa,
        ok_hf=np.ones(n, bool), ok_lf=np.ones(n, bool), stations=st,
        geom=geometry_matrix(design_df), targets=np.array(target_names(n_st)), demo=True,
    )


def load_dataset(path):
    d = dict(np.load(path, allow_pickle=False))
    valid = d["ok_hf"] & d["ok_lf"] & np.all(np.isfinite(d["Y_hf"]), axis=1) \
        & np.all(np.isfinite(d["Y_lf"]), axis=1)
    d["valid"] = valid
    return d
