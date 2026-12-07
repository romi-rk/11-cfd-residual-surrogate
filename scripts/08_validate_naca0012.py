"""Optional validation of the fine (high fidelity) setup: NACA 0012, Re = 6e6,
alpha = 0 and 10 deg, compared with the NASA Turbulence Modeling Resource
SST results (CFL3D, 897x257 grid, far field at 500 chords).

Expect small offsets: this repo uses a 15 chord domain, about 40k cells and the
classic closed trailing edge NACA formula (TMR rescales the airfoil slightly).
"""
import argparse
import json

import _common  # noqa: F401
from cfdsurrogate import level_config, load_config, rpath
from cfdsurrogate.foamcase import write_case
from cfdsurrogate.foamio import extract_case
from cfdsurrogate.runner import run_case, solver_command

# https://turbmodels.larc.nasa.gov/naca0012_val_sst.html (CFL3D row)
REFERENCE = {0.0: {"Cl": 0.0, "Cd": 0.00809}, 10.0: {"Cl": 1.0778, "Cd": 0.01236}}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--level", default="fine")
ap.add_argument("--skip-run", action="store_true", help="only evaluate existing results")
args = ap.parse_args()

cfg = load_config()
level = level_config(cfg, args.level)
level["n_iter"] = max(level["n_iter"], 6000)
root = rpath(cfg, "cases") / "validation"
rows = []
for alpha, ref in REFERENCE.items():
    case = root / f"naca0012_{args.level}_a{alpha:02.0f}"
    if not args.skip_run:
        write_case(case, {"case_id": case.name, "m": 0.0, "p": 0.4, "t": 0.12,
                          "alpha_deg": alpha, "re": 6.0e6}, level, cfg["solver"])
        print("running", case.name, run_case(case, solver_command()))
    r = extract_case(case, cfg["targets"]["n_cp_stations"])
    rows.append({"alpha": alpha, "Cl": r.get("Cl"), "Cd": r.get("Cd"), "Cl_ref": ref["Cl"],
                 "Cd_ref": ref["Cd"], "converged": r.get("converged"), "source": r.get("source")})
print(f"\n{'alpha':>6s} {'Cl':>8s} {'Cl ref':>8s} {'Cd':>9s} {'Cd ref':>9s} {'dCd [counts]':>13s}")
for r in rows:
    print(f"{r['alpha']:6.1f} {r['Cl']:8.4f} {r['Cl_ref']:8.4f} {r['Cd']:9.5f} {r['Cd_ref']:9.5f} "
          f"{(r['Cd'] - r['Cd_ref']) * 1e4:13.1f}")
out = rpath(cfg, "results") / f"validation_naca0012_{args.level}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rows, indent=2))
print("saved", out)
