"""Step 2: write one OpenFOAM case per design point and mesh level -> cases/<level>/<case_id>"""
import argparse

import pandas as pd

import _common  # noqa: F401
from cfdsurrogate import level_config, load_config, rpath
from cfdsurrogate.foamcase import write_case

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--levels", nargs="+", default=["coarse", "fine"])
ap.add_argument("--limit", type=int, default=0, help="only the first N cases (0 = all)")
ap.add_argument("--cases", nargs="+", help="only these case ids, e.g. case_0219")
args = ap.parse_args()

cfg = load_config()
df = pd.read_csv(rpath(cfg, "design"))
if args.limit:
    df = df.head(args.limit)
if args.cases:
    df = df[df.case_id.isin(args.cases)]
for level_name in args.levels:
    level = level_config(cfg, level_name)
    root = rpath(cfg, "cases") / level_name
    for r in df.itertuples():
        params = {"case_id": r.case_id, "m": r.m, "p": r.p, "t": r.t,
                  "alpha_deg": r.alpha_deg, "re": r.re}
        info = write_case(root / r.case_id, params, level, cfg["solver"])
    print(f"{level_name:6s}: {len(df)} cases in {root}  ({info['cells']} cells each)")
