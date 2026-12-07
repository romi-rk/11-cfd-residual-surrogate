"""Step 1: Latin hypercube design of experiments -> data/design.csv"""
import argparse

import _common  # noqa: F401
from cfdsurrogate import load_config, rpath
from cfdsurrogate.design import latin_hypercube

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--n", type=int, help="number of cases (default: config)")
args = ap.parse_args()

cfg = load_config()
n = args.n or cfg["design"]["n_samples"]
df = latin_hypercube(n, cfg["design"]["ranges"], cfg["design"]["seed"])
out = rpath(cfg, "design")
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"wrote {len(df)} design points to {out}")
print(df.describe().loc[["min", "max"]].round(4).to_string())
