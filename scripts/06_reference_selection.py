"""Step 6: how should the reference sample be chosen? (random, nearest in
parameters, nearest in shape, nearest in the cheap solution, small pools)"""
import argparse

import pandas as pd

import _common
from cfdsurrogate import load_config, plotting
from cfdsurrogate.data import load_dataset
from cfdsurrogate.experiments import prepare, run_selection_study

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--demo", action="store_true")
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

cfg = load_config()
if args.quick:
    cfg["ml"]["seeds"] = cfg["ml"]["seeds"][:1]
    cfg["ml"]["epochs"] = 600
data_path, out = _common.dataset_and_outdir(cfg, args.demo)
P = prepare(load_dataset(data_path), cfg)
df = pd.DataFrame(run_selection_study(P, cfg))
df.to_csv(out / "reference_selection.csv", index=False)
plotting.selection_bars(df, out / "figures" / "reference_selection.png")
summary = (df.groupby(["n_train", "method", "criterion"])[["Cl_MAE", "Cd_MAE_counts", "Cp_RMSE",
                                                             "mean_ref_distance"]].mean().round(4))
summary.to_csv(out / "reference_selection_summary.csv")
print(summary.to_string())
