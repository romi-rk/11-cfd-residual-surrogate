"""Step 5: compare all surrogate variants for growing training set sizes."""
import argparse
import json

import numpy as np
import pandas as pd

import _common
from cfdsurrogate import load_config
from cfdsurrogate.data import load_dataset
from cfdsurrogate.experiments import prepare, run_learning_curves
from cfdsurrogate import plotting

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--demo", action="store_true", help="use the panel method demo data set")
ap.add_argument("--methods", nargs="+",
                default=["direct_mlp", "gp", "mf_input", "mf_residual", "ref_copy", "ref_residual"])
ap.add_argument("--quick", action="store_true", help="one seed, fewer epochs (smoke test)")
args = ap.parse_args()

cfg = load_config()
if args.quick:
    cfg["ml"]["seeds"] = cfg["ml"]["seeds"][:1]
    cfg["ml"]["epochs"] = 600
data_path, out = _common.dataset_and_outdir(cfg, args.demo)
d = load_dataset(data_path)
P = prepare(d, cfg)
print(f"{P['n_valid']} valid cases: {len(P['pool'])} training pool, {len(P['test'])} test")
rows = run_learning_curves(P, cfg, args.methods)
df = pd.DataFrame(rows)
df.to_csv(out / "learning_curves.csv", index=False)
plotting.learning_curves(df, out / "figures" / "learning_curves.png")
table = plotting.summary_table(df, out / "summary_full_training_set.txt")
print("\nmean over seeds, full training set:\n" + table)
json.dump({"test_cases": P["case_id"][P["test"]].tolist()}, open(out / "test_split.json", "w"), indent=1)
