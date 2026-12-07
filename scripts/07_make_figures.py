"""Step 7: final models on the full training set, parity plots and Cp examples."""
import argparse

import numpy as np

import _common
from cfdsurrogate import load_config, plotting
from cfdsurrogate.data import load_dataset
from cfdsurrogate.experiments import METHODS, prepare

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--demo", action="store_true")
args = ap.parse_args()

cfg = load_config()
data_path, out = _common.dataset_and_outdir(cfg, args.demo)
d = load_dataset(data_path)
P = prepare(d, cfg)
tr, te = P["pool"], P["test"]
fig = out / "figures"

ok = d["ok_hf"] & d["ok_lf"]
plotting.design_space(d["X"], ok, fig / "design_space.png")

preds = {name: METHODS[name](P, tr, te, cfg, 0) for name in ("direct_mlp", "mf_residual", "ref_residual")}
np.savez_compressed(out / "test_predictions.npz", case_id=P["case_id"][te], Y_true=P["Y"][te],
                    Y_lf=P["Ylf"][te], **{f"Y_{k}": v for k, v in preds.items()})
plotting.parity(P["Y"][te], preds, fig / "parity_cl_cd.png")

# Cp examples: easiest, median and hardest test case for the direct MLP
err = np.sqrt(np.mean((preds["direct_mlp"][:, 2:] - P["Y"][te][:, 2:]) ** 2, axis=1))
pick = np.argsort(err)[[0, len(err) // 2, -1]]
titles = []
for k in pick:
    m, p, t, a, lre = P["X"][te][k]
    titles.append(f"{P['case_id'][te][k]}: m={m:.3f} p={p:.2f} t={t:.3f}\nalpha={a:.1f} deg, Re={10**lre:.2e}")
plotting.cp_examples(P["stations"], P["Y"][te][pick], P["Ylf"][te][pick],
                     {k: v[pick] for k, v in preds.items()}, titles, fig / "cp_examples.png")
print(f"figures written to {fig}")
