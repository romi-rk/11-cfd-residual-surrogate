"""Step 4: read all finished cases -> data/dataset.npz and a status report"""
import _common  # noqa: F401
from cfdsurrogate import load_config, rpath
from cfdsurrogate.data import build_dataset

cfg = load_config()
out = rpath(cfg, "dataset")
report = build_dataset(cfg, rpath(cfg, "design"), rpath(cfg, "cases"), out)
rep_path = out.with_name("dataset_report.csv")
report.to_csv(rep_path, index=False)
for key in ("hf", "lf"):
    col = f"{key}_status"
    if col in report:
        print(f"{key}: " + ", ".join(f"{k} {v}" for k, v in report[col].value_counts().items()))
print(f"wrote {out} and {rep_path}")
