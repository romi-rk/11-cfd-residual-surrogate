"""Optional: synthetic demo data set from the panel method (no OpenFOAM needed).

Use it to check that the machine learning part runs on your machine before the
CFD runs are finished. The numbers are not CFD results.
"""
import _common  # noqa: F401
from cfdsurrogate import load_config, rpath
from cfdsurrogate.data import make_demo_dataset
from cfdsurrogate.design import latin_hypercube

cfg = load_config()
df = latin_hypercube(cfg["design"]["n_samples"], cfg["design"]["ranges"], cfg["design"]["seed"])
out = rpath(cfg, "demo_dataset")
out.parent.mkdir(parents=True, exist_ok=True)
make_demo_dataset(cfg, df, out)
print(f"wrote demo data set with {len(df)} cases to {out}")
