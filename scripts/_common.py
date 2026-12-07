"""Make the package in ../src importable without installing it."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def dataset_and_outdir(cfg, demo):
    """Paths for the real CFD data set or the demo data set."""
    from cfdsurrogate import rpath

    if demo:
        out = rpath(cfg, "results") / "demo"
        data = rpath(cfg, "demo_dataset")
    else:
        out = rpath(cfg, "results")
        data = rpath(cfg, "dataset")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if not data.exists():
        hint = "python scripts/00_demo_dataset.py" if demo else "steps 01 to 04"
        raise SystemExit(f"{data} not found, run {hint} first")
    return data, out
