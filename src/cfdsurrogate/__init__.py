"""Residual learning surrogates for 2D airfoil CFD (OpenFOAM, k omega SST)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_root"] = str(ROOT)
    return cfg


def level_config(cfg, name):
    level = dict(cfg["mesh_common"])
    level.update(cfg["mesh_levels"][name])
    level["name"] = name
    return level


def rpath(cfg, key):
    """Absolute path for an entry of cfg['paths']."""
    return ROOT / cfg["paths"][key]
