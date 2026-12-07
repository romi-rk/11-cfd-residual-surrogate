"""Latin hypercube design over geometry (m, p, t) and flow (alpha, Re)."""
import numpy as np
import pandas as pd
from scipy.stats import qmc

PARAMS = ["m", "p", "t", "alpha_deg", "log10_re"]


def latin_hypercube(n, ranges, seed):
    sampler = qmc.LatinHypercube(d=len(PARAMS), seed=seed, optimization="random-cd")
    unit = sampler.random(n)
    lo = np.array([ranges[k][0] for k in PARAMS])
    hi = np.array([ranges[k][1] for k in PARAMS])
    vals = lo + unit * (hi - lo)
    df = pd.DataFrame(vals, columns=PARAMS)
    df.insert(0, "case_id", [f"case_{i:04d}" for i in range(n)])
    df["re"] = 10.0 ** df["log10_re"]
    df["naca"] = [naca_name(r.m, r.p, r.t) for r in df.itertuples()]
    return df


def naca_name(m, p, t):
    """Nearest classic 4 digit label, for plots only (design values are continuous)."""
    return f"NACA {int(round(m * 100))}{int(round(p * 10)) if m > 0.005 else 0}{int(round(t * 100)):02d}"


def normalise(X, ranges):
    lo = np.array([ranges[k][0] for k in PARAMS])
    hi = np.array([ranges[k][1] for k in PARAMS])
    return (X - lo) / (hi - lo)
