"""Train and compare the surrogate variants on a fixed test set.

Methods
-------
direct_mlp     params -> HF targets
gp             Gaussian process, params -> HF targets
mf_input       params + LF solution -> HF targets (LF as plain extra input)
mf_residual    params + LF solution -> (HF - LF)   (multi fidelity residual)
ref_copy       HF solution of the nearest reference case, no learning
ref_residual   params + (params - ref params) + ref HF solution -> (HF - ref HF)
"""
import time

import numpy as np

from . import models, references
from .design import normalise


# ----------------------------------------------------------------------------
# data preparation
# ----------------------------------------------------------------------------
def prepare(d, cfg):
    ml = cfg["ml"]
    lf_key = "Y_lf" if ml["lowfi_source"] == "coarse" else "Y_panel"
    valid = d["ok_hf"] & np.all(np.isfinite(d["Y_hf"]), axis=1) & np.all(np.isfinite(d[lf_key]), axis=1)
    if ml["lowfi_source"] == "coarse":
        valid &= d["ok_lf"]
    idx = np.where(valid)[0]
    rng = np.random.default_rng(ml["split_seed"])
    perm = rng.permutation(idx)
    n_test = int(round(ml["test_fraction"] * len(idx)))
    geom = d["geom"]
    geom = (geom - geom.mean(0)) / np.where(geom.std(0) < 1e-12, 1, geom.std(0))
    return {
        "Xn": normalise(d["X"], cfg["design"]["ranges"]),
        "X": d["X"], "Y": d["Y_hf"], "Ylf": d[lf_key], "geom": geom,
        "test": np.sort(perm[:n_test]), "pool": np.sort(perm[n_test:]),
        "case_id": d["case_id"], "stations": d["stations"], "n_valid": len(idx),
    }


def metrics(Y_true, Y_pred, n_st):
    cl = np.abs(Y_pred[:, 0] - Y_true[:, 0])
    cd = np.abs(Y_pred[:, 1] - Y_true[:, 1])
    cp = np.sqrt(np.mean((Y_pred[:, 2:] - Y_true[:, 2:]) ** 2, axis=1))
    ss = np.sum((Y_true[:, 0] - Y_true[:, 0].mean()) ** 2)
    return {
        "Cl_MAE": float(cl.mean()),
        "Cl_maxAE": float(cl.max()),
        "Cl_R2": float(1 - np.sum((Y_pred[:, 0] - Y_true[:, 0]) ** 2) / ss) if ss > 0 else np.nan,
        "Cd_MAE_counts": float(cd.mean() * 1e4),
        "Cd_MAPE_pct": float(np.mean(cd / np.abs(Y_true[:, 1])) * 100),
        "Cp_RMSE": float(cp.mean()),
    }


# ----------------------------------------------------------------------------
# individual methods (all return predictions in physical units)
# ----------------------------------------------------------------------------
def run_direct(P, tr, te, cfg, seed):
    s = models.Standardiser().fit(P["Y"][tr])
    w = models.loss_weights(P["Y"].shape[1], cfg["ml"]["scalar_weight"])
    net = models.fit_mlp(P["Xn"][tr], s.fwd(P["Y"][tr]), w, cfg["ml"], seed)
    return s.inv(models.predict(net, P["Xn"][te]))


def run_gp(P, tr, te, cfg, seed):
    s = models.Standardiser().fit(P["Y"][tr])
    gp = models.fit_gp(P["Xn"][tr], s.fwd(P["Y"][tr]), seed)
    return s.inv(gp.predict(P["Xn"][te]))


def _mf_features(P, rows, s):
    return np.hstack([P["Xn"][rows], s.fwd(P["Ylf"][rows])])


def run_mf(P, tr, te, cfg, seed, residual=True):
    s = models.Standardiser().fit(P["Y"][tr])
    w = models.loss_weights(P["Y"].shape[1], cfg["ml"]["scalar_weight"])
    F_tr, F_te = _mf_features(P, tr, s), _mf_features(P, te, s)
    Z = s.fwd(P["Y"][tr])
    if residual:
        Z = Z - s.fwd(P["Ylf"][tr])
    net = models.fit_mlp(F_tr, Z, w, cfg["ml"], seed, zero_last=residual)
    Zp = models.predict(net, F_te)
    if residual:
        Zp = Zp + s.fwd(P["Ylf"][te])
    return s.inv(Zp)


def _ref_features(P, q, r, s):
    return np.hstack([P["Xn"][q], P["Xn"][q] - P["Xn"][r], s.fwd(P["Y"][r])])


def run_ref(P, tr, te, cfg, seed, criterion="param_nearest", learn=True):
    ml = cfg["ml"]
    rng = np.random.default_rng(seed)
    s = models.Standardiser().fit(P["Y"][tr])
    feats = {"x": P["Xn"], "geom": P["geom"], "lf": s.fwd(P["Ylf"])}
    pool_size = ml.get("pool_size", 12)
    refs_te = references.select(criterion, te, tr, ml["n_refs_test"], feats, rng,
                                exclude_self=False, pool_size=pool_size, seed=seed)
    if not learn:
        return np.mean(P["Y"][refs_te], axis=1), refs_te
    refs_tr = references.select(criterion, tr, tr, ml["n_refs_train"], feats, rng,
                                exclude_self=True, pool_size=pool_size, seed=seed)
    q = np.repeat(tr, refs_tr.shape[1])
    r = refs_tr.reshape(-1)
    w = models.loss_weights(P["Y"].shape[1], ml["scalar_weight"])
    Z = s.fwd(P["Y"][q]) - s.fwd(P["Y"][r])
    net = models.fit_mlp(_ref_features(P, q, r, s), Z, w, ml, seed, zero_last=True)
    qt = np.repeat(te, refs_te.shape[1])
    rt = refs_te.reshape(-1)
    Zp = models.predict(net, _ref_features(P, qt, rt, s)) + s.fwd(P["Y"][rt])
    Zp = Zp.reshape(len(te), refs_te.shape[1], -1).mean(axis=1)
    return s.inv(Zp), refs_te


METHODS = {
    "direct_mlp": lambda P, tr, te, c, s: run_direct(P, tr, te, c, s),
    "gp": lambda P, tr, te, c, s: run_gp(P, tr, te, c, s),
    "mf_input": lambda P, tr, te, c, s: run_mf(P, tr, te, c, s, residual=False),
    "mf_residual": lambda P, tr, te, c, s: run_mf(P, tr, te, c, s, residual=True),
    "ref_copy": lambda P, tr, te, c, s: run_ref(P, tr, te, c, s, learn=False)[0],
    "ref_residual": lambda P, tr, te, c, s: run_ref(P, tr, te, c, s)[0],
}


def training_subset(P, n, seed):
    pool = P["pool"]
    if n <= 0 or n >= len(pool):
        return pool
    rng = np.random.default_rng(1000 + seed)
    return np.sort(rng.choice(pool, n, replace=False))


def run_learning_curves(P, cfg, methods, log=print):
    rows = []
    n_st = len(P["stations"])
    te = P["test"]
    # how good is the raw low fidelity solution on its own?
    m0 = metrics(P["Y"][te], P["Ylf"][te], n_st)
    rows.append({"method": "lowfi_only", "n_train": 0, "seed": -1, "fit_s": 0.0, **m0})
    for n in cfg["ml"]["train_sizes"]:
        for seed in cfg["ml"]["seeds"]:
            tr = training_subset(P, n, seed)
            for name in methods:
                t0 = time.time()
                Yp = METHODS[name](P, tr, te, cfg, seed)
                dt = time.time() - t0
                m = metrics(P["Y"][te], Yp, n_st)
                rows.append({"method": name, "n_train": len(tr), "seed": seed, "fit_s": dt, **m})
                log(f"  n={len(tr):4d} seed={seed} {name:13s} Cl_MAE={m['Cl_MAE']:.4f} "
                    f"Cd={m['Cd_MAE_counts']:.1f} cnt Cp_RMSE={m['Cp_RMSE']:.4f} ({dt:.1f}s)")
    return rows


def run_selection_study(P, cfg, log=print):
    rows = []
    n_st = len(P["stations"])
    te = P["test"]
    for n in cfg["ml"]["selection_train_sizes"]:
        for seed in cfg["ml"]["seeds"]:
            tr = training_subset(P, n, seed)
            for crit in cfg["ml"]["selection_criteria"]:
                for learn in (False, True):
                    t0 = time.time()
                    Yp, refs = run_ref(P, tr, te, cfg, seed, criterion=crit, learn=learn)
                    m = metrics(P["Y"][te], Yp, n_st)
                    dist = float(np.mean(np.linalg.norm(P["Xn"][te][:, None] - P["Xn"][refs], axis=-1)))
                    name = "ref_residual" if learn else "ref_copy"
                    rows.append({"method": name, "criterion": crit, "n_train": len(tr), "seed": seed,
                                 "mean_ref_distance": dist, "fit_s": time.time() - t0, **m})
                    log(f"  n={len(tr):4d} seed={seed} {crit:17s} {name:12s} Cl_MAE={m['Cl_MAE']:.4f} "
                        f"Cd={m['Cd_MAE_counts']:.1f} cnt Cp_RMSE={m['Cp_RMSE']:.4f}")
    return rows
