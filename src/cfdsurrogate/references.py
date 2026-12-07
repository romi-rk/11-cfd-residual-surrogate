"""Reference sample selection for the reference residual model.

A reference is an already computed high fidelity CFD solution of a different
case. The residual model gets the new case parameters plus the reference
solution and only has to learn the difference. Which reference to use is a
design choice that this module makes explicit:

random            any training case
param_nearest     closest in normalised (geometry + flow) parameter space
geometry_nearest  closest airfoil shape, ignoring the flow condition
lowfi_nearest     closest cheap low fidelity solution (needs one cheap run
                  of the new case, but captures flow similarity directly)
kmeans_pool       only a small pool of representative cases (k means medoids)
                  may serve as references; nearest in parameter space within it
random_pool       same pool size, but picked at random (control for kmeans_pool)
"""
import numpy as np
from sklearn.cluster import KMeans


def _dist(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))


def kmeans_pool(Xn, size, seed):
    km = KMeans(n_clusters=min(size, len(Xn)), n_init=10, random_state=seed).fit(Xn)
    pool = [int(np.argmin(((Xn - c) ** 2).sum(1))) for c in km.cluster_centers_]
    return np.unique(pool)


def select(criterion, query, pool, k, feats, rng, exclude_self=False, pool_size=12, seed=0):
    """Return an array (len(query), k) of indices into the training arrays.

    query, pool: index arrays into the feature matrices in feats.
    feats: dict with 'x' (normalised params), 'geom' (shape signature),
           'lf' (standardised low fidelity output).
    """
    if criterion in ("kmeans_pool", "random_pool"):
        size = min(pool_size, len(pool))
        if criterion == "kmeans_pool":
            sub = pool[kmeans_pool(feats["x"][pool], size, seed)]
        else:
            sub = rng.choice(pool, size, replace=False)
        return select("param_nearest", query, sub, k, feats, rng, exclude_self, pool_size, seed)

    if criterion == "random":
        out = []
        for q in query:
            cand = pool[pool != q] if exclude_self else pool
            out.append(rng.choice(cand, min(k, len(cand)), replace=len(cand) < k))
        return np.array(out)

    key = {"param_nearest": "x", "geometry_nearest": "geom", "lowfi_nearest": "lf"}[criterion]
    D = _dist(feats[key][query], feats[key][pool])
    if criterion == "geometry_nearest":
        # same shape distance for many cases: break ties with the flow condition
        D = D + 1e-3 * _dist(feats["x"][query], feats["x"][pool])
    if exclude_self:
        D[query[:, None] == pool[None, :]] = np.inf
    kk = min(k, len(pool) - int(exclude_self))
    return pool[np.argsort(D, axis=1)[:, :kk]]
