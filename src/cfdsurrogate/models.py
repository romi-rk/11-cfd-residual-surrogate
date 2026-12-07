"""Surrogate models: PyTorch MLP training loop and a Gaussian process baseline."""
import os
import warnings

import numpy as np
import torch
from torch import nn
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

# small MLPs train fastest on one thread; more threads only fight with
# OpenFOAM runs on the same machine. Override with CFDSURR_TORCH_THREADS.
torch.set_num_threads(int(os.environ.get("CFDSURR_TORCH_THREADS", "1")))


class Standardiser:
    def fit(self, Y):
        self.mu = Y.mean(axis=0)
        sd = Y.std(axis=0)
        self.sd = np.where(sd < 1e-8, 1.0, sd)
        return self

    def fwd(self, Y):
        return (Y - self.mu) / self.sd

    def inv(self, Z):
        return Z * self.sd + self.mu


def loss_weights(n_targets, scalar_weight):
    """Cl and Cd get 'scalar_weight' of the loss each, the Cp stations share the rest."""
    w = np.full(n_targets, (1.0 - 2.0 * scalar_weight) / (n_targets - 2))
    w[:2] = scalar_weight
    return w / w.sum() * n_targets


class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden, zero_last=False):
        super().__init__()
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.SiLU()]
            last = h
        layers.append(nn.Linear(last, n_out))
        if zero_last:
            # residual models start from "no correction", i.e. from the input solution
            nn.init.zeros_(layers[-1].weight)
            nn.init.zeros_(layers[-1].bias)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fit_mlp(F, Z, weights, ml, seed, val_fraction=0.15, zero_last=False):
    """Train an MLP on features F -> standardised targets Z with early stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(F)
    idx = rng.permutation(n)
    n_val = max(2, int(round(val_fraction * n))) if n >= 12 else 0
    va, tr = idx[:n_val], idx[n_val:]
    Ft = torch.tensor(F, dtype=torch.float32)
    Zt = torch.tensor(Z, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)

    model = MLP(F.shape[1], Z.shape[1], ml["hidden"], zero_last)
    opt = torch.optim.AdamW(model.parameters(), lr=ml["lr"], weight_decay=ml["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ml["epochs"], eta_min=ml["lr"] * 0.02)
    best, best_state, wait = np.inf, None, 0
    batch = 256
    for epoch in range(ml["epochs"]):
        model.train()
        perm = tr[rng.permutation(len(tr))]
        for b in range(0, len(perm), batch):
            j = perm[b:b + batch]
            opt.zero_grad()
            loss = (((model(Ft[j]) - Zt[j]) ** 2) * w).mean()
            loss.backward()
            opt.step()
        sched.step()
        if n_val:
            model.eval()
            with torch.no_grad():
                v = float((((model(Ft[va]) - Zt[va]) ** 2) * w).mean())
            if v < best - 1e-7:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                wait += 1
                if wait > ml["patience"]:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, F):
    with torch.no_grad():
        return model(torch.tensor(F, dtype=torch.float32)).numpy()


def fit_gp(F, Z, seed):
    kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(F.shape[1]), nu=2.5,
                                          length_scale_bounds=(1e-2, 1e3)) \
        + WhiteKernel(1e-4, (1e-10, 1e-1))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False, n_restarts_optimizer=2,
                                  random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # optimiser hitting a bound is harmless here
        gp.fit(F, Z)
    return gp
