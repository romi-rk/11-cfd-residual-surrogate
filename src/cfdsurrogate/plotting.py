"""Figures for the README and the write up."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {
    "lowfi_only": "#9e9e9e", "direct_mlp": "#1f77b4", "gp": "#17becf", "mf_input": "#bcbd22",
    "mf_residual": "#d62728", "ref_copy": "#ff7f0e", "ref_residual": "#2ca02c",
}
LABELS = {
    "lowfi_only": "coarse CFD alone", "direct_mlp": "direct MLP", "gp": "Gaussian process",
    "mf_input": "MLP with LF input", "mf_residual": "multi fidelity residual",
    "ref_copy": "nearest reference (no ML)", "ref_residual": "reference residual",
}
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def learning_curves(df, path):
    metrics = [("Cl_MAE", "Cl mean abs. error"), ("Cd_MAE_counts", "Cd mean abs. error [counts]"),
               ("Cp_RMSE", "Cp RMSE")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    base = df[df.method == "lowfi_only"]
    for ax, (col, title) in zip(axes, metrics):
        for name, g in df[df.method != "lowfi_only"].groupby("method"):
            s = g.groupby("n_train")[col].agg(["mean", "std"]).reset_index()
            ax.errorbar(s.n_train, s["mean"], yerr=s["std"].fillna(0), marker="o", ms=4, capsize=3,
                        color=COLORS.get(name), label=LABELS.get(name, name))
        if len(base):
            ax.axhline(base[col].iloc[0], color=COLORS["lowfi_only"], ls="--", label=LABELS["lowfi_only"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("number of high fidelity training cases")
        ax.set_title(title)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def selection_bars(df, path):
    sizes = sorted(df.n_train.unique())
    crits = list(dict.fromkeys(df.criterion))
    fig, axes = plt.subplots(len(sizes), 3, figsize=(15, 3.6 * len(sizes)), squeeze=False)
    for row, n in enumerate(sizes):
        sub = df[df.n_train == n]
        for ax, (col, title) in zip(axes[row], [("Cl_MAE", "Cl MAE"), ("Cd_MAE_counts", "Cd MAE [counts]"),
                                                 ("Cp_RMSE", "Cp RMSE")]):
            x = np.arange(len(crits))
            for k, meth in enumerate(["ref_copy", "ref_residual"]):
                g = sub[sub.method == meth].groupby("criterion")[col].agg(["mean", "std"]).reindex(crits)
                ax.bar(x + (k - 0.5) * 0.38, g["mean"], 0.38, yerr=g["std"].fillna(0), capsize=3,
                       color=COLORS[meth], label=LABELS[meth])
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_", "\n") for c in crits], fontsize=8)
            ax.set_title(f"{title}, n_train = {n}")
        axes[row][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def parity(Y_true, preds, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, j, title, scale in [(axes[0], 0, "Cl", 1.0), (axes[1], 1, "Cd [counts]", 1e4)]:
        lo, hi = Y_true[:, j].min() * scale, Y_true[:, j].max() * scale
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k-", lw=0.8)
        for name, Yp in preds.items():
            ax.scatter(Y_true[:, j] * scale, Yp[:, j] * scale, s=14, alpha=0.75,
                       color=COLORS.get(name), label=LABELS.get(name, name))
        ax.set_xlabel(f"{title} fine mesh CFD")
        ax.set_ylabel(f"{title} predicted")
        ax.set_aspect("equal", adjustable="box")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cp_examples(stations, Y_true, Y_lf, preds, titles, path):
    n = len(titles)
    ns = len(stations)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.4), squeeze=False)
    for k, ax in enumerate(axes[0]):
        for side, sl, ls in (("upper", slice(2, 2 + ns), "-"), ("lower", slice(2 + ns, 2 + 2 * ns), "-")):
            ax.plot(stations, Y_true[k, sl], "k", lw=2.2, ls=ls, label="fine CFD" if side == "upper" else None)
            ax.plot(stations, Y_lf[k, sl], color=COLORS["lowfi_only"], ls="--",
                    label="coarse CFD" if side == "upper" else None)
            for name, Yp in preds.items():
                ax.plot(stations, Yp[k, sl], color=COLORS.get(name), lw=1.2,
                        label=LABELS.get(name, name) if side == "upper" else None)
        ax.invert_yaxis()
        ax.set_xlabel("x/c")
        ax.set_ylabel("Cp")
        ax.set_title(titles[k], fontsize=9)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def design_space(X, ok, path):
    names = ["m", "p", "t", "alpha [deg]", "log10 Re"]
    pairs = [(2, 3), (0, 1), (3, 4)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (i, j) in zip(axes, pairs):
        ax.scatter(X[ok, i], X[ok, j], s=12, c="#1f77b4", label="converged")
        if (~ok).any():
            ax.scatter(X[~ok, i], X[~ok, j], s=22, c="#d62728", marker="x", label="excluded")
        ax.set_xlabel(names[i])
        ax.set_ylabel(names[j])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def summary_table(df, out_md):
    full = df[df.n_train == df.n_train.max()]
    tab = full.groupby("method")[["Cl_MAE", "Cd_MAE_counts", "Cp_RMSE"]].mean()
    base = df[df.method == "lowfi_only"][["Cl_MAE", "Cd_MAE_counts", "Cp_RMSE"]]
    if len(base):
        tab.loc["lowfi_only"] = base.iloc[0]
    tab = tab.sort_values("Cp_RMSE")
    tab.index = [LABELS.get(i, i) for i in tab.index]
    lines = [f"{'method':28s} {'Cl MAE':>8s} {'Cd MAE [counts]':>16s} {'Cp RMSE':>8s}"]
    for name, r in tab.iterrows():
        lines.append(f"{name:28s} {r.Cl_MAE:8.4f} {r.Cd_MAE_counts:16.1f} {r.Cp_RMSE:8.4f}")
    text = "\n".join(lines) + "\n"
    with open(out_md, "w") as f:
        f.write(text)
    return text


def load_csv(path):
    return pd.read_csv(path)
