"""Plot the C grid of one case (near field, trailing edge and full domain).

    python scripts/09_plot_mesh.py cases/fine/case_0000
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

import _common  # noqa: F401,E402
from cfdsurrogate.foamio import read_faces, read_plain_list  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("case")
ap.add_argument("--out", default=None, help="png path (default: <case>/mesh.png)")
args = ap.parse_args()

case = Path(args.case)
poly = case / "constant" / "polyMesh"
pts = read_plain_list(poly / "points", "vector")
faces = read_faces(poly / "faces")
z0 = pts[:, 2].min()
segs = []
for f in faces:
    p = pts[f]
    if abs(p[:, 2] - z0).max() < 1e-12:  # faces on the front plane only
        q = p[:, :2]
        segs.extend([(q[k], q[(k + 1) % len(q)]) for k in range(len(q))])

views = [("leading edge", (-0.06, 0.3), (-0.12, 0.12)), ("trailing edge", (0.85, 1.15), (-0.1, 0.1)),
         ("full domain", None, None)]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (title, xl, yl) in zip(axes, views):
    ax.add_collection(LineCollection(segs, colors="k", linewidths=0.15))
    if xl:
        ax.set_xlim(xl)
        ax.set_ylim(yl)
    else:
        ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title(title)
fig.tight_layout()
out = Path(args.out) if args.out else case / "mesh.png"
fig.savefig(out, dpi=130)
print("saved", out)
