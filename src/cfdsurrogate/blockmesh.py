r"""Structured 2D C grid around a NACA 4 digit airfoil, written as a blockMeshDict.

Block layout (z is the extrusion direction, one cell thick):

            3 ------------------- 5 --------------------- 7
           /|        B1           |          B3           |
          / |                     |                       |
    arc  |  1 ~~~ upper ~~~~~~~~~ 0 (TE) ---- wake ------- 9
    B0   |  2 ~~~ lower ~~~~~~~~~ |                       |
          \ |        B2           |          B4           |
           \|                     |                       |
            4 ------------------- 6 --------------------- 8

B0 wraps around the leading edge, B1/B2 cover the upper/lower surface up to the
trailing edge, B3/B4 resolve the wake. Grading along the airfoil is given as
blockMesh multi section grading so that the cell size is smooth from the leading
edge to the trailing edge (two sided Vinokur stretching).
"""
import numpy as np
from scipy.optimize import brentq

from . import naca


# ----------------------------------------------------------------------------
# 1D point distributions
# ----------------------------------------------------------------------------
def geometric_ratio(length, n, first):
    """Cell to cell ratio q so that n cells starting with size 'first' fill 'length'."""
    if abs(first * n - length) < 1e-12 * length:
        return 1.0

    def f(q):
        return first * (q**n - 1.0) / (q - 1.0) - length

    if first * n < length:
        return brentq(f, 1.0 + 1e-12, 50.0)
    return brentq(f, 1e-6, 1.0 - 1e-12)


def geometric_nodes(length, n, first):
    q = geometric_ratio(length, n, first)
    sizes = first * q ** np.arange(n)
    sizes *= length / sizes.sum()
    return np.concatenate([[0.0], np.cumsum(sizes)])


def vinokur_nodes(length, n, d0, d1):
    """Two sided stretching (Vinokur 1983) with first cell d0 and last cell d1."""
    s0, s1 = d0 / length, d1 / length
    A = np.sqrt(s1 / s0)
    B = 1.0 / (n * np.sqrt(s0 * s1))
    xi = np.linspace(0.0, 1.0, n + 1)
    if B > 1.0 + 1e-6:
        delta = brentq(lambda d: np.sinh(d) / d - B, 1e-8, 100.0)
        u = 0.5 * (1.0 + np.tanh(delta * (xi - 0.5)) / np.tanh(0.5 * delta))
    elif B < 1.0 - 1e-6:
        delta = brentq(lambda d: np.sin(d) / d - B, 1e-8, np.pi - 1e-8)
        u = 0.5 * (1.0 + np.tan(delta * (xi - 0.5)) / np.tan(0.5 * delta))
    else:
        u = xi
    s = u / (A + (1.0 - A) * u)
    return length * s


def nodes_to_grading(nodes, cells_per_section=5):
    """Convert a node distribution into blockMesh multi section grading text."""
    n = len(nodes) - 1
    length = nodes[-1] - nodes[0]
    sizes = np.diff(nodes)
    sections = []
    start = 0
    while start < n:
        stop = min(start + cells_per_section, n)
        if n - stop < cells_per_section // 2 and stop < n:
            stop = n  # merge a short tail into the last section
        seg = sizes[start:stop]
        frac_len = seg.sum() / length
        frac_cells = (stop - start) / n
        expansion = seg[-1] / seg[0] if len(seg) > 1 else 1.0
        sections.append((frac_len, frac_cells, expansion))
        start = stop
    # Length fractions are snapped to multiples of 2^-30 so that they sum to
    # exactly 1.0 in floating point. Otherwise the cumulative sum inside
    # blockMesh can end at 1 + 1e-15, and OpenFOAM 9 aborts with
    # "Parameter out of range, lambda = 1" on straight and arc edges.
    q = 2**30
    ints = np.maximum(np.round(np.array([s[0] for s in sections]) * q).astype(np.int64), 1)
    ints[np.argmax(ints)] += q - ints.sum()
    fl = ints / q
    inner = " ".join(f"({a!r} {b:.10g} {c:.12g})" for a, (_, b, c) in zip(fl.tolist(), sections))
    return f"({inner})"


# ----------------------------------------------------------------------------
# Wall spacing from a y+ target
# ----------------------------------------------------------------------------
def first_cell_height(re, yplus):
    """Estimate of the first cell height (chord units) for a target y+.

    Uses the Schlichting skin friction correlation for a flat plate.
    """
    cf = (2.0 * np.log10(re) - 0.65) ** -2.3
    u_tau = np.sqrt(0.5 * cf)  # U_inf = 1
    nu = 1.0 / re
    return yplus * nu / u_tau


# ----------------------------------------------------------------------------
# blockMeshDict writer
# ----------------------------------------------------------------------------
def _vec(p, z):
    return f"({p[0]:.10g} {p[1]:.10g} {z:.10g})"


def _spline(a, b, pts, z):
    inner = "\n        ".join(_vec(p, z) for p in pts)
    return f"    spline {a} {b}\n    (\n        {inner}\n    )"


def build_blockmesh_dict(m, p, t, re, level):
    """Return the blockMeshDict text for one airfoil and one mesh level.

    level is a dict with keys n_le, n_upper, n_lower, n_wake, n_normal,
    yplus, ds_le, ds_te, radius, x_out, x_split, span.
    """
    R = level["radius"]
    xo = level["x_out"]
    xs = level["x_split"]
    span = level["span"]
    # the outer corners of the leading edge block are moved upstream a little,
    # otherwise its corner points are collinear and blockMesh rejects the block
    shift = level.get("outer_shift", 1.0)

    # key points on the surface
    xu_s, yu_s = naca.surface(np.array([xs]), m, p, t, "upper")
    xl_s, yl_s = naca.surface(np.array([xs]), m, p, t, "lower")
    U = (xu_s[0], yu_s[0])
    L = (xl_s[0], yl_s[0])
    TE = (1.0, 0.0)

    v2d = [
        TE,               # 0
        U,                # 1
        L,                # 2
        (xs - shift, R),  # 3
        (xs - shift, -R), # 4
        (1.0, R),         # 5
        (1.0, -R),        # 6
        (xo, R),          # 7
        (xo, -R),         # 8
        (xo, 0.0),        # 9
    ]
    nv = len(v2d)

    # dense surface descriptions for the spline edges
    n_dense = 80
    x_le = naca.cosine_spacing(n_dense, 0.0, xs)
    xa, ya = naca.surface(x_le[::-1], m, p, t, "lower")   # L -> LE
    xb, yb = naca.surface(x_le[1:], m, p, t, "upper")     # LE -> U
    le_x = np.concatenate([xa, xb])
    le_y = np.concatenate([ya, yb])
    x_aft = naca.cosine_spacing(n_dense, xs, 1.0)
    up_x, up_y = naca.surface(x_aft, m, p, t, "upper")    # U -> TE
    lo_x, lo_y = naca.surface(x_aft[::-1], m, p, t, "lower")  # TE -> L
    up_x[-1], up_y[-1] = 1.0, 0.0
    lo_x[0], lo_y[0] = 1.0, 0.0

    s_le = naca.arc_length(le_x, le_y)
    s_up = naca.arc_length(up_x, up_y)
    s_lo = naca.arc_length(lo_x, lo_y)

    n_le, n_up, n_lo = level["n_le"], level["n_upper"], level["n_lower"]
    n_wk, n_nr = level["n_wake"], level["n_normal"]
    ds_le, ds_te = level["ds_le"], level["ds_te"]

    # leading edge block: symmetric, smallest cells at the LE
    half = n_le // 2
    nodes_half = geometric_nodes(0.5 * s_le, half, ds_le)          # from LE outwards
    d_split = nodes_half[-1] - nodes_half[-2]
    left = (0.5 * s_le - nodes_half[::-1])                        # L -> LE
    right = 0.5 * s_le + nodes_half[1:]                            # LE -> U
    le_nodes = np.concatenate([left, right])
    if n_le % 2:  # odd count: fall back to two sided stretching
        le_nodes = vinokur_nodes(s_le, n_le, d_split, d_split)
    grad_le = nodes_to_grading(le_nodes)

    # outer arc of B0: place each far field node in the direction of the wall
    # normal of the matching airfoil node, so grid lines leave the leading
    # edge (nearly) orthogonally. Pure arc length mapping gives about 55 deg
    # non orthogonality at the wall and makes high Re runs diverge.
    seg = np.hypot(np.diff(le_x), np.diff(le_y))
    s_cum = np.concatenate([[0.0], np.cumsum(seg)])
    tx = np.gradient(le_x, s_cum)
    ty = np.gradient(le_y, s_cum)
    phi = np.unwrap(np.arctan2(tx, -ty))          # outward normal angle (fluid side)
    phi_nodes = np.interp(le_nodes, s_cum, phi)
    frac_angle = (phi_nodes - phi_nodes[0]) / (phi_nodes[-1] - phi_nodes[0])
    frac_len = le_nodes / le_nodes[-1]
    w = level.get("le_normal_blend", 0.9)
    arc_frac = w * frac_angle + (1.0 - w) * frac_len
    steps = np.maximum(np.diff(arc_frac), 0.25 / n_le)   # no collapsed far field cells
    arc_frac = np.concatenate([[0.0], np.cumsum(steps)])
    arc_frac /= arc_frac[-1]
    grad_arc = nodes_to_grading(arc_frac)

    grad_up = nodes_to_grading(vinokur_nodes(s_up, n_up, d_split, ds_te))
    grad_lo = nodes_to_grading(vinokur_nodes(s_lo, n_lo, ds_te, d_split))

    # wake: starts with the trailing edge spacing and grows to the outlet
    q_w = geometric_ratio(xo - 1.0, n_wk, ds_te)
    e_wake = q_w ** (n_wk - 1)

    # wall normal direction from the y+ estimate
    y1 = first_cell_height(re, level["yplus"])
    q_n = geometric_ratio(R, n_nr, y1)
    e_norm = q_n ** (n_nr - 1)

    # at the outlet the wake line spacing is relaxed (edgeGrading in B3/B4);
    # keeping the wall spacing all the way downstream gives extreme aspect
    # ratios in the wake and makes the fine mesh runs diverge
    d_out = max(level.get("wake_out_dy", 0.01), y1)
    e_out = geometric_ratio(R, n_nr, d_out) ** (n_nr - 1)

    z0, z1 = 0.0, span
    verts = [_vec(v, z0) for v in v2d] + [_vec(v, z1) for v in v2d]

    def hexv(*ids):
        return "(" + " ".join(str(i) for i in ids) + " " + " ".join(str(i + nv) for i in ids) + ")"

    ew = f"{e_wake:.10g}"
    blocks = [
        f"    hex {hexv(2, 1, 3, 4)} ({n_le} {n_nr} 1) edgeGrading ({grad_le} {grad_arc} {grad_arc} {grad_le} "
        f"{e_norm:.10g} {e_norm:.10g} {e_norm:.10g} {e_norm:.10g} 1 1 1 1)",
        f"    hex {hexv(1, 0, 5, 3)} ({n_up} {n_nr} 1) simpleGrading ({grad_up} {e_norm:.10g} 1)",
        f"    hex {hexv(0, 2, 4, 6)} ({n_lo} {n_nr} 1) simpleGrading ({grad_lo} {e_norm:.10g} 1)",
        f"    hex {hexv(0, 9, 7, 5)} ({n_wk} {n_nr} 1) edgeGrading ({ew} {ew} {ew} {ew} "
        f"{e_norm:.10g} {e_out:.10g} {e_out:.10g} {e_norm:.10g} 1 1 1 1)",
        f"    hex {hexv(6, 8, 9, 0)} ({n_wk} {n_nr} 1) edgeGrading ({ew} {ew} {ew} {ew} "
        f"{1.0 / e_norm:.10g} {1.0 / e_out:.10g} {1.0 / e_out:.10g} {1.0 / e_norm:.10g} 1 1 1 1)",
    ]

    le_pts = list(zip(le_x[1:-1], le_y[1:-1]))
    up_pts = list(zip(up_x[1:-1], up_y[1:-1]))
    lo_pts = list(zip(lo_x[1:-1], lo_y[1:-1]))
    arc_mid = (xs - R, 0.0)
    edges = []
    for z, off in ((z0, 0), (z1, nv)):
        edges.append(_spline(2 + off, 1 + off, le_pts, z))
        edges.append(_spline(1 + off, 0 + off, up_pts, z))
        edges.append(_spline(0 + off, 2 + off, lo_pts, z))
        edges.append(f"    arc {4 + off} {3 + off} {_vec(arc_mid, z)}")

    def quad(a, b):
        return f"({a} {b} {b + nv} {a + nv})"

    airfoil = [quad(2, 1), quad(1, 0), quad(0, 2)]
    farfield = [quad(4, 3), quad(3, 5), quad(5, 7), quad(6, 4), quad(8, 6)]
    outlet = [quad(9, 7), quad(8, 9)]

    def patch(name, ptype, faces):
        f = "\n            ".join(faces)
        return (f"    {name}\n    {{\n        type {ptype};\n        faces\n        (\n"
                f"            {f}\n        );\n    }}")

    vert_txt = "\n    ".join(verts)
    text = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}
// generated by cfdsurrogate.blockmesh
// NACA m={m:.5f} p={p:.5f} t={t:.5f}  Re={re:.4g}  first cell={y1:.3e}

convertToMeters 1;

vertices
(
    {vert_txt}
);

blocks
(
{chr(10).join(blocks)}
);

edges
(
{chr(10).join(edges)}
);

boundary
(
{patch("airfoil", "wall", airfoil)}
{patch("farfield", "patch", farfield)}
{patch("outlet", "patch", outlet)}
);

defaultPatch
{{
    name frontAndBack;
    type empty;
}}

mergePatchPairs ();
"""
    info = {
        "cells": (n_le + n_up + n_lo + 2 * n_wk) * n_nr,
        "first_cell": y1,
        "normal_ratio": q_n,
        "wake_ratio": q_w,
    }
    return text, info
