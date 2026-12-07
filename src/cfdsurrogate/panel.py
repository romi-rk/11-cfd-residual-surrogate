"""Hess Smith panel method (constant source panels plus one uniform vortex).

Inviscid, incompressible, 2D. Used as an extremely cheap third fidelity level
(milliseconds per case) and for the demo dataset that lets the machine
learning part run without OpenFOAM.
"""
import numpy as np

from . import naca


def solve(x, y, alpha_deg):
    """x, y: closed contour ordered TE -> lower -> LE -> upper -> TE.

    Returns control point x, y and Cp, plus Cl and Cm about c/4.
    """
    a = np.radians(alpha_deg)
    n = len(x) - 1
    xm = 0.5 * (x[:-1] + x[1:])
    ym = 0.5 * (y[:-1] + y[1:])
    dx = np.diff(x)
    dy = np.diff(y)
    s = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    # geometry of every control point i relative to every panel j
    xi = xm[:, None]
    yi = ym[:, None]
    r1 = np.hypot(xi - x[None, :-1], yi - y[None, :-1])
    r2 = np.hypot(xi - x[None, 1:], yi - y[None, 1:])
    beta = np.arctan2((yi - y[None, 1:]) * (xi - x[None, :-1]) - (xi - x[None, 1:]) * (yi - y[None, :-1]),
                      (xi - x[None, 1:]) * (xi - x[None, :-1]) + (yi - y[None, 1:]) * (yi - y[None, :-1]))
    np.fill_diagonal(beta, np.pi)
    lg = np.log(r2 / r1)
    np.fill_diagonal(lg, 0.0)
    dth = th[:, None] - th[None, :]
    sin_d, cos_d = np.sin(dth), np.cos(dth)

    k = 1.0 / (2.0 * np.pi)
    an = k * (sin_d * lg + cos_d * beta)          # normal velocity from sources
    bn = k * (cos_d * lg - sin_d * beta)          # normal velocity from vortices
    at = k * (sin_d * beta - cos_d * lg)          # tangential velocity from sources
    bt = k * (sin_d * lg + cos_d * beta)          # tangential velocity from vortices

    A = np.zeros((n + 1, n + 1))
    rhs = np.zeros(n + 1)
    A[:n, :n] = an
    A[:n, n] = bn.sum(axis=1)
    rhs[:n] = np.sin(th - a)
    # Kutta condition: equal tangential speed on the first and last panel
    A[n, :n] = at[0] + at[-1]
    A[n, n] = bt[0].sum() + bt[-1].sum()
    rhs[n] = -np.cos(th[0] - a) - np.cos(th[-1] - a)
    sol = np.linalg.solve(A, rhs)
    q, gam = sol[:n], sol[n]

    vt = np.cos(th - a) + at @ q + gam * bt.sum(axis=1)
    cp = 1.0 - vt**2

    # forces from the pressure integral; the contour is clockwise, so the
    # outward normal of the body is (-dy, dx)/s
    nx, ny = -dy / s, dx / s
    fx = -np.sum(cp * nx * s)
    fy = -np.sum(cp * ny * s)
    cl = fy * np.cos(a) - fx * np.sin(a)
    cm = np.sum(cp * s * ((xm - 0.25) * ny - ym * nx))  # nose up positive
    return {"x": xm, "y": ym, "cp": cp, "Cl": float(cl), "Cm": float(cm)}


def airfoil(m, p, t, alpha_deg, n_panels=160):
    x, y = naca.closed_contour(m, p, t, n_side=n_panels // 2 + 1)
    return solve(x, y, alpha_deg)


def flat_plate_cf(re):
    """Turbulent flat plate skin friction (Schlichting), both sides together."""
    return 2.0 * (2.0 * np.log10(re) - 0.65) ** -2.3
