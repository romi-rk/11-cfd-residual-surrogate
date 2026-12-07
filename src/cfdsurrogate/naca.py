"""NACA 4 digit airfoil geometry (closed trailing edge).

All lengths are normalised by the chord (c = 1). The airfoil sits at zero
incidence; the angle of attack is applied by rotating the free stream.
"""
import numpy as np


def thickness(x, t):
    """Half thickness distribution, closed trailing edge coefficient (-0.1036)."""
    x = np.asarray(x, dtype=float)
    return 5.0 * t * (0.2969 * np.sqrt(np.clip(x, 0, None)) - 0.1260 * x
                      - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)


def camber(x, m, p):
    """Mean camber line yc(x) and its slope dyc/dx."""
    x = np.asarray(x, dtype=float)
    yc = np.zeros_like(x)
    dyc = np.zeros_like(x)
    if m <= 0.0:
        return yc, dyc
    p = float(np.clip(p, 0.05, 0.95))
    front = x < p
    yc[front] = m / p**2 * (2 * p * x[front] - x[front] ** 2)
    dyc[front] = 2 * m / p**2 * (p - x[front])
    back = ~front
    yc[back] = m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x[back] - x[back] ** 2)
    dyc[back] = 2 * m / (1 - p) ** 2 * (p - x[back])
    return yc, dyc


def surface(x, m, p, t, side):
    """Surface coordinates for parameter values x on the 'upper' or 'lower' side."""
    x = np.asarray(x, dtype=float)
    yt = thickness(x, t)
    yc, dyc = camber(x, m, p)
    th = np.arctan(dyc)
    if side == "upper":
        return x - yt * np.sin(th), yc + yt * np.cos(th)
    if side == "lower":
        return x + yt * np.sin(th), yc - yt * np.cos(th)
    raise ValueError(side)


def cosine_spacing(n, x0=0.0, x1=1.0):
    """n points from x0 to x1, clustered at both ends."""
    beta = np.linspace(0.0, np.pi, n)
    return x0 + (x1 - x0) * 0.5 * (1.0 - np.cos(beta))


def closed_contour(m, p, t, n_side=100):
    """Closed contour ordered TE -> lower surface -> LE -> upper surface -> TE.

    Returns (x, y) with 2*n_side - 1 points; first and last point are the TE.
    """
    xs = cosine_spacing(n_side)
    xl, yl = surface(xs[::-1], m, p, t, "lower")
    xu, yu = surface(xs[1:], m, p, t, "upper")
    return np.concatenate([xl, xu]), np.concatenate([yl, yu])


def shape_signature(m, p, t, n=40):
    """Vector describing the airfoil shape only (used for geometric distance)."""
    xs = cosine_spacing(n + 2)[1:-1]
    _, yu = surface(xs, m, p, t, "upper")
    _, yl = surface(xs, m, p, t, "lower")
    return np.concatenate([yu, yl])


def arc_length(x, y):
    return float(np.sum(np.hypot(np.diff(x), np.diff(y))))
