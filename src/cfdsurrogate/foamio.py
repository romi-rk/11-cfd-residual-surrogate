"""Read results from a finished OpenFOAM case.

Two independent routes are implemented:

1. Function object output (postProcessing/forceCoeffs1/...): gives the full
   Cl / Cd history, used for the convergence check.
2. Direct integration from the written fields (polyMesh + p, U, nut): works
   with every OpenFOAM version because it only needs the plain ASCII field
   files. It is used for the surface Cp distribution and as a fallback for
   Cl / Cd when no function object output exists.
"""
import json
import re
from pathlib import Path

import numpy as np

from . import naca

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


# ----------------------------------------------------------------------------
# low level parsing of OpenFOAM ASCII files
# ----------------------------------------------------------------------------
def _strip_header(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    i = text.find("FoamFile")
    if i >= 0:
        depth, j = 0, text.index("{", i)
        while True:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        text = text[j + 1:]
    return text


def _parse_list_body(body, kind):
    if kind == "scalar":
        return np.array(re.findall(_NUM, body), dtype=float)
    if kind == "vector":
        vals = np.array(re.findall(_NUM, body.replace("(", " ").replace(")", " ")), dtype=float)
        return vals.reshape(-1, 3)
    if kind == "label":
        return np.array(re.findall(r"-?\d+", body), dtype=np.int64)
    raise ValueError(kind)


def read_plain_list(path, kind):
    """points, owner, neighbour: 'N ( ... )' after the header."""
    text = _strip_header(Path(path).read_text())
    m = re.search(r"(\d+)\s*\(", text)
    n = int(m.group(1))
    body = text[m.end():text.rindex(")")]
    arr = _parse_list_body(body, kind)
    if len(arr) != n:
        raise ValueError(f"{path}: expected {n} entries, got {len(arr)}")
    return arr


def read_faces(path):
    text = _strip_header(Path(path).read_text())
    m = re.search(r"(\d+)\s*\(", text)
    n = int(m.group(1))
    body = text[m.end():text.rindex(")")]
    faces = [np.array(f.split(), dtype=np.int64) for f in re.findall(r"\d+\s*\(([^)]*)\)", body)]
    if len(faces) != n:
        raise ValueError(f"{path}: expected {n} faces, got {len(faces)}")
    return faces


def read_boundary(path):
    text = _strip_header(Path(path).read_text())
    patches = {}
    for name, body in re.findall(r"(\w+)\s*\{([^{}]*)\}", text):
        nf = re.search(r"nFaces\s+(\d+)", body)
        sf = re.search(r"startFace\s+(\d+)", body)
        if nf and sf:
            patches[name] = (int(sf.group(1)), int(nf.group(1)))
    return patches


def _field_entry(text, key, kind, n):
    """Parse 'key uniform X;' or 'key nonuniform List<T> N ( ... );'."""
    m = re.search(key + r"\s+(uniform|nonuniform)", text)
    if m is None:
        return None
    rest = text[m.end():]
    if m.group(1) == "uniform":
        if kind == "scalar":
            v = float(re.match(r"\s*(" + _NUM + ")", rest).group(1))
            return np.full(n, v)
        v = np.array(re.findall(_NUM, rest[:rest.index(")") + 1]), dtype=float)
        return np.tile(v, (n, 1))
    m2 = re.search(r"List<\w+>\s*(\d+)\s*\(", rest)
    cnt = int(m2.group(1))
    start = m2.end()
    if kind == "scalar":
        end = rest.index(")", start)
    else:
        depth, end = 1, start
        while depth:
            c = rest[end]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            end += 1
        end -= 1
    arr = _parse_list_body(rest[start:end], kind)
    assert len(arr) == cnt, (key, cnt, len(arr))
    return arr


def read_field(path, kind, patch, n_patch):
    """Return (internal values or None, patch values) of a volume field file."""
    text = _strip_header(Path(path).read_text())
    i = text.index("boundaryField")
    internal_txt, bnd_txt = text[:i], text[i:]
    internal = None
    m = re.search(r"internalField\s+nonuniform", internal_txt)
    if m:
        internal = _field_entry(internal_txt, "internalField", kind, 0)
    pm = re.search(r"\b" + patch + r"\b\s*\{", bnd_txt)
    sub = bnd_txt[pm.end():]
    depth, j = 1, 0
    while depth:
        if sub[j] == "{":
            depth += 1
        elif sub[j] == "}":
            depth -= 1
        j += 1
    sub = sub[:j]
    values = _field_entry(sub, "value", kind, n_patch)
    return internal, values


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def latest_time_dir(case):
    times = []
    for d in Path(case).iterdir():
        if d.is_dir():
            try:
                t = float(d.name)
            except ValueError:
                continue
            if t > 0 and (d / "p").exists():
                times.append((t, d))
    return max(times)[1] if times else None


def read_force_history(case):
    """Cl/Cd history from forceCoeffs output of any OpenFOAM version."""
    files = sorted(Path(case).glob("postProcessing/forceCoeffs*/**/*.dat"))
    files = [f for f in files if f.stat().st_size > 0]
    if not files:
        return None
    rows, header = [], None
    for f in files:
        for line in f.read_text().splitlines():
            if line.startswith("#"):
                tokens = line.lstrip("#").split()
                if tokens and tokens[0] == "Time":
                    header = tokens
                continue
            if line.strip():
                try:
                    rows.append([float(v) for v in line.split()])
                except ValueError:
                    pass
    if header is None or not rows:
        return None
    width = min(len(header), min(len(r) for r in rows))
    data = np.array([r[:width] for r in rows])
    col = {name: k for k, name in enumerate(header[:width])}
    if "Cl" not in col or "Cd" not in col:
        return None
    order = np.argsort(data[:, 0], kind="stable")
    data = data[order]
    return {"iter": data[:, 0], "Cl": data[:, col["Cl"]], "Cd": data[:, col["Cd"]]}


def parse_solver_log(case):
    logs = list(Path(case).glob("log.simpleFoam")) + list(Path(case).glob("log.foamRun"))
    if not logs:
        return {"solver_converged": False, "iterations": 0, "crashed": True}
    text = logs[0].read_text(errors="ignore")
    conv = re.search(r"converged in (\d+) iterations", text)
    times = re.findall(r"^Time = (" + _NUM + ")", text, flags=re.M)
    crashed = bool(re.search(r"FOAM FATAL|printStack|sigFpe::sigHandler|core dumped", text))
    # last initial residuals: a run that stalls on a low plateau slightly above
    # residualControl is accepted as converged as well
    last = {}
    for field in ("Ux", "Uy", "p", "k", "omega"):
        r = re.findall(r"Solving for " + field + r", Initial residual = (" + _NUM + ")", text)
        if r:
            last[field] = float(r[-1])
    plateau = bool(last) and last.get("p", 1) < 1e-4 and \
        max(last.get(f, 1) for f in ("Ux", "Uy", "k", "omega")) < 1e-5
    return {"solver_converged": conv is not None,
            "residual_plateau": plateau,
            "final_residuals": last,
            "iterations": int(float(times[-1])) if times else 0,
            "crashed": crashed}


# ----------------------------------------------------------------------------
# force and Cp from fields
# ----------------------------------------------------------------------------
def airfoil_surface_data(case, patch="airfoil"):
    """Face centres, Cp and wall shear based force coefficients from the fields."""
    case = Path(case)
    meta = json.loads((case / "case.json").read_text())
    tdir = latest_time_dir(case)
    if tdir is None:
        return None
    mesh = case / "constant" / "polyMesh"
    points = read_plain_list(mesh / "points", "vector")
    faces = read_faces(mesh / "faces")
    owner = read_plain_list(mesh / "owner", "label")
    neighbour = read_plain_list(mesh / "neighbour", "label")
    start, n = read_boundary(mesh / "boundary")[patch]

    fids = np.arange(start, start + n)
    centres = np.zeros((n, 3))
    areas = np.zeros((n, 3))
    for k, fi in enumerate(fids):
        pts = points[faces[fi]]
        c0 = pts.mean(axis=0)
        sf = np.zeros(3)
        for a in range(len(pts)):
            sf += 0.5 * np.cross(pts[a] - c0, pts[(a + 1) % len(pts)] - c0)
        centres[k] = c0
        areas[k] = sf  # points out of the fluid domain (into the airfoil)

    # owner cell centres (vertex average, exact enough for extruded quads)
    cells = owner[fids]
    n_internal = len(neighbour)
    cell_pts = {c: set() for c in cells}
    cell_set = set(cells.tolist())
    for fi in np.where(np.isin(owner, cells))[0]:
        cell_pts[owner[fi]].update(faces[fi].tolist())
    for fi in np.where(np.isin(neighbour, cells))[0]:
        if neighbour[fi] in cell_set:
            cell_pts[neighbour[fi]].update(faces[fi].tolist())
    cell_c = np.array([points[sorted(cell_pts[c])].mean(axis=0) for c in cells])

    p_int, p_w = read_field(tdir / "p", "scalar", patch, n)
    if p_w is None:  # zeroGradient patches do not store a value entry
        p_w = p_int[cells]
    u_int, _ = read_field(tdir / "U", "vector", patch, n)
    _, nut_w = read_field(tdir / "nut", "scalar", patch, n)
    nu = 1.0 / meta["re"]

    mag = np.linalg.norm(areas, axis=1)
    nhat = areas / mag[:, None]
    up = u_int[cells] if u_int is not None else np.zeros((n, 3))
    u_t = up - np.sum(up * nhat, axis=1)[:, None] * nhat
    dist = np.abs(np.sum((cell_c - centres) * nhat, axis=1))
    tau = (nu + nut_w)[:, None] * u_t / dist[:, None]   # wall shear (kinematic)

    f_p = np.sum(p_w[:, None] * areas, axis=0)
    f_v = np.sum(tau * mag[:, None], axis=0)
    a = np.radians(meta["alpha_deg"])
    lift_dir = np.array([-np.sin(a), np.cos(a), 0.0])
    drag_dir = np.array([np.cos(a), np.sin(a), 0.0])
    q_aref = 0.5 * meta["mesh_span"] if "mesh_span" in meta else 0.5 * float(np.ptp(points[:, 2]))
    force = f_p + f_v
    return {
        "x": centres[:, 0], "y": centres[:, 1], "cp": 2.0 * p_w,
        "Cl": float(force @ lift_dir / q_aref),
        "Cd": float(force @ drag_dir / q_aref),
        "Cd_pressure": float(f_p @ drag_dir / q_aref),
        "time": float(tdir.name),
    }


def cp_on_stations(x, y, cp, m, p, stations):
    """Split surface Cp into upper/lower with the camber line, interpolate on stations."""
    yc, _ = naca.camber(x, m, p)
    out = []
    for upper in (True, False):
        sel = y >= yc if upper else y < yc
        xs, cs = x[sel], cp[sel]
        order = np.argsort(xs)
        out.append(np.interp(stations, xs[order], cs[order]))
    return np.concatenate(out)


def cp_stations(n):
    """Cosine spaced stations on 0.01 ... 0.99 chord."""
    return naca.cosine_spacing(n + 2, 0.01, 0.99)[1:-1]


def extract_case(case, n_stations, average_last=200, converged_tol=0.002):
    """Collect Cl, Cd, Cp on stations and convergence info for one case.

    Convergence: with a forceCoeffs history, Cl must be steady over the last
    'average_last' iterations (std < tol) and must not drift over the last
    1000 (std < 2.5 tol). Without a history, the solver's residualControl
    message or a low residual plateau decides.
    """
    case = Path(case)
    meta = json.loads((case / "case.json").read_text())
    info = parse_solver_log(case)
    res = {"ok": False, **info}
    surf = None
    try:
        surf = airfoil_surface_data(case)
    except Exception as exc:  # noqa: BLE001
        res["error"] = f"field read failed: {exc}"
    hist = read_force_history(case)
    if hist is not None and len(hist["Cl"]) > 5:
        w = min(average_last, len(hist["Cl"]))
        cl_win, cd_win = hist["Cl"][-w:], hist["Cd"][-w:]
        res["Cl"] = float(cl_win.mean())
        res["Cd"] = float(cd_win.mean())
        res["Cl_std"] = float(cl_win.std())
        res["Cl_std_1000"] = float(hist["Cl"][-1000:].std())
        res["source"] = "forceCoeffs"
        steady = res["Cl_std"] < converged_tol and res["Cl_std_1000"] < 2.5 * converged_tol
        converged = info["solver_converged"] or steady
    elif surf is not None:
        res["Cl"], res["Cd"] = surf["Cl"], surf["Cd"]
        res["Cl_std"] = float("nan")
        res["source"] = "fields"
        converged = info["solver_converged"] or info["residual_plateau"]
    else:
        return res
    res["converged"] = bool(converged) and not info["crashed"]
    if surf is not None:
        st = cp_stations(n_stations)
        res["cp"] = cp_on_stations(surf["x"], surf["y"], surf["cp"], meta["m"], meta["p"], st)
        res["Cl_fields"], res["Cd_fields"] = surf["Cl"], surf["Cd"]
        res["ok"] = True
    return res
