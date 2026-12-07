"""Run blockMesh, checkMesh and the steady solver for one case directory."""
import os
import shutil
import subprocess
import time
from pathlib import Path


def solver_command():
    """simpleFoam (openfoam.com and older openfoam.org) or foamRun (openfoam.org v11+)."""
    forced = os.environ.get("CFDSURR_SOLVER")
    if forced:
        return forced.split()
    if shutil.which("simpleFoam"):
        return ["simpleFoam"]
    if shutil.which("foamRun"):
        return ["foamRun", "-solver", "incompressibleFluid"]
    raise SystemExit("No OpenFOAM solver found. Source the OpenFOAM bashrc in this shell first.")


def _run(cmd, case, log):
    with open(case / log, "w") as f:
        return subprocess.run(cmd, cwd=case, stdout=f, stderr=subprocess.STDOUT).returncode


def clean(case):
    """Remove old time directories and postProcessing so a rerun starts clean."""
    for d in Path(case).iterdir():
        if not d.is_dir() or d.name in ("0", "constant", "system"):
            continue
        if d.name == "postProcessing":
            shutil.rmtree(d)
            continue
        try:
            float(d.name)
        except ValueError:
            continue
        shutil.rmtree(d)
    poly = Path(case) / "constant" / "polyMesh"
    if poly.exists():
        shutil.rmtree(poly)


def run_case(case, solver):
    case = Path(case)
    t0 = time.time()
    clean(case)
    if _run(["blockMesh"], case, "log.blockMesh") != 0:
        return case.name, "blockMesh failed", time.time() - t0
    _run(["checkMesh"], case, "log.checkMesh")
    log = "log.simpleFoam" if solver[0] == "simpleFoam" else "log.foamRun"
    rc = _run(solver, case, log)
    status = "ok" if rc == 0 else f"solver exit code {rc}"
    (case / ".done").write_text(status)
    return case.name, status, time.time() - t0
