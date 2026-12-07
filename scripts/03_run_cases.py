"""Step 3: mesh and solve all cases, several at the same time.

Source your OpenFOAM environment first, for example
    source /opt/openfoam12/etc/bashrc      (openfoam.org)
    source /usr/lib/openfoam/openfoam2412/etc/bashrc   (openfoam.com)
"""
import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import _common  # noqa: F401
from cfdsurrogate import load_config, rpath
from cfdsurrogate.runner import run_case, solver_command


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", nargs="+", default=["coarse", "fine"])
    ap.add_argument("--jobs", type=int, help="parallel cases (default: config solver.n_jobs)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--force", action="store_true", help="rerun cases that already finished")
    ap.add_argument("--cases", nargs="+", help="only these case ids, e.g. case_0219")
    args = ap.parse_args()

    cfg = load_config()
    jobs = args.jobs or cfg["solver"]["n_jobs"]
    solver = solver_command()
    print("solver command:", " ".join(solver), "| parallel cases:", jobs)
    for level in args.levels:
        root = rpath(cfg, "cases") / level
        cases = sorted(p for p in root.iterdir() if (p / "system" / "blockMeshDict").exists())
        if args.limit:
            cases = cases[: args.limit]
        if args.cases:
            cases = [c for c in cases if c.name in args.cases]
        todo = [c for c in cases if args.force or not (c / ".done").exists()]
        print(f"\n[{level}] {len(todo)} of {len(cases)} cases to run")
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(run_case, c, solver) for c in todo]
            for k, f in enumerate(as_completed(futs), 1):
                name, status, dt = f.result()
                el = time.time() - t0
                eta = el / k * (len(todo) - k)
                print(f"  [{k:4d}/{len(todo)}] {name} {status:20s} {dt:7.1f}s   elapsed {el / 60:6.1f} min"
                      f"   eta {eta / 60:6.1f} min", flush=True)


if __name__ == "__main__":
    main()
