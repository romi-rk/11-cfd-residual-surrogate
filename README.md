# 11 · Residual learning for CFD surrogates (2D airfoils, OpenFOAM + PyTorch)

This is my attempt to understand how machine learning surrogates for CFD work, and especially what "residual learning" means in practice. Instead of predicting the flow from scratch, the model starts from a CFD solution that already exists and only learns the correction.

I am a mechanical design engineer by background and still learning both CFD and machine learning, so please read this as a learning project and not as a finished research tool. I wrote down what worked, what did not, and what I would do differently next time.

## Why I did this

I came across a Master thesis topic on residual learning for industrial CFD surrogate models and wanted to find out what that actually involves before applying. Before this I had done a CFD validation case (DFG cylinder benchmark, repo 05) and an FEM surrogate for a crane girder (repo 09). This project puts the two together.

The question I wanted to answer: if I already have a cheap CFD result (coarse mesh) or the result of a similar case, does it help the network to start from there instead of from nothing?

## What I built

1. A set of 240 NACA 4 digit airfoils with different camber, camber position, thickness, angle of attack (minus 2 to 8 deg) and Reynolds number (3.2e5 to 3.2e6), picked with a Latin hypercube so they cover the range evenly.
2. A Python script that writes a structured C grid (blockMesh) and a complete OpenFOAM case for every airfoil. Every airfoil is run twice: on a **fine** mesh (56k cells, y+ around 1), which I treat as the "truth", and on a **coarse** mesh (7k cells, wall functions), which is the cheap solution.
3. Steady RANS with k omega SST in OpenFOAM 9 (simpleFoam). 480 runs in total, about 8 hours on my laptop.
4. A small panel method (Hess Smith) as an almost free third level, mainly for sanity checks.
5. Six surrogate models in PyTorch and scikit learn, all predicting Cl, Cd and the Cp distribution on 50 points per side:
   * `direct_mlp`: parameters → fine result (the normal way)
   * `gp`: Gaussian process, same inputs
   * `mf_input`: parameters + coarse result → fine result
   * `mf_residual`: parameters + coarse result → only the difference fine minus coarse
   * `ref_copy`: just take the fine result of the most similar case already computed (no ML, as a baseline)
   * `ref_residual`: parameters + fine result of a similar case → only the difference to that case
6. A small study on how to choose that "similar case" (the reference): random, nearest in parameters, nearest in shape, nearest in the coarse solution, or from a small pool of 12 cases picked with k means or at random.

## Results

221 of the 240 airfoils had a usable fine and coarse solution (more on the other 19 below). I kept 44 cases aside as a test set and trained on up to 177. All numbers are averages over 3 random seeds.

![learning curves](results/figures/learning_curves.png)

What I see in the numbers:

* **With few training cases the residual idea really helps.** With only 24 fine CFD cases, `mf_residual` reaches a Cp error (RMSE) of 0.015. The normal MLP needs all 177 cases to get there (0.013). The Gaussian process is at 0.032 with 24 cases.
* **It is the residual that matters, not only the extra input.** `mf_input` and `mf_residual` get exactly the same inputs. Only predicting the difference lowers the Cp error from 0.097 to 0.015 with 24 cases, and from 0.0149 to 0.0086 with 177 cases. Simply adding the coarse solution as an input was actually worse than not using it.
* **Drag:** the coarse mesh alone is off by about 36 drag counts (1 count = 0.0001). `ref_residual` gets this down to 1.4 counts with 177 cases, the best of all models.
* **But:** with all 177 cases, the plain Gaussian process has the lowest Cp error (0.0059). With only 5 smooth input parameters a GP is very hard to beat. I think the residual networks would matter more with real geometries described by many surface points, but I have not tested that yet.

![Cp examples](results/figures/cp_examples.png)

The right plot is a hard case (thick, strongly cambered airfoil at low Re). The normal MLP smooths out the suction peak, the two residual models follow it better.

**Choosing the reference case:** with all 177 cases available it hardly matters which "nearest" rule I use, only random references are clearly worse. It matters a lot when I only allow 12 stored reference cases: picking them with k means gave a Cp error of 0.0105, picking them at random gave 0.087 and very unstable results between seeds.

![reference selection](results/figures/reference_selection.png)

## What went wrong along the way

This took a lot more debugging than I expected. The main problems:

* **First fine meshes diverged.** The velocity reached 17 times the free stream in the wake. Two causes: extremely flat cells in the wake (aspect ratio above 60 000, because the wall spacing was carried all the way to the outlet) and grid lines leaving the leading edge at about 55 deg instead of at right angles. I fixed both in the mesh generator (relaxed wake spacing towards the outlet, outer nodes placed along the wall normal).
* **Domain too small.** With a 15 chord domain the NACA 0012 validation at 10 deg had 38 drag counts too much. With 40 chords it is about 14.
* **blockMesh crashed for 15 of the 240 airfoils** on OpenFOAM 9 with "Parameter out of range, lambda = 1", but the same files worked on another OpenFOAM version. It turned out the grading fractions along the airfoil added up to 1.000000000000001 because of floating point rounding, and OpenFOAM 9 checks that strictly. Now the fractions are rounded so that they sum to exactly 1.
* **About 7% of the designs did not converge** in steady RANS, and some of them looked converged but had negative or huge drag (one had Cl = 45). I added a convergence check on the Cl history and a plausibility check on the drag. My first version also compared Cl with the panel method and threw away good cases: thick, strongly cambered airfoils at high angle really lose a lot of lift because of viscous effects, which the panel method does not know about. I learned something about decambering there.
* **Running 12 cases at once on my laptop** did not make it 12 times faster. Every case took 3 to 4 times longer than alone, because CFD is limited by memory bandwidth and not only by the number of cores.

## What I learned

* Residual learning helps most when expensive data is scarce. With enough data the advantage gets smaller.
* The cheap solution has to be used as the starting point (the residual), not just as one more input.
* Drag is harder than pressure for the coarse to fine correction. The coarse mesh uses wall functions, so its friction drag error changes a lot from case to case, and with 24 samples the drag correction was worse (8 counts) than the normal MLP (5 counts).
* A surrogate can only be as good as its training data. Checking convergence and physical plausibility of every CFD run took more effort than training the models.
* For a few smooth parameters, start with a Gaussian process as a baseline before building neural networks.

## Validation of the fine mesh

![fine C grid](docs/mesh_naca0012_fine.png)

`08_validate_naca0012.py` runs the NACA 0012 at Re = 6e6 with the fine mesh settings and compares with the SST results from the NASA Turbulence Modeling Resource (CFL3D, 897x257 grid, far field at 500 chords). My result with OpenFOAM 9:

```
 alpha      Cl   Cl ref       Cd    Cd ref   dCd [counts]
   0.0  0.0000   0.0000  0.00813   0.00809          +0.4
  10.0  1.0488   1.0778  0.01376   0.01236         +14.0
```

At zero lift the drag matches well. At 10 deg Cl is 2.7% too low and Cd 14 counts too high. I think this comes mostly from the smaller domain (40 instead of 500 chords) and the coarser grid. So my "truth" has an error of its own, which is worth keeping in mind when reading the surrogate errors.

## Limitations and open points

* Only 2D, steady and fully turbulent RANS. No transition, no stall (angles only up to 8 deg).
* I did not do a full grid convergence study for the fine mesh, so it is a practical reference and not a grid independent one.
* The airfoils are described by 4 NACA parameters. Real design work would need the shape itself as input (point clouds or meshes).
* Next things I would like to try: point based networks (PyTorch Geometric or NVIDIA PhysicsNeMo) and a 3D car like body, for example the open AhmedML dataset.

## How to run (WSL Ubuntu)

Requirements: OpenFOAM (I used openfoam.org v9; openfoam.com v2006 or newer should also work), Python 3.10 or newer.

```bash
cd ~/11-cfd-residual-surrogate
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# optional: test the ML part first with synthetic panel method data (a few minutes)
python scripts/00_demo_dataset.py
python scripts/05_learning_curves.py --demo --quick

# CFD part: source OpenFOAM in the same shell
source /opt/openfoam9/etc/bashrc

python scripts/01_sample_design.py
python scripts/02_write_cases.py
python scripts/03_run_cases.py --levels fine --limit 2 --jobs 2     # test 2 cases first
python scripts/03_run_cases.py --levels coarse fine --jobs 8        # all cases, overnight
python scripts/04_build_dataset.py

python scripts/05_learning_curves.py
python scripts/06_reference_selection.py
python scripts/07_make_figures.py
python scripts/08_validate_naca0012.py
```

Notes
* Every case runs on one core. More parallel jobs than physical cores did not help much on my laptop.
* `03_run_cases.py` skips finished cases, so you can stop and restart it. `--cases case_0042` reruns a single case.
* Cases that do not converge or give implausible drag are excluded automatically and listed in `data/dataset_report.csv`.
* My run logs are in `results/`.

## Repository structure

```
config.yaml                 all settings (design ranges, mesh levels, solver, ML)
src/cfdsurrogate/
    naca.py                 NACA 4 digit geometry
    blockmesh.py            C grid generator
    foamcase.py             OpenFOAM case writer (k omega SST)
    runner.py               runs blockMesh, checkMesh and the solver
    foamio.py               reads OpenFOAM results, forces and Cp
    panel.py                Hess Smith panel method
    design.py               Latin hypercube sampling
    data.py                 builds the dataset, convergence and plausibility checks
    models.py               PyTorch MLP and Gaussian process
    references.py           rules for choosing the reference case
    experiments.py          training and evaluation
    plotting.py             figures
scripts/                    the numbered steps above
```

## References

* Menter, F. R. (1994): Two equation eddy viscosity turbulence models for engineering applications. AIAA Journal 32(8).
* Vinokur, M. (1983): On one dimensional stretching functions for finite difference calculations. J. Comp. Physics 50.
* Hess, J. L., Smith, A. M. O. (1967): Calculation of potential flow about arbitrary bodies. Progress in Aerospace Sciences 8.
* NASA Turbulence Modeling Resource, 2D NACA 0012 validation case: https://turbmodels.larc.nasa.gov/naca0012_val.html
