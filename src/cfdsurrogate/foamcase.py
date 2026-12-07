"""Write a complete steady RANS (k omega SST) OpenFOAM case for one airfoil.

The files are written so the same case runs with both OpenFOAM lines:
  * ESI / openfoam.com (v1912 ... v2412): simpleFoam,
    constant/transportProperties and constant/turbulenceProperties
  * Foundation / openfoam.org (v9 ... v12): simpleFoam or
    foamRun -solver incompressibleFluid, constant/physicalProperties and
    constant/momentumTransport
Each solver reads the files it knows and ignores the others.

Non dimensional setup: chord = 1, |U_inf| = 1, nu = 1/Re, so the kinematic
pressure p equals Cp/2.
"""
import json
import math
from pathlib import Path

from .blockmesh import build_blockmesh_dict

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    location    "{loc}";
    object      {obj};
}}
"""


def _write(path, cls, obj, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    loc = path.parent.name
    path.write_text(HEADER.format(cls=cls, loc=loc, obj=obj) + "\n" + body)


def freestream(alpha_deg, re, intensity, nut_ratio):
    a = math.radians(alpha_deg)
    ux, uy = math.cos(a), math.sin(a)
    nu = 1.0 / re
    k = 1.5 * intensity**2
    omega = k / (nut_ratio * nu)
    return ux, uy, nu, k, omega


def write_case(case_dir, params, level, solver_cfg):
    """Create the OpenFOAM case. params: dict with m, p, t, alpha_deg, re."""
    case = Path(case_dir)
    m, p, t = params["m"], params["p"], params["t"]
    alpha, re = params["alpha_deg"], params["re"]
    ux, uy, nu, k_inf, w_inf = freestream(alpha, re, solver_cfg["turbulence_intensity"],
                                          solver_cfg["nut_ratio"])
    n_iter = int(level["n_iter"])
    span = level["span"]

    bm_text, info = build_blockmesh_dict(m, p, t, re, level)
    (case / "system").mkdir(parents=True, exist_ok=True)
    (case / "system" / "blockMeshDict").write_text(bm_text)

    # ------------------------------------------------------------------ 0/
    uinf = f"({ux:.10g} {uy:.10g} 0)"
    _write(case / "0" / "U", "volVectorField", "U", f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform {uinf};
boundaryField
{{
    airfoil     {{ type noSlip; }}
    farfield    {{ type freestreamVelocity; freestreamValue uniform {uinf}; value uniform {uinf}; }}
    outlet      {{ type freestreamVelocity; freestreamValue uniform {uinf}; value uniform {uinf}; }}
    frontAndBack {{ type empty; }}
}}
""")
    _write(case / "0" / "p", "volScalarField", "p", """
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    airfoil     { type zeroGradient; }
    farfield    { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }
    outlet      { type freestreamPressure; freestreamValue uniform 0; value uniform 0; }
    frontAndBack { type empty; }
}
""")
    _write(case / "0" / "k", "volScalarField", "k", f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k_inf:.10g};
boundaryField
{{
    airfoil     {{ type kqRWallFunction; value uniform {k_inf:.10g}; }}
    farfield    {{ type inletOutlet; inletValue uniform {k_inf:.10g}; value uniform {k_inf:.10g}; }}
    outlet      {{ type inletOutlet; inletValue uniform {k_inf:.10g}; value uniform {k_inf:.10g}; }}
    frontAndBack {{ type empty; }}
}}
""")
    _write(case / "0" / "omega", "volScalarField", "omega", f"""
dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {w_inf:.10g};
boundaryField
{{
    airfoil     {{ type omegaWallFunction; value uniform {w_inf:.10g}; }}
    farfield    {{ type inletOutlet; inletValue uniform {w_inf:.10g}; value uniform {w_inf:.10g}; }}
    outlet      {{ type inletOutlet; inletValue uniform {w_inf:.10g}; value uniform {w_inf:.10g}; }}
    frontAndBack {{ type empty; }}
}}
""")
    _write(case / "0" / "nut", "volScalarField", "nut", """
dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    airfoil     { type nutUSpaldingWallFunction; value uniform 0; }
    farfield    { type calculated; value uniform 0; }
    outlet      { type calculated; value uniform 0; }
    frontAndBack { type empty; }
}
""")

    # ---------------------------------------------------------- constant/
    _write(case / "constant" / "transportProperties", "dictionary", "transportProperties", f"""
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] {nu:.10g};
""")
    _write(case / "constant" / "physicalProperties", "dictionary", "physicalProperties", f"""
viscosityModel  constant;
nu              [0 2 -1 0 0 0 0] {nu:.10g};
""")
    _write(case / "constant" / "turbulenceProperties", "dictionary", "turbulenceProperties", """
simulationType  RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     off;
}
""")
    _write(case / "constant" / "momentumTransport", "dictionary", "momentumTransport", """
simulationType  RAS;
RAS
{
    model           kOmegaSST;
    turbulence      on;
    printCoeffs     off;
}
""")

    # ------------------------------------------------------------ system/
    a = math.radians(alpha)
    lift_dir = f"({-math.sin(a):.10g} {math.cos(a):.10g} 0)"
    drag_dir = f"({math.cos(a):.10g} {math.sin(a):.10g} 0)"
    use_fo = solver_cfg.get("function_objects", True)
    fo_open = "functions\n{" if use_fo else "/* function objects switched off in config.yaml\nfunctions\n{"
    fo_close = "}" if use_fo else "}\n*/"
    _write(case / "system" / "controlDict", "dictionary", "controlDict", f"""
application     simpleFoam;
solver          incompressibleFluid;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {n_iter};
deltaT          1;
writeControl    timeStep;
writeInterval   {n_iter};
purgeWrite      1;
writeFormat     ascii;
writePrecision  10;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable false;

{fo_open}
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            ("libforces.so");
        writeControl    timeStep;
        writeInterval   1;
        log             false;
        patches         (airfoil);
        rho             rhoInf;
        rhoInf          1;
        p               p;
        U               U;
        liftDir         {lift_dir};
        dragDir         {drag_dir};
        CofR            (0.25 0 0);
        pitchAxis       (0 0 1);
        magUInf         1;
        lRef            1;
        Aref            {span:.10g};
    }}
{fo_close}
""")
    _write(case / "system" / "fvSchemes", "dictionary", "fvSchemes", """
ddtSchemes      { default steadyState; }
gradSchemes
{
    default         Gauss linear;
    grad(U)         cellLimited Gauss linear 1;
    grad(k)         cellLimited Gauss linear 1;
    grad(omega)     cellLimited Gauss linear 1;
}
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
    div((nuEff*dev(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
wallDist        { method meshWave; }
""")
    residuals = """        residualControl
        {
            p               1e-5;
            U               1e-6;
            "(k|omega)"     1e-6;
        }"""
    _write(case / "system" / "fvSolution", "dictionary", "fvSolution", f"""
solvers
{{
    p
    {{
        solver          GAMG;
        smoother        DICGaussSeidel;
        nCellsInCoarsestLevel 50;
        agglomerator    faceAreaPair;
        mergeLevels     1;
        cacheAgglomeration true;
        tolerance       1e-8;
        relTol          0.05;
        maxIter         200;
    }}
    "(U|k|omega)"
    {{
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-9;
        relTol          0.1;
    }}
}}

SIMPLE
{{
    nNonOrthogonalCorrectors 0;
    consistent      no;
{residuals}
}}

PIMPLE
{{
    nOuterCorrectors 1;
    nCorrectors     1;
    nNonOrthogonalCorrectors 0;
    consistent      no;
{residuals}
}}

relaxationFactors
{{
    fields
    {{
        p               0.3;
    }}
    equations
    {{
        U               0.7;
        k               0.7;
        omega           0.7;
    }}
}}
""")
    meta = dict(params)
    meta.update({"level": level["name"], "n_iter": n_iter, "mesh_span": span, "mesh": info})
    (case / "case.json").write_text(json.dumps(meta, indent=2))
    return info
