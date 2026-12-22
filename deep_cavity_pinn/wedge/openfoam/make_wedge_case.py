"""OpenFOAM case for the 2D lid-driven wedge of wedge2d.py (2026-12-21).  usage: make_wedge_case.py <case> <Nx> <nproc>
Apex at the origin, half-angle 15 deg, lid on y = 1 with the end regularisation of wedge2d.psi_p, Re = 100 (nu = 0.01).
The wedge is cut by a wall at y = Y0 = 0.004 (the PINN has no cut; its collocation points stop at r = 0.02).
One block: Nx uniform cells across, Ny cells in y in geometric progression so that cells are nearly square everywhere."""
import math, os, shutil, sys
case, Nx, nproc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "openfoam_template")
ALPHA = math.radians(15.0); Y0 = 0.004; RE = 100.0; t = math.tan(ALPHA)
Ny = int(round(math.log(1 / Y0) / (2 * t / Nx)))
shutil.copytree(T, case)
HEAD = "FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n    object %s;\n}\n\n"
v = [(-Y0 * t, Y0), (Y0 * t, Y0), (t, 1.0), (-t, 1.0)]
vert = "\n".join("    (%.16g %.16g %g)" % (x, y, z) for z in (0.0, 0.1) for x, y in v)
open(os.path.join(case, "system/blockMeshDict"), "w").write(HEAD % ("dictionary", "blockMeshDict") + """scale 1;
vertices
(
%s
);
blocks ( hex (0 1 2 3 4 5 6 7) (%d %d 1) simpleGrading (1 %.16g 1) );
edges ();
boundary
(
    lid { type wall; faces ( (3 7 6 2) ); }
    walls { type wall; faces ( (0 4 7 3) (1 2 6 5) (0 1 5 4) ); }
    frontAndBack { type empty; faces ( (0 3 2 1) (4 5 6 7) ); }
);
""" % (vert, Nx, Ny, 1 / Y0))
p = os.path.join(case, "0/U"); s = open(p).read()
old = "fld[i] = vector((1.0 - Foam::exp(-x*x/d2))*(1.0 - Foam::exp(-(x - 1.0)*(x - 1.0)/d2)), 0, 0);"
assert old in s
new = ("const scalar dp = %.16g - x*%.16g; const scalar dm = %.16g + x*%.16g;\n                "
       "fld[i] = vector((1.0 - Foam::exp(-dp*dp/d2))*(1.0 - Foam::exp(-dm*dm/d2)), 0, 0);") % (math.sin(ALPHA), math.cos(ALPHA), math.sin(ALPHA), math.cos(ALPHA))
open(p, "w").write(s.replace(old, new))
for f, a, b in (("constant/transportProperties", "NU_VALUE", "%.16g" % (1 / RE)), ("system/decomposeParDict", "NPROC", str(nproc))):
    p = os.path.join(case, f); s = open(p).read(); assert a in s; open(p, "w").write(s.replace(a, b))
print("case", case, "Nx", Nx, "Ny", Ny, "cells", Nx * Ny)
