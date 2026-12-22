"""Set up a steady OpenFOAM case for the 3D deep lid-driven cavity (2026-12-07).

Box x in [0, 1] (lid direction), z in [0, 1] (span), y in [1 - D, 1] (depth), lid y = 1.
Lid velocity u = g(x) g(z), g(t) = (1 - e^{-t^2/d2})(1 - e^{-(t-1)^2/d2}), d2 = 1e-3: the 2D regularized lid of
arXiv:2610.38814 extended with the same taper at the two spanwise walls, so the lid data are smooth (C-infinity) and
vanish on every lid edge.  usage: python make_of3d_case.py <case dir> <D> <Re> <level: coarse|medium|fine> <nproc>
Copies system/fvSchemes and fvSolution from the 2D template (../openfoam_template) and writes everything else.
Mesh (cells per W): x and z graded to both walls; y: lid layer 1 W graded to the lid, uniform middle, floor layer 1 W.
"""
import os, shutil, sys

case, D, Re, level, nproc = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], int(sys.argv[5])
N = dict(coarse=(48, 70, 18, 35), medium=(64, 100, 25, 50), fine=(96, 150, 38, 75), xfine=(128, 150, 38, 150))[level]   # nx(=nz), lid, mid/W, floor
nx, nl, nmw, nf = N
y0 = 1 - D
nm = int(round(nmw * (D - 2))) if D > 2 else 0
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
os.makedirs(os.path.join(case, "system"), exist_ok=True); os.makedirs(os.path.join(case, "0"), exist_ok=True)
os.makedirs(os.path.join(case, "constant"), exist_ok=True)
for f in ("fvSchemes", "fvSolution", "controlDict"):
    shutil.copy(os.path.join(root, "openfoam_template", "system", f), os.path.join(case, "system", f))
# 3D: converge to 1e-10 (1e-12/1e-13 in 2D is out of reach at ~1e6 cells in reasonable time); write every 2000 iterations
fs = os.path.join(case, "system", "fvSolution"); s = open(fs).read()
s = s.replace("residualControl { p 1e-12; U 1e-13; }", "residualControl { p 1e-10; U 1e-11; }"); open(fs, "w").write(s)
cd = os.path.join(case, "system", "controlDict"); s = open(cd).read()
s = s.replace("writeInterval 10000;", "writeInterval 2000;"); open(cd, "w").write(s)
H = lambda loc, cls, obj: ('FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n    location "%s";\n'
                           '    object %s;\n}\n' % (cls, loc, obj))
open(os.path.join(case, "system", "decomposeParDict"), "w").write(
    H("system", "dictionary", "decomposeParDict") + "numberOfSubdomains %d;\nmethod scotch;\n" % nproc)
open(os.path.join(case, "constant", "transportProperties"), "w").write(
    H("constant", "dictionary", "transportProperties") + "transportModel Newtonian;\nnu %r;\n" % (1.0 / Re))
open(os.path.join(case, "constant", "momentumTransport"), "w").write(
    H("constant", "dictionary", "momentumTransport") + "simulationType laminar;\n")
open(os.path.join(case, "constant", "turbulenceProperties"), "w").write(
    H("constant", "dictionary", "turbulenceProperties") + "simulationType laminar;\n")
grade = "((0.5 0.5 4) (0.5 0.5 0.25))"
if D > 2:
    ny = nf + nm + nl
    yg = "((%.6f %.6f 0.25) (%.6f %.6f 1) (%.6f %.6f 0.1))" % (1 / D, nf / ny, (D - 2) / D, nm / ny, 1 / D, nl / ny)
else:
    ny = int(round(2 * nl * D)); yg = grade
open(os.path.join(case, "system", "blockMeshDict"), "w").write(H("system", "dictionary", "blockMeshDict") + """scale 1;
vertices ( (0 %(y0)g 0) (1 %(y0)g 0) (1 1 0) (0 1 0) (0 %(y0)g 1) (1 %(y0)g 1) (1 1 1) (0 1 1) );
blocks ( hex (0 1 2 3 4 5 6 7) (%(nx)d %(ny)d %(nx)d) simpleGrading ( %(g)s %(yg)s %(g)s ) );
boundary
(
    lid { type wall; faces ((3 7 6 2)); }
    walls { type wall; faces ((0 4 7 3) (2 6 5 1) (1 5 4 0) (0 3 2 1) (4 5 6 7)); }
);
""" % dict(y0=y0, nx=nx, ny=ny, g=grade, yg=yg))
open(os.path.join(case, "0", "U"), "w").write(H("0", "volVectorField", "U") + """
dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{
    lid
    {
        // 3D Gaussian-regularized lid: u = g(x) g(z), g(t) = (1 - exp(-t^2/d2))(1 - exp(-(t-1)^2/d2)), d2 = 1e-3
        type codedFixedValue;
        value uniform (0 0 0);
        name gaussianLid3D;
        code
        #{
            const vectorField& Cf = patch().Cf();
            vectorField& fld = *this;
            const scalar d2 = 1.0e-3;
            forAll(Cf, i)
            {
                const scalar x = Cf[i].x(); const scalar z = Cf[i].z();
                const scalar gx = (1.0 - Foam::exp(-x*x/d2))*(1.0 - Foam::exp(-(x - 1.0)*(x - 1.0)/d2));
                const scalar gz = (1.0 - Foam::exp(-z*z/d2))*(1.0 - Foam::exp(-(z - 1.0)*(z - 1.0)/d2));
                fld[i] = vector(gx*gz, 0, 0);
            }
        #};
    }
    walls { type noSlip; }
}
""")
open(os.path.join(case, "0", "p"), "w").write(H("0", "volScalarField", "p") + """
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    lid { type zeroGradient; }
    walls { type zeroGradient; }
}
""")
print("3D case %s: D=%g Re=%g level=%s mesh %d x %d x %d = %.2fM cells" % (case, D, Re, level, nx, ny, nx, nx * ny * nx / 1e6))
