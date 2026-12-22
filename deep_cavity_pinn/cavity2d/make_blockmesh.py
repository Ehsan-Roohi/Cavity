"""blockMeshDict for the deep cavity of any depth D (W = 1): lid layer 1 W (400 cells, graded to 1/10 at the lid),
middle D-2 W uniform (100 cells per W), floor layer 1 W (200 cells, graded 1/4 at the floor); x 160 cells graded to both walls."""
import sys
D = float(sys.argv[1]); y0 = 1 - D; nm = int(round(100 * (D - 2))); ny = 200 + nm + 400; L = D
f = lambda a: a / L
hdr = 'FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    location "system";\n    object blockMeshDict;\n}\n'
body = """scale 1;
vertices ( (0 %(y0)g 0) (1 %(y0)g 0) (1 1 0) (0 1 0) (0 %(y0)g 0.1) (1 %(y0)g 0.1) (1 1 0.1) (0 1 0.1) );
blocks
(
    hex (0 1 2 3 4 5 6 7) (160 %(ny)d 1)
    simpleGrading
    (
        ((0.5 0.5 4) (0.5 0.5 0.25))
        ((%(a).6f %(fa).6f 0.25) (%(b).6f %(fb).6f 1) (%(c).6f %(fc).6f 0.1))
        1
    )
);
boundary
(
    lid { type wall; faces ((3 7 6 2)); }
    walls { type wall; faces ((0 4 7 3) (2 6 5 1) (1 5 4 0)); }
    frontAndBack { type empty; faces ((0 3 2 1) (4 5 6 7)); }
);
""" % dict(y0=y0, ny=ny, a=f(1), b=f(D - 2), c=f(1), fa=200 / ny, fb=nm / ny, fc=400 / ny)
if D < 2:
    # square/shallow cavity: 320 cells in y graded to both walls (as in x)
    body = body.split("blocks")[0] + """blocks
(
    hex (0 1 2 3 4 5 6 7) (160 320 1)
    simpleGrading ( ((0.5 0.5 4) (0.5 0.5 0.25)) ((0.5 0.5 4) (0.5 0.5 0.25)) 1 )
);
boundary""" + body.split("boundary", 1)[1]
open("system/blockMeshDict", "w").write(hdr + body)
print("blockMesh D=%g cells 160 x %d" % (D, ny))
