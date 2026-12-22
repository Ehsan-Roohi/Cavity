"""Reduced fine-mesh field of the wedge for the figure (post-processing only, no solver).  usage: export_of_field.py <time dir> <Nx> <out.npz>
psi at the mesh vertices from the face fluxes phi: psi = -cumsum(flux through the upper faces of a row)/thickness, zero on the left wall."""
import sys, re, numpy as np
d, Nx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; T = np.tan(np.radians(15.0)); Y0 = 0.004
def field(p, k):
    s = open(p).read(); i = s.index("internalField"); m = re.search(r"\n(\d+)\s*\n\(\n", s[i:]); n = int(m.group(1)); a = s[i + m.end():]; a = a[:a.index("\n)\n")]
    a = np.array(a.replace("(", " ").replace(")", " ").split(), float); return a.reshape(n, k) if k > 1 else a
C, U, p, ph = field(d + "/C", 3), field(d + "/U", 3), field(d + "/p", 1), field(d + "/phi", 1); Ny = len(p) // Nx
x, y, u, v, p = (q.reshape(Ny, Nx) for q in (C[:, 0], C[:, 1], U[:, 0], U[:, 1], p)); assert (np.diff(x, axis=1) > 0).all() and (np.diff(y[:, 0]) > 0).all()
assert len(ph) == Ny * (Nx - 1) + (Ny - 1) * Nx
q = ph[:(Ny - 1) * (2 * Nx - 1)].reshape(Ny - 1, 2 * Nx - 1); up = np.c_[q[:, 1:2 * Nx - 2:2], q[:, -1]]   # per cell: right face, upper face; the last cell has the upper face only
psi = -np.c_[np.zeros(Ny - 1), np.cumsum(up, 1)] / 0.1; k = (1 / Y0) ** (1 / (Ny - 1)); dy = k ** np.arange(Ny); dy *= (1 - Y0) / dy.sum(); f = Y0 + np.cumsum(dy)[:-1]
w = 2 * f * T / Nx; vf = 0.5 * (v[1:] + v[:-1]); A = np.sqrt((up / 0.1 / w[:, None] - vf) ** 2).mean(1) / np.sqrt(vf ** 2).mean(1); m = f > .02
print("flux/width against cell v, relative, max over rows with y > 0.02: %.3e" % A[m].max()); print("net flux of a row / max|psi|: %.3e" % (np.abs(psi[:, -1]) / np.abs(psi).max(1))[m].max())
j, jj = f > .018, y[:, 0] > .018; X = f[:, None] * T * np.linspace(-1, 1, Nx + 1)[None]
np.savez_compressed(out, xv=X[j], yv=f[j], psi=psi[j], x=x[jj], y=y[jj, 0], u=u[jj], v=v[jj], p=p[jj], p_apex=p[:Nx // 2].mean(), p_row=p.mean(1), y_all=y[:, 0]); print("p near apex", p[0].mean(), p[200].mean(), p[400].mean(), "EXPORT_DONE")
