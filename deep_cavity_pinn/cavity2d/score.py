"""Compact eddy summary used by train.py (written for this release; it replaces the original scoring module).
Eddies are located on the vertical centreline x = W/2 at the extrema of psi between sign changes of u."""
import numpy as np, torch
from cavity import fields


def score(net, g, nx=257, test_n=0, device="cpu", **_):
    y = np.linspace(1 - g.D, 1, int(8 * nx * max(g.D, 1)) + 1)[1:-1]
    X = torch.tensor(np.column_stack([np.full_like(y, 0.5 * g.W), y]), dtype=torch.float64, device=device)
    u, _, _, psi = (torch.cat(q).cpu().numpy()[:, 0] for q in zip(*[fields(net, c, g) for c in torch.split(X, 16384)]))
    k = np.nonzero(np.sign(u[1:]) != np.sign(u[:-1]))[0][::-1]
    yc = [float(y[i] - u[i] * (y[i + 1] - y[i]) / (u[i + 1] - u[i])) for i in k]; pc = [float(psi[i]) for i in k]
    ratios = [abs(a / b) if b else float("inf") for a, b in zip(pc[:-1], pc[1:])]
    st = dict(n_large=len(pc), psi=pc, centres=[[0.5 * g.W, c] for c in yc], depths=[1 - c for c in yc], ratios=ratios,
              spacings=[a - b for a, b in zip(yc[:-1], yc[1:])], signs_alternate=all(a * b < 0 for a, b in zip(pc[:-1], pc[1:])))
    return dict(geometry=g.to_dict(), nx=nx, structure=st)


def compare_ref(sc, ref):
    raise NotImplementedError("--ref is not supported by this compact version")


def summary_lines(sc, g):
    st = sc["structure"]
    return ["D=%g Re=%g  %d eddies on the centreline (Stokes limit: ratio 358, spacing 1.396 W)" % (g.D, g.Re, st["n_large"])] + [
        "  eddy %d  psi %+.4e  height y = %.4f" % (i + 1, p, c[1]) for i, (p, c) in enumerate(zip(st["psi"], st["centres"]))]
