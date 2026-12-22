"""Streamlines for the 3D figure: same seeds in the PINN and the finite-volume field, RK4 along u/|u| (arc length), as in _old_make_volume3d.py but with nested loops in every eddy.
usage: python trace3d.py <vol npz> <out npz>"""
import sys, numpy as np
from scipy.interpolate import RegularGridInterpolator as RGI
from concurrent.futures import ProcessPoolExecutor
d = dict(np.load(sys.argv[1])); y0 = 1 - float(d["D"]); xs, ys, zs = np.r_[0, d["xs"], 1], np.r_[y0, d["ys"], 1], np.r_[0, d["zs"], 1]; DS = .004; ZS = (.06, .2, .35, .65, .8, .94)
def field(n): U = np.zeros((len(zs), len(ys), len(xs), 3)); U[1:-1, 1:-1, 1:-1] = d[n]; U[1:-1, -1, 1:-1, 0] = 1.; return U
def centres(U):
    k, m = len(zs) // 2, len(xs) // 2; c = U[k, :, m, 0]; out = []
    for j in np.nonzero(np.sign(c[1:-2]) != np.sign(c[2:-1]))[0][::-1] + 1:
        yy = (ys > max(ys[j] - .3, y0 + .03)) & (ys < min(ys[j] + .3, .97)); xx = (xs > .25) & (xs < .85); s = np.hypot(*np.moveaxis(U[k][np.ix_(yy, xx)][..., :2], -1, 0)); a = np.unravel_index(s.argmin(), s.shape); out.append((xs[xx][a[1]], ys[yy][a[0]]))
    return out
c = centres(field("of")); print("eddy centres (finite volume, midplane)", np.round(c, 3).tolist()); G = []   # (x, y, half length)
G += [(c[0][0] - .17, c[0][1], 2.6)]
G += [(c[1][0] - .15, c[1][1], 2.4), (c[1][0], c[1][1] - .45, 2.4), (c[1][0], c[1][1] - .85, 2.2)]
G += [(c[2][0] + (.15 if c[2][0] < .5 else -.15), c[2][1], 1.6), (.5, c[2][1] - .42, 2.0), (.5, c[2][1] - .85, 2.2)]
G += [(c[3][0] + (.15 if c[3][0] < .5 else -.15), c[3][1], 1.6), (.5, c[3][1] - .28, 2.0)]
seeds = np.array([(x, y, z) for x, y, _ in G for z in ZS]); half = np.array([h for *_, h in G for z in ZS]); eddy = np.repeat([0, 1, 1, 1, 2, 2, 2, 3, 3], len(ZS))
def trace(n):
    f = RGI((zs, ys, xs), field(n)); lo, hi = np.array([0, y0, 0]) + 1e-6, np.ones(3) - 1e-6
    def v(p): u = f(np.clip(p, lo, hi)[:, ::-1]); return u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
    nst = np.round(half / DS).astype(int); both = []
    for h in (-DS, DS):
        p = seeds.copy(); P = [p.copy()]
        for i in range(nst.max()):
            k1 = v(p); k2 = v(p + .5 * h * k1); k3 = v(p + .5 * h * k2); k4 = v(p + h * k3); p = np.where((i < nst)[:, None], np.clip(p + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, lo, hi), p); P.append(p.copy())
        both.append(np.array(P))
    return np.concatenate([both[0][::-1], both[1][1:]])
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: a, b = ex.map(trace, ("pinn", "of"))
    s = np.linalg.norm(a - b, axis=2).max(0)
    for e in range(4): print("eddy", e + 1, "largest distance between the two lines at the same arc length, by line:", np.round(s[eddy == e], 3).tolist(), "max %.3f" % s[eddy == e].max())
    np.savez_compressed(sys.argv[2], seeds=seeds, eddy=eddy, pinn_p=a.astype("f4"), of_p=b.astype("f4")); print("TRACE_DONE", a.shape)
