"""Compare 3D PINN runs (and other OpenFOAM meshes) with a 3D OpenFOAM reference.

usage: python compare3d.py <reference OF case> <D> [--of <other OF case>]... [<run dir>]...
The OF cases must hold, in their latest time directory, U and C (cell centres: `postProcess -func writeCellCentres`).
blockMesh writes a single structured block, so the cell centres form a tensor grid (x fastest, then y, then z).
Regions (3D analogues of compare_nek.py, h = y - y0 = height above the floor):
  interior  x, z in (0.02, 0.98), h in (0.02, D - 0.02)
  corner    interior & x < 0.25 & h > D - 0.25          (upstream lid corner, all span positions)
  floor     interior & h < 0.4
Metrics: velocity NRMSE sqrt(mean|u_p - u_r|^2 / mean|u_r|^2) and vorticity NRMSE (|omega| vector), with vorticity
computed for BOTH fields by the same finite differences on the reference grid.  Other OF meshes are interpolated
(trilinear) onto the reference grid.  Writes compare3d_<tag>.json next to the reference case.
"""
import json, os, re, sys
import numpy as np, torch
from scipy.interpolate import RegularGridInterpolator
torch.set_default_dtype(torch.float64)


def latest(case):
    ts = [d for d in os.listdir(case) if re.fullmatch(r"[0-9.e+-]+", d) and d != "0"]
    return os.path.join(case, max(ts, key=float))


def read_vec(path):
    s = open(path).read(); i = s.index("internalField"); j = s.index("(", s.index("\n", i))
    n = int(s[s.index("\n", i):j].strip().split()[-1])
    body = s[j + 1:]
    a = np.array(re.findall(r"\(([^()]*)\)", body[:body.index("\n)") + 2])[:n], dtype=object)
    return np.array([list(map(float, t.split())) for t in a])


def load_of(case):
    t = latest(case)
    C, U = read_vec(os.path.join(t, "C")), read_vec(os.path.join(t, "U"))
    R = np.round(C, 9)                                    # cell centres carry ~1e-17 jitter: index on rounded values
    xs, ys, zs = (np.unique(R[:, k]) for k in range(3))
    shp = (len(zs), len(ys), len(xs))
    assert np.prod(shp) == len(C), "not a single structured block"
    G = np.full(shp + (3,), np.nan)
    G[np.searchsorted(zs, R[:, 2]), np.searchsorted(ys, R[:, 1]), np.searchsorted(xs, R[:, 0])] = U
    assert not np.isnan(G).any(), "cell-centre grid not filled"
    return xs, ys, zs, G, t


def vorticity(U, xs, ys, zs):
    d = lambda f, ax, c: np.gradient(f, c, axis=ax, edge_order=2)
    u, v, w = U[..., 0], U[..., 1], U[..., 2]
    return np.stack([d(w, 1, ys) - d(v, 0, zs), d(u, 0, zs) - d(w, 2, xs), d(v, 2, xs) - d(u, 1, ys)], -1)


def regions(xs, ys, zs, D):
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij"); H = Y - (1 - D)
    ins = (X > .02) & (X < .98) & (Z > .02) & (Z < .98) & (H > .02) & (H < D - .02)
    return {"interior": ins, "corner": ins & (X < .25) & (H > D - .25), "floor": ins & (H < .4)}


def metrics(Up, Ur, Wp, Wr, reg):
    out = {}
    for k, m in reg.items():
        e = np.sqrt((((Up - Ur) ** 2).sum(-1))[m].mean() / ((Ur ** 2).sum(-1))[m].mean())
        w = np.sqrt((((Wp - Wr) ** 2).sum(-1))[m].mean() / ((Wr ** 2).sum(-1))[m].mean())
        out[k] = dict(vel_nrmse=float(e), w_nrmse=float(w))
    return out


def pinn_on_grid(run, xs, ys, zs):
    import cavity3d as c3
    ck = torch.load(os.path.join(run, "weights.pth"), map_location="cpu", weights_only=False)
    g = c3.Geom(**{k: v for k, v in ck["geom"].items() if k != "y0"})
    a = ck["args"]; net = c3.MLP(c3.n_inputs(g), a["width"], a["depth"]); net.load_state_dict(ck["model"])
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    P = torch.tensor(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))
    out = []
    for c in torch.split(P, 32768):
        x, y, z = (c[:, i:i + 1].clone().requires_grad_(True) for i in range(3))
        u, _, _, _ = c3.fields(net, x, y, z, g, need_residual=False)
        out.append(u.detach().numpy())
    res = json.load(open(os.path.join(run, "result.json")))
    return np.concatenate(out).reshape(X.shape + (3,)), res


def main():
    ref, D = sys.argv[1], float(sys.argv[2]); rest = sys.argv[3:]
    xs, ys, zs, Ur, tr = load_of(ref); Wr = vorticity(Ur, xs, ys, zs); reg = regions(xs, ys, zs, D)
    print("reference %s (%s), grid %d x %d x %d" % (ref, os.path.basename(tr), len(xs), len(ys), len(zs)))
    rows = []
    i = 0
    while i < len(rest):
        if rest[i] == "--of":
            xo, yo, zo, Uo, to = load_of(rest[i + 1])
            Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij"); pts = np.column_stack([Z.ravel(), Y.ravel(), X.ravel()])
            Ui = np.stack([RegularGridInterpolator((zo, yo, xo), Uo[..., k], bounds_error=False, fill_value=None)(pts)
                           for k in range(3)], -1).reshape(Ur.shape)
            m = metrics(Ui, Ur, vorticity(Ui, xs, ys, zs), Wr, reg); rows.append(dict(model="of:" + rest[i + 1], **m)); i += 2
        else:
            Up, res = pinn_on_grid(rest[i], xs, ys, zs)
            m = metrics(Up, Ur, vorticity(Up, xs, ys, zs), Wr, reg)
            rows.append(dict(model=rest[i], ratio=res["ratio"], stop=res["stop"], **m)); i += 1
        r = rows[-1]
        print("%-45s " % r["model"] + "  ".join("%s u %.3g%% w %.3g%%" % (k, 100 * r[k]["vel_nrmse"], 100 * r[k]["w_nrmse"])
                                                for k in reg) + ("  ratio %.3g" % r["ratio"] if "ratio" in r else ""), flush=True)
    tag = os.environ.get("CMP_TAG", "default")
    json.dump(dict(reference=ref, D=D, rows=rows), open(os.path.join(ref, "compare3d_%s.json" % tag), "w"), indent=1)


if __name__ == "__main__":
    main()
