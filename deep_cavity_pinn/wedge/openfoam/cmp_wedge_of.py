"""PINN with the envelope against the OpenFOAM wedge (2026-12-21).  usage: cmp_wedge_of.py <of dir> <weights> <out>
Area-weighted velocity NRMSE in the 8 bands of ln r between 1 and 0.02; axis centres, size and intensity ratios."""
import sys, os, re, json, math, glob, numpy as np, torch
import wedge2d as w
ofd, wts, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
AL = math.radians(15.0); T = math.tan(AL); Y0 = 0.004; RMIN = 0.02

def field(p, vec):
    s = open(p).read(); i = s.index("internalField"); m = re.search(r"\n(\d+)\s*\n\(\n", s[i:]); n = int(m.group(1))
    a = s[i + m.end():]; a = a[:a.index("\n)\n")]
    a = np.array(a.replace("(", " ").replace(")", " ").split(), float); return a.reshape(n, 3) if vec else a
def case(name, Nx):
    d = max((q for q in glob.glob(f"{ofd}/{name}/[0-9]*") if os.path.basename(q) != "0"), key=lambda q: float(os.path.basename(q)))
    C = field(d + "/C", True) if os.path.exists(d + "/C") else np.c_[field(d + "/Cx", False), field(d + "/Cy", False)]
    U = field(d + "/U", True); Ny = len(U) // Nx; assert Ny * Nx == len(U)
    x, y, u, v = (q.reshape(Ny, Nx) for q in (C[:, 0], C[:, 1], U[:, 0], U[:, 1]))
    assert (np.diff(x, axis=1) > 0).all() and (np.diff(y[:, 0]) > 0).all()
    k = (1 / Y0) ** (1 / (Ny - 1)); dy = k ** np.arange(Ny); dy *= (1 - Y0) / dy.sum(); f = Y0 + np.r_[0, np.cumsum(dy)]
    assert abs(0.5 * (f[1:] + f[:-1]) - y[:, 0]).max() < 0.02 * dy.max(), "row order/grading"
    A = np.repeat((T * (f[1:] ** 2 - f[:-1] ** 2) / Nx)[:, None], Nx, 1)
    print(name, d, Nx, Ny, "area", A.sum(), T * (1 - Y0 ** 2)); return dict(x=x, y=y, u=u, v=v, A=A, d=d)
def axis(c):
    h = c["u"].shape[1] // 2; u = c["u"]; return c["y"][:, h], (9 * (u[:, h - 1] + u[:, h]) - (u[:, h - 2] + u[:, h + 1])) / 16
def eddies(y, u):
    m = (y >= RMIN) & (y <= 0.999); y, u = y[m], u[m]; i = np.nonzero(np.sign(u[1:]) != np.sign(u[:-1]))[0][::-1]
    rc = [float(np.exp(np.log(y[j]) - u[j] * np.log(y[j + 1] / y[j]) / (u[j + 1] - u[j]))) for j in i]
    e = [0.999] + rc + [RMIN]; amp = [float(abs(u[(y <= a) & (y >= b)]).max()) for a, b in zip(e[:-1], e[1:])]
    return dict(centres=rc, size=[a / b for a, b in zip(rc[:-1], rc[1:])], amp=amp, intensity=[a / b for a, b in zip(amp[:-1], amp[1:])])

F, M = case("fine", 192), case("med", 96); assert F["u"].shape == (2 * M["u"].shape[0], 2 * M["u"].shape[1])
ck = torch.load(wts, map_location="cpu", weights_only=False); q = ck["geom"]; g = w.Geom(q["alpha_deg"], q["Re"], q["envelope"], q["rmin"], q["knee"])
net = w.MLP(w.N_IN, ck["args"]["width"], ck["args"]["depth"]); net.load_state_dict(ck["model"]); net.double()
def pinn(x, y):
    U = []; X, Y = (torch.tensor(a.ravel())[:, None] for a in (x, y))
    for i in range(0, len(X), 20000):
        a, b = X[i:i + 20000].clone().requires_grad_(True), Y[i:i + 20000].clone().requires_grad_(True); p, _ = w.psi_p(net, a, b, g)
        U.append(torch.cat([w._g(p, b), -w._g(p, a)], 1).detach().numpy())
    U = np.concatenate(U); return U[:, 0].reshape(x.shape), U[:, 1].reshape(x.shape)
r = np.hypot(F["x"], F["y"]); pu, pv = pinn(F["x"], F["y"])
blk = lambda a: (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])
fA = blk(F["A"]); fu, fv = blk(F["A"] * F["u"]) / fA, blk(F["A"] * F["v"]) / fA; rm = np.hypot(M["x"], M["y"])
edges = np.exp(np.linspace(math.log(RMIN), 0.0, 9))[::-1]; bands = []
def nr(du, dv, u, v, A, m): return float(100 * np.sqrt((A * (du ** 2 + dv ** 2))[m].sum() / (A * (u ** 2 + v ** 2))[m].sum()))
for a, b in zip(edges[:-1], edges[1:]):
    m, n = (r <= a) & (r > b), (rm <= a) & (rm > b)
    bands.append(dict(r_hi=float(a), r_lo=float(b), pinn_vs_fine=nr(pu - F["u"], pv - F["v"], F["u"], F["v"], F["A"], m), med_vs_fine=nr(M["u"] - fu, M["v"] - fv, fu, fv, fA, n),
                      rms_fine=float(np.sqrt((F["A"] * (F["u"] ** 2 + F["v"] ** 2))[m].sum() / F["A"][m].sum()))))
    print("band %.4f..%.4f  PINN-fine %.4f %%  med-fine %.4f %%  rms %.3e" % (a, b, bands[-1]["pinn_vs_fine"], bands[-1]["med_vs_fine"], bands[-1]["rms_fine"]))
yf, uf = axis(F); ym, um = axis(M); yp = np.exp(np.linspace(math.log(RMIN), math.log(0.999), 6000)); up, _ = pinn(np.zeros_like(yp), yp)
E = dict(pinn=eddies(yp, up), fine=eddies(yf, uf), med=eddies(ym, um))
for k, e in E.items(): print(k, *(n + " " + " ".join("%.5g" % z for z in e[n]) + ";" for n in e))
json.dump(dict(bands=bands, eddies=E), open(out + "/cmp_of.json", "w"), indent=1)
np.savez_compressed(out + "/axis_of.npz", y_fine=yf, u_fine=uf, y_med=ym, u_med=um, y_pinn=yp, u_pinn=up)
print("CMP_DONE")
