"""Mid-span slices of a 3D PINN and the OpenFOAM reference, for contour figures (2026-12-14).
usage: python slices3d.py <OF case> <run dir> <out.npz>
Writes, on the reference cell-centre grid, the slice z = 0.5 (nearest cell plane) and the slice x = 0.5:
u, v, w, p and the vorticity component normal to the slice, for PINN and OpenFOAM.  Pressure is shifted to zero mean
on each slice (the PINN pressure is defined up to a constant)."""
import os, sys
import numpy as np, torch
import compare3d as cmp, cavity3d as c3
torch.set_default_dtype(torch.float64)
ref, run, out = sys.argv[1:4]
xs, ys, zs, Ur, t = cmp.load_of(ref)

# OpenFOAM scalar p on the same tensor grid
s = open(os.path.join(t, "p")).read(); i = s.index("internalField"); j = s.index("(", s.index("\n", i))
n = int(s[s.index("\n", i):j].strip().split()[-1]); body = s[j + 1:]
P = np.array(body[:body.index("\n)")].split()[:n], dtype=float)
C = cmp.read_vec(os.path.join(t, "C")); R = np.round(C, 9)
Pr = np.full((len(zs), len(ys), len(xs)), np.nan)
Pr[np.searchsorted(zs, R[:, 2]), np.searchsorted(ys, R[:, 1]), np.searchsorted(xs, R[:, 0])] = P
k = int(np.argmin(abs(zs - 0.5))); m = int(np.argmin(abs(xs - 0.5)))
ck = torch.load(os.path.join(run, "weights.pth"), map_location="cpu", weights_only=False)
g = c3.Geom(**{kk: v for kk, v in ck["geom"].items() if kk != "y0"})
a = ck["args"]; net = c3.MLP(c3.n_inputs(g), a["width"], a["depth"]); net.load_state_dict(ck["model"])


def pinn(X, Y, Z):
    pts = torch.tensor(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))
    U, Pp = [], []
    for c in torch.split(pts, 32768):
        x, y, z = (c[:, i:i + 1].clone().requires_grad_(True) for i in range(3))
        u, p, _, _ = c3.fields(net, x, y, z, g, need_residual=False)
        U.append(u.detach().numpy()); Pp.append(p.detach().numpy())
    return np.concatenate(U).reshape(X.shape + (3,)), np.concatenate(Pp).reshape(X.shape)


res = {}
# z = zs[k] slice, grid (y, x)
Y, X = np.meshgrid(ys, xs, indexing="ij"); Up, Pp = pinn(X, Y, np.full_like(X, zs[k]))
Uo, Po = Ur[k], Pr[k]
for name, U_, P_ in (("pinn", Up, Pp), ("of", Uo, Po)):
    wz = np.gradient(U_[..., 1], xs, axis=1, edge_order=2) - np.gradient(U_[..., 0], ys, axis=0, edge_order=2)
    res["z_" + name + "_u"] = U_; res["z_" + name + "_p"] = P_ - P_.mean(); res["z_" + name + "_wz"] = wz
# x = xs[m] slice, grid (z, y)
Z, Y2 = np.meshgrid(zs, ys, indexing="ij"); Up2, Pp2 = pinn(np.full_like(Z, xs[m]), Y2, Z)
Uo2, Po2 = Ur[:, :, m], Pr[:, :, m]
for name, U_, P_ in (("pinn", Up2, Pp2), ("of", Uo2, Po2)):
    wx = np.gradient(U_[..., 2], ys, axis=1, edge_order=2) - np.gradient(U_[..., 1], zs, axis=0, edge_order=2)
    res["x_" + name + "_u"] = U_; res["x_" + name + "_p"] = P_ - P_.mean(); res["x_" + name + "_wx"] = wx
np.savez_compressed(out, xs=xs, ys=ys, zs=zs, zk=zs[k], xm=xs[m], D=g.D, Re=g.Re, **res)
print("written", out, "z slice at", zs[k], "x slice at", xs[m])
