"""Checks of the v2 cavity module before any training.  CPU, a few seconds."""
import math
import os
import subprocess
import sys

import torch

torch.set_default_dtype(torch.float64)
import cavity
from cavity import CavityNet, Geometry, MLP, lid_terms, fields, residual

ok = True


def check(name, val, tol):
    global ok
    good = bool(val <= tol) and math.isfinite(float(val))
    ok &= good
    print("%-58s %.3e  (tol %.0e)  %s" % (name, float(val), tol, "PASS" if good else "FAIL"))


torch.manual_seed(1)
g = Geometry(W=1.0, D=5.0, Re=1000.0, envelope=True)
net = CavityNet(MLP(), g)
print("config: bc_len=%g features=%s inputs=%d mask=%g excl=%g params=%d"
      % (g.bc_len, g.features, cavity.N_INPUTS, g.mask_radius, g.excl_radius, net.mlp.n_params()))

# 1. analytic derivatives of the boundary factor and of psi_lid against autograd
X = torch.rand(4000, 2)
x = X[:, 0:1].clone().requires_grad_(True)
y = (g.y0 + g.D * X[:, 1:2]).clone().requires_grad_(True)
b, bx, by, pl, plx, ply = lid_terms(x, y, g)
for nm, f, fx, fy in (("B", b, bx, by), ("psi_lid", pl, plx, ply)):
    ax, ay = torch.autograd.grad(f, (x, y), torch.ones_like(f), retain_graph=True)
    check("d%s/dx analytic vs autograd" % nm, (ax - fx).abs().max(), 1e-10)
    check("d%s/dy analytic vs autograd" % nm, (ay - fy).abs().max(), 1e-10)

# 2. no-slip on the three stationary walls, lid speed on the lid, any weights
s = torch.rand(2000, 1)
ys = g.y0 + g.D * s
for nm, P in (("left wall", torch.cat([torch.zeros_like(s), ys], 1)),
              ("right wall", torch.cat([torch.full_like(s, g.W), ys], 1)),
              ("floor", torch.cat([g.W * s, torch.full_like(s, g.y0)], 1))):
    u, v, p, psi = fields(net, P, g)
    check("|u|,|v|,|psi| on the %s" % nm, max(u.abs().max(), v.abs().max(), psi.abs().max()), 1e-12)
P = torch.cat([g.W * s, torch.ones_like(s)], 1)
u, v, p, psi = fields(net, P, g)
xs = g.W * s
ulid = (1 - torch.exp(-xs**2 / g.dx**2)) * (1 - torch.exp(-(xs - g.W)**2 / g.dx**2))
check("u - U_lid on the lid", (u - ulid).abs().max(), 1e-12)
check("|v|,|psi| on the lid", max(v.abs().max(), psi.abs().max()), 1e-12)

# 3. B is O(1) a few bc_len from the walls and the residual is finite everywhere,
#    including at 1e-3 from the top corners
b_mid = lid_terms(torch.tensor([[0.5]]), torch.tensor([[1.0 - 0.2]]), g)[0]
check("1 - B at mid-width, 0.2 below the lid", (1 - b_mid).abs().max(), 2e-3 if (g.bc_len > 0 and g.bc_kind == "tanh") else 1.0)
th = torch.rand(500, 1) * (math.pi / 2 - 0.02) + 0.01
r = torch.exp(torch.rand(500, 1) * math.log(250.0)) * 1e-3
C = torch.cat([r * torch.cos(th), 1 - r * torch.sin(th)], 1)
Xall = torch.cat([C, torch.cat([X[:1500, 0:1], g.y0 + g.D * X[:1500, 1:2]], 1)], 0)
r1, r2 = residual(net, Xall, g)
check("residual finite (0 = yes)", 0.0 if bool(torch.isfinite(r1).all() & torch.isfinite(r2).all()) else 1.0, 0.5)
print("   scaled residual rms at random weights: corners %.3e, box %.3e"
      % (float((r1[:500]**2 + r2[:500]**2).mean().sqrt()), float((r1[500:]**2 + r2[500:]**2).mean().sqrt())))

# 4. with the four switches set back, the module reproduces the original one
if os.environ.get("CAVITY_SELFTEST_CHILD") != "1":
    env = dict(os.environ, CAVITY_BC_LEN="0", CAVITY_FEATURES="raw", CAVITY_MASK_RADIUS="1e-2",
               CAVITY_EXCL_RADIUS="2e-2", CAVITY_BC_KIND="tanh", CAVITY_SELFTEST_CHILD="1")
    code = r'''
import torch, cavity, cavity_original as co
torch.set_default_dtype(torch.float64); torch.manual_seed(3)
g = cavity.Geometry(D=5.0, Re=1000.0, envelope=True); g0 = co.Geometry(D=5.0, Re=1000.0, envelope=True)
m = cavity.MLP(); n = cavity.CavityNet(m, g); n0 = co.CavityNet(m, g0)
X = co.sample_points(3000, g0, 5)
a = cavity.residual(n, X, g); b = co.residual(n0, X, g0)
print(float(max((a[0]-b[0]).abs().max(), (a[1]-b[1]).abs().max())), float(max(b[0].abs().max(), b[1].abs().max())))
'''
    o = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    try:
        dmax, scale = (float(t) for t in o.stdout.split())
        check("original switches: residual vs original module (rel.)", dmax / scale, 1e-12)
    except Exception:
        ok = False
        print("original-equivalence check could not run:", o.stdout[-300:], o.stderr[-600:])

print("SELFTEST_V2", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
