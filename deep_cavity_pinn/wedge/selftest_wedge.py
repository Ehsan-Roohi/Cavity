"""Self-test of wedge2d.py (CPU, seconds): exact no-slip on the walls and lid for random weights; the momentum residual
against the exact Kovasznay solution; the sampler stays inside the wedge; Moffatt exponents (60 deg: 5.00, 687)."""
import math, numpy as np, torch, wedge2d as w
torch.manual_seed(1); g = w.Geom(15.0, 100.0, True); net = w.MLP(w.N_IN, 32, 3)
for p in net.parameters(): torch.nn.init.normal_(p, std=0.5)
fn = lambda a, b: w.psi_p(net, a, b, g); ok = True
r = torch.exp(torch.linspace(math.log(0.02), -0.05, 200)).reshape(-1, 1)
for sgn in (1, -1):
    x = (sgn * r * math.sin(g.alpha)).requires_grad_(True); y = (r * math.cos(g.alpha)).requires_grad_(True)
    u, v, _, _ = w.momentum(fn, x, y, g.Re); e = float(torch.sqrt(u * u + v * v).max()); print("wall %+d: max |u| %.2e" % (sgn, e)); ok &= e < 1e-10
x = (torch.linspace(-0.9, 0.9, 181).reshape(-1, 1) * math.tan(g.alpha)).requires_grad_(True); y = torch.ones_like(x).requires_grad_(True)
u, v, _, _ = w.momentum(fn, x, y, g.Re)
dp = math.sin(g.alpha) - x * math.cos(g.alpha); dm = math.sin(g.alpha) + x * math.cos(g.alpha)
ul = (1 - torch.exp(-dp ** 2 / w.DX_LID ** 2)) * (1 - torch.exp(-dm ** 2 / w.DX_LID ** 2))
e = float(torch.max(torch.abs(u - ul) + torch.abs(v))); print("lid: max |u - u_lid| + |v| %.2e   u_lid at centre %.6f" % (e, float(ul[90]))); ok &= e < 1e-10
Re = 40.0; lam = Re / 2 - math.sqrt(Re * Re / 4 + 4 * math.pi ** 2)
kov = lambda a, b: (b - torch.exp(lam * a) * torch.sin(2 * math.pi * b) / (2 * math.pi), 0.5 * (1 - torch.exp(2 * lam * a)) + 0 * b)
x = torch.rand(500, 1).requires_grad_(True); y = torch.rand(500, 1).requires_grad_(True)
u, v, Rx, Ry = w.momentum(kov, x, y, Re); e = float(torch.max(torch.abs(Rx) + torch.abs(Ry))); print("Kovasznay residual %.2e" % e); ok &= e < 1e-9
gen = torch.Generator(); gen.manual_seed(0)
for kind in ("log", "area"):
    x, y = w.sample(20000, g, gen, "cpu", kind); th = torch.atan2(x, y)
    inside = bool((th.abs().max() < g.alpha) and (y.max() < 1) and ((x * x + y * y).min() > g.rmin ** 2)) and x.shape[0] == 20000
    print("sampler %s inside %s  min r %.4f  share r<0.1: %.3f" % (kind, inside, float(torch.sqrt(x * x + y * y).min()), float(((x * x + y * y) < 0.01).double().mean()))); ok &= inside
l = float(w.loss_on(net, x[:2000], y[:2000], g, 2000)); print("scaled loss finite: %.3e" % l); ok &= math.isfinite(l)
lam = w.moffatt(math.radians(30)); s, i = math.exp(math.pi / lam.imag), math.exp(math.pi * (lam.real - 1) / lam.imag)
print("Moffatt 60 deg: size %.3f intensity %.1f" % (s, i)); ok &= abs(s - 5.0) < 0.01
print("PASSED" if ok else "FAILED")
