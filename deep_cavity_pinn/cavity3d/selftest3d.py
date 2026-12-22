"""3D selftest, random weights, every factor: u = 0 on five faces, u = (g(x) g(z), 0, 0) on the lid, div u at round-off
in the interior, residual finite near edges and corners."""
import torch
from cavity3d import Geom, MLP, n_inputs, fields, divergence, gz, _g
torch.set_default_dtype(torch.float64)
ok = True
for kind in ("poly", "polyscaled", "adf", "tanh"):
    g = Geom(D=5.0, Re=100.0, kind=kind)
    torch.manual_seed(1); net = MLP(n_inputs(g), 32, 3)
    with torch.no_grad():
        net.o.weight.mul_(30.0)   # make the network contribution large so a wrong constraint would show
    n = 64; r = lambda: torch.rand(n, 1)
    faces = {"x0": (torch.zeros(n, 1), g.y0 + g.D * r(), r()), "x1": (torch.ones(n, 1), g.y0 + g.D * r(), r()),
             "z0": (r(), g.y0 + g.D * r(), torch.zeros(n, 1)), "z1": (r(), g.y0 + g.D * r(), torch.ones(n, 1)),
             "floor": (r(), torch.full((n, 1), g.y0), r()), "lid": (r(), torch.ones(n, 1), r())}
    worst = {}
    for name, (x, y, z) in faces.items():
        x, y, z = (t.clone().requires_grad_(True) for t in (x, y, z))
        u, _, _, _ = fields(net, x, y, z, g, need_residual=False)
        tgt = torch.zeros_like(u)
        if name == "lid":
            gx = (1 - torch.exp(-x ** 2 / 1e-3)) * (1 - torch.exp(-(x - 1) ** 2 / 1e-3))
            tgt[:, 0:1] = (gx * gz(z, g)).detach()
        worst[name] = float((u - tgt).abs().max())
    x = r(); y = g.y0 + g.D * r(); z = r()
    x, y, z = (t.clone().requires_grad_(True) for t in (x, y, z))
    div = float(divergence(net, x, y, z, g).abs().max())
    # near an edge (x ~ 1e-3, y ~ 1 - 1e-3) and a corner, residual must be finite
    e = torch.tensor([[1e-3, 1 - 1e-3, 0.5], [1e-3, 1 - 1e-3, 1e-3], [0.5, g.y0 + 1e-3, 1e-3]])
    xe, ye, ze = (e[:, i:i + 1].clone().requires_grad_(True) for i in range(3))
    _, _, R, E = fields(net, xe, ye, ze, g)
    fin = bool(torch.isfinite(R / E).all())
    bad = max(worst.values()) > 1e-10 or div > 1e-8 or not fin
    ok = ok and not bad
    print("%-10s max wall error %s  max|div u| %.2e  edge residual finite %s %s" % (
        kind, {k: "%.1e" % v for k, v in worst.items()}, div, fin, "FAIL" if bad else "ok"))
print("SELFTEST3D", "PASSED" if ok else "FAILED")
