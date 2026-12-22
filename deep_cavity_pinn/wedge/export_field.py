"""Export psi, u, v of a trained wedge network on a (ln r, theta) grid (2026-12-20, CPU, no training).
usage: python export_field.py runs/<tag>   -> runs/<tag>/field.npz"""
import math, os, sys
import numpy as np, torch
import wedge2d as w
out = sys.argv[1]; ck = torch.load(os.path.join(out, "weights.pth"), map_location="cpu", weights_only=False)
gd = ck["geom"]; g = w.Geom(gd["alpha_deg"], gd["Re"], gd["envelope"], gd["rmin"], gd["knee"], gd["beta"]); a = ck["args"]
net = w.MLP(w.N_IN, a["width"], a["depth"]); net.load_state_dict(ck["model"])
s = np.linspace(math.log(g.rmin), -math.log(math.cos(g.alpha)), 900); th = np.linspace(-g.alpha, g.alpha, 161)
S, T = np.meshgrid(s, th, indexing="ij"); X = np.exp(S) * np.sin(T); Y = np.exp(S) * np.cos(T)
x = torch.tensor(X.reshape(-1, 1), requires_grad=True); y = torch.tensor(Y.reshape(-1, 1), requires_grad=True)
psi, p = w.psi_p(net, x, y, g); u = w._g(psi, y); v = -w._g(psi, x)
f = lambda q: q.detach().numpy().reshape(S.shape)
np.savez_compressed(os.path.join(out, "field.npz"), s=s, th=th, x=X, y=Y, psi=f(psi), u=f(u), v=f(v), p=f(p), alpha=g.alpha, lam_re=g.lam_re, lam_im=g.lam_im)
print("written", out, float(np.abs(f(psi)).max()))
