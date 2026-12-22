"""2D lid-driven wedge (triangular) cavity: test of a power-law envelope for Moffatt corner eddies (2026-12-20).

Geometry: apex at the origin, walls theta = +-alpha (theta measured from the +y axis: x = r sin theta, y = r cos theta),
lid on y = 1 moving in +x, regularised at its two ends as in cavity.py.  Towards the apex the flow is Moffatt's sequence
of eddies: psi ~ Re[r^lam f(theta)], lam complex (root of sin(2(lam-1)alpha) + (lam-1) sin(2 alpha) = 0), so successive
eddies are exp(pi/Im lam) times smaller and exp(pi (Re lam - 1)/Im lam) times weaker.  In s = ln r the wedge is a strip
and the decay is exponential: the deep-cavity formulation with y replaced by ln r.

    psi = psi_lid + B^2 E(r) N_psi,   u = psi_y, v = -psi_x,   p = E(r) r^-2 N_p,   loss = mean |R r^3 / E|^2
    B = (1 - (theta/alpha)^2) tanh((1 - y)/l)       (zero on both walls and the lid: no-slip exact)
    E = r^(Re lam) below a knee, 1 near the lid     (--envelope 0: E = 1, weight 1: the control)

Sampler "log": uniform in (ln r, theta) down to r_min plus a lid layer; "area": uniform in area (the control).
No reference solution is used in training.  The check is Moffatt's two ratios on the axis theta = 0."""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn
torch.set_default_dtype(torch.float64)
DX_LID = math.sqrt(1e-3); DY_LID = math.sqrt(1e-2); BC_LEN = 0.05; LID_SCALES = (0.03, 0.1, 0.3); WALL_SCALE = 0.03


def moffatt(alpha):
    """lam of the leading even-psi corner mode of a wedge of half-angle alpha (Newton from the small-angle root)."""
    f = lambda l: np.sin(2 * (l - 1) * alpha) + (l - 1) * np.sin(2 * alpha)
    lam = 1 + (4.2124 + 2.2507j) / (2 * alpha)
    for _ in range(80):
        h = 1e-7; lam = lam - f(lam) / ((f(lam + h) - f(lam - h)) / (2 * h))
    assert abs(f(lam)) < 1e-10 and lam.imag > 0
    return lam


class Geom:
    def __init__(self, alpha_deg=15.0, Re=100.0, envelope=True, rmin=0.02, knee=0.3, beta=10.0):
        self.alpha_deg, self.Re, self.envelope, self.rmin, self.knee, self.beta = float(alpha_deg), float(Re), bool(envelope), float(rmin), float(knee), float(beta)
        self.alpha = math.radians(self.alpha_deg); lam = moffatt(self.alpha); self.lam_re, self.lam_im = float(lam.real), float(lam.imag)
    def to_dict(self): return dict(alpha_deg=self.alpha_deg, Re=self.Re, envelope=self.envelope, rmin=self.rmin, knee=self.knee, beta=self.beta,
                                   lam_re=self.lam_re, lam_im=self.lam_im)


class MLP(nn.Module):
    def __init__(self, n_in, width, depth, n_out=2):
        super().__init__(); d = [n_in] + [width] * depth
        self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(d[:-1], d[1:])); self.last = nn.Linear(width, n_out)
        for m in list(self.hidden) + [self.last]: nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, z):
        for lin in self.hidden: z = torch.tanh(lin(z))
        return self.last(z)


N_IN = 2 + len(LID_SCALES) + 2


def envelope(x, y, g, force=False):
    """E: 1 near the lid, r^(Re lam) below the knee (in t = -ln r - knee, as cavity.envelope in depth)."""
    if not (g.envelope or force): return torch.ones_like(x)
    sp = lambda t: torch.logaddexp(g.beta * t, torch.zeros_like(t)) / g.beta
    t = -0.5 * torch.log(x * x + y * y) - g.knee
    return torch.exp(-g.lam_re * (sp(t) - sp(torch.full_like(t[:1], -g.knee))))


def psi_p(net, x, y, g):
    a = g.alpha; s = 0.5 * torch.log(x * x + y * y); th = torch.atan2(x, y)
    dp = y * math.sin(a) - x * math.cos(a); dm = y * math.sin(a) + x * math.cos(a)        # distances to the two walls
    feat = [s, th / a] + [torch.tanh((1 - y) / c) for c in LID_SCALES] + [torch.tanh(dp / WALL_SCALE), torch.tanh(dm / WALL_SCALE)]
    out = net(torch.cat(feat, 1))
    B = (1 - (th / a) ** 2) * torch.tanh((1 - y) / BC_LEN)
    lid = (y - 1) * (1 - torch.exp(-dp ** 2 / DX_LID ** 2)) * (1 - torch.exp(-dm ** 2 / DX_LID ** 2)) * torch.exp(-(1 - y) ** 2 / DY_LID ** 2)
    E = envelope(x, y, g)
    return lid + B * B * E * out[:, 0:1], E / (x * x + y * y) * out[:, 1:2]


def _g(f, v): return torch.autograd.grad(f, v, torch.ones_like(f), create_graph=True)[0]


def momentum(fn, x, y, Re):
    """(u, v, R_x, R_y) of steady Navier-Stokes for fn(x, y) -> (psi, p); u = psi_y, v = -psi_x."""
    psi, p = fn(x, y)
    u = _g(psi, y); v = -_g(psi, x)
    ux, uy = _g(u, x), _g(u, y); vx, vy = _g(v, x), _g(v, y)
    Rx = u * ux + v * uy + _g(p, x) - (_g(ux, x) + _g(uy, y)) / Re
    Ry = u * vx + v * vy + _g(p, y) - (_g(vx, x) + _g(vy, y)) / Re
    return u, v, Rx, Ry


def scaled_r2(net, x, y, g):
    x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True)
    _, _, Rx, Ry = momentum(lambda a, b: psi_p(net, a, b, g), x, y, g.Re)
    w = (x * x + y * y) ** 1.5 if getattr(g, "wenv", 0) == 2 else ((x * x + y * y) ** 1.5 / envelope(x, y, g, force=True) if (g.envelope or getattr(g, "wenv", False)) else 1.0)
    return (Rx * w) ** 2 + (Ry * w) ** 2


def loss_on(net, x, y, g, chunk, backward=False):
    tot = 0.0; n = x.shape[0]
    for i in range(0, n, chunk):
        lc = scaled_r2(net, x[i:i + chunk], y[i:i + chunk], g).sum() / n
        if backward: lc.backward()
        tot = tot + lc.detach()
    return tot


def sample(n, g, gen, dev, kind, lid_frac=0.25, lid_band=0.3):
    r = lambda m: torch.rand(m, 1, generator=gen, device=dev)
    xs, ys, left = [], [], n
    while left > 0:
        m = 2 * left + 64
        if kind == "log":
            s = math.log(g.rmin) + r(m) * (-math.log(math.cos(g.alpha)) - math.log(g.rmin)); th = (2 * r(m) - 1) * g.alpha
            x, y = torch.exp(s) * torch.sin(th), torch.exp(s) * torch.cos(th)
        else:
            y = torch.sqrt(r(m)); x = (2 * r(m) - 1) * y * math.tan(g.alpha)
        k = int(m * lid_frac); yl = 1 - r(k) * lid_band; y[:k] = yl; x[:k] = (2 * r(k) - 1) * yl * math.tan(g.alpha)
        pm = torch.randperm(m, generator=gen, device=dev); x, y = x[pm], y[pm]      # so that the lid share survives the cut below
        ok = ((y < 1) & (x * x + y * y > g.rmin ** 2))[:, 0]; ok = ok & (torch.cumsum(ok.long(), 0) <= left)
        xs.append(x[ok]); ys.append(y[ok]); left -= int(ok.sum())
    x, y = torch.cat(xs), torch.cat(ys); perm = torch.randperm(n, generator=gen, device=dev)
    return x[perm], y[perm]


def evaluate(net, g, dev, out):
    """Axis theta = 0: sign changes of u (eddy centres) and the extrema of |u| between them, against Moffatt's ratios;
    fresh-point residual relative to the viscous scale by band of ln r."""
    y = torch.exp(torch.linspace(math.log(g.rmin), math.log(0.999), 4000, device=dev)).reshape(-1, 1).requires_grad_(True); x = torch.zeros_like(y).requires_grad_(True)
    u, v, _, _ = momentum(lambda a, b: psi_p(net, a, b, g), x, y, g.Re)
    yy = y.detach().cpu().numpy()[:, 0]; uu = u.detach().cpu().numpy()[:, 0]
    i = np.nonzero(np.sign(uu[1:]) != np.sign(uu[:-1]))[0][::-1]
    rc = [float(np.exp(np.log(yy[j]) - uu[j] * (np.log(yy[j + 1]) - np.log(yy[j])) / (uu[j + 1] - uu[j]))) for j in i]
    edges = [0.999] + rc + [g.rmin]; amp = [float(np.abs(uu[(yy <= a) & (yy >= b)]).max()) for a, b in zip(edges[:-1], edges[1:])]
    size = [a / b for a, b in zip(rc[:-1], rc[1:])]; inten = [a / b for a, b in zip(amp[:-1], amp[1:])]
    ms, mi = math.exp(math.pi / g.lam_im), math.exp(math.pi * (g.lam_re - 1) / g.lam_im)
    print("Moffatt: size ratio %.4f  intensity ratio %.2f   (lam = %.4f + %.4f i)" % (ms, mi, g.lam_re, g.lam_im))
    print("eddy centres on the axis (r): " + " ".join("%.5f" % c for c in rc))
    print("size ratios r_n/r_n+1       : " + " ".join("%.4f" % c for c in size))
    print("max |u| between sign changes: " + " ".join("%.3e" % c for c in amp))
    print("intensity ratios            : " + " ".join("%.2f" % c for c in inten))
    gen = torch.Generator(device=dev); gen.manual_seed(987654321); bands = []
    xf, yf = sample(40000, g, gen, dev, "log", lid_frac=0.0); xf = xf.clone().requires_grad_(True); yf = yf.clone().requires_grad_(True)
    uf, vf, Rx, Ry = momentum(lambda a, b: psi_p(net, a, b, g), xf, yf, g.Re)
    rr = torch.sqrt(xf * xf + yf * yf).detach(); sp = torch.sqrt(uf * uf + vf * vf).detach(); R = torch.sqrt(Rx * Rx + Ry * Ry).detach()
    e = np.exp(np.linspace(math.log(g.rmin), 0.0, 9))[::-1]
    print("fresh points by band of r: rms|u|, rms|R|, rms|R| r^2 Re / rms|u| (residual over the viscous scale)")
    for a, b in zip(e[:-1], e[1:]):
        m = (rr <= a) & (rr > b)
        if int(m.sum()) < 10: continue
        us = float(torch.sqrt((sp[m] ** 2).mean())); rs = float(torch.sqrt((R[m] ** 2).mean())); q = rs * a * b * g.Re / max(us, 1e-300)
        bands.append((float(a), float(b), us, rs, q)); print("  r %.4f..%.4f  %.3e  %.3e  %.3g" % (a, b, us, rs, q))
    res = dict(moffatt_size=ms, moffatt_intensity=mi, centres=rc, size_ratios=size, amplitudes=amp, intensity_ratios=inten, bands=bands)
    np.savez_compressed(os.path.join(out, "axis.npz"), y=yy, u=uu)
    json.dump(res, open(os.path.join(out, "eval.json"), "w"), indent=1); return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha-deg", type=float, default=15.0, help="half-angle of the wedge"); ap.add_argument("--Re", type=float, default=100.0)
    ap.add_argument("--envelope", type=int, default=1); ap.add_argument("--weight-envelope", type=int, default=0, help="with --envelope 0: keep the residual weight r^3/E of the envelope run (2026-12-20b)"); ap.add_argument("--sampler", default="log", choices=["log", "area"])
    ap.add_argument("--rmin", type=float, default=0.02); ap.add_argument("--knee", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", type=int, default=32768); ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--soap-steps", type=int, default=5000); ap.add_argument("--soap-lr", type=float, default=2e-3); ap.add_argument("--soap-batch-every", type=int, default=50)
    ap.add_argument("--steps", type=int, default=5000); ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--out", required=True); ap.add_argument("--eval-only", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = Geom(a.alpha_deg, a.Re, a.envelope, a.rmin, a.knee); g.wenv = int(a.weight_envelope)
    torch.manual_seed(a.seed); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    net = MLP(N_IN, a.width, a.depth).to(dev)
    wpath = os.path.join(a.out, "weights.pth")
    if a.eval_only:
        net.load_state_dict(torch.load(wpath, map_location=dev, weights_only=False)["model"]); evaluate(net, g, dev, a.out); return
    x, y = sample(a.n, g, gen, dev, a.sampler); xt, yt = sample(a.n, g, gen, dev, a.sampler)
    save = lambda path: torch.save(dict(model=net.state_dict(), geom=g.to_dict(), args=vars(a)), path)
    t0 = time.time(); hist = []; stop = "completed"
    from pytorch_optimizer.optimizer.soap import SOAP
    opt = SOAP(net.parameters(), lr=a.soap_lr, betas=(0.99, 0.999)); gb = torch.Generator(device=dev); gb.manual_seed(a.seed * 1000003 + 500009)
    for k in range(a.soap_steps):
        if k % a.soap_batch_every == 0: xb, yb = sample(a.n, g, gb, dev, a.sampler)
        opt.zero_grad(); lv = float(loss_on(net, xb, yb, g, a.chunk, backward=True)); opt.step()
        if not math.isfinite(lv): stop = "soap_nonfinite"; break
        if k % 200 == 0: hist.append(("soap", k, lv)); print("soap %d %.6e  %.1f min" % (k, lv, (time.time() - t0) / 60), flush=True)
        if (time.time() - t0) / 3600 > a.max_hours: stop = "time"; break
    if stop == "completed":
        save(os.path.join(a.out, "weights_soap.pth"))
        from optimizer import SSBroydenLM
        opt = SSBroydenLM(net.parameters(), m=a.steps + 1, device=dev)
        closure = lambda: loss_on(net, x, y, g, a.chunk, backward=True)
        for k in range(a.steps):
            try: lv = float(opt.step(closure))
            except Exception as ex: stop = "ssb_error: %s" % str(ex)[:200]; break
            if not math.isfinite(lv): stop = "ssb_nonfinite"; break
            if k % 100 == 0: hist.append(("ssb", k, lv)); print("ssb %d %.6e  %.1f min" % (k, lv, (time.time() - t0) / 60), flush=True)
            if k % 500 == 0: save(os.path.join(a.out, "weights_ssb.pth"))
            if (time.time() - t0) / 3600 > a.max_hours: stop = "time"; break
    l_tr = float(loss_on(net, x, y, g, a.chunk)); l_te = float(loss_on(net, xt, yt, g, a.chunk)); save(wpath)
    print("RESULT", json.dumps(dict(stop=stop, loss=l_tr, test_loss=l_te, hours=(time.time() - t0) / 3600)))
    ev = evaluate(net, g, dev, a.out)
    json.dump(dict(args=vars(a), geom=g.to_dict(), stop=stop, loss=l_tr, test_loss=l_te, hours=(time.time() - t0) / 3600, history=hist, eval=ev),
              open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
