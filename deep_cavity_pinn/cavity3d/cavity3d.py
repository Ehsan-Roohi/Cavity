"""3D deep lid-driven cavity PINN with exactly divergence-free, exactly no-slip velocity (2026-12-07).

Box x in [0, W] (lid direction), z in [0, S] (span), y in [y0, 1], y0 = 1 - D; lid y = 1 moves in +x.

FORMULATION (vector potential; the 3D analogue of the 2D stream function psi = psi_lid + B^2 E N)

    A   = A_lid + B^2 E(y) N_A(x, y, z)          (N_A: three network outputs)
    u   = curl A                                  (div u = 0 identically)
    p   = E(y) N_p                                (fourth output)
    A_lid = (0, 0, psi_lid(x, y) g(z))            psi_lid as in the 2D code, g(z) the same Gaussian taper as in x

B vanishes on all six faces, so B^2 and grad(B^2) = 2 B grad B vanish there and curl(B^2 E N) = 0 on every wall for any
weights: no-slip is exact.  curl A_lid = (psi_lid_y g, -psi_lid_x g, 0): on the lid u = g(x) g(z), the 2D regularized lid
tapered at the span walls; it vanishes on the other five faces (psi_lid and grad psi_lid vanish at x = 0, W and at the
floor, g and the velocity it multiplies vanish at z = 0, S).  The OpenFOAM reference (make_of3d_case.py) uses the same lid.
Loss = mean |R / E|^2, R = (u . grad) u + grad p - (1/Re) lap u.

Boundary factors (BC_KIND):  poly  64 xh(1-xh) eta(1-eta) zh(1-zh)   (1 at the centre, ~ d/D at the lid)
                             polyscaled  (D/W) * poly
                             tanh  product of tanh(wall distance / l), l = 0.05
                             adf   R0-conjunction distance function of the six faces, normalized to 1 at the centre
"""
import argparse, json, math, os, time
import torch, torch.nn as nn

torch.set_default_dtype(torch.float64)
DX = math.sqrt(1.0e-3)          # lid taper (as 2D)
DY = math.sqrt(1.0e-2)          # depth over which psi_lid decays (as 2D)
X_SCALES = (0.03, 0.1)
D_SCALES = (0.03, 0.1, 0.3, 1.0)


class Geom:
    def __init__(self, D=5.0, Re=100.0, W=1.0, S=1.0, kind="tanh", bc_len=0.05, kappa=4.212, y0_env=0.25, beta=10.0,
                 envelope=True, features="multiscale"):
        self.D, self.Re, self.W, self.S = float(D), float(Re), float(W), float(S)
        self.y0 = 1.0 - self.D
        self.kind, self.bc_len, self.kappa, self.y0_env, self.beta = kind, bc_len, kappa, y0_env, beta
        self.envelope, self.features = envelope, features

    def to_dict(self):
        return dict(self.__dict__)


def n_inputs(g):
    return 3 + (4 * len(X_SCALES) + len(D_SCALES) if g.features == "multiscale" else 0)


class MLP(nn.Module):
    def __init__(self, n_in, width=64, depth=6, n_out=4):
        super().__init__()
        dims = [n_in] + [width] * depth
        self.h = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.o = nn.Linear(width, n_out)
        for m in list(self.h) + [self.o]:
            nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, z):
        for lin in self.h:
            z = torch.tanh(lin(z))
        return self.o(z)


def features(x, y, z, g):
    cols = [x, y, z]
    if g.features == "multiscale":
        for s in X_SCALES:
            cols += [torch.tanh(x / s), torch.tanh((g.W - x) / s), torch.tanh(z / s), torch.tanh((g.S - z) / s)]
        for s in D_SCALES:
            cols.append(torch.tanh((1 - y) / s))
    return torch.cat(cols, 1)


def factor(x, y, z, g):
    W, S, D, y0 = g.W, g.S, g.D, g.y0
    if g.kind in ("poly", "polyscaled"):
        xh, eta, zh = x / W, (y - y0) / D, z / S
        b = 64 * xh * (1 - xh) * eta * (1 - eta) * zh * (1 - zh)
        return b * (D / W) if g.kind == "polyscaled" else b
    if g.kind == "tanh":
        l = g.bc_len
        return (torch.tanh(x / l) * torch.tanh((W - x) / l) * torch.tanh((y - y0) / l) * torch.tanh((1 - y) / l)
                * torch.tanh(z / l) * torch.tanh((S - z) / l))
    if g.kind == "adf":
        def R(p, q): return p + q - torch.sqrt(p * p + q * q + 1e-30)
        def phi(x, y, z): return R(R(R(x, W - x), R(y - y0, 1 - y)), R(z, S - z))
        c = phi(torch.tensor(W / 2), torch.tensor(y0 + D / 2), torch.tensor(S / 2))
        return phi(x, y, z) / c
    raise ValueError(g.kind)


def _softplus(t, beta):
    return torch.logaddexp(beta * t, torch.zeros_like(t)) / beta


def envelope(y, g):
    if not g.envelope:
        return torch.ones_like(y)
    d = 1 - y
    return torch.exp(-g.kappa * (_softplus(d - g.y0_env, g.beta) - _softplus(torch.tensor(-g.y0_env), g.beta)))


def gz(z, g):
    return (1 - torch.exp(-z ** 2 / DX ** 2)) * (1 - torch.exp(-(z - g.S) ** 2 / DX ** 2))


def psi_lid(x, y, g):
    eta = (y - g.y0) / g.D
    return ((y - 1) * eta ** 2 * (1 - torch.exp(-(x - g.W) ** 2 / DX ** 2)) * (1 - torch.exp(-x ** 2 / DX ** 2))
            * torch.exp(-(1 - y) ** 2 / DY ** 2))


def _g(f, v):
    return torch.autograd.grad(f, v, torch.ones_like(f), create_graph=True)[0]


def fields(net, x, y, z, g, need_residual=True):
    """Returns u (n,3), p (n,1) and, if asked, the momentum residual R (n,3) and E (n,1). x, y, z require grad."""
    out = net(features(x, y, z, g))
    E = envelope(y, g)
    B = factor(x, y, z, g)
    A = (B * B * E) * out[:, :3]
    Az = A[:, 2:3] + psi_lid(x, y, g) * gz(z, g)
    Ax, Ay = A[:, 0:1], A[:, 1:2]
    dAx = [_g(Ax, v) for v in (x, y, z)]; dAy = [_g(Ay, v) for v in (x, y, z)]; dAz = [_g(Az, v) for v in (x, y, z)]
    u = dAz[1] - dAy[2]
    v = dAx[2] - dAz[0]
    w = dAy[0] - dAx[1]
    p = E * out[:, 3:4]
    if not need_residual:
        return torch.cat([u, v, w], 1), p, None, E
    X = (x, y, z); U = (u, v, w)
    grad = [[_g(c, s) for s in X] for c in U]                     # grad[i][j] = d u_i / d x_j
    lap = [sum(_g(grad[i][j], X[j]) for j in range(3)) for i in range(3)]
    gp = [_g(p, s) for s in X]
    R = [sum(U[j] * grad[i][j] for j in range(3)) + gp[i] - lap[i] / g.Re for i in range(3)]
    return torch.cat(U, 1), p, torch.cat(R, 1), E


def divergence(net, x, y, z, g):
    u, _, _, _ = fields(net, x, y, z, g, need_residual=False)
    return _g(u[:, 0:1], x) + _g(u[:, 1:2], y) + _g(u[:, 2:3], z)


SAMPLER = "orig"            # set from --sampler; "edge" added 2026-12-13


def sample_edge(n, g, gen, dev):
    """Sampler "edge" (2026-12-13).  Diagnostics on fresh points showed 85% of the loss within 0.01 of the lid AND 0.01
    of a side wall, a strip that holds 0.04% of the "orig" points.  Here x and z are, with probability 1/2 each,
    uniform or at distance 0.1 r^2 from a (random) side wall; the depth below the lid is uniform over D (25%),
    uniform in 0.3 (35%) or 0.3 r^3 (40%).  About 4% of the points fall in that strip."""
    r = lambda: torch.rand(n, 1, generator=gen, device=dev)
    def side(L):
        t = r() * L; dw = 0.1 * r() ** 2
        near = r() < 0.5; far_wall = r() < 0.5
        return torch.where(near, torch.where(far_wall, L - dw, dw), t)
    x, z = side(g.W), side(g.S)
    c = r(); d = torch.where(c < 0.25, r() * g.D, torch.where(c < 0.60, r() * 0.3, 0.3 * r() ** 3))
    return x, 1 - d, z


def sample(n, g, gen, dev, lid_frac=0.25, lid_band=0.3):
    """Uniform in the box, plus a share in the lid layer (1 - y < lid_band); the same set for every factor."""
    if SAMPLER == "edge":
        return sample_edge(n, g, gen, dev)
    x = torch.rand(n, 1, generator=gen, device=dev) * g.W
    z = torch.rand(n, 1, generator=gen, device=dev) * g.S
    y = g.y0 + torch.rand(n, 1, generator=gen, device=dev) * g.D
    k = int(n * lid_frac)
    y[:k] = 1 - torch.rand(k, 1, generator=gen, device=dev) * lid_band
    return x, y, z


def loss_on(net, x, y, z, g, chunk, backward=False):
    # Chunked mean of (R/E)^2.  With backward=True each chunk is back-propagated at once and its graph freed, so the
    # gradient (accumulated in .grad) is the same sum as before but GPU memory scales with the chunk, not with n.
    # Returns the detached loss.  (Before 2026-12-12 the chunk graphs were summed and kept until one backward.)
    tot = 0.0; n = x.shape[0]
    for i in range(0, n, chunk):
        xa, ya, za = (t[i:i + chunk].clone().requires_grad_(True) for t in (x, y, z))
        _, _, R, E = fields(net, xa, ya, za, g)
        lc = ((R / E) ** 2).sum() / n
        if backward: lc.backward()
        tot = tot + lc.detach()
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=float, default=5.0); ap.add_argument("--Re", type=float, required=True)
    ap.add_argument("--kind", default="tanh", choices=["poly", "polyscaled", "adf", "tanh"])
    ap.add_argument("--features", default="multiscale", choices=["multiscale", "raw"])
    ap.add_argument("--kappa", type=float, default=4.212)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=65536); ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--width", type=int, default=64); ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--soap-steps", type=int, default=10000); ap.add_argument("--soap-lr", type=float, default=2e-3)
    ap.add_argument("--soap-batch-every", type=int, default=50, help="fresh SOAP batch every k steps")
    ap.add_argument("--steps", type=int, default=10000, help="SSBroyden steps")
    ap.add_argument("--init", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--max-hours", type=float, default=1e9)
    ap.add_argument("--time-probe", action="store_true", help="time one loss+grad and exit")
    ap.add_argument("--sampler", default="orig", choices=["orig", "edge"])
    ap.add_argument("--ssb-m", type=int, default=50, help="SSBroyden memory; optimizer.py: must be >= number of steps")
    a = ap.parse_args()
    global SAMPLER; SAMPLER = a.sampler
    os.makedirs(a.out, exist_ok=True)
    rpath = os.path.join(a.out, "result.json")
    if os.path.exists(rpath):
        print("already done", rpath); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = Geom(D=a.D, Re=a.Re, kind=a.kind, kappa=a.kappa, features=a.features)
    torch.manual_seed(a.seed); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    net = MLP(n_inputs(g), a.width, a.depth).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)["model"])
    x, y, z = sample(a.n, g, gen, dev); xt, yt, zt = sample(a.n, g, gen, dev)
    L = lambda xx, yy, zz: loss_on(net, xx, yy, zz, g, a.chunk)
    LB = lambda xx, yy, zz: loss_on(net, xx, yy, zz, g, a.chunk, backward=True)
    if a.time_probe:
        for k in range(3):
            torch.cuda.synchronize() if dev == "cuda" else None; t0 = time.time()
            net.zero_grad(); l = LB(x, y, z)
            torch.cuda.synchronize() if dev == "cuda" else None
            print("loss+grad %d points: %.3f s  loss %.4e  peak mem %.1f GB" % (a.n, time.time() - t0, float(l),
                  torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0), flush=True)
        return
    t_start = time.time(); hist = []; stop = "completed"
    ck_soap = os.path.join(a.out, "weights_soap.pth")
    def save(path, extra=None):
        torch.save(dict(model=net.state_dict(), geom=g.to_dict(), args=vars(a), **(extra or {})), path + ".tmp")
        os.replace(path + ".tmp", path)
    if os.path.exists(ck_soap):
        net.load_state_dict(torch.load(ck_soap, map_location=dev, weights_only=False)["model"]); print("resumed after SOAP")
    else:
        from pytorch_optimizer.optimizer.soap import SOAP
        opt = SOAP(net.parameters(), lr=a.soap_lr, betas=(0.99, 0.999))
        gb = torch.Generator(device=dev); gb.manual_seed(a.seed * 1000003 + 500009)
        xb, yb, zb = x, y, z
        for k in range(a.soap_steps):
            if k % a.soap_batch_every == 0:
                xb, yb, zb = sample(a.n, g, gb, dev)
            opt.zero_grad(); l = LB(xb, yb, zb); opt.step(); lv = float(l)
            if not math.isfinite(lv): stop = "soap_nonfinite"; break
            if k % 200 == 0: hist.append(("soap", k, lv)); print("soap %d %.6e  %.1f min" % (k, lv, (time.time() - t_start) / 60), flush=True)
            if (time.time() - t_start) / 3600 > a.max_hours: stop = "time"; break
        if stop == "completed": save(ck_soap)
    if stop == "completed":
        from optimizer import SSBroydenLM
        opt = SSBroydenLM(net.parameters(), m=a.ssb_m, device=dev)
        def closure():
            return LB(x, y, z)
        # Stall guard (added 2026-12-08 after D5-adf job 54543978 sat at exactly 6.253276e-03 for 1100+ steps: the
        # Wolfe line search returned alpha = 0, so x and the L-memory never changed).  If the loss is unchanged for
        # 5 consecutive steps the SSBroyden memory is discarded (fresh optimizer, same weights); after 5 resets the
        # rung stops with "ssb_stalled".  Inactive unless a stall occurs, so non-stalling runs are unaffected.
        prev_lv, same, resets, reset_lv = None, 0, 0, float("inf")
        for k in range(a.steps):
            try:
                lv = float(opt.step(closure))
            except Exception as ex:
                stop = "ssb_error: %s" % str(ex)[:200]; break
            if not math.isfinite(lv): stop = "ssb_nonfinite"; break
            same = same + 1 if (prev_lv is not None and abs(lv - prev_lv) <= 1e-13 * abs(prev_lv)) else 0
            prev_lv = lv
            if same >= 5:
                if lv < 0.99 * reset_lv: resets = 0
                if resets >= 5: stop = "ssb_stalled"; break
                resets += 1; same = 0; reset_lv = lv; opt = SSBroydenLM(net.parameters(), m=a.ssb_m, device=dev)
                hist.append(("ssb_reset", k, lv)); print("ssb reset %d at step %d loss %.6e" % (resets, k, lv), flush=True)
            if k % 100 == 0:
                hist.append(("ssb", k, lv)); print("ssb %d %.6e  %.1f min" % (k, lv, (time.time() - t_start) / 60), flush=True)
                save(os.path.join(a.out, "weights_ssb.pth"), dict(k=k))
            if (time.time() - t_start) / 3600 > a.max_hours: stop = "time"; break
    l_tr = float(L(x, y, z).detach()); l_te = float(L(xt, yt, zt).detach())
    save(os.path.join(a.out, "weights.pth"))
    res = dict(args=vars(a), geom=g.to_dict(), stop=stop, loss=l_tr, test_loss=l_te, ratio=l_te / max(l_tr, 1e-300),
               hours=(time.time() - t_start) / 3600, history=hist)
    if stop in ("completed", "ssb_stalled"):   # stalled: 5 consecutive SSB resets each with <1% gain
        json.dump(res, open(rpath, "w"), indent=1)
    else:
        json.dump(res, open(os.path.join(a.out, "partial.json"), "w"), indent=1)
    print("RESULT", json.dumps({k: res[k] for k in ("stop", "loss", "test_loss", "ratio", "hours")}))


if __name__ == "__main__":
    main()
