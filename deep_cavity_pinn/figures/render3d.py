"""Small orthographic renderer (numpy/scipy only) for the three-dimensional figure: lit stream tubes and translucent lit iso-surfaces of the sampled fields.
usage: python render3d.py <vol npz> <lines npz> <out npz> <pixels per W>
Writes RGBA images (premultiplied over white is done by the figure script) for the PINN and the finite-volume solution. No solver, no network evaluation.
Coordinates: x along the lid, z across the span, y up."""
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates, gaussian_filter, label
from matplotlib import colormaps, colors
SPEED = colors.LinearSegmentedColormap.from_list("speed", ["#3b1f6b", "#3c54a4", "#2a88a8", "#3aa27a", "#c7a02c", "#e06a2b", "#b3202c"])   # log10(|u|/U) from -9 to 0, as in the film
colormaps.register(SPEED)
ELEV, AZ = 14., -58.
def cam(az=AZ, el=ELEV):
    e, a = np.radians(el), np.radians(az); c = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]); r = np.array([-np.sin(a), np.cos(a), 0.]); return r, np.cross(c, r), c   # right, up, towards the viewer; order (x, z, y)
def bounds(D, az=AZ):
    r, u, c = cam(az); K = np.array([[x, z, y] for x in (0, 1) for z in (0, 1) for y in (1 - D, 1)]); return (K @ r).min(), (K @ r).max(), (K @ u).min(), (K @ u).max()
def grid(D, ppw, az=AZ):
    s0, s1, t0, t1 = bounds(D, az); m = .03; return np.arange(s0 - m, s1 + m, 1 / ppw), np.arange(t1 + m, t0 - m, -1 / ppw)
def light(n, base, c, r, u, spec=.45, amb=.42):
    """n (…,3) unit normals facing the viewer, base (…,3) colours"""
    L = -.45 * r + .62 * u + .75 * c; L /= np.linalg.norm(L); H = L + c; H /= np.linalg.norm(H); F = .8 * r + .1 * u + .5 * c; F /= np.linalg.norm(F)
    d = np.clip(n @ L, 0, 1); f = np.clip(n @ F, 0, 1); s = np.clip(n @ H, 0, 1)**50; return np.clip(base * (amb + .62 * d + .16 * f)[..., None] + spec * s[..., None], 0, 1)
def tubes(P, val, cmap, S, T, rad, az=AZ):
    """depth buffer of tubes along polylines P (n, lines, 3) in (x, z, y); val gives the colour of every point"""
    r, u, c = cam(az); ppw = 1 / (S[1] - S[0]); Z = np.full((len(T), len(S)), -np.inf); N = np.zeros(Z.shape + (3,)); V = np.zeros(Z.shape); R = rad * ppw; k = int(np.ceil(R)) + 1
    for l in range(P.shape[1]):
        q = P[:, l]; q = q[np.isfinite(q).all(1)]; v = val[:len(q), l]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; keep = np.r_[True, np.diff(a) > 1e-9]; q, v, a = q[keep], v[keep], a[keep]
        if len(a) < 4: continue
        b = np.arange(0, a[-1], .35 * rad); tp = np.clip(np.minimum(b, a[-1] - b) / .3, .12, 1)**.7; q = np.stack([np.interp(b, a, q[:, i]) for i in range(3)], 1); v = np.interp(b, a, v); t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-30
        ps, pt, pl = (q @ r - S[0]) * ppw, (T[0] - q @ u) * ppw, q @ c
        for i in range(len(b)):
            j0, i0 = int(round(ps[i])), int(round(pt[i])); J0, J1, I0, I1 = max(j0 - k, 0), min(j0 + k + 1, len(S)), max(i0 - k, 0), min(i0 + k + 1, len(T))
            if J0 >= J1 or I0 >= I1: continue
            dx = (np.arange(J0, J1) - ps[i])[None] / (R * tp[i]); dy = -(np.arange(I0, I1) - pt[i])[:, None] / (R * tp[i]); w = 1 - dx**2 - dy**2; m = w > 0; w = np.sqrt(np.where(m, w, 0)); z = pl[i] + rad * tp[i] * w; m &= z > Z[I0:I1, J0:J1]
            if not m.any(): continue
            n = dx[..., None] * r + dy[..., None] * u + w[..., None] * c; n = n - (n @ t[i])[..., None] * t[i]; n /= np.linalg.norm(n, axis=-1)[..., None] + 1e-30
            Z[I0:I1, J0:J1][m] = z[m]; N[I0:I1, J0:J1][m] = n[m]; V[I0:I1, J0:J1][m] = v[i]
    m = np.isfinite(Z); rgb = np.zeros(Z.shape + (3,)); rgb[m] = light(N[m], colormaps[cmap](V[m])[:, :3], c, r, u)
    # depth darkening: pixels lying behind their neighbourhood get darker
    z = np.where(m, Z, 0.); g = gaussian_filter(z, 5 * R / 3) / np.maximum(gaussian_filter(m.astype(float), 5 * R / 3), 1e-6); rgb[m] *= (1 - .55 * np.clip((g - Z)[m] / .35, 0, 1))[:, None]
    return Z, rgb, m
def surfaces(Q, col, ax, S, T, levels, alphas, cmap, D, Ztube=None, az=AZ, step=.004, mask=None):
    """front-to-back composite of iso-surfaces of Q[z, y, x], coloured by col[z, y, x] in 0..1; returns RGBA in front of Ztube and behind it"""
    r, u, c = cam(az); xs, ys, zs = ax; sm = gaussian_filter(Q, .8); G = [np.gradient(sm, xs, axis=2), np.gradient(sm, zs, axis=0), np.gradient(sm, ys, axis=1)]; ix = [np.arange(len(a)) for a in (zs, ys, xs)]
    def smp(F, p, o=1): return map_coordinates(F, [np.interp(p[..., 1], zs, ix[0]), np.interp(p[..., 2], ys, ix[1]), np.interp(p[..., 0], xs, ix[2])], order=o, mode="nearest")
    out = np.zeros((len(T), len(S), 4)); SS = S[None, :, None] * r
    for i0 in range(0, len(T), 48):
        tt = T[i0:i0 + 48]; o = SS + tt[:, None, None] * u; lo, hi = np.full(o.shape[:2], -9.), np.full(o.shape[:2], 9.)
        for k, (a, b) in enumerate(((0, 1), (0, 1), (1 - D, ys[-1]))):
            l0, l1 = (a - o[..., k]) / c[k], (b - o[..., k]) / c[k]; lo = np.maximum(lo, np.minimum(l0, l1)); hi = np.minimum(hi, np.maximum(l0, l1))
        ok = hi > lo + 2 * step
        if not ok.any(): continue
        oo, h0, l0 = o[ok], hi[ok], lo[ok]
        if Ztube is not None: l0 = np.maximum(l0, Ztube[i0:i0 + 48][ok])
        rgb, A = np.zeros((len(oo), 3)), np.zeros(len(oo)); prev = None; n = int(np.ceil((h0 - l0).max() / step))
        for j in range(n + 1):
            lam = h0 - j * step; act = lam >= l0; v = smp(Q, oo + lam[:, None] * c)
            if prev is not None:
                for L, al in sorted(zip(levels, alphas)):
                    x = act & ((prev - L) * (v - L) < 0) & (A < .985)
                    if x.any():
                        w = (L - prev[x]) / (v[x] - prev[x]); p = oo[x] + (lam[x] + step * (1 - w))[:, None] * c; g = np.stack([smp(q, p) for q in G], -1); g /= np.linalg.norm(g, axis=1)[:, None] + 1e-30; g *= np.where(g @ c < 0, -1, 1)[:, None]
                        cc = light(g, colormaps[cmap](smp(col, p))[:, :3], c, r, u, spec=.35); rim = 1 - np.clip(g @ c, 0, 1); a = np.clip(al + (1 - al) * .75 * rim**3, 0, 1); rgb[x] += ((1 - A[x]) * a)[:, None] * cc; A[x] += (1 - A[x]) * a
            prev = v
        B = np.zeros(ok.shape + (4,)); B[ok] = np.c_[rgb, A]; out[i0:i0 + 48] = B
    return out
def fields(d, n):
    """rotation share q = |Omega|^2 / (|Omega|^2 + |S|^2) and spanwise share of the velocity, walls added at zero velocity"""
    xs, zs, ys = np.r_[0, d["xs"], 1], np.r_[0, d["zs"], 1], np.r_[1 - float(d["D"]), d["ys"]]; U = np.zeros((len(zs), len(ys), len(xs), 3)); U[1:-1, 1:, 1:-1] = d[n]
    J = np.stack([np.stack([np.gradient(U[..., i], xs, axis=2), np.gradient(U[..., i], ys, axis=1), np.gradient(U[..., i], zs, axis=0)], -1) for i in range(3)], -2); Sg, W = .5 * (J + np.swapaxes(J, -1, -2)), .5 * (J - np.swapaxes(J, -1, -2))
    s2, w2 = (Sg**2).sum((-1, -2)), (W**2).sum((-1, -2)); q = w2 / np.maximum(w2 + s2, 1e-300); sp = np.linalg.norm(U, axis=-1); share = np.where(sp > 0, U[..., 2] / np.maximum(sp, 1e-300), 0); return (xs, ys, zs), q, share, sp, W[..., 1, 0]
def down(a, k): return a[:a.shape[0] // k * k, :a.shape[1] // k * k].reshape(a.shape[0] // k, k, a.shape[1] // k, k, -1).mean((1, 3))
def clean(q, ax, L=.53, vmin=1e-4):
    """drop the pieces of q > L smaller than vmin W^3 (slivers in the first cells along the floor edges)"""
    xs, ys, zs = ax; dV = np.gradient(zs)[:, None, None] * np.gradient(ys)[None, :, None] * np.gradient(xs)[None, None, :]; lb, k = label(q > L); v = np.bincount(lb.ravel(), dV.ravel()); small = np.isin(lb, np.nonzero(v < vmin)[0]) & (lb > 0); return np.where(small, L - .03, q)
def job(a):
    vol, lin, n, ppw, what, part, parts = a; d = np.load(vol); D = float(d["D"]); S, T = grid(D, ppw); ax, q, share, sp, w = fields(d, n)
    if what == "tubes":
        P = np.load(lin)[n + "_p"].astype(float); U = np.zeros((len(ax[2]), len(ax[1]) + 1, len(ax[0]))); U[:, :-1] = sp; U[1:-1, -1, 1:-1] = 1; f = RegularGridInterpolator((ax[2], np.r_[ax[1], 1.], ax[0]), U)
        v = np.clip(1 + np.log10(np.maximum(f(np.clip(P[..., ::-1], [0, 1 - D, 0], 1)), 1e-12)) / 9, 0, 1); Z, rgb, m = tubes(P[..., [0, 2, 1]], v, "speed", S, T, RAD); return np.dstack([rgb * m[..., None], m])
    T = np.array_split(T, parts)[part]; return surfaces(clean(q, ax), np.clip(.5 + share, 0, 1), ax, S, T, LEVELS, ALPHAS, "RdBu_r", D)
RAD, LEVELS, ALPHAS = .011, (.53, .66), (.2, .96)
if __name__ == "__main__":
    vol, lin, out = sys.argv[1:4]; ppw = 2 * int(sys.argv[4]); W = int(sys.argv[5]); K = [(n, "tubes", 0, 1) for n in ("pinn", "of")] + [(n, "cores", i, W) for n in ("pinn", "of") for i in range(W)]
    with ProcessPoolExecutor(W) as ex: R = list(ex.map(job, [(vol, lin, n, ppw, w, i, m) for n, w, i, m in K]))
    I = {"tubes_pinn": R[0], "tubes_of": R[1], "cores_pinn": np.concatenate(R[2:2 + W]), "cores_of": np.concatenate(R[2 + W:])}
    np.savez_compressed(out, **{k: (np.clip(down(v, 2), 0, 1) * 255).round().astype(np.uint8) for k, v in I.items()}); print("RENDER_DONE", {k: v.shape for k, v in I.items()})
