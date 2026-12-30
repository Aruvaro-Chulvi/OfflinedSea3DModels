"""
hollowkit — things of sheet metal that can be looked into and entered: subway cars, armoured vehicles, a helicopter, undersea houses (needs numpy).

    sheet(fn, us, vs, keep, t, col)      a plate of thickness t bent along fn(u, v) -> points, open where keep(u, v) is False
    hull(points, col)                    the convex solid round some points, flat faces
    track(wheels, w, pitch)              a caterpillar track, link by link, round its wheels
    subway_car, chieftain, scorpion, ferret, duster, m113, lorry, cobra   the machines; z forward, y up, standing on y = 0
Author: Álvaro C. Chulvi (with AI assistance). MIT.
"""
import math

import numpy as np

from meshkit import Mesh, box, cyl, lathe as lathe_, tube, fbm, sstep
from stonekit import sculpt, limb, ball, slab, blend, cut, both as union, tint
from wreckkit import refine
from yardkit import keep as join

P2 = math.pi / 2
C = dict(red=(0.4, 0.12, 0.09), roof=(0.36, 0.35, 0.33), inside=(0.42, 0.4, 0.34), dark=(0.1, 0.1, 0.1), steel=(0.33, 0.33, 0.32), sand=(0.52, 0.45, 0.32), olive=(0.29, 0.31, 0.2), rubber=(0.085, 0.085, 0.085), glass=(0.12, 0.15, 0.17), white=(0.7, 0.7, 0.67), yellow=(0.68, 0.5, 0.12), conc=(0.55, 0.53, 0.48))


def lathe(prof, col, seg=16, **k):
    """meshkit's lathe, its faces always outwards whichever way the outline runs."""
    m = lathe_(prof, col, seg=seg, **k); a = m.v[m.f] - m.v.mean(0); return m if np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum() > 0 else Mesh(m.v, m.f[:, ::-1], m.c)


def crease(m, deg=32):
    """Split the vertices where faces meet at a sharp edge, so that edges look sharp and curves smooth."""
    a, b, c = (m.v[m.f[:, i]] for i in range(3)); n = np.cross(b - a, c - a); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; co = math.cos(math.radians(deg)); at = [[] for _ in range(len(m.v))]; f = m.f.copy(); V, K = list(m.v), list(m.c)
    for i, t in enumerate(m.f):
        for k in range(3): at[t[k]].append((i, k))
    for v, L in enumerate(at):
        G = []
        for i, k in L:
            for g in G:
                if n[i] @ g[0] > co: g[1].append((i, k)); break
            else: G.append([n[i], [(i, k)]])
        for g in G[1:]:
            V.append(m.v[v]); K.append(m.c[v])
            for i, k in g[1]: f[i, k] = len(V) - 1
    return Mesh(np.array(V), f, np.array(K))


def sheet(fn, us, vs, keep=None, t=0.03, col=C["steel"], inner=None, deg=32):
    """fn(u, v) (arrays) -> n×3. The plate has its thickness towards -(dP/du × dP/dv)."""
    us, vs = np.unique(np.round(us, 4)), np.unique(np.round(vs, 4)); nu, nv = len(us), len(vs); U, V = (q.ravel() for q in np.meshgrid(us, vs, indexing="ij")); e = 1e-3; P = fn(U, V); du, dv = fn(U + e, V) - fn(U - e, V), fn(U, V + e) - fn(U, V - e); N = np.cross(du, dv); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    A, B = (q.ravel() for q in np.meshgrid((us[1:] + us[:-1]) / 2, (vs[1:] + vs[:-1]) / 2, indexing="ij")); K = (np.ones(len(A), bool) if keep is None else keep(A, B)).reshape(nu - 1, nv - 1); m = nu * nv; id_ = lambda i, j: i * nv + j; F = []; i, j = np.nonzero(K); a, b, c, d = id_(i, j), id_(i + 1, j), id_(i + 1, j + 1), id_(i, j + 1)
    F += [np.stack(q, 1) for q in ((a, b, c), (a, c, d), (a + m, c + m, b + m), (a + m, d + m, c + m))]; pad = np.zeros((nu + 1, nv + 1), bool); pad[1:-1, 1:-1] = K
    for di, dj, p, q in ((-1, 0, d, a), (1, 0, b, c), (0, -1, a, b), (0, 1, c, d)):
        s = ~pad[i + 1 + di, j + 1 + dj]; p, q = p[s], q[s]; F += [np.stack([q, p, p + m], 1), np.stack([q, p + m, q + m], 1)]
    f = np.vstack(F); v = np.vstack([P, P - N * t]); k = np.vstack([np.tile(np.array(col, float), (m, 1)), np.tile(np.array(inner or np.array(col) * 0.7, float), (m, 1))]); used, inv = np.unique(f, return_inverse=True); return crease(Mesh(v[used], inv.reshape(-1, 3), k[used]), deg)


def steps(a, b, d): return np.linspace(a, b, max(2, int(math.ceil((b - a) / d)) + 1))


def path(pts):
    """-> (length, fn(u) -> x, y) along a polyline."""
    p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return s, lambda u: (np.interp(u, s, p[:, 0]) + (np.minimum(u, 0) + np.maximum(u - s[-1], 0)) * 0, np.interp(u, s, p[:, 1]))


def hull(pts, col, fine=0.6, deg=20):
    p = np.unique(np.round(np.array(pts, float), 4), axis=0); n = len(p); c = p.mean(0); F, seen = [], []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                q = np.cross(p[j] - p[i], p[k] - p[i]); l = np.linalg.norm(q)
                if l < 1e-9: continue
                q /= l; d = (p - p[i]) @ q
                if d.max() > 1e-4 and d.min() < -1e-4: continue
                if d.max() > 1e-4: q = -q
                w = q @ p[i]
                if any(q @ a > 0.99999 and abs(w - b) < 1e-3 for a, b in seen): continue
                seen.append((q, w)); on = np.nonzero(np.abs(p @ q - w) < 1e-3)[0]; m = p[on].mean(0); a = p[on[0]] - m; a /= np.linalg.norm(a); b = np.cross(q, a); o = on[np.argsort(np.arctan2((p[on] - m) @ b, (p[on] - m) @ a))]; F.append((p[o], [(0, g, g + 1) for g in range(1, len(o) - 1)]))
    return refine(join([Mesh(v, f, col) for v, f in F]), fine)


def mirror(pts): return [(e * x, y, z) for x, y, z in pts for e in (-1, 1)]
def rod(a, b, r, col, seg=8, r2=None):
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); m = cyl(r, r if r2 is None else r2, L, col, seg=seg); u = d / L; return m.R(math.acos(np.clip(u[1], -1, 1)), 0, 0).R(0, math.atan2(u[0], u[2]), 0).T(*a)
def bar(a, b, w, h, col): a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d); return box(w, h, L, col).T(0, -h / 2, 0).R(-math.asin(d[1] / L), 0, 0).R(0, math.atan2(d[0], d[2]), 0).T(*((a + b) / 2))
def disc(r, h, col, seg=18): return lathe([(0, h), (r * 0.94, h), (r, h * 0.8), (r, 0), (0, 0)], col, seg=seg)


def wheel(r, w, col, tyre=0.12, seg=20, bolts=0):
    """A wheel on the x axis, its outside towards +x: rubber, a dished disc, a hub."""
    k = np.array(col) * 0.9; P = [lathe([(r - tyre, -w / 2), (r * 0.985, -w / 2), (r, -w * 0.36), (r, w * 0.36), (r * 0.985, w / 2), (r - tyre, w / 2)], C["rubber"], seg=seg), lathe([(0, w * 0.52), (r * 0.18, w * 0.52), (r * 0.2, w * 0.3), (r * 0.36, w * 0.16), ((r - tyre) * 0.9, w * 0.3), (r - tyre, w / 2), (r - tyre, -w / 2), ((r - tyre) * 0.8, -w * 0.1), (0, -w * 0.1)], tuple(k), seg=seg)]
    P += [cyl(r * 0.035, r * 0.035, w * 0.08, tuple(k * 0.7), seg=5).T(r * 0.28 * math.cos(a), w * 0.2, r * 0.28 * math.sin(a)) for a in np.arange(bolts) * 6.283 / max(1, bolts)]; return join(P).R(0, 0, -P2)


def track(wheels, w, pitch, x, col=(0.15, 0.13, 0.11), sag=()):
    """wheels: [(z, y, r)] that the track goes round; the links are plates with their cleats and guide horns."""
    a = np.linspace(0, 2 * math.pi, 40, endpoint=False); p = np.vstack([np.c_[z + r * np.cos(a), y + r * np.sin(a)] for z, y, r in wheels]); p = p[np.lexsort((p[:, 1], p[:, 0]))]; h = []
    for s in (p, p[::-1]):
        l = []
        for q in s:
            while len(l) > 1 and np.cross(l[-1] - l[-2], q - l[-2]) <= 0: l.pop()
            l.append(q)
        h += l[:-1]
    h = np.array(h + [h[0]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; n = round(s[-1] / pitch); u = np.arange(n + 1) / n * s[-1]; z, y = np.interp(u, s, h[:, 0]), np.interp(u, s, h[:, 1]); top = y > np.percentile(y, 60); y = y - np.where(top, 0.035 * (1 - np.cos(z * 6)), 0); P = []
    for i in range(n):
        d = np.array([z[i + 1] - z[i], y[i + 1] - y[i]]); t = math.atan2(d[1], d[0]); l = join([box(w, 0.05, pitch * 0.86, col).T(0, -0.05, 0), box(w * 0.94, 0.035, pitch * 0.22, tuple(np.array(col) * 1.25)).T(0, -0.085, 0), box(0.05, 0.08, pitch * 0.4, col)]); P.append(l.R(-t, 0, 0).T(x, (y[i] + y[i + 1]) / 2, (z[i] + z[i + 1]) / 2))
    return P


def gear(road, r, y, w, drive, idler, x, pitch=0.16, col=C["sand"], rollers=(), tw=0.6, double=False):
    """The running gear of one side and the other: road wheels, sprocket with its teeth, idler, rollers, track."""
    P = []
    for e in (-1, 1):
        for z in road: P += [flip(wheel(r, w, col, bolts=8), e).T(e * (x + 0.02), y, z)]
        dz, dy, dr = drive; sp = join([disc(dr * 0.82, 0.08, tuple(np.array(col) * 0.8))] + [box(0.09, 0.07, 0.13, (0.2, 0.18, 0.16)).T(0, 0, dr * 0.84).R(0, a, 0) for a in np.arange(11) * 6.283 / 11] + [disc(dr * 0.4, 0.16, col, 12)]).R(0, 0, -P2 * e); P += [sp.T(e * (x + 0.1), dy, dz), flip(wheel(idler[2] - 0.02, w * 0.8, col, 0.05), e).T(e * x, idler[1], idler[0])] + [flip(wheel(q[2], w * 0.6, col, 0.03, 12), e).T(e * x, q[1], q[0]) for q in rollers]
        k = 0.05; P += track([(z, y, r + k) for z in (min(road), max(road))] + [(dz, dy, dr + k), (idler[0], idler[1], idler[2] + k)] + [(q[0], q[1], q[2] + k) for q in rollers], tw, pitch, e * x)
        P += [bar((e * (x - tw / 2 - 0.1), y + 0.12, z + 0.35), (e * (x - tw / 2 - 0.1), y, z), 0.08, 0.1, tuple(np.array(col) * 0.7)) for z in road]
    return P


def flip(m, e): return m if e > 0 else Mesh(m.v * [-1, 1, 1], m.f[:, ::-1], m.c.copy())
def flipped(m, e): return m if e > 0 else Mesh(m.v, m.f[:, ::-1], m.c)


def hatch(r, col, open_=1.9, yaw=0.0, seg=18):
    """A round hatch: its ring, the dark inside, the lid thrown back."""
    return join([lathe([(r + 0.05, 0), (r + 0.05, 0.06), (r, 0.06), (r, -0.02)], col, seg=seg), disc(r, 0.012, (0.03, 0.03, 0.03), seg), disc(r, 0.05, col, seg).T(0, 0, r).R(-open_, 0, 0).T(0, 0.06, -r)]).R(0, yaw, 0)
def lamp(r=0.09, col=C["dark"]): return join([lathe([(0, 0), (r * 0.7, 0.02), (r, 0.1), (r * 1.05, 0.14), (r * 0.95, 0.14), (r * 0.9, 0.11)], col, seg=12), disc(r * 0.9, 0.105, C["glass"], 12)]).R(P2, 0, 0)
def grille(w, l, n, col): return join([box(w, 0.05, l * 0.5 / n, tuple(np.array(col) * 0.85)).R(0.5, 0, 0).T(0, 0, -l / 2 + l * (i + 0.5) / n) for i in range(n)] + [box(w, 0.012, l, (0.03, 0.03, 0.03))] + [box(0.05, 0.07, l, col).T(e * w / 2, 0, 0) for e in (-1, 1)])
def cable(p, r=0.018, col=(0.2, 0.18, 0.16)): return tube(p, r, col, seg=5)
def box_(w, h, d, col, x, y, z, ry=0.0): return refine(box(w, h, d, col), 0.7).R(0, ry, 0).T(x, y, z)


# ── The machines ─────────────────────────────────────────────────────────────
def subway_car(seed=1, state=0, fine=True):
    """A stripped car of the New York subway, 15.5 m: doors, windows and wheels gone. state 0 whole, 1 holed and sagging, 2 the roof fallen in; fine=False is lighter, for the distance."""
    r = np.random.default_rng(seed); W, L, H = 1.32, 15.5, 2.62; arc = [(W * math.cos(a), H + 0.42 * math.sin(a)) for a in np.linspace(0, math.pi, 13)]; s, at = path([(W, 0.3), (W, H)] + arc[1:-1] + [(-W, H), (-W, 0.3)]); S = s[-1]; side = H - 0.3
    doors = [(z - 0.64, z + 0.64) for z in (-5.35, 0.0, 5.35)] if seed % 2 else [(z - 0.62, z + 0.62) for z in (-5.6, -1.9, 1.9, 5.6)]; win = []
    for a, b in zip([-L / 2 + 0.35] + [d[1] + 0.35 for d in doors], [d[0] - 0.35 for d in doors] + [L / 2 - 0.35]):
        n = max(0, round((b - a) / 1.15)); win += [(a + (b - a) * (i + 0.1) / n, a + (b - a) * (i + 0.9) / n) for i in range(n)] if b - a > 0.6 else []
    H_ = [(0.05, 1.98, *d) for d in doors] + [(0.98, 1.78, *w) for w in win]
    def ok(u, z):
        k = np.ones(len(u), bool); q = np.where(u > S / 2, S - u, u)
        for a, b, c, d in H_: k &= ~((q > a) & (q < b) & (z > c) & (z < d))
        if state: h = fbm(np.c_[u * 1.3, z, 0 * u], 0.55, seed, 4); k &= h > (0.36 if state == 1 else 0.4)
        if state == 2: k &= ~((np.abs(u - S / 2) < 1.25 + 0.5 * np.sin(z * 1.7)) & (z > -5.6 + 1.5 * r.random()) & (z < 4.4))
        return k
    us = np.r_[s, 0.05, 0.98, 1.78, 1.98, S - np.array([0.05, 0.98, 1.78, 1.98]), steps(0, S, 0.42 if fine else 1.2)]; zs = np.r_[[e for h in H_ for e in h[2:]], steps(-L / 2, L / 2, 0.45 if fine else 1.4)]; f = lambda u, z: np.c_[at(u)[0], at(u)[1], z]
    P = [sheet(f, us, zs, ok, 0.045, C["red"], C["inside"])]; roof = P[0].v[:, 1] > H + 0.05; P[0].c[roof & (P[0].c[:, 0] < 0.41)] = C["roof"]
    for e in (-1, 1):                                                  # the ends: a door and two windows
        g = lambda x, y, e=e: np.c_[x, np.minimum(y, H + 0.42 * np.sqrt(np.clip(1 - (x / W) ** 2, 0, 1))), np.full(len(x), e * L / 2)]; k = lambda x, y: ~((np.abs(x) < 0.4) & (y > 0.4) & (y < 2.4)) & ~((np.abs(np.abs(x) - 0.88) < 0.27) & (y > 1.35) & (y < 2.1)); m = sheet(g, np.r_[steps(-W, W, 0.33), -1.15, -0.61, -0.4, 0.4, 0.61, 1.15], np.r_[steps(0.3, 3.04, 0.35), 0.4, 1.35, 2.1, 2.4], k, 0.05 * e, C["red"], C["inside"]); P += [flipped(m, e), box(2.2, 0.16, 0.2, C["dark"]).T(0, 0.12, e * (L / 2 + 0.08)), box(2.2, 0.05, 0.24, C["dark"]).T(0, 0.33, e * (L / 2 + 0.08)), box(0.35, 0.3, 0.7, C["dark"]).T(0, -0.05, e * (L / 2 + 0.1))]
        P += [rod((q, 0.6, e * (L / 2 + 0.07)), (q, 2.2, e * (L / 2 + 0.07)), 0.018, C["steel"], 5) for q in (-0.52, 0.52, -1.26, 1.26)]
    fl = lambda x, z: np.c_[x, 0.34 + 0 * x, z]; hole = lambda x, z: fbm(np.c_[x, 0 * x, z], 0.7, seed + 5, 4) > (0.27, 0.36, 0.4)[state]; P.append(flipped(sheet(fl, steps(-W + 0.05, W - 0.05, 0.32 if fine else 0.7), steps(-L / 2, L / 2, 0.4 if fine else 1.0), hole, -0.05, C["steel"], C["dark"]), -1))
    P += [bar((x, 0.17, -L / 2 + 0.2), (x, 0.17, L / 2 - 0.2), 0.12, 0.26, C["dark"]) for x in (-1.2, -0.35, 0.35, 1.2)] + [box(2.4, 0.14, 0.1, C["dark"]).T(0, 0.14, z) for z in np.arange(-7, 7.1, 1.0)] + [disc(0.5, 0.14, C["dark"]).T(0, -0.02, z) for z in (-5.1, 5.1)] + [box(0.7, 0.4, l, C["dark"]).T(x, -0.28, z) for x, z, l in ((-0.75, -1.6, 1.5), (0.75, 1.2, 2.0), (-0.7, 2.1, 0.8))]
    if not fine: return tint(join(P), 0.5, 0.9, seed)
    for z in np.arange(-7.2, 7.3, 1.2):                                # the bows of the roof and the posts
        if state != 2 or z < -5.5 or z > 4.4 or r.random() < 0.55: P.append(tube([(x * 0.94, y - 0.07, z) for x, y in [(W, 1.95)] + arc[::2] + [(-W, 1.95)]], 0.035, C["inside"], seg=4))
    if state != 2: P += [box(0.34, 0.05, L - 0.8, C["white"]).T(e * 0.55, H + 0.27, 0) for e in (-1, 1)] + [disc(0.24, 0.09, C["dark"], 14).R(math.pi, 0, 0).T(0, H + 0.36, z) for z in (-4.5, -1.5, 1.5, 4.5)]
    P += [rod((x, 0.38, z), (x, H + 0.3, z), 0.02, C["steel"], 6) for z in (-3.6, 3.7) for x in (-0.5, 0.5) if state < 2] + [box(0.5, 0.16, 2.1, C["inside"]).T(e * 1.02, 0.62, z) for e, z in ((-1, -3.7), (1, 3.7)) if state == 0]
    for e in (-1, 1): P += [bar((e * (W + 0.02), y, a), (e * (W + 0.02), y, b), 0.03, 0.05, tuple(np.array(C["red"]) * 0.85)) for y in (1.2,) for a, b in zip([-L / 2] + [d[1] for d in doors], [d[0] for d in doors] + [L / 2])] + [bar((e * (W + 0.03), 2.36, d[0] - 0.1), (e * (W + 0.03), 2.36, d[1] + 0.1), 0.06, 0.04, C["roof"]) for d in doors] + [bar((e * (W - 0.04), H + 0.12, -L / 2), (e * (W - 0.04), H + 0.12, L / 2), 0.07, 0.03, C["roof"])]
    if state < 2: P += [box(0.6, 0.16, 0.9, C["roof"]).T(0, H + 0.4, z) for z in (-6, -3, 0, 3, 6)]
    m = join(P); y = m.v[:, 1]; z = m.v[:, 2]
    if state: q = np.clip(1 - ((z - 1.2) / 5.5) ** 2, 0, 1) * sstep(0.9, 2.7, y); m.v[:, 1] -= q * (0.55 if state == 1 else 0.3) * (0.7 + 0.5 * np.sin(z)); m.v[:, 0] += q * 0.28 * (1 if seed % 2 else -1); m.v[:, 0] *= 1 + 0.05 * q
    m.v += 0.05 * (np.c_[[fbm(m.v, 0.35, seed + i, 2) for i in range(3)]].T - 0.5); return tint(m, 0.5, 0.9, seed)


def chieftain(col=C["sand"], yaw=0.0, elev=0.06):
    d = tuple(np.array(col) * 0.72); P = gear((-2.35, -1.45, -0.55, 0.35, 1.25, 2.15), 0.4, 0.46, 0.44, (-3.15, 0.74, 0.34), (3.1, 0.7, 0.3), 1.42, col=col, rollers=((-1.5, 1.0, 0.12), (0.4, 1.0, 0.12), (1.9, 0.98, 0.12)), tw=0.61)
    P += [hull(mirror([(1.0, 0.5, 2.9), (1.0, 0.45, -3.1), (1.0, 0.95, 3.5), (1.0, 1.35, 2.3), (1.05, 1.3, -3.4), (1.0, 0.8, -3.5)]), col), hull(mirror([(1.65, 1.12, 2.2), (1.65, 1.12, -3.3), (1.65, 1.42, 1.7), (1.65, 1.45, -3.2), (0.9, 1.42, 2.1)]), col), hull(mirror([(0.95, 1.4, -0.6), (0.95, 1.62, -1.0), (0.95, 1.62, -3.1), (0.9, 1.35, -3.45)]), col)]
    for e in (-1, 1):
        P += [box_(0.03, 0.52, l, col, e * 1.77, 0.86, z) for z, l in ((-2.3, 1.7), (-0.5, 1.75), (1.3, 1.7))] + [box_(0.62, 0.035, 0.95, col, e * 1.42, 1.16, 2.75), box_(0.6, 0.32, 1.5, col, e * 1.4, 1.44, -2.3), box_(0.6, 0.26, 0.9, col, e * 1.4, 1.44, -0.9), lamp().T(e * 1.15, 1.3, 2.62), lamp(0.06).T(e * 0.95, 1.3, 2.66), cyl(0.12, 0.12, 0.9, d, seg=10).R(P2, 0, 0).T(e * 0.62, 1.25, -3.95)] + [tube([(e * 0.7, 0.86, 3.38), (e * 0.7, 0.9, 3.62), (e * 0.55, 0.9, 3.62), (e * 0.55, 0.86, 3.38)], 0.035, d, seg=6)]
    P += [grille(0.85, 1.4, 11, col).T(e * 0.47, 1.63, -2.2) for e in (-1, 1)] + [hatch(0.26, col, 1.5, 1.5).T(0, 1.42, 1.62), cable([(-1.5, 1.72, -2.9), (-0.6, 1.68, -1.2), (0.3, 1.66, -1.15), (1.5, 1.72, -1.4)])]
    T = [hull(mirror([(0.3, 0.02, 2.05), (0.16, 0.4, 2.1), (1.12, 0.05, 1.0), (1.2, 0.05, -0.9), (0.95, 0.66, -0.2), (0.95, 0.66, -1.0), (1.05, 0.1, -1.7), (0.95, 0.55, -1.75), (0.45, 0.62, 0.55), (1.28, 0.28, 0.1), (1.28, 0.28, -1.0)]), col, 0.4), cyl(1.12, 1.12, 0.1, d, seg=28).T(0, -0.07, -0.2)]
    g = [cyl(0.115, 0.11, 6.0, col, seg=16), cyl(0.15, 0.15, 1.5, col, seg=16).T(0, 0.15, 0), cyl(0.145, 0.145, 1.1, col, seg=16).T(0, 1.75, 0), cyl(0.17, 0.17, 0.75, col, seg=16).T(0, 2.95, 0), cyl(0.14, 0.14, 1.2, col, seg=16).T(0, 3.8, 0), cyl(0.13, 0.13, 0.7, col, seg=16).T(0, 5.1, 0), lathe([(0.065, 0), (0.065, -0.4), (0, -0.4)], (0.03, 0.03, 0.03), seg=12).T(0, 6.01, 0), cyl(0.045, 0.045, 0.16, d, seg=6).T(0, 5.85, 0.14)] + [cyl(0.155, 0.155, 0.04, d, seg=16).T(0, y, 0) for y in (0.5, 1.2, 2.0, 2.6, 4.1, 4.7)]; T.append(join(g).R(P2 - elev, 0, 0).T(0, 0.28, 1.95))
    T += [lathe([(0.44, 0), (0.42, 0.16), (0.34, 0.24), (0.3, 0.24)], col, seg=20).T(0.48, 0.63, -0.55), hatch(0.29, col, 2.0, 0.3).T(0.48, 0.86, -0.55), hatch(0.28, col, 1.7, -0.6).T(-0.48, 0.66, -0.5), box_(0.62, 0.55, 0.62, col, -1.45, 0.12, -0.3), box_(0.02, 0.4, 0.45, C["glass"], -1.77, 0.2, -0.3), box_(1.9, 0.42, 0.55, col, 0, 0.12, -2.05), box_(0.5, 0.36, 1.1, col, 1.35, 0.12, -1.1), rod((0.48, 1.1, -0.3), (0.52, 1.18, 0.6), 0.022, C["dark"], 6), box_(0.1, 0.13, 0.35, C["dark"], 0.48, 1.03, -0.45)] + [box_(0.16, 0.1, 0.12, C["glass"], 0.48 + 0.38 * math.sin(a), 0.78, -0.55 + 0.38 * math.cos(a), a) for a in np.arange(9) * 0.7] + [rod((e * (0.9 + 0.05 * i), 0.42, 1.0 - 0.13 * i), (e * (1.1 + 0.07 * i), 0.62, 1.22 - 0.1 * i), 0.045, d, 8) for e in (-1, 1) for i in range(6)]
    return tint(join(P + [join(T).R(0, yaw, 0).T(0, 1.5, -0.1)]), 0.35, 1.2)


def cvrt(kind="scorpion", col=C["sand"], yaw=0.0):
    """The small tracked family: "scorpion" with its 76 mm gun, "samaritan" the ambulance, its rear door open."""
    d = tuple(np.array(col) * 0.72); P = gear((-1.55, -0.85, -0.15, 0.55, 1.25), 0.29, 0.34, 0.3, (1.95, 0.62, 0.24), (-2.05, 0.5, 0.2), 0.88, 0.115, col, tw=0.43); hi = 1.36 if kind == "scorpion" else 1.36
    P += [hull(mirror([(0.62, 0.36, 1.9), (0.62, 0.34, -2.0), (0.62, 0.75, 2.35), (0.62, 1.1, 1.6), (0.62, 1.1, -2.3), (0.62, 0.6, -2.3)]), col), hull(mirror([(1.06, 0.8, 1.7), (1.06, 0.8, -2.2), (0.95, hi, 0.75), (0.95, hi, -2.2), (0.6, 0.85, 2.3)]), col), hatch(0.24, col, 1.6, 1.2).T(-0.42, hi - 0.02, 0.45), grille(0.7, 0.9, 8, col).R(0.47, 0, 0).T(0.35, 1.18, 1.35)] + [lamp().T(e * 0.85, 1.05, 1.85) for e in (-1, 1)] + [cable([(-0.9, 1.0, 1.9), (0, 1.05, 2.05), (0.9, 1.0, 1.9)], 0.015), tube([(1.0, 1.1, 1.3), (1.14, 1.2, 0.9), (1.14, 1.22, -0.3)], 0.06, d, seg=8)]
    if kind == "scorpion":
        T = [hull(mirror([(0.75, 0, 0.7), (0.9, 0, -0.5), (0.55, 0.0, -1.1), (0.4, 0.5, 0.65), (0.72, 0.55, -0.1), (0.6, 0.55, -0.9), (0.3, 0.05, 1.0), (0.3, 0.35, 1.0)]), col), join([cyl(0.075, 0.06, 2.1, col, seg=14), cyl(0.12, 0.1, 0.5, col, seg=14), lathe([(0.035, 0), (0.035, -0.25), (0, -0.25)], (0.03,) * 3, seg=10).T(0, 2.11, 0)]).R(P2 - 0.05, 0, 0).T(0, 0.22, 0.9), hatch(0.24, col, 1.9).T(0.36, 0.54, -0.35), hatch(0.24, col, 1.6, 0.5).T(-0.36, 0.54, -0.35), box_(0.24, 0.24, 0.3, col, 0.5, 0.42, 0.4), box_(1.1, 0.35, 0.35, col, 0, 0.08, -1.2)] + [rod((e * (0.62 + 0.05 * i), 0.3, 0.75 - 0.1 * i), (e * (0.78 + 0.05 * i), 0.44, 0.92 - 0.1 * i), 0.04, d, 8) for e in (-1, 1) for i in range(3)]; P.append(join(T).R(0, yaw, 0).T(0, hi, -0.55))
    else:                                                              # the tall hollow body of the ambulance
        s, at = path([(1.0, 1.3), (0.9, 2.1), (-0.9, 2.1), (-1.0, 1.3)]); P += [sheet(lambda u, z: np.c_[at(u)[0], at(u)[1], z], np.r_[s, steps(0, s[-1], 0.4)], steps(-2.25, 0.4, 0.4), None, 0.04, col, C["inside"]), sheet(lambda x, y: np.c_[x, y, 0.4 + (2.1 - y) * 0.35], steps(-0.95, 0.95, 0.4), steps(1.3, 2.1, 0.4), None, 0.04, col), box(0.5, 0.05, 1.7, C["white"]).T(0.6, 1.5, -1.3), box(0.5, 0.05, 1.7, C["white"]).T(-0.6, 1.5, -1.3), box(0.9, 1.0, 0.05, col).T(0.45, 0, 0).R(0, 1.9, 0).T(0.45, 1.05, -2.28)]
        for e in (-1, 1): a = np.linspace(-1.25, 1.25, 12); o = np.c_[-0.32 * np.cos(a), 0.32 * np.sin(a)]; i = np.c_[0.1 - 0.29 * np.cos(a * 1.05), 0.3 * np.sin(a)]; v = np.vstack([o, i]); f = [q for k in range(11) for q in ((k, k + 1, 12 + k), (k + 1, 13 + k, 12 + k))]; w = np.c_[np.full(24, e * 0.978 - 0.0 * v[:, 1]) - e * 0.1 * (v[:, 1] / 0.8), v[:, 1] + 1.7, -0.9 + v[:, 0]]; m = Mesh(w, f, (0.55, 0.1, 0.08)); P += [m, Mesh(m.v.copy(), m.f[:, ::-1], m.c.copy())]
    return tint(join(P), 0.35, 1.4)


def tyre(R, w, col, seg=22):
    """A tyre with blocks of tread on its rim, on the x axis, its outside towards +x."""
    t = R * 0.32; P = [lathe([(R - t, -w * 0.38), (R - t * 0.55, -w / 2), (R - t * 0.12, -w * 0.46), (R - 0.02, -w * 0.32), (R - 0.02, w * 0.32), (R - t * 0.12, w * 0.46), (R - t * 0.55, w / 2), (R - t, w * 0.38)], C["rubber"], seg=seg), lathe([(0, w * 0.2), (R * 0.2, w * 0.2), (R * 0.22, w * 0.02), (R * 0.52, w * 0.08), (R - t, w * 0.4), (R - t, -w * 0.4), (0, -w * 0.3)], col, seg=seg)]
    return join([q.R(0, 0, -P2) for q in P] + [box(w * 0.4, 0.05, R * 0.13, C["rubber"]).R(0, 0.35 * s, 0).T(s * w * 0.21, R - 0.05, 0).R(a + 0.1 * s, 0, 0) for a in np.arange(20) * 6.283 / 20 for s in (-1, 1)])


def pair(m): return [m, Mesh(m.v * [-1, 1, 1], m.f[:, ::-1], m.c.copy())]


def ferret(col=C["sand"], yaw=0.0):
    d = tuple(np.array(col) * 0.72); P = [hull(mirror([(0.45, 0.45, 1.5), (0.45, 0.45, -1.6), (0.62, 0.85, 1.75), (0.72, 0.95, -1.75), (0.55, 1.35, 0.75), (0.62, 1.4, -0.6), (0.6, 1.15, -1.75), (0.3, 1.0, 1.75)]), col, 0.4), grille(0.9, 0.7, 7, col).T(0, 1.22, -1.4).R(-0.03, 0, 0), box_(0.5, 0.3, 0.04, C["dark"], 0, 1.05, 1.42)]
    for z in (-1.14, 1.14): P += [q.T(0, 0, z) for q in pair(tyre(0.48, 0.3, d).T(0.82, 0.48, 0))] + [rod((-0.7, 0.5, z), (0.7, 0.5, z), 0.07, d)] + [q.T(0, 0, z) for q in pair(tube([(0.86, 0.72, -0.66), (0.86, 1.02, -0.42), (0.86, 1.08, 0.0), (0.86, 1.02, 0.42), (0.86, 0.72, 0.66)], 0.02, col, seg=4))] + [q for q in pair(sheet(lambda u, v, z=z: np.c_[0.68 + v, 0.5 + 0.58 * np.sin(u), z + 0.62 * np.cos(u)], steps(0.35, 2.8, 0.3), steps(0, 0.32, 0.16), None, 0.02, col))]
    P += pair(box_(0.24, 0.32, 0.8, col, 0.82, 0.55, 0.0)) + pair(lamp().T(0.5, 0.92, 1.62)) + pair(rod((0.68, 1.0, 0.55), (0.8, 1.2, 0.85), 0.035, d))
    P.append(tyre(0.46, 0.26, d).T(-0.98, 0.95, 0.0)); T = [hull(mirror([(0.42, 0, 0.45), (0.5, 0, -0.45), (0.33, 0.42, 0.3), (0.38, 0.42, -0.35)]), col, 0.4), rod((0.0, 0.22, 0.4), (0.0, 0.26, 1.25), 0.022, C["dark"], 8), rod((0.0, 0.22, 0.4), (0.0, 0.245, 0.9), 0.036, C["dark"], 8), hatch(0.25, col, 1.7).T(0, 0.41, -0.05)]; P.append(join(T).R(0, yaw, 0).T(0, 1.38, -0.05)); return tint(join(P), 0.35, 1.6)


def duster(col=C["olive"], yaw=0.0, elev=0.6):
    """M42: a low hull and an open tub with two 40 mm guns."""
    d = tuple(np.array(col) * 0.72); P = gear((-2.0, -1.15, -0.3, 0.55, 1.4), 0.32, 0.4, 0.4, (-2.75, 0.72, 0.3), (2.35, 0.62, 0.26), 1.3, 0.15, col, ((-1.3, 0.95, 0.1), (0.1, 0.97, 0.1), (1.3, 0.93, 0.1)), 0.53)
    P += [hull(mirror([(0.98, 0.42, 2.3), (0.98, 0.42, -2.6), (0.98, 0.85, 2.85), (0.98, 1.45, 1.75), (0.98, 1.2, -2.9), (0.98, 1.42, -1.2)]), col), grille(1.7, 1.2, 10, col).T(0, 1.36, -1.95).R(0, 0, 0), hatch(0.24, col, 1.6, 1.4).T(0.45, 1.44, 1.45), hatch(0.24, col, 1.9, -1.4).T(-0.45, 1.44, 1.45)]
    P += pair(box_(0.62, 0.04, 5.4, col, 1.3, 1.06, -0.1)) + pair(box_(0.55, 0.36, 1.3, col, 1.32, 1.1, -0.7)) + pair(box_(0.55, 0.3, 0.9, col, 1.32, 1.1, 0.7)) + pair(lamp(0.1).T(0.8, 1.18, 2.4)) + pair(cyl(0.16, 0.16, 1.5, d, seg=12).R(P2, 0, 0).T(1.36, 1.3, -2.8))
    k = lambda u, y: ~((np.abs(np.abs(u) - math.pi) < 0.35) & (y > 0.3)); T = [sheet(lambda a, y: np.c_[1.35 * np.sin(a) * (1 - 0.12 * y), y, 1.35 * np.cos(a) * (1 - 0.12 * y)], steps(-math.pi, math.pi, 0.35), steps(0, 0.8, 0.27), lambda a, y: ~((np.abs(a) < 0.42) & (y > 0.27)) & k(a, y), 0.04, d, col), cyl(1.35, 1.35, 0.06, d, seg=26).T(0, -0.03, 0)]
    G = []
    for e in (-1, 1): G += [cyl(0.065, 0.045, 2.3, d, seg=12).T(e * 0.16, 0.5, 0), lathe([(0.045, 0), (0.1, 0.22), (0.09, 0.22), (0.03, 0)], d, seg=12).T(e * 0.16, 2.75, 0), box(0.2, 1.0, 0.28, d).T(e * 0.16, -0.5, 0), box(0.12, 0.1, 0.5, C["dark"]).T(e * 0.16, 0.0, -0.35)] + [cyl(0.075, 0.075, 0.03, d, seg=12).T(e * 0.16, 0.6 + 0.12 * i, 0) for i in range(6)]
    T += [join(G).R(P2 - elev, 0, 0).T(0, 0.75, 0.15)] + pair(hull([(0.42, 0, -0.3), (0.42, 0, 0.35), (0.36, 0.85, -0.05), (0.36, 0.85, 0.2), (0.3, 0, -0.3), (0.3, 0, 0.35), (0.3, 0.85, -0.05), (0.3, 0.85, 0.2)], d)) + pair(box(0.36, 0.06, 0.36, C["dark"]).T(0.75, 0.35, -0.35)) + pair(rod((0.75, 0.0, -0.35), (0.75, 0.35, -0.35), 0.03, d))
    P.append(join(T).R(0, yaw, 0).T(0, 1.46, 0.1)); return tint(join(P), 0.35, 1.3)


def m113(col=C["sand"], ramp=1.45):
    """A troop carrier, hollow: the ramp is down and the benches are to be seen."""
    d = tuple(np.array(col) * 0.72); P = gear((-1.55, -0.85, -0.15, 0.55, 1.25), 0.3, 0.36, 0.34, (1.95, 0.62, 0.23), (-2.1, 0.5, 0.2), 1.12, 0.15, col, tw=0.38); s, at = path([(0.9, 0.42), (0.9, 0.95), (1.34, 0.98), (1.28, 1.9), (-1.28, 1.9), (-1.34, 0.98), (-0.9, 0.95), (-0.9, 0.42), (0.9, 0.42)]); m = s[4] - 0.0; mid = (s[3] + s[4]) / 2
    top = lambda u, z: ~((np.abs(u - mid) < 0.55) & (np.abs(z + 1.2) < 0.55)) & ~((np.abs(u - mid) < 0.3) & (np.abs(z - 0.15) < 0.3)); P += [sheet(lambda u, z: np.c_[at(u)[0], at(u)[1], z], np.r_[s, steps(0, s[-1], 0.45), mid - 0.55, mid + 0.55, mid - 0.3, mid + 0.3], np.r_[steps(-2.35, 1.3, 0.4), -1.75, -0.65, -0.15, 0.45], top, 0.045, col, C["inside"])]
    P += [hull(mirror([(0.9, 0.42, 1.28), (0.9, 0.6, 2.3), (1.34, 0.98, 1.28), (1.34, 0.98, 2.35), (1.28, 1.9, 1.28), (1.3, 1.5, 1.75)]), col), box_(2.1, 0.75, 0.05, col, 0, 0, 0).R(-0.95, 0, 0).T(0, 1.05, 2.46), sheet(lambda x, y: np.c_[x, y, 0 * x - 2.33], np.r_[steps(-1.32, 1.32, 0.35), -0.82, 0.82], np.r_[steps(0.42, 1.9, 0.35), 1.72], lambda x, y: (np.abs(x) > 0.82) & (y > 0.98) | (y > 1.72), 0.05, col)]
    P += [join([box_(1.62, 1.35, 0.06, col, 0, 0, 0), box_(0.6, 0.04, 0.03, d, 0, 0.6, -0.05)]).R(-ramp, 0, 0).T(0, 0.45, -2.38), lathe([(0.42, 0), (0.42, 0.12), (0.3, 0.12), (0.3, -0.03)], col, seg=18).T(0, 1.9, 0.15), disc(0.3, 0.05, col).T(0, 0, 0.3).R(-1.8, 0, 0).T(0, 2.02, -0.16), box_(1.1, 0.05, 1.1, col, 0, 0, 0.55).R(-2.2, 0, 0).T(0, 1.93, -1.75), hatch(0.24, col, 1.7, 1.4).T(-0.75, 1.9, 0.85), grille(0.9, 0.8, 7, col).T(0.55, 1.91, 0.95), rod((0, 2.2, 0.3), (0, 2.25, 1.5), 0.025, C["dark"], 8), box_(0.12, 0.16, 0.5, C["dark"], 0, 2.12, 0.1)]
    P += pair(box_(0.35, 0.06, 2.6, C["dark"], 0.7, 0.8, -1.0)) + pair(lamp().T(0.95, 1.55, 1.75)) + pair(box_(0.5, 0.04, 0.5, col, 1.12, 0.96, 2.4)); return tint(join(P), 0.35, 1.4)


def lorry(col=C["sand"], crane=True):
    """A six-wheeled army lorry, its cab hollow, with a crane on its bed (or a bare bed)."""
    d = tuple(np.array(col) * 0.7); P = []
    for z in (-2.7, -1.4, 2.5): P += [q.T(0, 0, z) for q in pair(tyre(0.56, 0.36, d).T(1.0, 0.56, 0))] + ([q.T(0, 0, z) for q in pair(tyre(0.56, 0.3, d).T(0.62, 0.56, 0))] if z < 0 else []) + [rod((-0.9, 0.56, z), (0.9, 0.56, z), 0.09, C["dark"])]
    P += pair(bar((0.42, 0.98, -3.7), (0.42, 0.98, 3.6), 0.1, 0.24, C["dark"])) + [box_(0.9, 0.1, 0.1, C["dark"], 0, 0.95, z) for z in (-3.6, -2, -0.4, 1, 3.3)] + [box_(2.4, 0.24, 0.14, d, 0, 0.72, 3.72), hull(mirror([(0.62, 1.05, 3.55), (0.68, 1.05, 2.15), (0.55, 1.7, 3.5), (0.68, 1.85, 2.15)]), col, 0.5), box_(1.0, 0.55, 0.05, C["dark"], 0, 1.1, 3.56)] + [box_(0.05, 0.55, 0.05, d, x, 1.1, 3.6) for x in np.linspace(-0.45, 0.45, 7)]
    P += pair(lamp(0.11).T(0.85, 1.25, 3.45)) + pair(sheet(lambda u, v: np.c_[0.78 + v, 0.56 + 0.72 * np.sin(u), 2.5 + 0.78 * np.cos(u)], steps(0.2, 2.9, 0.3), steps(0, 0.46, 0.23), None, 0.025, col)) + pair(cyl(0.3, 0.3, 1.1, d, seg=16).R(P2, 0, 0).T(1.0, 0.85, -0.5))
    s, at = path([(1.14, 1.05), (1.14, 1.95), (1.0, 2.75), (-1.0, 2.75), (-1.14, 1.95), (-1.14, 1.05)]); q = lambda u: np.minimum(u, s[-1] - u); P += [sheet(lambda u, z: np.c_[at(u)[0], at(u)[1], z], np.r_[s, steps(0, s[-1], 0.4), 0.98, 1.6, s[-1] - 0.98, s[-1] - 1.6], np.r_[steps(0.75, 2.15, 0.35), 0.95, 1.85], lambda u, z: ~((q(u) > 0.98) & (q(u) < 1.6) & (z > 0.95) & (z < 1.85)), 0.04, col, C["inside"]), sheet(lambda x, y: np.c_[x, y, 2.15 - np.maximum(0, y - 1.95) * 0.15], np.r_[steps(-1.08, 1.08, 0.3), -0.95, -0.05, 0.05, 0.95], np.r_[steps(1.05, 2.72, 0.3), 1.98, 2.55], lambda x, y: ~((y > 1.98) & (y < 2.55) & (np.abs(x) < 0.95) & (np.abs(x) > 0.05)), 0.04, col, C["inside"]), sheet(lambda x, y: np.c_[-x, y, 0 * x + 0.75], np.r_[steps(-1.08, 1.08, 0.3), -0.35, 0.35], np.r_[steps(1.05, 2.72, 0.3), 2.0, 2.4], lambda x, y: ~((y > 2.0) & (y < 2.4) & (np.abs(x) < 0.35)), 0.04, col, C["inside"]), box_(2.1, 0.05, 1.35, C["dark"], 0, 1.03, 1.45), box_(1.9, 0.14, 0.5, C["dark"], 0, 1.4, 1.1), box_(1.9, 0.5, 0.12, C["dark"], 0, 1.5, 0.85), lathe([(0.2, -0.015), (0.225, 0), (0.2, 0.015), (0.185, 0)], C["dark"], seg=18).R(0.9, 0, 0).T(-0.5, 1.85, 1.75), rod((-0.5, 1.4, 2.05), (-0.5, 1.85, 1.75), 0.02, C["dark"], 6)]
    P += [box_(2.4, 0.09, 4.3, col, 0, 1.2, -1.7)]
    if crane:
        P += [cyl(0.8, 0.8, 0.28, d, seg=24).T(0, 1.28, -1.9), hull(mirror([(0.5, 1.55, -2.9), (0.5, 1.55, -1.3), (0.4, 2.6, -2.5), (0.4, 2.6, -1.9)]), col), box_(1.5, 0.55, 0.6, d, 0, 1.6, -3.1)]; a, b = np.array([0, 2.45, -2.2]), np.array([0, 3.25, 5.2]); u = (b - a) / np.linalg.norm(b - a)
        P += [bar(a, a + u * 4.6, 0.46, 0.54, C["yellow"]), bar(a + u * 4.2, a + u * 6.4, 0.36, 0.42, C["yellow"]), bar(a + u * 6.2, b, 0.27, 0.32, C["yellow"]), rod((0, 1.75, -1.3), a + u * 2.4 - (0, 0.25, 0), 0.09, C["steel"], 10), disc(0.18, 0.12, C["dark"]).R(0, 0, P2).T(0.06, b[1], b[2]), cable([b, b - (0, 1.6, 0)]), box_(0.18, 0.36, 0.22, C["yellow"], 0, b[1] - 1.95, b[2]), tube([(0, b[1] - 1.95, b[2]), (0, b[1] - 2.1, b[2]), (0, b[1] - 2.2, b[2] + 0.08), (0, b[1] - 2.12, b[2] + 0.17)], 0.03, C["dark"], seg=6)]
        for z in (-3.5, 0.2): P += [box_(2.6, 0.2, 0.22, d, 0, 0.98, z)] + pair(cyl(0.07, 0.07, 0.85, C["steel"], seg=8).T(1.4, 0.14, z)) + pair(disc(0.26, 0.1, d).T(1.4, 0.04, z))
    else: P += pair(box_(0.05, 0.55, 4.2, col, 1.18, 1.29, -1.7)) + [box_(2.35, 0.55, 0.05, col, 0, 1.29, z) for z in (-3.8, 0.4)]
    return tint(join(P), 0.35, 1.3)


def cobra(col=C["olive"]):
    """An AH-1: narrow body, two seats one behind the other, the glass gone from its frames."""
    d = tuple(np.array(col) * 0.7); o = lambda x, y, z: (x, y, z)
    body = blend(0.35, limb(o(0, 1.35, 3.4), o(0, 1.45, 1.6), 0.24, 0.46), limb(o(0, 1.45, 1.6), o(0, 1.6, -1.6), 0.5, 0.62), limb(o(0, 1.7, -1.6), o(0, 1.95, -3.2), 0.55, 0.3), limb(o(0, 2.25, 0.1), o(0, 2.3, -1.8), 0.36, 0.42)); boom = limb(o(0, 1.95, -3.0), o(0, 2.25, -8.3), 0.33, 0.13); f = blend(0.15, body, boom); narrow = lambda p: f(p * [1.18, 1, 1]) * 0.85
    pit = blend(0.12, slab((0, 2.05, 2.15), (0.33, 0.62, 0.62), 0.1), slab((0, 2.2, 0.85), (0.33, 0.6, 0.6), 0.1)); inta = [ball((e * 0.5, 2.2, 0.25), (0.16, 0.24, 0.35)) for e in (-1, 1)]; m = sculpt(cut(narrow, pit, *inta, limb((0, 2.35, -2.2), (0, 2.4, -3.0), 0.24)), (-0.8, 0.6, -8.8), (0.8, 3.0, 4.0), 0.055, col); m = tint(m, 0.35, 1.5)
    P = [box_(0.42, 0.1, 0.42, C["dark"], 0, 1.62, 2.0), box_(0.42, 0.7, 0.08, C["dark"], 0, 1.65, 1.72).R(0, 0, 0), box_(0.42, 0.1, 0.42, C["dark"], 0, 1.72, 0.7), box_(0.42, 0.75, 0.08, C["dark"], 0, 1.75, 0.42), box_(0.5, 0.3, 0.12, C["dark"], 0, 1.75, 1.25), box_(0.5, 0.25, 0.12, C["dark"], 0, 1.6, 2.62)]
    fr = [(2.75, 1.62, 0.3), (2.2, 2.2, 0.32), (1.45, 2.38, 0.34), (0.75, 2.62, 0.34), (0.2, 2.62, 0.33)]
    for z, y, w in fr: P.append(tube([(-w, 1.75, z), (-w * 0.95, (y + 1.75) / 2 + 0.05, z), (-w * 0.6, y, z), (w * 0.6, y, z), (w * 0.95, (y + 1.75) / 2 + 0.05, z), (w, 1.75, z)], 0.026, col, seg=6))
    P += [q for e in (0.6, -0.6) for q in [tube([(w * e, y, z) for z, y, w in fr], 0.022, col, seg=5)]]
    P += [lathe([(0.0, 0.3), (0.2, 0.28), (0.27, 0.1), (0.27, 0)], col, seg=16).R(math.pi, 0, 0).T(0, 1.2, 2.95)] + [rod((0.03 * math.cos(a), 0.98 + 0.03 * math.sin(a), 3.0), (0.03 * math.cos(a), 0.98 + 0.03 * math.sin(a), 4.1), 0.013, C["dark"], 5) for a in (0, 2.1, 4.2)] + [disc(0.06, 0.05, C["dark"], 10).R(P2, 0, 0).T(0, 0.98, 3.9), box_(0.3, 0.24, 0.34, col, 0, 1.45, 3.45), disc(0.09, 0.02, C["glass"], 12).R(P2, 0, 0).T(0, 1.58, 3.8)]
    for q in pair(join([hull([(0.45, 1.5, 0.5), (0.45, 1.6, 0.5), (1.6, 1.42, 0.25), (1.6, 1.48, 0.25), (0.45, 1.5, -0.6), (0.45, 1.56, -0.6), (1.6, 1.42, -0.45), (1.6, 1.46, -0.45)], col), cyl(0.2, 0.2, 1.5, d, seg=16).R(P2, 0, 0).T(1.1, 1.22, -0.8), box_(0.06, 0.16, 0.4, col, 1.1, 1.36, -0.05), box_(0.34, 0.34, 1.35, d, 1.55, 1.02, -0.7)] + [cyl(0.032, 0.032, 0.02, (0.03,) * 3, seg=8).R(P2, 0, 0).T(1.1 + 0.11 * k * math.cos(a), 1.22 + 0.11 * k * math.sin(a), 0.7) for k, n in ((0, 1), (1, 6)) for a in np.arange(n) * 6.283 / n])): P.append(q)
    for q in pair(join([tube([(0.98, 0.06, -1.7), (0.98, 0.05, 1.6), (0.98, 0.12, 2.0), (0.98, 0.3, 2.25)], 0.045, d, seg=7)] + [tube([(0.98, 0.06, z), (0.8, 0.55, z), (0.3, 1.05, z)], 0.045, d, seg=7) for z in (-0.95, 1.05)])): P.append(q)
    P += [hull([(0.05, 2.1, -7.6), (-0.05, 2.1, -7.6), (0.05, 2.1, -8.5), (-0.05, 2.1, -8.5), (0.03, 3.75, -8.85), (-0.03, 3.75, -8.85), (0.03, 3.75, -9.25), (-0.03, 3.75, -9.25)], col, 0.4), hull(mirror([(0.95, 2.1, -6.4), (0.95, 2.13, -6.4), (0.95, 2.1, -6.95), (0.1, 2.1, -6.2), (0.1, 2.16, -6.2), (0.1, 2.1, -6.95)]), col), rod((0, 3.4, -9.0), (0.35, 3.4, -9.0), 0.05, d)] + [box_(0.03, 1.2, 0.2, C["dark"], 0, 0.1, 0).R(a, 0, 0).T(0.33, 3.4, -9.0) for a in (0.5, 0.5 + math.pi)]
    P += [cyl(0.1, 0.09, 0.75, d, seg=12).T(0, 2.65, -0.6), cyl(0.26, 0.2, 0.2, d, seg=14).T(0, 3.25, -0.6), box_(0.3, 0.14, 1.6, d, 0, 3.32, -0.6, 0.55)] + [hull([(e * s * 0.36, 0.0, l) for s in (-1, 1) for l in (0.7, 6.6) for e in (1,)] + [(0.1, 0.07, l) for l in (0.7, 6.6)], C["dark"], 0.9).R(0.05, a, 0).T(0, 3.38, -0.6) for a in (0.55, 0.55 + math.pi)]
    return join([m, tint(join(P), 0.3, 1.5)])


def m60(col=C["olive"], yaw=0.0, elev=0.04):
    """The rounder American tank: a hull like a boat's, a cast turret with its bustle, the 105 mm gun with its fume extractor."""
    d = tuple(np.array(col) * 0.72); P = gear((-2.1, -1.27, -0.44, 0.39, 1.22, 2.05), 0.33, 0.46, 0.5, (-2.95, 0.82, 0.32), (2.85, 0.75, 0.3), 1.45, col=col, rollers=((-1.5, 1.08, 0.13), (0.0, 1.1, 0.13), (1.6, 1.05, 0.13)), tw=0.66)
    P += [hull(mirror([(0.75, 0.42, 2.4), (0.75, 0.42, -2.9), (0.55, 0.9, 3.45), (1.05, 1.0, 3.0), (1.1, 1.5, 1.7), (1.1, 1.55, -3.0), (1.05, 0.9, -3.4), (0.3, 1.45, 2.1)]), col), grille(1.7, 1.5, 12, col).T(0, 1.55, -2.2), hatch(0.27, col, 1.4, 1.4).T(0, 1.47, 1.45)] + pair(box_(0.72, 0.035, 5.8, col, 1.45, 1.27, -0.2)) + pair(box_(0.5, 0.32, 2.2, col, 1.5, 1.3, -1.6)) + pair(box_(0.5, 0.26, 1.1, col, 1.5, 1.3, 0.4)) + pair(lamp().T(0.75, 1.32, 2.6)) + pair(box_(0.4, 0.5, 0.05, d, 0.5, 0.85, -3.42))
    f = blend(0.25, lambda p: (np.linalg.norm((p - [0, 0.1, 0.0]) / [1.25, 0.85, 1.75], axis=1) - 1) * 0.9, slab((0, 0.38, -1.55), (0.85, 0.3, 0.8), 0.2), limb((0, 0.35, 1.2), (0, 0.35, 1.95), 0.45, 0.3)); T = [sculpt(cut(f, slab((0, -1, 0), (3, 1, 4), 0.0)), (-1.5, 0, -2.6), (1.5, 1.1, 2.4), 0.085, col), cyl(1.1, 1.1, 0.12, d, seg=26).T(0, -0.1, -0.1), join([cyl(0.11, 0.095, 4.6, col, seg=16), cyl(0.19, 0.19, 0.75, col, seg=16).T(0, 2.7, 0), lathe([(0.055, 0), (0.055, -0.4), (0, -0.4)], (0.03,) * 3, seg=12).T(0, 4.61, 0)]).R(P2 - elev, 0, 0).T(0, 0.35, 1.8)]
    T += [lathe([(0.48, 0), (0.46, 0.3), (0.35, 0.45), (0, 0.45)], col, seg=18).T(0.42, 0.85, -0.45), box_(0.16, 0.16, 0.5, C["dark"], 0.42, 1.0, 0.1), rod((0.42, 1.1, 0.2), (0.42, 1.12, 1.0), 0.025, C["dark"], 6), hatch(0.28, col, 1.8, -0.5).T(-0.45, 0.84, -0.5), box_(1.5, 0.45, 0.06, d, 0, 0.2, -2.4)] + pair(tube([(0.95, 0.25, -2.3), (1.05, 0.55, -2.3), (1.05, 0.55, -1.2)], 0.022, d, seg=5)); P.append(join(T).R(0, yaw, 0).T(0, 1.62, 0.1)); return tint(join(P), 0.35, 1.2)


def shell(prof, keep_=None, t=0.05, col=C["yellow"], inner=None, da=0.2, ds=0.3, cuts=(), seams=()):
    """A hollow body turned round the y axis: keep_(angle, metres along the outline) opens holes. x = r sin a, z = r cos a."""
    s, at = path(prof); return sheet(lambda a, u: np.c_[at(u)[0] * np.sin(a), at(u)[1], at(u)[0] * np.cos(a)], np.r_[steps(-math.pi, math.pi, da), list(cuts)], np.r_[s, steps(0, s[-1], ds), list(seams)], keep_, t, col, inner)


def barrel(R, L, keep_=None, t=0.05, col=C["white"], inner=None, da=0.2, dz=0.5, cuts=(), seams=()):
    """A hollow cylinder lying along z, angle 0 at its top, + towards -x."""
    return sheet(lambda a, z: np.c_[-R * np.sin(a), R * np.cos(a), z], np.r_[steps(-math.pi, math.pi, da), list(cuts)], np.r_[steps(-L / 2, L / 2, dz), list(seams)], keep_, t, col, inner)


def port(r, col=C["steel"], glass=True):
    """A round window facing +z: rim with its bolts, the pane."""
    P = [lathe([(r, -0.05), (r * 1.62, -0.05), (r * 1.62, 0.03), (r * 1.4, 0.06), (r, 0.06), (r, -0.05)], col, seg=18)] + [cyl(r * 0.07, r * 0.07, 0.03, tuple(np.array(col) * 0.6), seg=5).T(r * 1.32 * math.cos(a), 0.045, r * 1.32 * math.sin(a)) for a in np.arange(10) * 0.6283]
    if glass: P.append(disc(r, 0.02, C["glass"], 16))
    return join(P).R(P2, 0, 0)


def cabin(x0, x1, z0, z1, y0, y1, holes=(), t=0.05, col=C["white"], inner=None, roof=0.12, d=0.5):
    """A room of plate, open where holes say: (side, middle, width, low, high), side one of "+z" "+x" "-z" "-x"."""
    s, at = path([(x0, z1), (x1, z1), (x1, z0), (x0, z0), (x0, z1)]); H = []
    for e, c, w, a, b in holes: m = {"+z": s[0] + c - x0, "+x": s[1] + z1 - c, "-z": s[2] + x1 - c, "-x": s[3] + c - z0}[e]; H.append((m - w / 2, m + w / 2, a, b))
    def ok(u, y):
        k = np.ones(len(u), bool)
        for a, b, c, e in H: k &= ~((u > a) & (u < b) & (y > c) & (y < e))
        return k
    P = [sheet(lambda u, y: np.c_[at(u)[0], y, at(u)[1]], np.r_[s, steps(0, s[-1], d), [q for h in H for q in h[:2]]], np.r_[steps(y0, y1, d), [q for h in H for q in h[2:]]], ok, t, col, inner)]
    return join(P + ([refine(box(x1 - x0 + 2 * roof, 0.07, z1 - z0 + 2 * roof, col), 0.9).T((x0 + x1) / 2, y1, (z0 + z1) / 2)] if roof is not None else []))


def tug(col=(0.13, 0.13, 0.15), L=23.0):
    """A harbour tug, 23 m, stripped: hull and deck of plate, the doors and windows of its houses open."""
    b = lambda z: 3.7 * np.clip(1 - np.abs(z / (L / 2)) ** 2.6, 0.0, 1) ** 0.62 + 0.03; top = lambda z: 3.3 + 1.0 * (np.maximum(0, z) / 11.5) ** 2 + 0.35 * (np.minimum(0, z) / 11.5) ** 2; low = lambda z: 0.0 + 1.3 * np.clip((np.abs(z) - 8) / 3.5, 0, 1) ** 1.6; h = lambda u, z: fbm(np.c_[u * 4, 0 * u, z], 0.5, 6, 3) > 0.27
    P = [sheet(lambda u, z: np.c_[b(z) * np.sign(u) * np.abs(np.sin(u * P2)) ** 0.55, low(z) + (top(z) - low(z)) * (1 - np.abs(np.cos(u * P2)) ** 0.62), z], steps(-1, 1, 0.09), steps(-L / 2, L / 2, 0.55), h, 0.05, col, C["steel"])]; hold = lambda x, z: ~((np.abs(x) < 0.3) & (np.abs(z - 6.6) < 0.7)) & ~((np.abs(x) < 0.35) & (np.abs(z + 5.8) < 0.8)); P.append(flipped(sheet(lambda x, z: np.c_[x * (b(z) - 0.03), top(z) - 0.75 + 0 * x, z], np.r_[steps(-1, 1, 0.2), -0.3, 0.3], np.r_[steps(-L / 2 + 0.2, L / 2 - 0.2, 0.7), 5.9, 7.3, -6.6, -5.0], hold, -0.05, (0.3, 0.27, 0.23), C["dark"]), -1))
    P += [tube([(e * (b(z) + 0.02), top(z), z) for z in np.linspace(-11.3, 11.3, 24)], 0.09, C["dark"], seg=6) for e in (-1, 1)] + [q for z in np.linspace(-7, 7.5, 8) for q in pair(lathe([(0.24, -0.12), (0.42, -0.14), (0.47, 0), (0.42, 0.14), (0.24, 0.12), (0.24, -0.12)], C["rubber"], seg=14).R(0, 0, P2).T(b(z) + 0.14, top(z) - 0.75, z))]
    y = 2.6; w = [(e, z, 0.7, y + 1.25, y + 1.9) for e in ("+x", "-x") for z in (-1.9, -0.6, 3.4)] + [(e, 1.7, 0.8, y + 0.15, y + 2.05) for e in ("+x", "-x")] + [("-z", 0, 0.8, y + 0.15, y + 2.05)]; P.append(cabin(-1.9, 1.9, -3, 4.6, y, y + 2.4, w, col=(0.58, 0.55, 0.47), inner=C["inside"])); y += 2.45; P.append(cabin(-1.45, 1.45, 1.4, 4.2, y, y + 2.2, [("+z", x, 0.75, y + 1.0, y + 1.85) for x in (-0.92, 0, 0.92)] + [(e, z, 0.8, y + 1.0, y + 1.85) for e in ("+x", "-x") for z in (3.5,)] + [(e, 2.2, 0.75, y + 0.1, y + 1.95) for e in ("+x", "-x")], col=(0.58, 0.55, 0.47), inner=C["inside"]))
    P += [lathe([(0.62, 0), (0.6, 1.6), (0.66, 1.62), (0.66, 1.75), (0.5, 1.75), (0.5, 0.3)], (0.42, 0.13, 0.09), seg=20).T(0, y, -1.2), rod((0, y + 2.2, 2.2), (0, y + 5.4, 2.0), 0.08, C["steel"]), rod((-0.8, y + 4.2, 2.08), (0.8, y + 4.2, 2.08), 0.04, C["steel"], 6), box_(1.6, 0.3, 0.3, C["steel"], 0, 3.2, -4.6), box_(1.0, 0.7, 0.9, C["steel"], 0, 2.6, 8.4), lathe([(0.0, 0.9), (0.42, 0.9), (0.28, 0.75), (0.26, 0.2), (0.42, 0.05), (0.42, 0)], C["steel"], seg=16).T(0, 2.6, 7.6)] + pair(rod((0.45, 2.2, -4.6), (0.45, 3.35, -4.6), 0.15, C["steel"], 12))
    P += [flip(hull([(0, 0.0, 0), (0.06, 0.1, 0), (0.02, 1.05, 0.25), (0.3, 0.95, 0.1), (0.28, 0.5, -0.1), (-0.02, 1.05, 0.2)], (0.4, 0.33, 0.18), 0.5), 1).R(0, 0, a).T(0, 1.0, -10.9) for a in (0, 1.571, 3.142, 4.712)] + [box_(0.1, 2.4, 1.0, col, 0, 0.1, -11.75), rod((0, 1.0, -11.2), (0, 1.0, -9.0), 0.12, C["steel"])]
    return tint(join(P), 0.5, 0.8)
