"""
reliefkit — rock that nobody built: blue holes, craters, vent chimneys, mounds, cold-water coral (needs numpy).

    well(prof, seed, step)            the wall of a hole or crater: prof [(radius, height)] from outside the rim down to the floor
    floor_(R, y, seed)                its bottom
    stalactites(r, h, seed)           a cluster hanging from y = 0
    chimney(h, r, kind, seed)         a vent chimney, "sulphide" (rust and black) or "carbonate" (white, with flanges)
    mound(fn, half, step, colour)     a hill of its own rock, height fn(x, z)
    lophelia(size, seed)              a thicket of branching cold-water coral
Author: Álvaro C. Chulvi (with AI assistance). MIT.
"""
import math

import numpy as np

from meshkit import Mesh, lathe, tube, fbm, noise3, sstep
from stonekit import sculpt, limb, ball, blend, tint
from yardkit import keep as join

LIME = (0.58, 0.55, 0.47)


def path(pts): p = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return s, lambda u: (np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1]))


def lattice(P, nu, nv, col, keep=None, wrap=False):
    """A sheet of nu × nv points; keep(centres) opens holes; wrap joins the last row to the first."""
    i, j = (q.ravel() for q in np.meshgrid(np.arange(nu if wrap else nu - 1), np.arange(nv - 1), indexing="ij")); a, d = i * nv + j, i * nv + j + 1; b, c = (i + 1) % nu * nv + j, (i + 1) % nu * nv + j + 1; F = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    if keep is not None: F = F[keep(P[F].mean(1))]
    k, f = np.unique(F, return_inverse=True); return Mesh(P[k], f.reshape(-1, 3), col if np.ndim(col) == 1 else col[k])


def well(prof, seed=1, step=2.0, col=LIME, lobes=0.05, ribs=2.5, beds=2.0, rough=0.9, bend=None, keep=None):
    """Rock from the rim to the floor, seen from inside: great lobes, ribs that run down it, beds that stand out, pits."""
    s, at = path(prof); u = np.unique(np.round(np.r_[s, np.arange(0, s[-1], step)], 3)); u = u[np.r_[True, np.diff(u) > step * 0.3]]; R = max(p[0] for p in prof[1:]); n = int(2 * math.pi * np.median([p[0] for p in prof]) / step); a = np.arange(n) * 2 * math.pi / n; A, U = (q.ravel() for q in np.meshgrid(a, u, indexing="ij")); r, y = at(U); e = 0.5; (r1, y1), (r0, y0) = at(np.minimum(U + e, s[-1])), at(np.maximum(U - e, 0)); L = np.maximum(np.hypot(r1 - r0, y1 - y0), 1e-6); ny, nr = np.abs(r1 - r0) / L, np.abs(y1 - y0) / L; c, k = np.sin(A), np.cos(A); w = sstep(prof[0][0], prof[1][0], r)
    q = np.c_[c * R, y, k * R]; d = lobes * R * 2 * (fbm(q * [1, 0.35, 1], 1.7 / R * 2, seed, 3) - 0.5) + ribs * (0.5 - np.abs(noise3(q * [1, 0.12, 1], 0.11, seed + 1) * 2 - 1)) * nr + beds * (sstep(0.35, 0.65, noise3(np.c_[c * R * 0.12, y, k * R * 0.12], 0.33, seed + 2)) - 0.5) * nr + 2 * rough * (fbm(q, 0.23, seed + 3, 4) - 0.5)
    r2 = np.maximum(0.2, r + d * (0.35 + 0.65 * nr) * w); y2 = y + 1.6 * rough * (fbm(q, 0.17, seed + 4, 4) - 0.5) * ny * w
    if bend: r2, y2 = bend(A, r2, y2)
    P = np.c_[r2 * c, y2, r2 * k]; m = fbm(q, 0.07, seed + 5, 3); C_ = np.array(col, float) * (0.72 + 0.55 * m)[:, None]; dark = sstep(0.55, 0.75, noise3(q * [1, 0.15, 1], 0.2, seed + 6)); return tint(lattice(P, n, len(u), C_ * (1 - 0.35 * dark * nr)[:, None], keep, True), 0.3, 0.6, seed)


def floor_(R, y, seed=1, step=2.5, col=(0.5, 0.47, 0.4), high=1.2):
    n = max(24, int(6.283 * R * 0.6 / step)); u = np.linspace(0.02, R, max(4, int(R / step))); A, U = (q.ravel() for q in np.meshgrid(np.arange(n) * 6.283185 / n, u, indexing="ij")); p = np.c_[U * np.sin(A), 0 * U, U * np.cos(A)]; h = y + high * 2 * (fbm(p, 0.05, seed, 4) - 0.5); m = lattice(np.c_[p[:, 0], h, p[:, 2]], n, len(u), np.array(col, float), None, True); return tint(Mesh(m.v, m.f[:, ::-1], m.c), 0.3, 0.3, seed)


def stalactites(r, h, seed=1, col=LIME, n=5):
    g = np.random.default_rng(seed); P = []
    for i in range(n):
        s = 1 if i == 0 else g.uniform(0.25, 0.7); x, z = (0, 0) if i == 0 else g.normal(0, r * 1.2, 2); L = h * s; q = r * (0.35 + 0.65 * s); t = np.linspace(0, 1, 13); m = lathe([(max(0.012, q * (1 - k) ** 0.72 * (1 + 0.16 * math.sin(k * 23 + i) + g.normal(0, 0.05))), -L * k) for k in t] + [(0, -L * 1.01)], tuple(col), seg=11); m.v[:, [0, 2]] *= 1 + 0.22 * np.sin(np.arctan2(m.v[:, 0], m.v[:, 2]) * 4 + i)[:, None]; m.v[:, 0] += 0.05 * L * (m.v[:, 1] / L) ** 2 * g.normal(); P.append(m.T(x, 0.3, z))
    m = join(P); q = m.v[m.f]; o = np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) * [1, 0, 1], q.mean(1)).sum(); return tint(m if o > 0 or n > 1 and o > 0 else Mesh(m.v, m.f[:, ::-1], m.c), 0.45, 2.5 / r, seed)


def shelf(c, w, t):
    c = np.array(c, float); return lambda p: np.hypot(np.maximum(np.hypot(p[:, 0] - c[0], p[:, 2] - c[2]) - w + t, 0), np.maximum(np.abs(p[:, 1] - c[1]) - t * 0.4, 0)) - t * 0.6


def biggest(m):
    """The one piece that stands: crumbs left in the water by the noise are dropped."""
    k, f = np.unique(np.round(m.v, 4), axis=0, return_inverse=True); f = f.ravel()[m.f]; L = np.arange(len(k))
    while True:
        n = L.copy(); q = L[f].min(1)
        for i in range(3): np.minimum.at(n, f[:, i], q)
        n = n[n]
        if (n == L).all(): break
        L = n
    l = L[f[:, 0]]; F = m.f[l == np.bincount(l).argmax()]; u, F = np.unique(F, return_inverse=True); return Mesh(m.v[u], F.reshape(-1, 3), m.c[u])


def chimney(h, r, kind="sulphide", seed=1, cell=None, spires=5, lean=0.05):
    g = np.random.default_rng(seed); k = np.linspace(0, 1, 6); sp = np.c_[np.cumsum(np.r_[0, g.normal(0, lean * h, 5)]), k * h, np.cumsum(np.r_[0, g.normal(0, lean * h, 5)])]; rr = r * (1 - 0.72 * k ** 0.9) * g.uniform(0.85, 1.18, 6); L = [limb(sp[i], sp[i + 1], rr[i], rr[i + 1]) for i in range(5)] + [limb((0, -0.12 * h, 0), (0, 0.1 * h, 0), 1.9 * r, 0.9 * r)]; tops = [sp[-1]]
    for i in range(spires):
        t = g.uniform(0.05, 0.62 if spires < 12 else 0.8); b = np.array([np.interp(t, k, sp[:, j]) for j in range(3)]); a = g.uniform(0, 6.283); o = np.interp(t, k, rr); d = np.array([math.cos(a), 0, math.sin(a)]); l = h * g.uniform(0.16, 0.42); m = b + d * o * g.uniform(1.0, 1.5) + (0, l * 0.35, 0); e = m + d * o * g.uniform(0, 0.5) + (0, l * 0.65, 0); q = o * g.uniform(0.4, 0.62); L += [limb(b, m, q, q * 0.9), limb(m, e, q * 0.9, q * 0.3)]; tops.append(e)
    fl = []
    if kind == "carbonate":                                             # shelves under which the warm water gathers
        for i in range(9): t = g.uniform(0.12, 0.8); a = g.uniform(0, 6.283); o = np.interp(t, k, rr); b = np.array([np.interp(t, k, sp[:, j]) for j in range(3)]) + np.array([math.cos(a), 0, math.sin(a)]) * o * 0.85; w = o * g.uniform(0.6, 1.0); fl.append(shelf(b, w, max(0.1 * w, (cell or h / 90) * 0.9)))
    f0 = blend(0.35 * r, *L); f1 = blend(0.1 * r, f0, *fl) if fl else f0; v = (1.0, 0.22, 1.0) if kind == "carbonate" else (1.0, 0.7, 1.0)
    def fine(p):                                                        # flutes that run down it and the crust in between
        if kind != "carbonate": return 0.0
        a, b = h / 15, h / 32; return h / 42 * (0.75 - np.abs(noise3(p / [a, 5 * a, a], 1.0, seed + 11) * 2 - 1) * 1.5) + h / 95 * (0.7 - np.abs(noise3(p / [b, 2.5 * b, b], 1.0, seed + 12) * 2 - 1) * 1.5) + h / 130 * (noise3(p / [2 * b, 0.35 * b, 2 * b], 1.0, seed + 13) - 0.5)
    def f(p): q = p * v; loc = np.interp(p[:, 1] / h, k, rr); d0, d1 = f0(p), f1(p); loc = loc * (0.25 + 0.75 * sstep(0.35 * r, 0.05 * r, d0 - d1)) if fl else loc; return d1 - fine(p) - loc * (0.75 * (fbm(q / r, 1.15, seed, 3) - 0.5) + 0.3 * (0.5 - np.abs(noise3(q / r, 3.1, seed + 1) * 2 - 1)))
    B = np.vstack([sp, tops]); lo, hi = B.min(0) - 2.9 * r, B.max(0) + 2.9 * r; lo[1] = -0.08 * h; hi[1] = B[:, 1].max() + 0.5 * r; m = biggest(sculpt(f, lo, hi, cell or h / 90, (0.5, 0.5, 0.5))); y = m.v[:, 1] / h; n1, n2, n3 = (fbm(m.v / r, w, seed + 7 + i, 3)[:, None] for i, w in enumerate((0.7, 1.6, 3.5)))
    if kind == "carbonate": C_ = np.array([0.74, 0.73, 0.68]) * (1 - (a_ := sstep(0.5, 0.72, n1 + 0.12 * (0.4 - y[:, None])))) + np.array([0.47, 0.44, 0.36]) * a_
    else: a_ = sstep(0.42, 0.62, n1); b_ = sstep(0.56, 0.7, n2); t_ = sstep(0.8, 0.97, y + 0.2 * (n2[:, 0] - 0.5))[:, None]; w_ = sstep(0.63, 0.7, n3) * 0.7; C_ = np.array([0.23, 0.19, 0.16]) * (1 - a_) + np.array([0.44, 0.25, 0.12]) * a_; C_ = C_ * (1 - b_) + np.array([0.6, 0.42, 0.17]) * b_; C_ = C_ * (1 - w_) + np.array([0.68, 0.67, 0.61]) * w_; C_ = C_ * (1 - t_) + np.array([0.12, 0.11, 0.11]) * t_
    m.c = np.clip(C_ * (0.78 + 0.44 * n3), 0, 1); return m, np.array(tops)


def block(r, col, seed=1, squash=0.75, h=None, sides=11):
    """A broken block: flat faces at odd angles, edges a little worn, a rough skin."""
    g = np.random.default_rng(seed); N = g.normal(0, 1, (sides, 3)); N /= np.linalg.norm(N, axis=1)[:, None]; N = np.vstack([N, np.eye(3), -np.eye(3)]); D = r * g.uniform(0.62, 0.95, len(N)) * np.where(np.abs(N[:, 1]) > 0.7, squash, 1.0)
    return tint(sculpt(lambda p: (p @ N.T - D).max(1) + 0.16 * r * (fbm(p / r, 1.6, seed, 4) - 0.5) + 0.05 * r * (0.5 - np.abs(noise3(p / r, 3.3, seed + 5) * 2 - 1)), (-1.15 * r,) * 3, (1.15 * r,) * 3, h or r / 7, col), 0.45, 1.4 / r, seed)


def mound(fn, half, step, col, seed=1, edge=0.05):
    """A sheet of rock on height fn(x, z) (arrays), only where it stands above the bottom."""
    n = int(2 * half / step) + 1; g = np.linspace(-half, half, n); X, Z = (q.ravel() for q in np.meshgrid(g, g, indexing="ij")); Y = fn(X, Z); P = np.c_[X, Y, Z]; m = lattice(P, n, n, np.array(col, float), lambda c: c[:, 1] > -edge); return Mesh(m.v, m.f[:, ::-1], m.c)


def stained(m, seed, cols, scale=0.05, at=((0.45, 0.62), (0.58, 0.7), (0.66, 0.74))):
    """Patches of other colours over a surface."""
    for i, (c, (a, b)) in enumerate(zip(cols, at)): k = sstep(a, b, fbm(m.v, scale * (1 + 0.9 * i), seed + i, 4))[:, None]; m.c = m.c * (1 - k) + np.array(c) * k
    m.c = np.clip(m.c * (0.75 + 0.5 * fbm(m.v, 0.8, seed + 9, 3))[:, None], 0, 1); return m


def lophelia(size=0.8, seed=1, col=(0.82, 0.78, 0.7)):
    """Branches that fork again and again, a polyp's cup at each bend."""
    g = np.random.default_rng(seed); P = []
    def grow(p, d, l, r, n):
        q = p + d * l; P.append(tube([p, (p + q) / 2 + g.normal(0, 0.12 * l, 3), q], r, col, seg=4)); P.append(lathe([(r * 0.9, 0), (r * 1.7, r * 2.2), (r * 1.2, r * 2.2)], tuple(np.minimum(1, np.array(col) * 1.12)), seg=5).R(g.normal(0, 0.6), 0, g.normal(0, 0.6)).T(*q))
        if n:
            for _ in range(2 if g.random() < 0.75 else 3): e = d + g.normal(0, 0.62, 3); e[1] = abs(e[1]) * 0.8 + 0.15; grow(q, e / np.linalg.norm(e), l * g.uniform(0.68, 0.92), r * 0.84, n - 1)
    for i in range(4): a = i * 1.57 + g.normal(0, 0.3); d = np.array([math.cos(a), 0.9, math.sin(a)]); grow(np.array([0.1 * size * math.cos(a), -0.05, 0.1 * size * math.sin(a)]), d / np.linalg.norm(d), size * 0.27, size * 0.036, 2)
    return tint(join(P), 0.25, 4, seed)
