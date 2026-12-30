"""
stonekit: drowned towns, statues and natural rock for the models (numpy only, MIT). Author: Álvaro C. Chulvi (with AI assistance).

    sculpt(f, lo, hi, h, col)     a solid given by its distance field f(points) -> smooth mesh (surface nets)
    ball, limb, slab, blend, cut  distance fields to build one with
    sphinx, king, queen, head, … statues; broken off by a rough plane with snap()
    stone, wall, blocks           squared blocks with worn edges, walls in courses, heaps of fallen blocks
    shaft_, capital_, base_       columns with real flutes, Corinthian capitals, moulded bases
    bricks, brick_shell, paving   brickwork brick by brick, floors of slabs or bricks
    jar, anchor_, boat            amphorae with handles, pierced stone anchors, the bottom of a small ancient ship
    class Site                    gathers it all, lays the sand against it and writes the model
"""
import math
import os

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, noise3, sstep
from wreckkit import refine, compact

P2 = math.pi / 2
C = dict(lime=(0.66, 0.62, 0.54), red=(0.55, 0.41, 0.36), grey=(0.44, 0.44, 0.45), black=(0.25, 0.26, 0.27), marble=(0.78, 0.76, 0.71), sand=(0.6, 0.5, 0.38), clay=(0.62, 0.42, 0.3), brick=(0.5, 0.27, 0.19), mortar=(0.56, 0.53, 0.46), wood=(0.36, 0.28, 0.19), basalt=(0.3, 0.29, 0.28), reef=(0.55, 0.52, 0.45))
keep = lambda P: merge([m for m in P if m is not None and len(m.f)])


# ── solids by their distance field ────────────────────────────────────────────────────────────────
def sculpt(f, lo, hi, h, col=(0.5, 0.5, 0.5)):
    """Surface nets over a grid of step h; f(points n×3) < 0 inside."""
    lo, hi = np.array(lo, float) - 1.5 * h, np.array(hi, float) + 1.5 * h; n = np.maximum(3, np.ceil((hi - lo) / h).astype(int) + 1); ax = [lo[k] + h * np.arange(n[k]) for k in range(3)]
    S = np.empty(n)
    for i in range(0, n[0], 24): g = np.stack(np.meshgrid(ax[0][i:i + 24], ax[1], ax[2], indexing="ij"), -1); S[i:i + 24] = f(g.reshape(-1, 3)).reshape(g.shape[:3])
    IN = S < 0; m = n - 1; s_, c_ = np.zeros((*m, 3)), np.zeros(m)
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for u in (0, 1):
            for v in (0, 1):
                sl0 = [None] * 3; sl0[a] = slice(0, -1); sl0[b] = slice(u, n[b] - 1 + u); sl0[c] = slice(v, n[c] - 1 + v); sl1 = list(sl0); sl1[a] = slice(1, None); A, B = S[tuple(sl0)], S[tuple(sl1)]; x = IN[tuple(sl0)] != IN[tuple(sl1)]; t = np.where(x, A / np.where(x, A - B, 1), 0); s_[..., a] += t; s_[..., b] += u * x; s_[..., c] += v * x; c_ += x
    on = c_ > 0; idx = np.full(m, -1); idx[on] = np.arange(on.sum()); V = (np.argwhere(on) + s_[on] / c_[on][:, None]) * h + lo; F = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3; sl0 = [slice(1, -1)] * 3; sl0[a] = slice(0, -1); sl1 = [slice(1, -1)] * 3; sl1[a] = slice(1, None); A, B = IN[tuple(sl0)], IN[tuple(sl1)]; q = np.argwhere(A != B); w = A[A != B]
        if not len(q): continue
        q[:, b] += 1; q[:, c] += 1; e = np.zeros(3, int); eb, ec = e.copy(), e.copy(); eb[b] = 1; ec[c] = 1; g = lambda o: idx[tuple((q - o).T)]; Q = np.stack([g(eb + ec), g(ec), g(e), g(eb)], 1); Q = np.where(w[:, None], Q, Q[:, ::-1]); Q = Q[(Q >= 0).all(1)]; F += [Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]
    return Mesh(V, np.vstack(F), col)


def rot(p, rx=0.0, ry=0.0, rz=0.0):
    for a, (i, j) in ((rz, (0, 1)), (rx, (1, 2)), (ry, (2, 0))):
        if a: p = p.copy(); x, y = p[:, i].copy(), p[:, j].copy(); p[:, i], p[:, j] = x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)
    return p


ball = lambda c, r: lambda p: (lambda k: (k - 1) * min(np.atleast_1d(r)) if np.ndim(r) else (k - 1) * r)(np.linalg.norm((p - np.array(c)) / np.array(r), axis=1))
slab = lambda c, b, r=0.02, e=(0, 0, 0): lambda p: (lambda q: np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r)(np.abs(rot(p - np.array(c), *e)) - (np.array(b) - r))


def limb(a, b, ra, rb=None):
    a, b = np.array(a, float), np.array(b, float); rb = ra if rb is None else rb; d = b - a; L = float(d @ d)
    return lambda p: (lambda t: np.linalg.norm(p - a - t[:, None] * d, axis=1) - (ra + (rb - ra) * t))(np.clip((p - a) @ d / L, 0, 1))


def blend(k, *F):
    def f(p):
        o = F[0](p)
        for g in F[1:]: q = g(p); h = np.maximum(k - np.abs(o - q), 0) / k; o = np.minimum(o, q) - h * h * k * 0.25
        return o
    return f


cut = lambda f, *G: lambda p: np.maximum(f(p), -np.min([g(p) for g in G], 0)); both = lambda *F: lambda p: np.min([g(p) for g in F], 0); worn = lambda f, a, w=2.0, s=3: lambda p: f(p) + a * (fbm(p, w, s, 3) - 0.45) * 2
snap = lambda f, c, n, s=1, a=0.12, w=2.0: lambda p: np.maximum(f(p), (p - np.array(c)) @ (np.array(n) / np.linalg.norm(n)) + a * (fbm(p, w, s, 4) - 0.5) * 2)                   # broken off beyond the point c, towards n
tint = lambda m, k=0.3, w=1.3, s=1: (setattr(m, "c", np.clip(m.c * (1 - k / 2 + k * fbm(m.v, w, s, 3))[:, None], 0, 1)), m)[1]


# ── statues (1 = their height or length; y up, looking to +z) ─────────────────────────────────────
def face(c, s, nemes=True, crown=None):
    """A royal head, c its centre and s its height."""
    c = np.array(c, float); o = lambda x, y, z: c + s * np.array([x, y, z]); F = [ball(o(0, 0, 0), (0.36 * s, 0.5 * s, 0.4 * s)), ball(o(0, -0.27, 0.13), (0.24 * s, 0.22 * s, 0.26 * s)), limb(o(0, 0.1, 0.37), o(0, -0.08, 0.45), 0.045 * s, 0.075 * s), limb(o(-0.13, 0.13, 0.33), o(0.13, 0.13, 0.33), 0.05 * s), limb(o(-0.09, -0.23, 0.36), o(0.09, -0.23, 0.36), 0.045 * s), limb(o(0, -0.4, 0.0), o(0, -0.75, -0.05), 0.2 * s, 0.24 * s)]
    E = [ball(o(e * 0.14, 0.04, 0.425), (0.095 * s, 0.05 * s, 0.05 * s)) for e in (-1, 1)]; f = blend(0.07 * s, *F); f = cut(f, *E); lid = both(*[ball(o(e * 0.14, 0.035, 0.35), (0.085 * s, 0.042 * s, 0.05 * s)) for e in (-1, 1)]); parts = [f, lid, *[ball(o(e * 0.38, 0.03, 0.02), (0.05 * s, 0.14 * s, 0.09 * s)) for e in (-1, 1)]]
    if nemes:                                                                                                                                                                        # the striped cloth: band on the brow, wings beside the neck, lappets on the chest
        w = blend(0.08 * s, ball(o(0, 0.12, -0.08), (0.45 * s, 0.47 * s, 0.44 * s)), slab(o(0, -0.22, -0.12), (0.52 * s, 0.4 * s, 0.17 * s), 0.1 * s)); w = cut(w, slab(o(0, -0.16, 0.42), (0.31 * s, 0.42 * s, 0.4 * s), 0.12 * s)); parts += [lambda p, w=w: w(p) + 0.012 * s * np.sin((p[:, 1] - c[1]) / s * 62), slab(o(-0.36, -0.75, 0.13), (0.12 * s, 0.32 * s, 0.05 * s), 0.03 * s), slab(o(0.36, -0.75, 0.13), (0.12 * s, 0.32 * s, 0.05 * s), 0.03 * s), limb(o(0, 0.36, 0.36), o(0, 0.55, 0.36), 0.05 * s, 0.035 * s)]
    if crown == "double": parts += [lambda p: np.maximum(np.maximum(np.hypot(p[:, 0] - c[0], p[:, 2] - c[2] + 0.05 * s) - (0.43 + 0.1 * np.clip((p[:, 1] - c[1]) / s, 0, 1)) * s, (p[:, 1] - c[1]) - 0.75 * s), c[1] + 0.22 * s - p[:, 1]), blend(0.1 * s, limb(o(0, 0.6, -0.03), o(0, 1.35, -0.12), 0.34 * s, 0.17 * s), ball(o(0, 1.5, -0.13), 0.17 * s)), slab(o(0, 1.05, -0.42), (0.14 * s, 0.45 * s, 0.05 * s), 0.02 * s)]
    if crown == "plumes": parts += [slab(o(e * 0.13, 1.15, -0.05), (0.13 * s, 0.62 * s, 0.06 * s), 0.05 * s) for e in (-1, 1)] + [ball(o(0, 0.8, 0.03), (0.24 * s, 0.24 * s, 0.07 * s)), slab(o(0, 0.5, -0.03), (0.33 * s, 0.09 * s, 0.33 * s), 0.05 * s)]
    if crown == "curls": parts += [lambda p: np.linalg.norm((p - o(0, 0.12, -0.1)) / (np.array([0.45, 0.5, 0.43]) * s), axis=1) * 0.45 * s - 0.45 * s + 0.06 * s * np.sin(p[:, 0] / s * 21) * np.sin(p[:, 1] / s * 19) * np.sin(p[:, 2] / s * 20)]; parts[-1] = cut(parts[-1], slab(o(0, -0.18, 0.4), (0.3 * s, 0.42 * s, 0.38 * s), 0.1 * s))
    if crown == "beard": q = lambda p: 0.02 * s * np.sin(p[:, 0] / s * 34 + 2 * np.sin(p[:, 1] / s * 9)) * np.sin(p[:, 1] / s * 13 + p[:, 2] / s * 9); a = blend(0.1 * s, ball(o(0, 0.12, -0.1), (0.46 * s, 0.5 * s, 0.45 * s))); a = cut(a, slab(o(0, -0.08, 0.42), (0.31 * s, 0.36 * s, 0.38 * s), 0.12 * s)); b = blend(0.15 * s, ball(o(0, -0.47, 0.17), (0.31 * s, 0.2 * s, 0.2 * s)), ball(o(0, -0.62, 0.15), (0.2 * s, 0.2 * s, 0.14 * s)), limb(o(-0.3, -0.12, 0.12), o(0, -0.42, 0.22), 0.09 * s), limb(o(0.3, -0.12, 0.12), o(0, -0.42, 0.22), 0.09 * s), limb(o(-0.12, -0.17, 0.39), o(0.12, -0.17, 0.39), 0.035 * s)); parts += [lambda p: a(p) + q(p), lambda p: b(p) + q(p), lambda p: np.maximum(np.hypot(p[:, 0] - c[0], p[:, 2] - c[2] + 0.1 * s) - (0.24 + 0.1 * (p[:, 1] - c[1] - 0.6 * s) / s) * s, np.abs(p[:, 1] - c[1] - 0.88 * s) - 0.3 * s)]
    return both(*parts)


def king(h=1.0, crown="double", tray=False, skirt=True):
    """A striding king against his back pillar; tray: Hapy, with the offering table."""
    k = h / 6.6; o = lambda x, y, z: (x * k, y * k, z * k); B = [limb(o(e * 0.42, 2.9, e * 0.12), o(e * 0.42, 1.55, e * 0.45), 0.4 * k, 0.3 * k) for e in (-1, 1)] + [limb(o(e * 0.42, 1.6, e * 0.45), o(e * 0.42, 0.45, e * 0.5), 0.29 * k, 0.17 * k) for e in (-1, 1)] + [limb(o(e * 0.42, 0.38, e * 0.5 - 0.1), o(e * 0.42, 0.33, e * 0.5 + 0.6), 0.17 * k, 0.13 * k) for e in (-1, 1)]
    T = [ball(o(0, 3.0, 0), o(0.8, 0.5, 0.52)), ball(o(0, 3.6, 0), o(0.66, 0.6, 0.45)), ball(o(0, 4.25, 0.04), o(0.95, 0.62, 0.52)), limb(o(-0.88, 4.62, 0), o(0.88, 4.62, 0), 0.27 * k)] + ([ball(o(e * 0.36, 4.25, 0.42), 0.28 * k) for e in (-1, 1)] if tray else [ball(o(e * 0.4, 4.32, 0.36), o(0.4, 0.27, 0.2)) for e in (-1, 1)])
    A = [m for e in (-1, 1) for m in ((limb(o(e * 1.12, 4.55, 0), o(e * 1.1, 3.6, 0.15), 0.25 * k, 0.21 * k), limb(o(e * 1.1, 3.6, 0.15), o(e * 0.8, 3.75, 1.2), 0.2 * k, 0.14 * k)) if tray else (limb(o(e * 1.12, 4.55, 0), o(e * 1.14, 3.6, 0), 0.25 * k, 0.2 * k), limb(o(e * 1.14, 3.6, 0), o(e * 1.06, 2.55, 0.12), 0.2 * k, 0.16 * k), ball(o(e * 1.04, 2.4, 0.14), 0.22 * k)))]
    body = blend(0.22 * k, *B, *T, *A); parts = [body, face(o(0, 5.55, 0.02), 1.05 * k, crown != "plumes", crown), slab(o(0, 2.75, -0.66), o(0.4, 2.75, 0.22), 0.03 * k), slab(o(0, 0.13, 0.1), o(1.0, 0.13, 1.35), 0.04 * k)]
    if skirt: g = lambda p: np.maximum(np.linalg.norm(np.c_[p[:, 0] / (0.86 + 0.1 * (3.2 - p[:, 1] / k)), p[:, 2] / (0.6 + 0.16 * (3.2 - p[:, 1] / k))], axis=1) - k, np.abs(p[:, 1] - 2.55 * k) - 0.75 * k) + 0.02 * k * np.sin(np.arctan2(p[:, 0], p[:, 2]) * 34); parts += [g, limb(o(-0.8, 3.3, 0.0), o(0.8, 3.3, 0.0), 0.1 * k), slab(o(0, 2.5, 0.74), o(0.22, 0.75, 0.09), 0.04 * k, (-0.12, 0, 0))]
    if tray: parts += [slab(o(0, 3.78, 1.15), o(1.0, 0.09, 0.55), 0.03 * k), *[ball(o(x, 3.95, 1.15 + z), 0.16 * k) for x in (-0.6, 0, 0.6) for z in (-0.25, 0.25)]]
    f = both(*parts); f.size = (o(-1.6, 0, -0.9), o(1.6, 7.45 if crown else 6.2, 1.75)); return f


def queen(h=1.0, jar=False):
    """A standing queen as Isis in a thin pleated dress, the knot on her breast; jar: a priest in his mantle holding the Osiris jar."""
    k = h / 6.6; o = lambda x, y, z: (x * k, y * k, z * k); g = lambda p: (1.0 if not jar else 1.6) * 0.02 * k * np.sin(p[:, 0] / k * (24 if not jar else 11) + 1.2 * np.sin(p[:, 1] / k * 1.4)) * sstep(4.9 * k, 3.5 * k, p[:, 1])
    body = blend(0.35 * k, limb(o(-0.33, 3.0, 0), o(-0.33, 0.4, 0.0), 0.5 * k, 0.3 * k), limb(o(0.33, 3.0, 0), o(0.36, 0.4, 0.3), 0.5 * k, 0.3 * k), ball(o(0, 3.1, 0), o(0.86, 0.62, 0.58)), ball(o(0, 3.85, 0), o(0.6, 0.6, 0.42)), ball(o(0, 4.4, 0.02), o(0.8, 0.52, 0.44)), limb(o(-0.72, 4.72, 0), o(0.72, 4.72, 0), 0.23 * k), limb(o(-0.35, 1.7, -0.25), o(-0.4, 0.3, -0.3), 0.4 * k, 0.45 * k), limb(o(0.35, 1.7, -0.2), o(0.4, 0.3, -0.2), 0.4 * k, 0.45 * k))
    arms = [limb(o(0.95, 4.65, 0), o(1.0, 3.75, 0.05), 0.21 * k, 0.17 * k), limb(o(-0.95, 4.65, 0), o(-1.0, 3.75, 0.05), 0.21 * k, 0.17 * k)] + ([limb(o(e * 1.0, 3.75, 0.05), o(e * 0.4, 3.95, 0.75), 0.18 * k, 0.15 * k) for e in (-1, 1)] if jar else [limb(o(e * 1.0, 3.75, 0.05), o(e * 0.98, 2.75, 0.15), 0.16 * k, 0.12 * k) for e in (-1, 1)]); a = blend(0.12 * k, *arms); parts = [lambda p: body(p) + g(p), a, slab(o(0, 2.6, -0.62), o(0.36, 2.6, 0.2), 0.03 * k), slab(o(0, 0.14, 0.05), o(0.95, 0.14, 1.0), 0.04 * k), *[limb(o(e * 0.34, 0.36, 0.2), o(e * 0.34, 0.33, 0.75), 0.14 * k, 0.1 * k) for e in (-1, 1)]]
    parts += [face(o(0, 5.62, 0.06), 1.0 * k, False, None if jar else "curls"), limb(o(0, 5.2, 0), o(0, 4.7, 0), 0.26 * k, 0.3 * k)] + ([blend(0.1 * k, ball(o(0, 4.1, 0.85), 0.33 * k), limb(o(0, 4.4, 0.85), o(0, 4.75, 0.85), 0.14 * k, 0.2 * k))] if jar else [blend(0.05 * k, *[limb(o(e * 0.42, 4.75, 0.3), o(0, 4.12, 0.5), 0.07 * k) for e in (-1, 1)], limb(o(0, 4.15, 0.5), o(0.0, 2.4, 0.66), 0.09 * k, 0.05 * k), ball(o(0, 4.15, 0.5), 0.14 * k))])
    f = both(*parts); f.size = (o(-1.4, 0, -1.0), o(1.4, 6.35, 1.35)); return f


def sphinx(L=1.0, crown=None):
    k = L / 4.4; o = lambda x, y, z: (x * k, y * k, z * k); B = blend(0.3 * k, limb(o(0, 1.05, -1.2), o(0, 1.2, 0.7), 0.5 * k, 0.55 * k), ball(o(0, 0.95, -1.25), o(0.62, 0.6, 0.72)), *[ball(o(e * 0.5, 0.78, -1.15), o(0.27, 0.45, 0.62)) for e in (-1, 1)], ball(o(0, 1.25, 0.85), o(0.52, 0.66, 0.45)), *[limb(o(e * 0.46, 1.0, 0.7), o(e * 0.46, 0.55, 0.75), 0.26 * k, 0.22 * k) for e in (-1, 1)])
    legs = blend(0.1 * k, *[m for e in (-1, 1) for m in (limb(o(e * 0.46, 0.5, 0.6), o(e * 0.46, 0.48, 1.95), 0.19 * k, 0.17 * k), ball(o(e * 0.46, 0.47, 2.05), o(0.2, 0.16, 0.25)), limb(o(e * 0.66, 0.46, -1.0), o(e * 0.68, 0.45, -0.15), 0.18 * k, 0.15 * k))]); tail = blend(0.05 * k, *[limb(o(0.55 + 0.25 * math.sin(a), 0.55 + 0.2 * a / 3, -1.9 + 0.32 * a), o(0.55 + 0.25 * math.sin(a + 0.6), 0.55 + 0.2 * (a + 0.6) / 3, -1.9 + 0.32 * (a + 0.6)), 0.08 * k) for a in np.arange(0, 3, 0.6)])
    f = both(blend(0.1 * k, B, legs), tail, face(o(0, 2.5, 1.0), 1.12 * k, True, crown), slab(o(0, 0.17, 0.05), o(0.92, 0.17, 2.25), 0.03 * k)); f.size = (o(-1.05, 0, -2.3), o(1.05, 3.3 if not crown else 4.4, 2.4)); return f


def naos(h=2.6, w=1.6, d=1.7):
    """A shrine cut from one block, its niche open, a cornice and a low pyramid above."""
    f = both(slab((0, h * 0.42, 0), (w / 2, h * 0.42, d / 2), 0.03), slab((0, h * 0.86, 0.04), (w / 2 + 0.12, h * 0.05, d / 2 + 0.1), 0.05), lambda p: np.maximum(np.maximum(np.abs(p[:, 0]) / (w / 2), np.abs(p[:, 2]) / (d / 2)) * 0.9 * h * 0.2 + (p[:, 1] - h * 0.9) - 0.1 * h, h * 0.88 - p[:, 1])); f = cut(f, slab((0, h * 0.46, d * 0.35), (w * 0.3, h * 0.29, d * 0.55), 0.02), slab((0, h * 0.46, d * 0.5), (w * 0.36, h * 0.33, 0.06), 0.01)); f.size = ((-w / 2 - 0.15, 0, -d / 2 - 0.1), (w / 2 + 0.15, h * 1.1, d / 2 + 0.2)); return f


def stela(h=1.95, w=0.88, t=0.32, rows=14):
    """A round-topped stela, with the lunette and the lines of its writing sunk in the stone."""
    def f(p):
        a = np.maximum(np.maximum(np.abs(p[:, 0]) - w / 2, np.abs(p[:, 2]) - t / 2), np.where(p[:, 1] > h - w / 2, np.hypot(p[:, 0], (p[:, 1] - h + w / 2)) - w / 2, -p[:, 1])); y = (p[:, 1] - 0.08 * h) / (0.62 * h) * rows; q = np.floor(y); g = noise3(np.c_[p[:, 0] * 17 + q * 7.1, q * 3.7, 0 * q], 1.0, 5); ink = (y > 0) & (y < rows) & (np.abs(y - q - 0.5) < 0.32) & (g > 0.5) & (np.abs(p[:, 0]) < w * 0.42); return a + np.where(p[:, 2] > 0, 0.018 * ink, 0)
    f.size = ((-w / 2, 0, -t / 2), (w / 2, h, t / 2)); return f


def carve(f, h, col, k=0.3, s=1, lo=None, hi=None): a, b = f.size if lo is None else (lo, hi); return tint(sculpt(f, a, b, h, col), k, 1.6, s)


def sized(f, g): g.size = f.size; return g


def broken(f, y, s=1, a=0.12, up=True, tilt=0.25): r = np.random.default_rng(s); n = (r.normal(0, tilt), 1 if up else -1, r.normal(0, tilt)); return sized(f, snap(f, (0, y, 0), n, s, a, 1.6))


def laid(m, yaw=0.0, x=0.0, z=0.0, roll=0.0, sink=0.15, up=True, pitch=0.0):
    """A figure lying on the sand on its back (up) or on its face, its middle at (x, z), sunk a little."""
    m.R(-P2 + pitch if up else P2 + pitch, 0, 0); q = (m.v.min(0) + m.v.max(0)) / 2; m.T(*-q).R(0, 0, roll).R(0, yaw, 0); return m.T(x, -m.v[:, 1].min() - sink, z)


def roman(h=1.9, kind="robed", seed=1, wear=0.012):
    """A Roman figure on its base: "robed" (a woman in a long dress and mantle), "youth" (a cloak over one shoulder, a cup held out), "guest" (bending, a wineskin under the arm). The weight on one leg."""
    k = h / 6.6; r = np.random.default_rng(seed); o = lambda x, y, z: (x * k, y * k, z * k); q = 1 if r.random() < 0.5 else -1; lean = 0.55 if kind == "guest" else 0.0; u = lambda x, y, z: o(q * x, y, z + lean * max(0, y - 3) * 0.55)
    leg = [limb(u(0.4, 3.0, 0), u(0.36, 1.7, 0.08), 0.42 * k, 0.29 * k), limb(u(0.36, 1.7, 0.08), u(0.34, 0.45, -0.05), 0.28 * k, 0.16 * k), limb(u(-0.42, 2.95, 0), u(-0.55, 1.7, 0.45), 0.42 * k, 0.28 * k), limb(u(-0.55, 1.7, 0.45), u(-0.6, 0.45, -0.1), 0.27 * k, 0.15 * k)] + [limb(u(x, 0.38, z), u(x * 1.1, 0.34, z + 0.55), 0.15 * k, 0.12 * k) for x, z in ((0.34, -0.1), (-0.6, -0.1))]
    tor = [ball(u(0.05, 3.1, 0), o(0.8, 0.55, 0.52)), ball(u(0.03, 3.75, 0), o(0.64, 0.6, 0.42)), ball(u(-0.02, 4.4, 0.03), o(0.84, 0.62, 0.48)), limb(u(-0.78, 4.68, 0), u(0.78, 4.78, 0), 0.24 * k)]; a1 = [limb(u(0.98, 4.7, 0), u(1.12, 3.75, 0.1), 0.22 * k, 0.18 * k), limb(u(1.12, 3.75, 0.1), u(0.95, 3.5, 0.95), 0.17 * k, 0.13 * k)]; a2 = [limb(u(-0.98, 4.6, 0), u(-1.15, 3.65, -0.1), 0.22 * k, 0.18 * k), limb(u(-1.15, 3.65, -0.1), u(-0.75, 3.1, 0.35), 0.17 * k, 0.13 * k)]
    fold = lambda deep, w=9: lambda p: deep * k * np.sin(np.arctan2(p[:, 0], p[:, 2] - 0.05 * k) * w + 1.6 * np.sin(p[:, 1] / k * 1.3) + p[:, 0] / k * 3); body = blend(0.25 * k, *leg, *tor, *a1, *a2); P = [lambda p: body(p)]
    if kind == "robed": sk = blend(0.4 * k, limb(u(0, 3.0, 0), u(0.05, 0.5, 0.05), 0.8 * k, 0.95 * k), limb(u(-0.4, 2.0, 0.35), u(-0.5, 0.6, 0.25), 0.4 * k, 0.5 * k)); fo = fold(0.07); sk = cut(sk, lambda p: p[:, 1] - 0.24 * k); wrap = blend(0.2 * k, limb(u(0.6, 4.75, -0.05), u(-0.7, 3.0, 0.35), 0.38 * k, 0.4 * k), limb(u(-0.7, 3.0, 0.3), u(0.7, 2.7, 0.2), 0.42 * k, 0.45 * k), limb(u(0.75, 4.5, -0.3), u(0.85, 2.0, -0.25), 0.3 * k, 0.4 * k)); P += [lambda p: sk(p) + fo(p), lambda p: wrap(p) + 0.05 * k * np.sin((p[:, 1] + 0.75 * q * p[:, 0]) / k * 7)]
    else: wrap = blend(0.2 * k, limb(u(0.75, 4.8, 0), u(0.85, 1.6, -0.45), 0.32 * k, 0.4 * k), limb(u(0.6, 3.1, 0.25), u(-0.6, 3.0, 0.2), 0.36 * k, 0.3 * k)); P += [lambda p: wrap(p) + 0.05 * k * np.sin(p[:, 0] / k * 11 + p[:, 2] / k * 6), limb(u(0.75, 0.2, -0.45), u(0.7, 2.3, -0.35), 0.38 * k, 0.28 * k)]
    P += [blend(0.1 * k, limb(u(0.5, 3.9, 0.6), u(1.15, 3.7, 0.9), 0.42 * k, 0.3 * k), limb(u(0.5, 3.9, 0.6), u(0.1, 4.1, 0.9), 0.3 * k, 0.1 * k))] if kind == "guest" else [cut(ball(u(0.95, 3.75, 1.1), 0.24 * k), ball(u(0.95, 3.95, 1.1), 0.2 * k))] if kind == "youth" else []
    c = u(0.05, 5.6, 0.08); P += [face(c, 1.0 * k, False, "curls"), limb(u(0, 4.75, 0), c, 0.27 * k, 0.24 * k), slab(o(0, 0.13, 0.1), o(1.15, 0.13, 0.95), 0.05 * k)]; f = worn(both(*P), wear, 3.0, seed); f.size = (o(-1.7, 0, -1.2), o(1.7, 6.5, 2.4 + lean)); return f


# ── blocks, walls, heaps ──────────────────────────────────────────────────────────────────────────
_U = np.array([-1, -0.86, 0.86, 1.0])


def _cube():
    V, F = [], []
    for a in range(3):
        for s in (-1, 1):
            b, c = (a + 1) % 3, (a + 2) % 3; i0 = len(V)
            for u in _U:
                for v in _U: q = np.zeros(3); q[a], q[b], q[c] = s, u, v; V.append(q)
            for i in range(3):
                for j in range(3): k = i0 + 4 * i + j; t = [(k, k + 4, k + 5), (k, k + 5, k + 1)]; F += t if s > 0 else [x[::-1] for x in t]
    V = np.array(V); u, inv = np.unique(np.round(V, 4), axis=0, return_inverse=True); return u, inv.ravel()[np.array(F)]


_CV, _CF = _cube()


def stone(w, h, d, col, seed=0, r=0.04, rough=0.03, chip=0.25):
    """A squared block with worn edges and, sometimes, a corner knocked off; standing on y = 0."""
    g = np.random.default_rng(seed); b = np.array([w, h, d]) / 2; r = min(r, b.min() * 0.5); u = _CV; a = np.abs(u) > 0.8; v = np.sign(u) * np.where(np.abs(u) == 1, b, b - 1.6 * r) * np.where(a, 1, 0); e = (np.abs(u) == 1).sum(1); v = v * (1 - (e >= 2)[:, None] * (r * 0.42 / b) * (np.abs(u) == 1))
    if g.random() < chip: s = np.sign(g.normal(size=3)); k = (np.sign(u) == s).all(1) & (e >= 1); v[k] -= s * b * g.uniform(0.08, 0.3, 3) * (e[k] / 3)[:, None]
    v = v + rough * (np.stack([noise3(v + 9 * i + seed % 97, 1.9 / max(0.5, b.max()), seed % 1000 + i) for i in range(3)], 1) - 0.5) * 2; m = Mesh(v, _CF.copy(), np.clip(np.array(col) * g.uniform(0.82, 1.14), 0, 1)); m.T(0, h / 2, 0); return m


def wall(a, b, h, th, col, seed, block=(0.9, 1.6), course=0.5, ruin=0.5, fallen=0.35, side=0, top=None, gap=0.012):
    """Courses of worn blocks from a to b (x, z), standing to about h; top(t in 0…1) -> its height; the missing ones lie beside (side: towards which)."""
    r = np.random.default_rng(seed); a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); yaw = math.atan2(*(b - a)); P = []; hh = lambda t: (h * (1 - ruin * 1.7 * max(0, float(fbm(np.array([[t * L * 0.22, seed * 0.7, 0.3]]), 1.0, seed, 3)[0]) - 0.22)) if top is None else top(t)); x = lambda t, o: a + (b - a) * t + o * np.array([math.cos(yaw), -math.sin(yaw)])
    for c in range(int(max(1, h / course)) + 1):
        z = -0.5 * block[0] * (c % 2) * r.random()
        while z < L - 0.2:
            l = r.uniform(*block); z0, z1 = max(0, z), min(L, z + l); z += l
            if z1 - z0 < 0.25: continue
            t = (z0 + z1) / 2 / L; up = hh(t)
            if (c + 0.6) * course < up: q = x(t, r.normal(0, 0.025) * (1 + c)); P.append(stone(th * r.uniform(0.93, 1.0), course - gap, z1 - z0 - gap, col, r.integers(1 << 30), 0.05 * course / 0.5, 0.03).R(r.normal(0, 0.012), yaw + r.normal(0, 0.02), r.normal(0, 0.015)).T(q[0], c * course, q[1]))
            elif c * course < h and r.random() < fallen: s = side or r.choice([-1, 1]); q = x(t, s * (th / 2 + 0.3 + abs(r.normal(0, 1.4)))); P.append(stone(th, course - gap, z1 - z0, col, r.integers(1 << 30), 0.07, 0.05, 0.6).R(r.normal(0, 0.2), yaw + r.normal(0, 0.7), r.normal(0, 0.25)).T(q[0], -0.12, q[1]))
    return P


def heap(n, x, z, sx, sz, size, col, seed, high=0.0, flat=0.6, long=1.6, tilt=0.25):
    """Fallen blocks, lying on each other towards the middle."""
    r = np.random.default_rng(seed); P = []
    for i in range(n): s = size * r.uniform(0.5, 1.25); u, v = r.normal(0, 0.5, 2); k = math.exp(-(u * u + v * v) * 2.2); P.append(stone(s * r.uniform(0.75, 1.1), s * flat * r.uniform(0.7, 1.2), s * long * r.uniform(0.7, 1.3), col, r.integers(1 << 30), 0.08 * s ** 0.5, 0.06 * s, 0.6).R(r.normal(0, tilt), r.uniform(0, 6.28), r.normal(0, tilt)).T(x + sx * u, high * k * r.random() - 0.15 * s, z + sz * v))
    return P


def crag(r_, col, seed, squash=0.6, h=None):
    """Rock built up by old coral: lobes and shelves over each other, overhangs, gaps and pits."""
    g = np.random.default_rng(seed); L = [((g.normal(0, 0.42), g.uniform(-0.35, 0.5), g.normal(0, 0.42)), g.uniform(0.32, 0.62), g.uniform(0.4, 0.95)) for _ in range(9)]
    def f(p):
        q = p / [r_, r_ * squash, r_]; d = np.full(len(p), 9.0)
        for c, s, k in L: e = (np.linalg.norm((q - c) / [1, k, 1], axis=1) - s) * k; w = np.clip(0.5 + (d - e) / 0.16, 0, 1); d = d * (1 - w) + e * w - 0.08 * w * (1 - w)
        n = fbm(q, 2.6, seed + 1, 3) - 0.5; pits = np.maximum(0, noise3(q, 4.2, seed + 2) - 0.62); return (d - 0.34 * n + 0.5 * pits + 0.05 * np.sin(q[:, 1] * 11 + 5 * n)) * r_ * squash
    return tint(sculpt(f, (-1.35 * r_, -1.1 * r_ * squash, -1.35 * r_), (1.35 * r_, 1.25 * r_ * squash, 1.35 * r_), h or r_ / 9, col), 0.5, 1.6 / r_, seed)


def boulder(r_, col, seed, squash=0.7, h=None):
    """A rounded natural rock with facets and cracks."""
    f = lambda p: np.linalg.norm(p * [1, 1 / squash, 1], axis=1) - r_ * (0.72 + 0.62 * fbm(p / r_, 0.9, seed, 2)) - 0.12 * r_ * (np.abs(noise3(p / r_, 1.7, seed + 5) - 0.5) * 2 - 0.4); return tint(sculpt(f, (-1.35 * r_,) * 3, (1.35 * r_,) * 3, h or r_ / 6, col), 0.4, 1.2 / r_, seed)


def drystone(S, a, b, h, seed, col, th=0.6, size=0.36, name="fieldstones"):
    """A low wall of rough stones between two points, put down one by one as copies of a few shapes in the Site."""
    if name + "_0" not in S.shapes:
        for i in range(6): S.shape(f"{name}_{i}", boulder(0.5, tuple(np.array(col) * (0.8 + 0.07 * i)), 70 + i, 0.62, 0.32))
    r = np.random.default_rng(seed); a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); u = (b - a) / max(L, 1e-6); n = np.array([u[1], -u[0]]); yaw = math.atan2(u[0], u[1])
    for c in range(max(1, round(h / (0.5 * size)))):
        for e in (-1, 1):
            z = r.uniform(0, size)
            while z < L:
                s = size * r.uniform(0.75, 1.35); top = h * (1.25 - 0.9 * fbm(np.array([[z * 0.3, seed, 0.0]]), 1.0, seed, 2)[0])
                if (c * 0.5 + 0.1) * size < top and r.random() > 0.07 + 0.05 * c: q = a + u * z + n * e * (th / 2 - 0.4 * s) * (1 - 0.12 * c) + r.normal(0, 0.03, 2); S.put(f"{name}_{r.integers(6)}", q[0], q[1], c * 0.5 * size + 0.02, yaw + r.normal(0, 0.3), r.normal(0, 0.12), r.normal(0, 0.12), s)
                z += s * 0.92
    for _ in range(int(L * 1.1)): q = a + u * r.uniform(0, L) + n * r.normal(0, 0.9); S.put(f"{name}_{r.integers(6)}", q[0], q[1], -0.03, None, r.normal(0, 0.2), r.normal(0, 0.2), size * r.uniform(0.35, 0.9))


def tree(L, r_, col, seed, roots=True, stubs=5, h=0.1):
    """A drowned trunk lying along +z, its roots at the near end, the bark gone, broken at the far one."""
    g = np.random.default_rng(seed); n = 6; p = np.array([(0.25 * math.sin(i * 1.3 + seed) * L / 12, r_ * 0.75 + 0.2 * math.sin(i * 0.9 + seed), L * i / (n - 1)) for i in range(n)]); w = r_ * np.linspace(1, 0.5, n); P = [limb(p[i], p[i + 1], w[i], w[i + 1]) for i in range(n - 1)]
    if roots: P += [m for i in range(7) for t, l in ((i * 0.9 + g.uniform(-0.2, 0.2), r_ * g.uniform(2.2, 4.2)),) for e in (p[0] + np.array([math.cos(t) * l * 0.55, math.sin(t) * l * 0.55, -0.5 * r_]),) for m in (limb(p[0] + (0, 0, 0.2), e, 0.42 * r_, 0.24 * r_), limb(e, p[0] + np.array([math.cos(t + 0.3) * l, math.sin(t + 0.3) * l, -0.2 * r_]), 0.24 * r_, 0.07 * r_))]
    for i in range(stubs): t = g.uniform(0.35, 0.95); c = p[0] + (p[-1] - p[0]) * t; a = g.uniform(-0.3, 3.4); l = g.uniform(0.6, 2.2) * r_ * 2.2; P.append(limb(c, c + np.array([math.cos(a) * l, math.sin(a) * l, 0.6 * l]), 0.3 * r_, 0.1 * r_))
    f = blend(0.35 * r_, *P); q = lambda p_: f(p_) + 0.05 * r_ * np.sin(np.arctan2(p_[:, 1] - 0.7 * r_, p_[:, 0]) * 9 + p_[:, 2] * 0.8) + 0.12 * r_ * (fbm(p_ * [2.5, 2.5, 0.5], 1.0, seed, 3) - 0.5); b = 4.6 * r_; m = sculpt(q, (-b, -b * (0.7 if roots else 0.3), -1.2 * r_), (b, b, L + r_), h, col); return tint(m, 0.45, 1.5, seed)


def tiles(x0, x1, z0, z1, pattern, seed, size=0.12, lost=0.3, y=0.03, bed=(0.45, 0.42, 0.36)):
    """A mosaic: little squares coloured by pattern(u, v) (metres from the middle) -> colours; holes where it is lost."""
    r = np.random.default_rng(seed); x, z = np.arange(x0, x1 - size / 2, size), np.arange(z0, z1 - size / 2, size); g = np.stack(np.meshgrid(x, z, indexing="ij"), -1).reshape(-1, 2) + size / 2; g = g[(fbm(np.c_[g[:, 0], 0 * g[:, 0], g[:, 1]], 0.3, seed, 4) > lost + 0.12)]; n = len(g)
    if not n: return Mesh()
    c = pattern(g[:, 0] - (x0 + x1) / 2, g[:, 1] - (z0 + z1) / 2) * r.uniform(0.86, 1.1, n)[:, None]; e = size * 0.47; P = np.stack([np.c_[g[:, 0] + a * e, np.full(n, y), g[:, 1] + b * e] for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))], 1).reshape(-1, 3); f = (np.arange(n)[:, None, None] * 4 + np.array([(0, 1, 2), (0, 2, 3)])).reshape(-1, 3)
    return keep([Mesh(P, f, np.repeat(np.clip(c, 0, 1), 4, 0)), box(x1 - x0, 0.1, z1 - z0, bed).T((x0 + x1) / 2, y - 0.112, (z0 + z1) / 2)])


# ── columns ───────────────────────────────────────────────────────────────────────────────────────
def shaft_(r, h, col, seed=0, flutes=0, rough=0.35, taper=0.9, both_ends=True):
    """A shaft along +y; its ends broken (rough) or dressed (0); flutes: how many, 0 = the smooth granite ones."""
    n = flutes * 3 if flutes else 20; a = np.linspace(0, 2 * math.pi, n, endpoint=False); k = np.where(np.arange(n) % 3 == 0, 1.0, 0.925) if flutes else np.ones(n); ys = np.linspace(0, 1, max(3, int(h / 0.7) + 1)); R = []
    for i, y in enumerate(ys):
        s = r * (1 - (1 - taper) * y ** 1.6); p = np.c_[np.cos(a) * s * k, np.full(n, y * h), np.sin(a) * s * k]
        if i == len(ys) - 1 or i == 0 and both_ends: p[:, 1] += rough * r * 2 * (fbm(p * [1, 0, 1] + seed, 0.9 / r, seed, 3) - 0.5) * (1 if i else -1)
        R.append(p)
    V = np.vstack(R + [R[0], R[-1]] + [R[0].mean(0)[None] + [0, rough * r * 0.2, 0], R[-1].mean(0)[None] - [0, rough * r * 0.2, 0]]); q = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + j, (i + 1) * n + (j + 1) % n) for i in range(len(ys) - 1) for j in range(n)]; e = len(ys) * n; F = [t for a_, b_, c_, d_ in q for t in ((a_, c_, b_), (b_, c_, d_))] + [(len(V) - 2, e + j, e + (j + 1) % n) for j in range(n)] + [(len(V) - 1, e + n + (j + 1) % n, e + n + j) for j in range(n)]
    return tint(Mesh(V, F, col), 0.3, 1.2, seed)


def capital_(s, col, kind="corinth"):
    """s = the radius of the shaft under it."""
    if kind == "papyrus": a = np.linspace(0, 1, 9); m = lathe([(0.0, 0.0)] + [(s * (1 + 0.95 * t ** 2.6), 2.3 * s * t) for t in a] + [(0.9 * s, 2.32 * s), (0, 2.32 * s)], col, seg=32); k = np.arctan2(m.v[:, 2], m.v[:, 0]); m.v[:, [0, 2]] *= (1 - 0.05 * (np.cos(k * 8) > 0.6))[:, None]; return tint(keep([m, stone(1.7 * s, 0.4 * s, 1.7 * s, col, 1, 0.02).T(0, 2.3 * s, 0)]))
    def leaf(w, h, out):
        n = 6; v = [(x * w * (1 - 0.75 * t ** 2.2) * (1 + 0.16 * math.cos(t * 19) * abs(x)), h * (t if t < 0.86 else 0.86 - (t - 0.86) * 0.9), out * t ** 2.4 + 0.05 * s * (1 - abs(x)) + (0.1 * s if t > 0.86 else 0)) for t in np.linspace(0, 1, n) for x in (-1, -0.5, 0, 0.5, 1)]; return Mesh(v + [(x, y, z - 0.14 * s) for x, y, z in v], [q for i in range(n - 1) for j in range(4) for a in [i * 5 + j] for q in ((a, a + 1, a + 5), (a + 1, a + 6, a + 5), (a + 30, a + 35, a + 31), (a + 31, a + 35, a + 36))], col)
    P = [lathe([(0, 0), (0.98 * s, 0), (1.02 * s, 1.2 * s), (1.35 * s, 2.0 * s), (0, 2.0 * s)], col, seg=20)] + [leaf(0.36 * s, (0.85 if row == 0 else 1.45) * s, 0.27 * s).T(0, 0.02 * s, 0.98 * s).R(0, (i + 0.5 * row) * math.pi / 4, 0) for row in (0, 1) for i in range(8)]
    P += [tube([(1.15 * s * (1 - 0.12 * a) * 0 + (0.95 + 0.3 * math.cos(a) * (1 - a / 9)) * s * 1.18, (1.62 + 0.3 * math.sin(a) * (1 - a / 9)) * s, 0) for a in np.linspace(-1.2, 6.5, 12)], 0.09 * s, col, seg=5).R(0, math.pi / 4 + i * P2, 0) for i in range(4)]; f = lambda p: np.maximum(np.maximum(np.maximum(np.abs(p[:, 0]), np.abs(p[:, 2])) - 1.45 * s, -np.minimum(np.hypot(p[:, 0], np.abs(p[:, 2]) - 3.6 * s), np.hypot(np.abs(p[:, 0]) - 3.6 * s, p[:, 2])) + 2.35 * s), np.abs(p[:, 1] - 2.14 * s) - 0.15 * s)
    return tint(keep(P + [sculpt(f, (-1.5 * s, 1.95 * s, -1.5 * s), (1.5 * s, 2.35 * s, 1.5 * s), 0.17 * s, col)]))


def base_(s, col): return tint(keep([stone(2.9 * s, 0.45 * s, 2.9 * s, col, 2, 0.02)] + [lathe([(0, 0.44 * s), (1.32 * s, 0.44 * s)] + [(1.32 * s + 0.12 * s * math.sin(a), 0.44 * s + 0.15 * s * (1 - math.cos(a))) for a in np.linspace(0.4, math.pi - 0.3, 5)] + [(1.16 * s, 0.78 * s), (1.14 * s, 0.92 * s), (1.2 * s, 0.98 * s), (1.22 * s, 1.08 * s), (1.12 * s, 1.16 * s), (1.0 * s, 1.2 * s), (0, 1.2 * s)], col, seg=28)]))


lie = lambda m, r, yaw=0.0, x=0.0, z=0.0, y=0.0, pitch=0.0: m.R(P2 + pitch, 0, 0).R(0, yaw, 0).T(x, r * 0.8 + y, z)


# ── brick and floors ──────────────────────────────────────────────────────────────────────────────
def bricks(O, U, V, w, h, seed, col=C["brick"], size=(0.23, 0.068), keep_=None, lost=0.03, jit=0.004, bond="flemish", mortar=C["mortar"]):
    """One face of brickwork: O a corner, U and V its directions; keep_(u, v) -> what still stands. The bricks stand 9 mm proud of the mortar."""
    r = np.random.default_rng(seed); U, V, O = (np.array(x, float) for x in (U, V, O)); N = np.cross(U, V); a, b = size; Q, K = [], []
    for j in range(int(h / b)):
        z = -a * 0.75 * (j % 2) if bond == "flemish" else -a * 0.5 * (j % 2); i = 0
        while z < w:
            l = a if (i + j) % 2 or bond != "flemish" else a / 2; i += 1; u0, u1 = max(0, z), min(w, z + l - 0.012); z += l
            if u1 - u0 > 0.04: Q.append((u0, u1, j * b, (j + 1) * b - 0.012)); K.append(j)
    if not Q: return Mesh()
    Q = np.array(Q); m = np.c_[(Q[:, 0] + Q[:, 1]) / 2, (Q[:, 2] + Q[:, 3]) / 2]; ok = keep_(m[:, 0], m[:, 1]) if keep_ else np.ones(len(Q), bool); W = Q[ok]; ok2 = r.random(len(W)) > lost; W2 = W[ok2]; n = len(W2)
    if not len(W): return Mesh()
    e = 0.009 + r.normal(0, jit, n); P = np.stack([np.stack([W2[:, i], W2[:, j], e], 1) for i, j in ((0, 2), (1, 2), (1, 3), (0, 3))], 1).reshape(-1, 3); g = 0.012; W_ = []
    for w_ in W[np.lexsort((W[:, 0], W[:, 2]))]:                                                                                                                                         # the mortar behind, a strip for each run of bricks
        if W_ and abs(W_[-1][2] - w_[2]) < 1e-6 and w_[0] - W_[-1][1] < 0.03: W_[-1][1] = w_[1]
        else: W_.append(list(w_))
    W = np.array(W_); M = np.stack([np.stack([W[:, i] + di, W[:, j] + dj, 0 * W[:, 0]], 1) for i, j, di, dj in ((0, 2, -g, -g), (1, 2, g, -g), (1, 3, g, g), (0, 3, -g, g))], 1).reshape(-1, 3); A = np.vstack([P, M]); v = O + A[:, :1] * U + A[:, 1:2] * V + A[:, 2:] * N
    t = np.array([(0, 1, 2), (0, 2, 3)]); f = (np.arange(len(A) // 4)[:, None, None] * 4 + t).reshape(-1, 3); q = np.clip(np.array(col) * r.uniform(0.62, 1.22, n)[:, None] * np.array([1, 1, 1]) + r.normal(0, 0.02, (n, 1)), 0.03, 1); c = np.vstack([np.repeat(q, 4, 0), np.tile(mortar, (len(M), 1))]); return Mesh(v, f, c)


def brick_shell(a, b, h, th, seed, ruin=0.6, y=0.0, openings=(), top=None, col=C["brick"]):
    """A brick wall from a to b with two faces, its broken top and its ends; openings: (from, to, sill, head) in metres."""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); u = (b - a) / L; n = np.array([-u[1], u[0]]); s = 0.068; T = np.arange(0, L + 0.5, 0.35); H = np.array([top(t / L) if top else h * (1 - ruin * 1.8 * max(0, float(fbm(np.array([[t * 0.35, seed, 0.0]]), 1.0, seed, 3)[0]) - 0.25)) for t in T]); H = np.round(np.maximum(H, s) / s) * s; ht = lambda x: np.interp(np.floor(x / 0.35) * 0.35, T, H); op = lambda x, z: np.any([(x > o[0]) & (x < o[1]) & (z > o[2]) & (z < o[3]) for o in openings], 0) if openings else np.zeros(len(x), bool); ok = lambda x, z: (z < ht(x)) & ~op(x, z); w3 = lambda p, y_: np.array([p[0], y_, p[1]])
    P = [bricks(w3(a + n * th / 2, y), w3(u, 0), (0, 1, 0), L, H.max(), seed, col, keep_=ok), bricks(w3(b - n * th / 2, y), w3(-u, 0), (0, 1, 0), L, H.max(), seed + 1, col, keep_=lambda x, z: ok(L - x, z))]; q = []
    for i in range(len(T) - 1):                                                                                                                                                      # the core seen from above, step by step
        x0, x1 = T[i], min(L, T[i] + 0.35)
        if x1 - x0 < 0.02: continue
        xs = np.array([(x0 + x1) / 2]); zz = sorted({0.0, H[i], *[z for o in openings if o[0] < xs[0] < o[1] for z in o[2:4] if z < H[i]]}); segs = [(p0, p1) for p0, p1 in zip(zz, zz[1:]) if p1 - p0 > 0.02 and not op(xs, np.array([(p0 + p1) / 2]))[0]]
        for p0, p1 in segs: c = a + u * (x0 + x1) / 2; q.append(box(th - 0.004, p1 - p0 - 0.006, x1 - x0, tuple(np.array(C["mortar"]) * 0.6 + np.array(col) * 0.3)).R(0, math.atan2(u[0], u[1]), 0).T(c[0], y + p0, c[1]))
    return keep(P + q)


def brick_heap(n, x, z, sx, sz, seed, col=C["brick"], high=0.25):
    """Loose bricks and lumps of fallen wall."""
    r = np.random.default_rng(seed); P = []
    for i in range(n):
        u, v = r.normal(0, 0.5, 2); k = math.exp(-2 * (u * u + v * v)); y = high * k * r.random(); q = tuple(np.clip(np.array(col) * r.uniform(0.65, 1.2), 0, 1)); m = box(0.11, 0.062, 0.225, q)
        P.append(m.R(r.normal(0, 0.35), r.uniform(0, 6.28), r.normal(0, 0.35)).T(x + sx * u, y - 0.01, z + sz * v))
    return P


def paving(x0, x1, z0, z1, size, cols, seed, lost=0.25, y=0.0, jit=0.02, th=0.12):
    """A floor of slabs, sunk and broken here and there."""
    r = np.random.default_rng(seed); P = []; nx, nz = max(1, int((x1 - x0) / size[0])), max(1, int((z1 - z0) / size[1])); a, b = (x1 - x0) / nx, (z1 - z0) / nz
    for i in range(nx):
        for j in range(nz):
            x, z = x0 + (i + 0.5) * a, z0 + (j + 0.5) * b
            if fbm(np.array([[x * 0.16, 0, z * 0.16]]), 1.0, seed, 3)[0] < lost + 0.25: continue
            m = box(a - 0.015, th, b - 0.015, tuple(np.array(cols[r.integers(len(cols))]) * r.uniform(0.85, 1.1))); P.append(m.R(r.normal(0, jit), 0, r.normal(0, jit)).T(x, y - th + 0.03 + r.normal(0, 0.012), z))
    return P


# ── small things ──────────────────────────────────────────────────────────────────────────────────
JARS = dict(greek=[(0, 0), (0.045, 0.01), (0.05, 0.06), (0.13, 0.22), (0.19, 0.42), (0.2, 0.58), (0.15, 0.72), (0.065, 0.8), (0.055, 0.96), (0.075, 0.98), (0.075, 1.02), (0.05, 1.02), (0.04, 0.9)], egypt=[(0, 0), (0.05, 0.02), (0.12, 0.15), (0.16, 0.35), (0.165, 0.6), (0.13, 0.76), (0.06, 0.84), (0.055, 0.92), (0.07, 0.95), (0.05, 0.95), (0.04, 0.85)], roman=[(0, 0), (0.05, 0), (0.06, 0.1), (0.14, 0.25), (0.15, 0.7), (0.12, 0.82), (0.06, 0.9), (0.06, 1.08), (0.08, 1.12), (0.055, 1.12), (0.045, 0.95)])


def jar(kind="greek", col=C["clay"], broken_=0.0, seed=1):
    p = JARS[kind]; m = lathe(p, col, seg=16); H = max(q[1] for q in p); P = [m] + [tube([(e * 0.05, H - 0.08, 0), (e * 0.13, H - 0.06, 0), (e * 0.155, H - 0.14, 0), (e * 0.15, H * 0.72, 0)], 0.017, col, seg=5) for e in (-1, 1)]; m = keep(P)
    if broken_: m = refine(m, 0.06); q = m.v[m.f].mean(1); m.f = m.f[q[:, 1] + 0.12 * (fbm(q, 6, seed, 2) - 0.5) < H * (1 - broken_)]; m = compact(m); m.v += 0
    return tint(m, 0.35, 5, seed).T(0, -H / 2, 0).R(P2 - 0.12, 0, 0).T(0, 0.15, 0)


def anchor_(s, col, holes=1, h=0.1):
    """A pierced stone anchor lying flat, s its length."""
    f = lambda p: np.maximum(np.maximum(np.abs(p[:, 2]) - 0.5 * s, np.abs(p[:, 0]) - (0.4 - 0.16 * np.clip(p[:, 2] / s + 0.2, -0.3, 1)) * s), np.abs(p[:, 1]) - 0.1 * s) - 0.03; f = blend(0.04, f); g = cut(f, *[lambda p, x=x, z=z: np.hypot(p[:, 0] - x * s, p[:, 2] - z * s) - 0.075 * s for x, z in ((0, 0.32), (-0.19, -0.3), (0.19, -0.3))[:holes]]); return tint(sculpt(worn(g, 0.012, 4), (-0.5 * s, -0.16 * s, -0.55 * s), (0.5 * s, 0.16 * s, 0.55 * s), h * s, col), 0.35, 3).T(0, 0.06 * s, 0)


def boat(L, B, seed, col=C["wood"], left=0.7, deep=1.1):
    """The bottom of a small ancient ship lying in the sand: short thick planks laid like bricks, frames, a keelson; what is left of the sides uneven."""
    r = np.random.default_rng(seed); w = lambda t: B / 2 * max(0.02, (1 - abs(2 * t - 1) ** 2.4)) ; pt = lambda t, s, k=0.0: np.array([w(t) * math.sin(s * 1.15) / math.sin(1.15), deep * (1 - math.cos(s * 1.15)) * 1.6 * (0.6 + 0.8 * abs(2 * t - 1) ** 2) + 0.35 * abs(2 * t - 1) ** 3 * deep + k, (t - 0.5) * L]); P = []; n = 9
    def strip(A, B_, th, c): A, B_ = np.array(A), np.array(B_); d = np.array([0, th, 0]); m = len(A); v = np.vstack([A, B_, A - d, B_ - d]); f = [q for i in range(m - 1) for q in ((i, m + i, i + 1), (i + 1, m + i, m + i + 1), (2 * m + i, 2 * m + i + 1, 3 * m + i), (2 * m + i + 1, 3 * m + i + 1, 3 * m + i), (i, i + 1, 2 * m + i), (i + 1, 2 * m + i + 1, 2 * m + i), (m + i, 3 * m + i, m + i + 1), (m + i + 1, 3 * m + i, 3 * m + i + 1))] + [(0, 2 * m, m), (m, 2 * m, 3 * m), (m - 1, 2 * m - 1, 3 * m - 1), (2 * m - 1, 4 * m - 1, 3 * m - 1)]; return Mesh(v, [q[::-1] for q in f], tuple(np.clip(np.array(col) * c, 0, 1)))
    for i in range(-n, n):
        s0, s1 = i / n, (i + 1) / n; t = 0.03 + 0.05 * (i % 2)
        while t < 0.95:
            l = r.uniform(1.6, 2.6) / L; t1 = min(0.97, t + l); up = max(abs(s0), abs(s1)); lim = left + 0.5 * (fbm(np.array([[t * 5, seed, 0.2 * np.sign(s0)]]), 1.0, seed, 2)[0] - 0.5)
            if up < lim and r.random() > 0.06: q = np.linspace(t, t1 - 0.02 / L, 4); P.append(strip([pt(x, s0 + 0.006) for x in q], [pt(x, s1 - 0.006) for x in q], 0.07, r.uniform(0.7, 1.15)))
            t = t1
    for t in np.arange(0.12, 0.9, 1.5 / L): lim = left + 0.35 * r.random() - 0.1; q = [pt(t, s, 0.09) for s in np.linspace(-lim, lim, 12)]; P.append(tube(q, 0.075, tuple(np.array(col) * r.uniform(0.7, 1.0)), seg=5))
    return keep(P + [tube([pt(t, 0, 0.16) for t in np.linspace(0.08, 0.92, 9)], 0.11, col, seg=6)])


# ── the site ──────────────────────────────────────────────────────────────────────────────────────
class Site:
    """solid: what the sand banks up against; loose: laid on the sand; copies: repeated shapes with their places."""

    def __init__(self, seed): self.solid, self.plain, self.I, self.shapes, self.r, self.seed = {}, {}, {}, {}, np.random.default_rng(seed), seed
    def add(self, name, ms, key="stone"): self.solid.setdefault((name, key), []).extend(ms if isinstance(ms, list) else [ms]); return self
    def lay(self, name, ms, key="artefact"): self.plain.setdefault((name, key), []).extend(ms if isinstance(ms, list) else [ms]); return self
    def shape(self, name, m, key="stone"): self.shapes[name] = (m, key); return self
    def put(self, name, x, z, y=0.0, yaw=None, rx=0.0, rz=0.0, s=1.0, on=True): self.I.setdefault(name, []).append((x, y, z, self.r.uniform(0, 6.28) if yaw is None else yaw, rx, rz, s, on)); return self

    def turn(self, a):
        """The whole place turned about the vertical (to face the light)."""
        c, k = math.cos(a), math.sin(a); [m.R(0, a, 0) for D in (self.solid, self.plain) for l in D.values() for m in l]
        for n, E in self.I.items(): self.I[n] = [(x * c + z * k, y, z * c - x * k, w + a, *o) for x, y, z, w, *o in E]
        return self

    def write(self, out, depth, drift=0.3, muds=(), lighten=0.012, sand=True, ground=None, extra=None, mats=None, hole=None):
        from scenekit import bake_ao, write_model, instances, material
        from dresskit import sediment_field, zone_of, SED_BASE
        from fixkit import fix_meshes
        from placekit import _mats
        from hullkit import _q, qmul
        from simplify import simplify
        out.parent.mkdir(parents=True, exist_ok=True); zone = zone_of(depth); solid = [(n, keep(ms), k) for (n, k), ms in self.solid.items()]; plain = [(n, keep(ms), k) for (n, k), ms in self.plain.items()]; full = os.environ.get("SEA3D_NO_FIX") != "1"
        if full: fix_meshes([m for _, m, k in solid if k != "brick"], [m for _, m, k in solid if k == "brick"], settle=True, log=print)   # (thousands of bricks, each one a piece: they only hold up the rest)
        S = [m for _, m, _ in solid]; parts = []
        if sand:
            if ground:                                              # a mound of the place's own: a sheet of sand that follows ground(x, z)
                b = np.vstack([m.v for m in S] + [np.array([q[:3] for q in E], float) for E in self.I.values()]); hAt = ground; x, z = (np.arange(b[:, i].min() - 14, b[:, i].max() + 14, max(0.6, float(np.ptp(b[:, [0, 2]], 0).max()) / 130)) for i in (0, 2)); X, Z = np.meshgrid(x, z, indexing="ij"); Y = hAt(X.ravel(), Z.ravel()); n = len(z); i = (np.arange(len(x) - 1)[:, None] * n + np.arange(n - 1)).ravel()
                F = np.vstack([np.stack([i, i + 1, i + n], 1), np.stack([i + n, i + 1, i + n + 1], 1)]); F = F[(Y[F] > 0.0).any(1) if not hole else np.hypot(X.ravel()[F].mean(1), Z.ravel()[F].mean(1)) > hole]; k, F = np.unique(F, return_inverse=True); V = np.stack([X.ravel(), np.where((Y > 0) | bool(hole), Y, -0.25), Z.ravel()], 1)[k]; sed = Mesh(V, F.reshape(-1, 3), SED_BASE[zone])
            else: sed, hAt = sediment_field(S, list(muds), zone, self.seed, drift=drift)
            if not ground and sed.tris > 60000: sed, hAt = sediment_field(S, list(muds), zone, self.seed, cell=math.sqrt(sed.tris / 50000), drift=drift)
            if not sed.tris: sed = None
            base = SED_BASE[zone]
            for m in S: k = 0.6 * sstep(0.5, -0.15, m.v[:, 1] - hAt(m.v[:, 0], m.v[:, 2])); m.c = m.c * (1 - k[:, None]) + (base * 0.8)[None] * k[:, None]
        else: hAt = ground or (lambda x, z: 0 * np.asarray(x, float)); sed = None
        for _, m, _ in plain: m.v[:, 1] += hAt(m.v[:, 0], m.v[:, 2])
        T = S + [m for _, m, _ in plain] + ([sed] if sed is not None else []); cell = max(0.4, float(np.ptp(np.vstack([m.v for m in S]), 0).max()) / 260)
        lit = [(m, m.c.copy()) for _, m, k in solid if k == "dry"]                # rooms with their lamps on: only a soft shade in the corners
        bake_ao(T, occluders=S + ([sed] if sed is not None else []), ground=(lambda X, Z: np.zeros_like(X)) if sand and not hole else None, cell=cell, rays=22, reach=8, strength=0.8)
        for m, c in lit: q = m.c.mean(1) / np.maximum(c.mean(1), 1e-3); m.c = c * (0.62 + 0.38 * np.clip(q / max(1e-3, np.percentile(q, 92)), 0, 1))[:, None]
        if sed is not None: lum = sed.c.mean(1); ref = np.percentile(lum, 90); sed.c = np.minimum(sed.c / ref * base.mean() * (base / base.mean())[None], base[None]); parts.append(("sediment", simplify(sed, 0.03, 0.4) if full else sed, "sediment"))
        INS = []
        for n, E in self.I.items():
            m, key = self.shapes[n]; bake_ao([m], occluders=[m], ground=None, cell=max(0.05, float(np.ptp(m.v, 0).max()) / 40), rays=18, reach=1.5, strength=0.7); e = np.array([q[:7] for q in E], float); on = np.array([q[7] for q in E], bool); p = e[:, :3].copy(); p[:, 1] += np.where(on, hAt(p[:, 0], p[:, 2]), 0)
            INS.append((n, m, key, instances(p, rot=np.array([qmul(_q(q[3], 1), qmul(_q(q[4], 0), _q(q[5], 2))) for q in e]), scale=np.repeat(e[:, 6:7], 3, 1)))); print(n, len(E), "x", len(m.f))
        parts = [(n, simplify(m, lighten, 0.5) if full and lighten and k in ("stone", "rock", "wood") else m, k) for n, m, k in solid] + parts + plain + (extra or []); M = _mats() | {"brick": material(rough=0.95)} | (mats or {}); used = {p[2] for p in parts} | {e[2] for e in INS}; tris, size = write_model(out, parts, {k: v for k, v in M.items() if k in used}, instanced=INS, fix=False, coarse=True)
        print(f"{out}: {tris:,} triangles, {size / 2**20:.2f} MB, zone {zone}"); return tris, size
