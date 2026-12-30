"""
Submarines: a pressure hull and an outer hull drawn as rings (sections by angle), so that round hulls keep their shape and can be broken open.
Author: Álvaro C. Chulvi (with AI assistance). Code: see the licence of the repository.
"""
from __future__ import annotations

import math

import numpy as np

from hullkit import corrode
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from warkit import Warship, P2
from wreckkit import refine, rng_hash
from yardkit import keep


def ring(zd, sec, a, b, col, seed, new, n=40, step=1.4, rot=0.05, cut=None, plate=6.0, rows=10, thick=0.05, cell=3.0, fine=1.2, caps=False, dent=0.03, at=()):
    """A hull of rings. sec(d, th) -> (x, y), arrays; th from the keel round by port. col: a colour or col(d, y). cut(p): positive = gone (only on the wreck)."""
    ds = np.unique(np.r_[np.arange(a, b, step), b, [q for q in at if a < q < b]]); th = np.linspace(0, 2 * math.pi, n + 1); D, T = np.meshgrid(ds, th, indexing="ij"); X, Y = sec(D, T); X, Y = np.broadcast_to(X, D.shape).copy(), np.broadcast_to(Y, D.shape).copy()
    row = np.floor(T / (2 * math.pi) * rows).astype(int) % rows; pn = np.floor(D / plate + 0.5 * (row % 2)).astype(np.int64); h = rng_hash(pn, row, np.full(D.shape, seed % 97))
    if not new: c = Y.mean(1, keepdims=True); q = 1 - dent * (h - 0.4) / np.maximum(np.hypot(X, Y - c), 0.6); X, Y = X * q, c + (Y - c) * q
    k = n + 1; i, j = np.meshgrid(np.arange(len(ds) - 1), np.arange(n), indexing="ij"); q = (i * k + j).ravel(); f = np.vstack([np.stack([q, q + 1, q + k], 1), np.stack([q + 1, q + k + 1, q + k], 1)]); m = Mesh(np.stack([X.ravel(), Y.ravel(), zd(D).ravel()], 1), f)
    p = m.v[m.f]; nn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); mid = p.mean(1); cy = np.interp(-mid[:, 2], -zd(ds), Y.mean(1)); m.f = m.f if (nn[:, 0] * mid[:, 0] + nn[:, 1] * (mid[:, 1] - cy)).sum() > 0 else m.f[:, ::-1]
    m.c = (col(D.ravel(), Y.ravel()) if callable(col) else np.tile(np.asarray(col, float), (len(m.v), 1))) * ((0.93 + 0.12 * h.ravel()) if new else (0.8 + 0.4 * h.ravel()))[:, None]
    return m if new else corrode(m, rot, seed, cell=cell, fine=fine, cut=cut, thick=thick)


def disc(zd, sec, d, col, face, n=32, m=5, holes=None, new=True, seed=1, rot=0.06, cell=1.6, fine=0.7):
    """A flat or torn end: the section at d filled in. face: +1 looks forward, -1 aft. holes(p): positive = open."""
    th = np.linspace(0, 2 * math.pi, n + 1)[:-1]; X, Y = sec(np.full(n, d), th); c = np.array([X.mean(), Y.mean()]); v = [(c[0], c[1], zd(d))] + [(c[0] + (x - c[0]) * k / m, c[1] + (y - c[1]) * k / m, zd(d)) for k in range(1, m + 1) for x, y in zip(X, Y)]
    f = [(0, 1 + i, 1 + (i + 1) % n) for i in range(n)] + [t for k in range(m - 1) for i in range(n) for a, b in [(1 + k * n + i, 1 + k * n + (i + 1) % n)] for t in ((a, a + n, b), (b, a + n, b + n))]; q = Mesh(v, f, col); p = q.v[q.f]; nz = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2].sum(); q = q if nz * face > 0 else Mesh(q.v, q.f[:, ::-1], q.c)
    return q if new and holes is None else corrode(q, 0 if new else rot, seed, cell=cell, fine=fine, cut=holes)


def foil(span, c0, c1, th, col, sweep=0.0, flap=0.0, n=3, bare=None):
    """A diving plane or fin: root at the origin, reaching along +x, leading edge towards +z. flap: angle of its after part. bare: colour of the ribs when its skin has gone."""
    prof = [(0.0, 0.0), (0.06, 0.6), (0.25, 1.0), (0.55, 0.85), (1.0, 0.08), (1.0, -0.08), (0.55, -0.85), (0.25, -1.0), (0.06, -0.6)]; S = np.linspace(0, 1, n + 1); v, k = [], len(prof)
    for s in S:
        c = c0 + (c1 - c0) * s; t = th * (0.45 + 0.55 * (c / c0))
        for u, w in prof: z = -(u * c) - sweep * s; y = w * t / 2; y -= max(0.0, u - 0.55) * c * math.tan(flap); v.append((s * span, y, z))
    f = [t for i in range(n) for j in range(k) for q in [(j + 1) % k] for t in ((i * k + j, i * k + q, (i + 1) * k + j), (i * k + q, (i + 1) * k + q, (i + 1) * k + j))] + [(n * k, n * k + j, n * k + j + 1) for j in range(1, k - 1)] + [(0, j + 1, j) for j in range(1, k - 1)]; m = Mesh(v, f, col); p = m.v[m.f]; vol = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum(); m = m if vol > 0 else Mesh(m.v, m.f[:, ::-1], m.c)
    if bare is None: return m
    return keep([tube([(0, 0, -c0 * q), (span, 0, -c1 * q - sweep)], th * 0.3, bare, seg=5) for q in (0.05, 0.4, 0.97)] + [box(0.05, th * 0.7, (c0 + (c1 - c0) * s), bare).T(s * span, -th * 0.35, -sweep * s - (c0 + (c1 - c0) * s) / 2) for s in np.linspace(0.08, 1, max(3, int(span / 0.45)))])


class Sub(Warship):
    """half(d, y) is the PRESSURE hull (what one can move about in): a circle r(d) about the axis cy(d)."""

    def setup(self, r, cy, floor=None):
        self.r, self.cy = r, cy; self.half = lambda d, y=None: np.sqrt(np.maximum(r(np.asarray(d, float)) ** 2 - ((np.asarray(cy(np.asarray(d, float)) if y is None else y, float)) - cy(np.asarray(d, float))) ** 2, 4e-6)); self.keel = lambda d: cy(np.asarray(d, float)) - r(np.asarray(d, float)); self.top = lambda d: float(cy(d) + r(d)); self.deck_at = lambda d: cy(np.asarray(d, float)) + r(np.asarray(d, float)) * 0.9; return self

    def round_(self, g=0.0): return lambda d, th: ((self.r(d) + g) * np.sin(th), self.cy(d) - (self.r(d) + g) * np.cos(th))

    def ribs(self, a, b, step, g=-0.02, deep=0.16, w=0.1, col=None, th=(0.0, 2 * math.pi), n=20):
        """The ring frames inside the pressure hull."""
        P = []; sec = self.round_(g); t = np.linspace(*th, n + 1)
        for d in np.arange(a, b, step):
            x, y = sec(np.full(n + 1, d), t); x2, y2 = self.round_(g - deep)(np.full(n + 1, d), t); z = self.zd(d); v = np.vstack([np.c_[x, y, 0 * x + z - w / 2], np.c_[x2, y2, 0 * x + z - w / 2], np.c_[x2, y2, 0 * x + z + w / 2], np.c_[x, y, 0 * x + z + w / 2]]); k = n + 1
            f = np.array([q for r_ in range(3) for i in range(n) for a_ in [r_ * k + i] for q in ((a_, a_ + 1, a_ + k), (a_ + 1, a_ + k + 1, a_ + k))]); m = Mesh(v, f, col or self.C["black"]); p = m.v[m.f]; s = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); c = float(self.cy(d)); i = np.abs(p[:, :, 2] - z - w / 2).max(1) < 1e-6; m = m if s[i][:, 2].sum() > 0 else Mesh(m.v, m.f[:, ::-1], m.c); P.append(m)
        return P

    def wallat(self, d, doors, seed, col=None, rot=0.05, new=False):
        """A round bulkhead with openings [(x, y, half width, half height)]."""
        def h(p): return np.max([1 - np.maximum(np.abs(p[:, 0] - x) / u, np.abs(p[:, 1] - y) / v) ** 1 for x, y, u, v in doors], 0) * 0.8 if doors else np.full(len(p), -3.0)
        P = [disc(self.zd, self.round_(-0.03), d, col or self.C["in"], 1, holes=h, new=False, seed=seed, rot=rot)]
        for x, y, u, v in doors: P.append(tube([(x + u * math.copysign(abs(math.cos(a)) ** 0.5, math.cos(a)), y + v * math.copysign(abs(math.sin(a)) ** 0.5, math.sin(a)), self.zd(d)) for a in np.linspace(0, 2 * math.pi, 17)], 0.05, self.C["grey"], seg=5))
        return P


def valves(r, C, n, w, h, seed=0):
    """A bank of hand wheels, gauges and pipes against a wall: in the plane z = 0, facing +z, its foot at y = 0."""
    P = [box(w, h * 0.9, 0.05, C["in"]).T(0, 0.05, -0.12)] + [tube([(x, 0, -0.03), (x, h, -0.03)], 0.035, C["grey"], seg=5) for x in np.linspace(-w / 2 + 0.1, w / 2 - 0.1, max(2, int(w / 0.32)))]
    for _ in range(n):
        x, y, q = r.uniform(-w / 2 + 0.15, w / 2 - 0.15), r.uniform(0.3, h - 0.15), r.uniform(0.08, 0.2)
        if r.random() < 0.65: P += [lathe([(q - 0.02, -0.018), (q + 0.02, 0), (q - 0.02, 0.018)], C[("grey", "black", "brass")[r.integers(3)]], seg=12, axis="z").T(x, y, 0.16), box(2 * q, 0.03, 0.02, C["black"]).T(x, y - 0.015, 0.16), box(0.03, 0.03, 0.3, C["grey"]).T(x, y - 0.015, 0.02)]
        else: P += [cyl(q, q, 0.07, C["brass"], seg=12).R(P2, 0, 0).T(x, y, 0.0)]
    return keep(P)
