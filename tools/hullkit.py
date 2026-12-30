"""
hullkit — what a steel ship that can be explored inside is made of (needs numpy).

    S = Ship(L, half, deck, rows, plate)     half(d, y or None) -> half width; deck(d) -> height of the main deck
    S.shell(…)  S.floor(…)  S.cross(…)  S.portholes(…)      plus corrode(), bar(), Things, on_side(), silt()

Coordinates while building: d = metres from the stem, x (+ = port), y over the keel, z = L/2 - d. The wreck's script then
lays everything on the seabed with one function. (Q25173_wreck.py has its own copy of these, from which they come.)
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, tube, fbm
from wreckkit import weld, refine, tear, eaten, rng_hash

_q = lambda a, i: np.array([math.sin(a / 2) if k == i else 0.0 for k in range(3)] + [math.cos(a / 2)])


def qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def facing(n):
    """The turn that takes +z to the direction n, keeping upright."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    return qmul(_q(math.atan2(n[0], n[2]), 1), _q(-math.asin(np.clip(n[1], -1, 1)), 0))


def corrode(m, rot, seed, cell=2.6, fine=1.2, thick=0.05, cut=None, where=None, size=0.5, edge=0.7):
    """A skin of steel with its rust holes (rot 0…1) and what `cut` takes away (a field: positive = gone)."""
    m = weld(m)
    if not len(m.f):
        return m
    hole = lambda p: eaten(p, seed, rot * (where(p) if where else 1.0), size) * 6 if rot else np.full(len(p), -9.0)
    f = (lambda p: np.maximum(hole(p), cut(p))) if cut else hole
    m = refine(m, cell)
    if rot or cut:
        m = refine(m, fine, lambda p: np.abs(f(p)) < 0.45)
    if cut and edge < 1:
        m = refine(m, fine * edge, lambda p: np.abs(cut(p)) < 0.3)
    return tear(m, f, thick=thick)


def bar(a, b, h, w, col, n=1):
    """An angle bar from a to b: a web h deep and a flange w wide along the bottom."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, n + 1)[:, None]; p = a + (b - a) * t
    s = np.cross(b - a, [0, 1, 0]); s /= np.linalg.norm(s); m = n + 1; i = np.arange(n)
    v = np.vstack([p, p - [0, h, 0], p - [0, h, 0] + s * w])
    return Mesh(v, np.vstack([np.stack([i, i + 1, m + i + 1], 1), np.stack([i, m + i + 1, m + i], 1), np.stack([m + i, m + i + 1, 2 * m + i + 1], 1), np.stack([m + i, 2 * m + i + 1, 2 * m + i], 1)]), col)


def on_side(m, x, y, z, spin=0.0):
    """Something flat (lying on y = 0), now on the port wall of a ship that lies on her port side."""
    return m.R(0, spin, 0).R(0, 0, math.pi / 2).T(x, y, z)


def q_side(spin=0.0):
    return qmul(_q(math.pi / 2, 2), _q(spin, 1))


class Things:
    """The repeated pieces with baked detail, in ship coordinates. lay: points of the ship -> on the seabed; turn: its rotation."""

    def __init__(self, L, lay, turn, outside=()):
        self.I = {}; self.L, self.lay, self.turn, self.outside = L, lay, turn, set(outside)

    def put(self, kind, d, x, y, yaw=0.0, rx=0.0, rz=0.0, s=1.0, q=None):
        q = qmul(_q(yaw, 1), qmul(_q(rx, 0), _q(rz, 2))) if q is None else q
        self.I.setdefault(kind, []).append((x, y, self.L / 2 - d, q, s))

    def out(self, K, shapes=None):
        """shapes: {kind: mesh} for what is made of several parts. ":" in a name keeps copies apart (outside / inside)."""
        from scenekit import instances
        res = []
        for k, E in self.I.items():
            base, _, side = k.partition(":"); part = (shapes or {}).get(base); part = K.part(base) if part is None else part
            p = self.lay(np.array([e[:3] for e in E], float))
            sc = np.array([np.ones(3) * e[4] if np.isscalar(e[4]) else e[4] for e in E], float)
            far = base in self.outside and side != "i" or side == "o"
            res.append((("fittings_" if far else "cargo_") + base + ("_" + side if side else ""), part, instances(p, rot=np.array([qmul(self.turn, e[3]) for e in E]), scale=sc)))
            print(k, len(E), "x", len(part.f))
        return res


class Ship:
    def __init__(self, L, half, deck, rows, plate=7.0):
        self.L, self.half, self.deck, self.rows, self.plate = L, half, deck, np.asarray(rows, float), plate

    def zd(self, d):
        return self.L / 2 - d

    def dist(self, p):
        return self.L / 2 - p[:, 2]

    def skin(self, d, y, side):
        """Half width of the shell at each point, plate by plate: laps, dents, the steel sunk between the frames."""
        d, y, side = np.broadcast_arrays(np.asarray(d, float), np.asarray(y, float), np.asarray(side, float))
        R = self.rows; row = np.clip(np.searchsorted(R, y, "right") - 1, 0, len(R) - 2)
        u = np.clip((y - R[row]) / (R[row + 1] - R[row]), 0, 1); q = d / self.plate + 0.5 * (row % 2); n = np.floor(q).astype(np.int64)
        h = rng_hash(row, n, side.astype(np.int64)); belly = np.sin(u * math.pi) * np.sin((q - n) * math.pi)
        o = 0.05 * (row % 2) + 0.04 * (h - 0.5) - 0.22 * belly * np.maximum(0, h - 0.45) - 0.035 * np.sin(d / 0.8 * math.pi) ** 2 * belly
        x = self.half(d, y)
        return x + o * np.minimum(1, x / 1.5)

    def shell(self, d0, d1, top, col, rot, seed, cut=None, step=1.4, where=None, cell=3.0, fine=1.3):
        """Both sides, as two meshes, from the keel to top(d). col(d, y) -> (N, 3)."""
        ds = np.r_[np.arange(d0, d1, step), d1]; out = []; e = np.array([q for q in getattr(self, "stations", ()) if d0 < q < d1])
        if len(e): ds = np.unique(np.r_[ds[(ds < e.min() - 0.3) | (ds == d1)], e])          # closer stations where the hull turns quickly
        ys = [q for a, b in zip(self.rows[:-1], self.rows[1:]) for q in (a + 0.02, b - 0.02)]; ys[0] = 0.0; ys = np.array(ys); n = len(ys)
        for s in (-1, 1):
            D, Y = np.meshgrid(ds, ys, indexing="ij"); t = np.array([float(top(d)) for d in ds])[:, None]; Y = np.minimum(Y, t); Y[:, -1:] = t
            X = self.skin(D, Y, s) * s; lo = self.keel(D); Y = np.maximum(Y, lo)
            i, j = np.meshgrid(np.arange(len(ds) - 1), np.arange(n - 1), indexing="ij"); q = (i * n + j).ravel()
            f = np.vstack([np.stack([q, q + n, q + 1], 1), np.stack([q + 1, q + n, q + n + 1], 1)])
            m = Mesh(np.stack([X.ravel(), Y.ravel(), self.zd(D).ravel()], 1), f if s > 0 else f[:, ::-1])
            row = np.clip(np.searchsorted(self.rows, Y.ravel(), "right") - 1, 0, len(self.rows) - 2); pn = np.floor(D.ravel() / self.plate + 0.5 * (row % 2)).astype(np.int64)
            h = rng_hash(pn, row, np.full(len(row), s + 7)); m.c = col(D.ravel(), Y.ravel()) * (0.8 + 0.4 * h)[:, None]
            out.append(corrode(m, rot, seed + s, cell=cell, fine=fine, cut=(lambda p, s=s: cut(p, s)) if cut else None, where=where))
        return out

    def keel(self, d):
        return np.zeros_like(np.asarray(d, float))

    def floor(self, a, b, y, hw, holes=(), col=(0.36, 0.31, 0.25), step=2.4):
        """A deck from a to b with square holes [(d0, d1, half width) or (d0, d1, x0, x1)]; y: a number or y(d)."""
        yy = y if callable(y) else (lambda d: y); H = [(h[0], h[1], -h[2], h[2]) if len(h) == 3 else h for h in holes]
        ds = sorted({a, b} | {q for h in H for q in h[:2] if a < q < b}); st = [ds[0]]
        for p, q in zip(ds[:-1], ds[1:]):
            n = max(1, round((q - p) / step)); st += [p + (q - p) * (k + 1) / n for k in range(n)]
        st = sorted({*st, *(q for q in getattr(self, "sterns", ()) if a + 0.05 < q < b - 0.01)})                  # and where a round stern turns
        cols = [-9e9] + sorted({x for h in H for x in h[2:]} | {0.0}) + [9e9]; v, f = [], []
        for d in st:
            h = float(hw(d)); v += [(max(-h, min(h, x)), float(yy(d)), self.zd(d)) for x in cols]
        n = len(cols)
        for i in range(len(st) - 1):
            for j in range(n - 1):
                dm, xm = (st[i] + st[i + 1]) / 2, (max(cols[j], -50) + min(cols[j + 1], 50)) / 2
                if any(h[0] < dm < h[1] and h[2] < xm < h[3] for h in H):
                    continue
                q = i * n + j; f += [(q, q + 1, q + n), (q + 1, q + n + 1, q + n)]
        return Mesh(v, f, col)

    def cross(self, d, y0, y1, holes=(), col=(0.3, 0.27, 0.24), hw=None, cell=1.6):
        """A bulkhead across the ship at d, reaching the sides (or ±hw); holes [(x0, x1, y0, y1)]."""
        ys = np.linspace(y0, y1, max(2, round((y1 - y0) / cell) + 1)); v, f = [], []; n = 9
        for y in ys:
            h = float(self.half(d, y)) - 0.05 if hw is None else hw
            v += [(x, y, self.zd(d)) for x in np.linspace(-h, h, n)]
        for i in range(len(ys) - 1):
            for j in range(n - 1):
                q = i * n + j; f += [(q, q + 1, q + n), (q + 1, q + n + 1, q + n)]
        m = Mesh(v, f, col)
        if holes:
            g = lambda p: np.maximum.reduce([np.minimum(np.minimum(p[:, 0] - x0, x1 - p[:, 0]), np.minimum(p[:, 1] - a, b - p[:, 1])) for x0, x1, a, b in holes])
            m = tear(refine(m, 0.5, lambda p: np.abs(g(p)) < 0.45), g, thick=0.05)
        return m

    def frames(self, a, b, y0, y1, step, col, deep=0.2, skip=None):
        """The ribs on the inside of both sides, between two heights."""
        P = []
        for d in np.arange(a, b, step):
            ys = np.linspace(float(y0(d)), float(y1(d)), 5)
            for s in (-1, 1):
                if skip and skip(d, s):
                    continue
                x = np.array([float(self.half(d, y)) for y in ys]) - 0.04; p = np.c_[s * x, ys, np.full(5, self.zd(d))]; q = p - [s * deep, 0, 0]
                v = np.vstack([p, q, q + [0, 0, 0.09]]); i = np.arange(4)
                P.append(Mesh(v, np.vstack([np.stack([i, i + 1, 6 + i], 1), np.stack([i, 6 + i, 5 + i], 1), np.stack([5 + i, 6 + i, 11 + i], 1), np.stack([5 + i, 11 + i, 10 + i], 1)]), col))
        return P

    def port_at(self, d, y, s):
        """Where a porthole goes on the shell, and its turn (facing out)."""
        e = 0.4; x = float(self.skin(d, y, s))
        n = np.array([s, -(float(self.half(d, y + e)) - float(self.half(d, y - e))) / (2 * e), (float(self.half(d + e, y)) - float(self.half(d - e, y))) / (2 * e)])
        return s * (x + 0.02), facing(n), facing([-s, 0, 0])

    def silt(self, d0, d1, y0, y1, wall, col, seed, deep=0.5, step=0.9):
        """Silt lying on the port wall (she lies on her port side): wall(d, y) -> x; y0, y1 numbers or functions of d."""
        a, b = (y0 if callable(y0) else lambda d: y0), (y1 if callable(y1) else lambda d: y1)
        nd, ny = max(2, round((d1 - d0) / step)), max(2, round((float(b((d0 + d1) / 2)) - float(a((d0 + d1) / 2))) / step))
        D, U = np.meshgrid(np.linspace(d0, d1, nd + 1), np.linspace(0, 1, ny + 1), indexing="ij")
        lo, hi = np.vectorize(a)(D), np.vectorize(b)(D); Y = lo + (hi - lo) * U; p = np.stack([D.ravel(), Y.ravel(), 0 * D.ravel()], 1)
        rim = np.exp(-np.minimum(np.minimum(D - d0, d1 - D), np.minimum(Y - lo, hi - Y)) / 0.9)
        t = deep * (0.25 + 1.3 * np.clip(fbm(p, 0.4, seed, 3).reshape(D.shape) - 0.28, 0, 1)) + 0.35 * deep * rim
        X = np.array([[float(wall(d, y)) for d, y in zip(r1, r2)] for r1, r2 in zip(D, Y)]) - t
        i, j = np.meshgrid(np.arange(nd), np.arange(ny), indexing="ij"); n = ny + 1; q = (i * n + j).ravel()
        return Mesh(np.stack([X.ravel(), Y.ravel(), self.zd(D).ravel()], 1), np.vstack([np.stack([q, q + 1, q + n], 1), np.stack([q + 1, q + n + 1, q + n], 1)]), col)
