"""
woodkit — wooden ships that can be explored inside, and the same ships under sail (needs numpy).

    Y = Wooden(L, B, MD, WL, new=…, old=…, stem=…, post=…, bow=…, stern=…, …)      lines, on top of tools/yardkit.py
    Y.sides(…)     the planking, strake by strake, the wales standing proud; torn plank by plank on the wreck
    Y.ribs(…) Y.beam(…) Y.planks(…) Y.cap(…) Y.line(…)                               the timbers
    timber, spar, crow (a top), Rig (shrouds, stays, yards, sails), sail             masts and rigging
    barrel, crate, anchor, stock, capstan, relief …                                  things
    Copies    pieces repeated (guns, barrels, loose timbers): stored once, drawn many times

Ship coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel, z = L/2 - d.
"r" is a height amidships: the strakes, wales and gunports follow the sheer, and y_at(d, r) gives the real height.
First used for the Endurance (model_sources/Q911858_ship.py). Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
"""
from __future__ import annotations

import math

import numpy as np

from hullkit import Things, qmul, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, tear, rng_hash, weld
from yardkit import Yard, keep

P2 = math.pi / 2


# ── One timber ───────────────────────────────────────────────────────────────
def timber(p, w, h, col, up=(0, 1, 0), caps=True):
    """A squared timber along the points p: w across, h along `up`."""
    p = np.asarray(p, float); n = len(p); t = np.gradient(p, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    up = np.asarray(up, float); s = np.cross(t, up); ln = np.linalg.norm(s, axis=1, keepdims=True)
    if ln.min() < 1e-3: s = np.cross(t, up[[1, 2, 0]]); ln = np.linalg.norm(s, axis=1, keepdims=True)
    s /= ln; u = np.cross(s, t); w = np.broadcast_to(np.asarray(w, float), (n,))[:, None] / 2; h = np.broadcast_to(np.asarray(h, float), (n,))[:, None] / 2
    K = [p + s * w + u * h, p - s * w + u * h, p - s * w - u * h, p + s * w - u * h]; v, f = [], []; i = np.arange(n - 1)
    for k in range(4):
        o = 2 * n * k; v += [K[k], K[(k + 1) % 4]]; f += [np.stack([o + i, o + n + i, o + i + 1], 1), np.stack([o + i + 1, o + n + i, o + n + i + 1], 1)]
    if caps:
        o = 8 * n; v.append(np.array([K[k][e] for e in (0, -1) for k in range(4)])); f.append(np.array([(o, o + 2, o + 1), (o, o + 3, o + 2), (o + 4, o + 5, o + 6), (o + 4, o + 6, o + 7)]))
    m = Mesh(np.vstack(v), np.vstack(f), col); g = np.cross(m.v[m.f[0, 1]] - m.v[m.f[0, 0]], m.v[m.f[0, 2]] - m.v[m.f[0, 0]])
    return m if g @ (m.v[m.f[0]].mean(0) - p[:2].mean(0)) > 0 else Mesh(m.v, m.f[:, ::-1], m.c)


def spar(a, b, r0, r1, col, seg=9, n=5, mid=False, broken=0):
    """A round spar from a to b, tapering (mid: thickest in the middle, as a yard); broken: seed of a splintered end."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, n); p = a + (b - a) * t[:, None]
    r = r0 + (r1 - r0) * (np.abs(2 * t - 1) ** 1.6 if mid else t); q = (b - a) / np.linalg.norm(b - a); p = np.vstack([p[0] - q * 0.04, p, p[-1] + q * 0.04]); r = np.r_[0.01, r, 0.01]
    m = tube(p, 1.0, col, seg=seg); c = np.repeat(p, seg, 0); m.v = c + (m.v - c) * np.repeat(r, seg)[:, None]
    if broken:
        g = np.random.default_rng(broken); e = np.arange(len(m.v)) >= len(m.v) - 2 * seg; k = np.tile(g.uniform(-0.2, 1.1, seg), len(p))
        m.v[e] += q * (k[e] * r0 * 1.7)[:, None]; m.v[-seg:] = m.v[-2 * seg:-seg] * 0.98 + p[-1] * 0.02
    return m


def bent(ln, w, h, bend, col, seed=0, n=5, split=True):
    """A loose timber lying along x, bent a little, its ends broken off slantwise."""
    g = np.random.default_rng(seed); t = np.linspace(-0.5, 0.5, n); p = np.c_[t * ln, 0 * t, bend * (4 * t * t - 0.33)]; k = np.ones(n)
    if split: k[-1] = g.uniform(0.35, 0.9); k[0] = g.uniform(0.6, 1.0)
    m = timber(p, w * k, h * (0.6 + 0.4 * k), col); m.c = np.clip(m.c * (0.75 + 0.5 * fbm(m.v, 0.9, seed, 2))[:, None], 0, 1); return m


# ── The ship ─────────────────────────────────────────────────────────────────
class Wooden(Yard):
    def __init__(self, L, B, MD, WL, new, old, stem=lambda y: 0 * np.asarray(y, float), post=lambda y: 0 * np.asarray(y, float), sheer=(0.8, 0.8), bow=(9.0, 6.0, 1.0, 0.6), bowy=(1.0, 5.0), stern=(12.0, 9.0, 0.03, 0.6, 1.0, 0.8),
                 sterny=(2.0, 5.0), bilge=3.0, full=(1.8, 3.4), tumble=(4.0, 8.0, 0.0), rise=(0.9, 1.0, 0.2), strake=0.42, wales=(), wale=0.1, top=None, end=0.0):
        """bow: length of the entrance low / high, its powers; stern: length of the run low / high, width of the stern low / high (share of the beam), powers;
        bowy, sterny: the heights between which low becomes high; tumble: (from, to, share of the half beam lost); wales: [(r0, r1)] thicker strakes."""
        super().__init__(L, B, MD, WL, new, old, stem=stem, rise=rise, sheer=sheer, top=top)
        self.post, self.bow, self.bowy, self.aft, self.sterny, self.bil, self.ful, self.tum, self.wales, self.wale, self.rnd = post, bow, bowy, stern, sterny, bilge, full, tumble, tuple(wales), wale, end
        R = [0.0]; edges = sorted({q for w in wales for q in w}); hi = MD + 12.0
        while R[-1] < hi:
            nx = R[-1] + strake; e = [q for q in edges if R[-1] + 0.05 < q < nx + 0.2]; R.append(e[0] if e else nx)
        self.rows = np.array(R); self.half = self._w

    def deck_at(self, d):
        t = np.asarray(d, float) / self.L; return self.MD + self.sh[0] * np.clip(1 - t / 0.5, 0, 1) ** 2 + self.sh[1] * np.clip((t - 0.5) / 0.5, 0, 1) ** 2

    def y_at(self, d, r): s = self.deck_at(d) - self.MD; r = np.asarray(r, float); return r + s * np.clip(r / self.MD, 0, 1)
    def r_of(self, d, y): s = self.deck_at(d) - self.MD; y = np.asarray(y, float); return np.where(y < self.MD + s, y / (1 + s / self.MD), y - s)

    def _w(self, d, y=None):
        d = np.asarray(d, float); y = np.asarray(self.deck_at(d) if y is None else y, float); mix = lambda a, b, k: a + (b - a) * k
        k = sstep(*self.bowy, y); l0, l1, p0, p1 = self.bow; u = np.clip((d - self.stem(y)) / mix(l0, l1, k), 0, 1); w = np.sin(u * P2) ** mix(p0, p1, k)
        k = sstep(*self.sterny, y); l0, l1, t0, t1, p0, p1 = self.aft; e = self.L - self.post(y); u = np.clip((e - d) / mix(l0, l1, k), 0, 1); tr = mix(t0, t1, k); w = w * (tr + (1 - tr) * np.sin(u * P2) ** mix(p0, p1, k))
        if self.rnd: w = w * np.sqrt(np.clip(1 - np.clip((d - (e - self.rnd)) / self.rnd, 0, 1) ** 2, 0, 1))
        yb = self.keel(d); q = np.clip((y - yb) / self.bil, 0, 1); mid = np.clip(np.minimum(d, self.L - d) / (0.33 * self.L), 0, 1); w = w * (1 - (1 - q) ** mix(*self.ful, mid))
        a, b, f = self.tum; w = w * (1 - f * np.clip((y - a) / (b - a), 0, 1.4) ** 1.3 * np.clip(mid * 3, 0.3, 1)); return np.maximum(self.B / 2 * w, 0.004)

    def relief(self, r, d, side):
        """How far each plank stands out: a little up and down, the wales more."""
        row = np.clip(np.searchsorted(self.rows, r, "right") - 1, 0, len(self.rows) - 2); n = np.floor(d / 7.0 + 0.37 * row).astype(np.int64); o = 0.03 * (rng_hash(row, n, np.broadcast_to(np.asarray(side, float), row.shape).astype(np.int64)) - 0.5)
        for a, b in self.wales: o = o + self.wale * ((r > a) & (r < b))
        return o

    def skin(self, d, y, side):
        d, y, side = np.broadcast_arrays(np.asarray(d, float), np.asarray(y, float), np.asarray(side, float)); x = self._w(d, y); return x + self.relief(self.r_of(d, y), d, side) * np.minimum(1, x / 0.8)

    def fair(self, d, y, X=6.0):
        """The stations crowd against the curve of the stem and of the sternpost."""
        s, e = self.stem(y), self.post(y); u = np.clip(1 - d / X, 0, 1); v = np.clip(1 - (self.L - d) / X, 0, 1); return d + s * u - e * v

    def sides(self, a, b, cut=None, inset=0.0, r0=0.0, top=None, col=None, step=1.2, s=(-1, 1), thick=0.2, seed=1, cell=2.6, fine=0.7):
        """The planking of both sides from a to b (a = 0 and b = L: to the stem, to the sternpost), from the strake r0 up to top(d).
        cut(p, s) > 0: gone. inset: the ceiling (the planking inside the frames)."""
        top = top or self.top; ends = [q for q in (0.0, 0.12, 0.3, 0.6, 1.0, 1.6)]; ds = np.unique(np.r_[np.arange(a, b, step), b, [q for q in ends if a <= q <= b], [self.L - q for q in ends if a <= self.L - q <= b]]); out = []
        rs = [r0 + 0.01] + [q for x, y in zip(self.rows[:-1], self.rows[1:]) for q in (x + 0.015, y - 0.015) if q > r0 + 0.03]; rs = np.array(rs); hi = max(float(self.r_of(d, top(d))) for d in ds); rs = np.r_[rs[rs < hi], hi + 0.01]
        for e in s:
            D, Q = np.meshgrid(ds, rs, indexing="ij"); Y = self.y_at(D, Q); t = np.array([float(top(d)) for d in ds])[:, None]; Y = np.minimum(Y, t); D = self.fair(D, Y); Y = np.maximum(Y, np.minimum(self.keel(D), t))
            X = (self.skin(D, Y, e) if not inset else np.maximum(self._w(D, Y) - inset, 0.01)) * e; n = len(rs); i, j = np.meshgrid(np.arange(len(ds) - 1), np.arange(n - 1), indexing="ij"); q = (i * n + j).ravel()
            f = np.vstack([np.stack([q, q + n, q + 1], 1), np.stack([q + 1, q + n, q + n + 1], 1)]); m = Mesh(np.stack([X.ravel(), Y.ravel(), self.zd(D).ravel()], 1), f if e > 0 else f[:, ::-1])
            row = np.clip(np.searchsorted(self.rows, Q.ravel(), "right") - 1, 0, len(self.rows) - 2); h = rng_hash(np.floor(D.ravel() / 7.0 + 0.37 * row).astype(np.int64), row, np.full(len(row), e + 7)); m.c = (self.livery(D.ravel(), Y.ravel()) if col is None else np.tile(col, (len(m.v), 1))) * ((0.93 + 0.12 * h) if self.NEW else (0.74 + 0.5 * h))[:, None]
            m = weld(m, 2e-3)
            if cut is not None:
                g = lambda p, e=e: cut(p, e); m = refine(m, cell); m = refine(m, fine, lambda p: np.abs(g(p)) < 0.5); m = tear(m, g, thick=thick)
            out.append(m)
        return out

    def ragged(self, p, seed, amp=1.6):
        """Planks do not end together: how much farther each strake runs, by its row (metres)."""
        d = self.dist(p); row = np.clip(np.searchsorted(self.rows, self.r_of(d, p[:, 1]), "right") - 1, 0, 99); return amp * (2 * rng_hash(row, np.floor(p[:, 0] > 0).astype(np.int64), row * 0 + seed) - 1) + 0.35 * (fbm(p, 1.4, seed, 2) - 0.5)

    def port(self, p, d0, r, w, h):
        """> 0 inside a square opening of the side."""
        d = self.dist(p); q = self.r_of(d, p[:, 1]); return np.minimum(w / 2 - np.abs(d - d0), h / 2 - np.abs(q - r)) * 3

    def close(self, y0=0.0, y1=None, n=16, col=None, d=None):
        """The flat stern (or what closes a rounded one) at the last station."""
        y1 = float(self.top(self.L)) if y1 is None else y1; v, f = [], []
        for y in np.linspace(y0, y1, n):
            e = float(self.fair(self.L if d is None else d, y)); x = float(self.skin(e, y, 1)); v += [(-x, y, self.zd(e)), (0, y, self.zd(e) - 0.0), (x, y, self.zd(e))]
        for i in range(n - 1):
            for j in (0, 1): k = 3 * i + j; f += [(k, k + 3, k + 1), (k + 1, k + 3, k + 4)]
        m = Mesh(np.array(v), np.array(f)); m.c = self.livery(np.full(len(m.v), self.L), m.v[:, 1]) if col is None else np.tile(col, (len(m.v), 1)); return m

    def follow(self, a, b, r, s, off=0.0, n=30):
        """Points along the side at the strake r (a number or r(d))."""
        ds = np.linspace(a, b, n); ds = np.unique(np.r_[ds, [self.L - e for e in (3, 2.4, 1.8, 1.3, 0.9, 0.6, 0.35, 0.17, 0.05) if a < self.L - e < b and b > self.L - 1]]); q = r if callable(r) else (lambda d: r); return np.array([(s * (float(self.skin(e, y, s)) + off), y, self.zd(e)) for d in ds for y in [float(self.y_at(d, q(d)))] for e in [float(self.fair(d, y))]])

    def line(self, a, b, r, w, h, col, off=0.0, s=(-1, 1), n=30): return [timber(self.follow(a, b, r, e, off, n), w, h, col) for e in s]

    def cap(self, a, b, w=0.36, h=0.14, col=None, s=(-1, 1), n=34, top=None):
        """The rail that caps the bulwark."""
        top = top or self.top; P = []
        for e in s: P.append(timber([(e * max(0.0, float(self._w(q, y)) - 0.02), y + h / 2, self.zd(q)) for d in np.linspace(a, b, n) for y in [float(top(d))] for q in [float(self.fair(d, y))]], w, h, col if col is not None else self.C["rail"]))
        return P

    def ribs(self, ds, r0, r1, s=(-1, 1), w=0.24, h=0.24, inset=0.02, col=None, n=8, skip=None):
        """Frames: squared timbers up the inside of the planking, from r0 to r1 (numbers or functions of d)."""
        P = []; f0, f1 = (q if callable(q) else (lambda d, q=q: q) for q in (r0, r1))
        for d in ds:
            for e in s:
                if skip and skip(d, e): continue
                y = self.y_at(d, np.linspace(f0(d), f1(d), n)); P.append(timber(np.c_[e * np.maximum(self._w(d, y) - inset - w / 2, 0.05), y, np.full(n, self.zd(d))], w, h, col or self.C["rib"], up=(0, 0, 1)))
        return P

    def beam(self, d, y, w=0.24, h=0.24, x0=None, x1=None, col=None, knees=True, less=0.05, sag=0.0):
        x = self.W(d, y) - less; x0, x1 = -x if x0 is None else x0, x if x1 is None else x1; c = col or self.C["rib"]; n = 5 if sag else 2; t = np.linspace(0, 1, n)
        P = [timber(np.c_[x0 + (x1 - x0) * t, y - h / 2 - sag * np.sin(t * math.pi), np.full(n, self.zd(d))], w, h, c)]
        if knees:
            for e, q in ((-1, x0), (1, x1)):
                if abs(abs(q) - x) < 0.02 and x > 1.0: xx = lambda u: self.W(d, u) - less - 0.1; P.append(timber([(e * xx(y - 1.0), y - 1.0, self.zd(d) - w * 0.9), (e * (xx(y - 0.45) - 0.04), y - 0.45, self.zd(d) - w * 0.9), (e * (xx(y) - 0.4), y - h - 0.02, self.zd(d) - w * 0.9), (e * (xx(y) - 1.0), y - h * 0.6, self.zd(d) - w * 0.9)], 0.2, 0.16, c, up=(0, 0, 1)))
        return P

    def beams_(self, a, b, y, step=1.5, holes=(), **k):
        """Beams under a deck y(d), cut at its openings [(d0, d1, half width)]."""
        P = []; yy = y if callable(y) else (lambda d: y)
        for d in np.arange(a, b, step):
            g = [q[2] for q in holes if q[0] < d < q[1]]; x = self.W(d, float(yy(d))) - 0.05
            for u, v in ([(-x, -max(g)), (max(g), x)] if g else [(None, None)]): P += self.beam(d, float(yy(d)) - 0.03, x0=u, x1=v, **k) if u is None or v - u > 0.4 else []
        return P

    def planks(self, a, b, y, holes=(), cut=None, col=None, step=2.0, less=0.04, wide=None, fine=0.7):
        yy = y if callable(y) else (lambda d: y); m = self.floor(a, b, yy, wide or (lambda d: max(0.03, self.W(d, float(yy(d))) - less)), holes, col or self.C["deck"], step=step)
        if cut is None: return m
        m = refine(m, 2.4); m = refine(m, fine, lambda p: np.abs(cut(p)) < 0.5); return tear(m, cut, thick=0.12)

    def plank_end(self, p, seed, w=0.3, amp=0.9):
        """For a broken deck: every plank (across x) ends where it pleases."""
        k = np.floor(p[:, 0] / w).astype(np.int64); return amp * (2 * rng_hash(k, np.floor(p[:, 2] / 6.0).astype(np.int64), k * 0 + seed) - 1)

    def bulkhead(self, d, y0, y1, holes=(), col=None, less=0.05):
        m = self.cross(d, y0, y1, holes, col or self.C["in"]); return m


# ── Rigging ──────────────────────────────────────────────────────────────────
def crow(r, col, h=0.12, seg=16): return keep([lathe([(0.05, 0), (r * 0.8, 0), (r, h), (r, h + 0.18), (r * 0.94, h + 0.18), (r * 0.94, h), (0.05, h)], col, seg=seg)])


def rope(p, col, r=0.03, sag=0.0, n=2):
    a, b = np.asarray(p[0], float), np.asarray(p[-1], float)
    if len(p) > 2 or not sag: return tube(p, r, col, seg=3)
    t = np.linspace(0, 1, max(n, 6)); q = a + (b - a) * t[:, None]; q[:, 1] -= sag * 4 * t * (1 - t); return tube(q, r, col, seg=3)


def shrouds(feet, head, col, rat=0.42, r=0.03, deadeyes=None):
    """The shrouds of one side with their ratlines; feet: points along the channel, head: near the masthead."""
    F = np.asarray(feet, float); h = np.asarray(head, float); P = [tube([f, h + (f - h) * 0.02], r, col, seg=3) for f in F]; n = int((h[1] - F[:, 1].mean()) / rat)
    for k in range(2, n - 2): t = k / n; P.append(tube(F + (h - F) * t, r * 0.6, col, seg=3))
    if deadeyes is not None: P += [cyl(0.11, 0.11, 0.08, deadeyes, seg=7).R(0, 0, P2).T(f[0] + 0.04, f[1] + q, f[2]) for f in F for q in (0.0, 0.45)]
    return P


def sail(c, col, belly=0.8, n=9, seam=0.62, side=1, seed=3, band=0):
    """A sail between its corners c (four, or three): bellied, its cloths sewn side by side. Order: head from one side to the other, then the foot back."""
    c = [np.asarray(q, float) for q in c]; c = c if len(c) == 4 else [c[0], c[0], c[1], c[2]]; a, b, e, f = c; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij"); u, v = u.ravel()[:, None], v.ravel()[:, None]
    p = (a + (b - a) * v) * (1 - u) + (f + (e - f) * v) * u; nn = np.cross(e - a, f - b); nn = nn / np.linalg.norm(nn) * side; p = p + nn * belly * np.sin(math.pi * v) ** 0.8 * np.sin(math.pi * (0.08 + 0.84 * u)); p[:, 1:2] += 0.35 * belly * np.sin(math.pi * v) * u ** 3
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij"); q = (i * n + j).ravel(); m = Mesh(p, np.vstack([np.stack([q, q + n, q + 1], 1), np.stack([q + 1, q + n, q + n + 1], 1)]), col); m.c = m.c * (0.9 + 0.13 * fbm(p, 0.5, seed, 3))[:, None]; m = refine(m, 1.3)
    return m


def furled(a, b, r, col, sag=0.25, n=9, seed=1):
    """A sail stowed along its yard."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, n); p = a + (b - a) * t[:, None]; p[:, 1] -= sag * np.abs(np.sin(t * math.pi * 4)) * 0.4 + r * 0.7; m = tube(p, 1.0, col, seg=7); c = np.repeat(p, 7, 0); g = np.random.default_rng(seed).uniform(0.75, 1.15, len(m.v)); k = np.repeat(np.r_[0.4, np.ones(n - 2), 0.4], 7); m.v = c + (m.v - c) * (r * g * k)[:, None]; return m


# ── Things ───────────────────────────────────────────────────────────────────
def barrel(h=0.95, r=0.34, col=(0.36, 0.27, 0.17), hoop=(0.24, 0.2, 0.15), seg=12):
    """Lying along +y from 0 to h."""
    y = np.array([0.0, 0.0, 0.16, 0.17, 0.25, 0.26, 0.5, 0.74, 0.75, 0.83, 0.84, 1.0, 1.0]) * h; q = lambda t: r * (0.8 + 0.2 * math.sin(math.pi * t)); R = [0.0] + [q(t / h) + (0.012 if 0.155 < t / h < 0.255 or 0.745 < t / h < 0.835 else 0) for t in y[1:-1]] + [0.0]; y[0] = 0.05 * h; y[-1] = 0.95 * h
    m = lathe(list(zip(R, y)), col, seg=seg); k = np.repeat([1 if 0.155 < t / h < 0.255 or 0.745 < t / h < 0.835 else 0 for t in y], seg)[:, None]; m.c = m.c * (1 - k) + np.array(hoop) * k; m.c = m.c * np.tile(np.random.default_rng(4).uniform(0.85, 1.12, seg), len(y))[:, None]; return m


def crate(w=0.9, h=0.6, d=0.7, col=(0.42, 0.32, 0.2)):
    P = [box(w, h, d, col)] + [box(0.09, h + 0.02, 0.04, col).T(s * (w / 2 - 0.05), 0, e * (d / 2 + 0.015)) for s in (-1, 1) for e in (-1, 1)] + [box(w, 0.09, 0.04, col).T(0, q, e * (d / 2 + 0.015)) for e in (-1, 1) for q in (0.0, h - 0.09)]; m = keep(P); m.c = m.c * np.repeat(np.random.default_rng(2).uniform(0.85, 1.1, len(m.v) // 4), 4)[:, None]; return m


def anchor(h=3.4, col=(0.16, 0.15, 0.14), wood=(0.33, 0.25, 0.16), stock=True):
    """An old anchor standing on its crown: shank along +y, arms along x, the wooden stock along z at the top."""
    a = np.linspace(-1.05, 1.05, 11); R = h * 0.42; p = np.c_[R * np.sin(a), R * (1 - np.cos(a)), 0 * a]; r = h * 0.032
    P = [timber([(0, 0, 0), (0, h * 0.5, 0), (0, h, 0)], [r * 2.6, r * 2, r * 1.6], [r * 2.6, r * 2, r * 1.6], col, up=(0, 0, 1)), timber(p, r * 2.1, r * 2.1, col, up=(0, 0, 1)), tube([(0.16 * math.cos(t), h + 0.12 + 0.16 * math.sin(t), 0) for t in np.linspace(0, 2 * math.pi, 11)], 0.045, col, seg=5)]
    for s in (-1, 1): q = p[-2] if s > 0 else p[1]; P.append(box(0.07, h * 0.17, h * 0.15, col).R(0, 0, s * 0.62).T(q[0] - s * 0.09, q[1] - h * 0.05, 0))
    if stock: P.append(timber([(0, h * 0.93, z) for z in (-h * 0.46, 0, h * 0.46)], [0.14, 0.27, 0.14], [0.14, 0.27, 0.14], wood))
    return keep(P)


def windlass(w, col, iron, r=0.26):
    """A barrel across the deck between its bitts, along x."""
    P = [cyl(r, r, w, col, seg=8).R(0, 0, P2).T(w / 2, 0.75, 0)] + [timber([(s * w * 0.42, -0.02, 0), (s * w * 0.42, 1.35, 0)], 0.24, 0.34, col, up=(0, 0, 1)) for s in (-1, 1)] + [cyl(r * 1.15, r * 1.15, 0.16, iron, seg=12).R(0, 0, P2).T(x + 0.08, 0.75, 0) for x in (-w * 0.3, 0, w * 0.3)]; return keep(P)


def pump(col, h=1.1): return keep([cyl(0.13, 0.13, h, col, seg=8), timber([(0, h - 0.05, -0.05), (0, h + 0.2, 0.9)], 0.07, 0.07, col), timber([(0, h * 0.75, 0.0), (0, h * 0.7, -0.35)], 0.1, 0.1, col)])


def pan(w, d, h, col, legs=True): return keep([box(w, h * 0.12, d, col).T(0, h * 0.88, 0)] + [box(0.08, h * 0.9, 0.08, col).T(s * (w / 2 - 0.07), 0, e * (d / 2 - 0.07)) for s in (-1, 1) for e in (-1, 1)])


def relief(draw, w, h, deep, col, n=44, blur=1.6, gold=None):
    """A carving: draw(ImageDraw, scale) paints its silhouette white on black in w x h metres; what is white swells out up to `deep`. It faces +z, its middle at the origin."""
    from PIL import Image, ImageDraw, ImageFilter
    k = n * 6 / max(w, h); im = Image.new("L", (int(w * k), int(h * k)), 0); draw(ImageDraw.Draw(im), k); a = np.asarray(im, float) / 255; nx, ny = max(6, int(n * w / max(w, h))), max(6, int(n * h / max(w, h)))
    b = np.zeros_like(a)
    for q in (blur, blur * 3, blur * 7): b += np.asarray(im.filter(ImageFilter.GaussianBlur(q)), float) / 255
    b = (b / 3) ** 1.0; X, Y = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)); ix, iy = (X * (a.shape[1] - 1)).astype(int), ((1 - Y) * (a.shape[0] - 1)).astype(int); m_ = (np.asarray(im.filter(ImageFilter.GaussianBlur(blur * 1.2)), float) / 255)[iy, ix]; Z = np.where(m_ > 0.3, b[iy, ix] * deep, -0.02)
    v = np.stack([((X - 0.5) * w).ravel(), ((Y - 0.5) * h).ravel(), Z.ravel()], 1); i, j = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij"); q = (i * nx + j).ravel(); f = np.vstack([np.stack([q, q + 1, q + nx], 1), np.stack([q + 1, q + nx + 1, q + nx], 1)]); ok = (Z.ravel()[f] > 0).any(1); m = Mesh(v, f[ok], col); m.c = m.c * (0.55 + 0.6 * np.clip(Z.ravel() / deep, 0, 1))[:, None]; u, inv = np.unique(m.f, return_inverse=True); return Mesh(m.v[u], inv.reshape(-1, 3), m.c[u])


# ── Many of the same ─────────────────────────────────────────────────────────
class Copies(Things):
    """Pieces repeated: put(kind, d, x, y, yaw, rx, rz, s) in ship coordinates; kinds: {name: (mesh, material key)}."""
    kinds: dict = {}

    def add(self, name, mesh, key="wood"): self.kinds = {**self.kinds, name: (mesh, key)}; return self
    def q(self, kind, p, q, s=1.0): self.I.setdefault(kind, []).append((p[0], p[1], p[2], q, s))

    def flat(self, kind, d, x, up, yaw, tilt=0.0, s=1.0):
        """A loose timber lying on a deck or on the bottom at the height `up`: its lower end touches."""
        m = self.kinds[kind][0]; h = np.ptp(m.v[:, 1]); ln = np.ptp(m.v[:, 0]); self.put(kind, d, x, up + h * s * 0.42 + abs(math.sin(tilt)) * ln * s * 0.42, yaw, 0.0, tilt, s)

    def list(self, prefix="copies_"):
        """[(name, mesh, key, instances)]"""
        from scenekit import instances
        out = []
        for k, E in self.I.items():
            m, key = self.kinds[k]; p = self.lay(np.array([e[:3] for e in E], float)); sc = np.array([np.ones(3) * e[4] if np.isscalar(e[4]) else e[4] for e in E], float); out.append((prefix + k, m, key, instances(p, rot=np.array([qmul(self.turn, e[3]) for e in E]), scale=sc))); print(k, len(E), "x", len(m.f))
        return out


def quat(rx=0.0, ry=0.0, rz=0.0): return qmul(_q(ry, 1), qmul(_q(rx, 0), _q(rz, 2)))


def axis_q(a, b=(0, 1, 0)):
    """The turn that takes the direction b to the direction a."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b); c = np.cross(b, a); w = 1 + a @ b
    if w < 1e-6: return np.array([1.0, 0, 0, 0])
    q = np.r_[c, w]; return q / np.linalg.norm(q)
