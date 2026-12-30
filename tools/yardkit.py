"""
yardkit — a shipyard: what the wrecks that can be explored, and the same ships as they sailed, have in common (needs numpy).

    Y = Yard(L, B, MD, WL, stem=…, rise=…, sheer=…, …, new=C_NEW, old=C_OLD)
    Y.mode(True / False)     the ship as she sailed / the wreck: rust, torn plates, open windows, broken rails
    Y.house(…) Y.rail(…) Y.mast(…) Y.boom(…) Y.ladder(…) Y.funnel(…) Y.coaming(…) Y.beams(…) …   lists of meshes
    lay = Lay(L, roll, yaw, d, seed); lay.rest(points, sink)        how a piece lies on the sand
    engine(…), screw(…), gun(…), shipkit-like machinery by code

Ship coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel, z = L/2 - d.
First used for the Giannis D (model_sources/Q20181784_ship.py). Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
"""
from __future__ import annotations

import math

import numpy as np

from hullkit import Ship, Things, corrode, bar, qmul, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall, refine, torn_plate, bent_frame, railing


def keep(P): return merge([p for p in P if p is not None and len(p.f)])


def both(m):
    """A thin sheet seen from both faces."""
    return merge([m, Mesh(m.v - 0.0, m.f[:, ::-1], m.c)])


class Yard(Ship):
    def __init__(self, L, B, MD, WL, new, old, stem=lambda y: 0 * np.asarray(y, float), rise=(0.86, 0.98, 6.0), sheer=(0.0, 0.0), ent=(25, 15), entp=(1.0, 0.6), enty=(2.5, 11.5),
                 run=(0.75, 2.2, 0.36, 0.5), runy=(4.5, 9.5), bilge=(5.0, 1.8), full=(1.7, 7.0), end=0.0, rows=None, plate=6.4, top=None):
        """rise: the keel climbs from L*a to L*b up to the counter's height; ent: length of the entrance at the keel / at the deck; run: where the
        after body starts to narrow (fraction of L), power, how much at the deck and how much more low down; end: metres in which the stern rounds off."""
        self.B, self.MD, self.WL, self.stem, self.rise, self.sh, self.ent, self.entp, self.enty, self.run, self.runy, self.bilge, self.full, self.end = B, MD, WL, stem, rise, sheer, ent, entp, enty, run, runy, bilge, full, end
        self.C_NEW, self.C_OLD, self.C, self.NEW = new, old, dict(old), False
        rows = np.linspace(0, MD + 3.5, 10) if rows is None else rows
        super().__init__(L, self._half, self.deck_at, rows, plate); self.top = top or (lambda d: self.deck_at(d) + 1.0)

    def mode(self, new):
        self.NEW = new; self.C.clear(); self.C.update(self.C_NEW if new else self.C_OLD); return self

    # ── lines ────────────────────────────────────────────────────────────────
    def deck_at(self, d):
        t = np.asarray(d, float) / self.L; return self.MD + self.sh[0] * np.clip(1 - t / 0.42, 0, 1) ** 2 + self.sh[1] * np.clip((t - 0.6) / 0.4, 0, 1) ** 2

    def keel(self, d):
        a, b, h = self.rise; u = np.clip((np.asarray(d, float) / self.L - a) / (b - a), 0, 1); return h * u * u * (3 - 2 * u)

    def _half(self, d, y=None):
        d = np.asarray(d, float); y = np.asarray(self.MD if y is None else y, float); L = self.L; k = sstep(self.enty[0], self.enty[1], y)
        u = np.clip((d - self.stem(y)) / (self.ent[0] + (self.ent[1] - self.ent[0]) * k), 0, 1); w = np.sin(u * math.pi / 2) ** (self.entp[0] + (self.entp[1] - self.entp[0]) * k)
        a, p, r, lo = self.run; t = np.clip((d / L - a) / (1 - a), 0, 1); w = w * (1 - t ** p * (r + lo * (1 - sstep(self.runy[0], self.runy[1], y))))
        if self.end: w = w * np.sqrt(np.clip(1 - np.clip((d - (L - self.end)) / self.end, 0, 1) ** 2, 0.0, 1))
        yb = self.keel(d); q = np.clip((y - yb) / np.maximum(self.bilge[0] - 0.4 * yb, self.bilge[1]), 0, 1); mid = np.clip(d / (0.2 * L), 0, 1) * (1 - 0.7 * sstep(0.72 * L, 0.92 * L, d))
        return np.maximum(self.B / 2 * w * (1 - (1 - q) ** (self.full[0] + self.full[1] * mid ** 2)), 0.002)

    def counter(self, ln, rake, y0, y1):
        """An elliptical counter stern: rounded over ln metres, its foot (y0) `rake` metres forward of the rail (y1)."""
        def half(d, y=None):
            d = np.asarray(d, float); q = np.asarray(self.MD if y is None else y, float); e = self.L - rake * (1 - sstep(y0, y1, q)); u = np.clip((e - d) / ln, 0, 1); return np.maximum(self._half(d, y) * np.sqrt(np.clip(1 - (1 - u) ** 2, 0, 1)), 0.002)
        self.half = half; return self

    def W(self, d, y): return float(self.half(d, y))
    def wd(self, y, less=0.05): return lambda d: max(0.05, self.W(d, y(d) if callable(y) else y) - less)
    def livery(self, d, y): return np.where((np.asarray(y) < self.WL - 0.2)[:, None], self.C["low"], self.C["hull"])
    def past_stem(self, p): return np.minimum(self.stem(p[:, 1]) - self.dist(p), 0.6)

    # ── steel ────────────────────────────────────────────────────────────────
    def Z(self, m, rot, seed, **k): return m if self.NEW else corrode(m, rot, seed, **k)
    def F(self, m, s=1.3): return m if self.NEW else refine(m, s)

    def hull(self, a, b, rot, seed, cut=None, **k):
        """The sides from a to b with the stem cut to its curve; on the sailing ship the plates all of one colour."""
        g = (lambda p, s: self.past_stem(p)) if cut is None else (lambda p, s: np.maximum(self.past_stem(p), cut(p, s)))
        m = self.shell(max(a, 0.02), min(b, self.L - 0.02), self.top, self.livery, 0.0 if self.NEW else rot, seed, cut=g if a < 14 or cut else None, **k)
        if self.NEW:
            for q in m: q.c = self.livery(self.dist(q.v), q.v[:, 1])
        return m

    def transom(self, n=9):
        """What closes a rounded stern: the strip between both sides at the last station."""
        d = self.L - 0.02; y1 = float(self.top(d)); ys = np.linspace(float(self.keel(d)), y1, n); v, f = [], []
        for y in ys: x = max(0.0, float(self.skin(d, y, 1))); x, z = (x, self.zd(d) - 0.01) if self.NEW else (x + 0.12, self.zd(d) + 0.05); v += [(-x, y, z), (x, y, z)]
        for i in range(n - 1): k = 2 * i; f += [(k, k + 2, k + 1), (k + 1, k + 2, k + 3)]
        m = Mesh(np.array(v), np.array(f), self.C["hull"]); m.c = self.livery(np.full(len(m.v), d), m.v[:, 1]); return m if self.NEW else __import__("wreckkit").refine(m, 0.7)

    def waterline(self, P, y):
        """Cut the shell along a level (y may follow the sheer: a function of d), so the paint ends in a clean line, and paint it again."""
        from wreckkit import weld
        out = []
        for m in P:
            for up in (1, -1):
                V, Fc = [], []; hv = (m.v[:, 1] - (y(self.dist(m.v)) if callable(y) else y)) * up; t_ = m.f[(hv[m.f] >= 0).any(1)]
                for t in t_:
                    q = []; h = hv[t]; p = m.v[t]
                    for i in range(3):
                        j = (i + 1) % 3
                        if h[i] >= 0: q.append(p[i])
                        if h[i] * h[j] < 0: q.append(p[i] + (p[j] - p[i]) * h[i] / (h[i] - h[j]))
                    if len(q) > 2: n = len(V); V += q; Fc += [(n, n + i, n + i + 1) for i in range(1, len(q) - 1)]
                if V: V = np.array(V); out.append(weld(Mesh(V, Fc, self.livery(self.dist(V), V[:, 1] + 1e-3 * up))))
        return out

    def paint(self, a, b, y0, y1, s, col, off=0.05, step=1.2, skin=True):
        """A painted band on the side from a to b, between the heights y0(d) and y1(d): name stripes, crosses, white lines."""
        f0, f1 = (q if callable(q) else (lambda d, q=q: q) for q in (y0, y1)); ds = np.linspace(a, b, max(2, int((b - a) / step) + 1)); n = max(2, int(abs(f1(a) - f0(a)) / 0.7) + 2); v = []
        for d in ds:
            for u in np.linspace(0, 1, n): y = f0(d) + (f1(d) - f0(d)) * u; v.append((s * ((float(self.skin(d, y, s)) if skin else self.W(d, y)) + off), y, self.zd(d)))
        f = np.array([t for i in range(len(ds) - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))]); return Mesh(v, f if s > 0 else f[:, ::-1], col)

    GL = dict(A="0,0,.5,1 .5,1,1,0 .22,.38,.78,.38", C="1,.8,.7,1 .7,1,.3,1 .3,1,0,.7 0,.7,0,.3 0,.3,.3,0 .3,0,.7,0 .7,0,1,.2", D="0,0,0,1 0,1,.6,1 .6,1,1,.7 1,.7,1,.3 1,.3,.6,0 .6,0,0,0", E="0,0,0,1 0,1,1,1 0,.5,.8,.5 0,0,1,0", F="0,0,0,1 0,1,1,1 0,.5,.8,.5",
              H="0,0,0,1 1,0,1,1 0,.5,1,.5", I=".5,0,.5,1", L="0,1,0,0 0,0,1,0", M="0,0,0,1 0,1,.5,.35 .5,.35,1,1 1,1,1,0", N="0,0,0,1 0,1,1,0 1,0,1,1", O=".3,0,0,.3 0,.3,0,.7 0,.7,.3,1 .3,1,.7,1 .7,1,1,.7 1,.7,1,.3 1,.3,.7,0 .7,0,.3,0", P="0,0,0,1 0,1,.8,1 .8,1,1,.8 1,.8,.8,.5 .8,.5,0,.5",
              R="0,0,0,1 0,1,.8,1 .8,1,1,.8 1,.8,.8,.5 .8,.5,0,.5 .5,.5,1,0", S="1,.85,.7,1 .7,1,.3,1 .3,1,0,.75 0,.75,.3,.52 .3,.52,.7,.48 .7,.48,1,.25 1,.25,.7,0 .7,0,.3,0 .3,0,0,.15", T="0,1,1,1 .5,0,.5,1", U="0,1,0,.3 0,.3,.3,0 .3,0,.7,0 .7,0,1,.3 1,.3,1,1", G="1,.8,.7,1 .7,1,.3,1 .3,1,0,.7 0,.7,0,.3 0,.3,.3,0 .3,0,.7,0 .7,0,1,.3 1,.3,1,.45 1,.45,.6,.45", B="0,0,0,1 0,1,.8,1 .8,1,1,.75 1,.75,.8,.52 .8,.52,1,.25 1,.25,.8,0 .8,0,0,0 0,.52,.8,.52", K="0,0,0,1 0,.4,1,1 .35,.6,1,0", V="0,1,.5,0 .5,0,1,1", W="0,1,.25,0 .25,0,.5,.7 .5,.7,.75,0 .75,0,1,1", Y="0,1,.5,.5 .5,.5,1,1 .5,.5,.5,0", Z="0,1,1,1 1,1,0,0 0,0,1,0")

    def name(self, text, d0, y, h, s, col, off=0.12, w=0.16):
        """The ship's name on the side s: letters of plate, h high, from d0 aft (y may follow the sheer)."""
        P, u = [], 0.0; ln = sum((0.35 if c == "I" else 0.7) * h + 0.32 * h if c != " " else 0.6 * h for c in text)
        for c in text:
            if c == " ": u += 0.6 * h; continue
            for q in self.GL[c].split():
                a = np.array([float(k) for k in q.split(",")]); lw = (0.35 if c == "I" else 0.7) * h; p, e = np.array([a[0] * lw, a[1] * h]), np.array([a[2] * lw, a[3] * h]); t = (e - p) / max(np.linalg.norm(e - p), 1e-6) * w * h / 2; n_ = np.array([-t[1], t[0]]); v = []; k = max(1, math.ceil(np.linalg.norm(e - p) / 0.45))   # short lengths: the stroke follows the curve of the side
                for i in range(k + 1):
                    for w_ in (-1, 1):
                        g = p - t + (e - p + 2 * t) * i / k + n_ * w_; d = d0 + u + g[0] if s > 0 else d0 + ln - u - g[0]; yy = (float(y(d)) if callable(y) else y) + g[1]; v.append((s * (float(self.skin(d, yy, s)) + off), yy, self.zd(d)))
                m = Mesh(v, [f for i in range(k) for f in ((2 * i, 2 * i + 1, 2 * i + 2), (2 * i + 1, 2 * i + 3, 2 * i + 2))], col); nn = np.cross(m.v[1] - m.v[0], m.v[2] - m.v[0]); P.append(m if nn[0] * s > 0 else Mesh(m.v, m.f[:, ::-1], col))
            u += lw + 0.32 * h
        return P

    def strake(self, a, b, y0, y1, col, step=2.2, off=0.02, base=None):
        """A strip of side plating over the hull from a to b, between y0(d) and y1(d), as wide as the hull at `base`."""
        f0, f1 = (q if callable(q) else (lambda d, q=q: q) for q in (y0, y1)); ds = np.linspace(a, b, max(2, int((b - a) / step) + 1)); P = []
        for s in (-1, 1): v = [(s * (self.W(d, base or self.MD) + off), y, self.zd(d)) for d in ds for y in (f0(d), (f0(d) + f1(d)) / 2, f1(d))]; f = np.array([t for i in range(len(ds) - 1) for j in (0, 1) for k in [3 * i + j] for t in ((k, k + 3, k + 1), (k + 1, k + 3, k + 4))]); P.append(Mesh(v, f if s > 0 else f[:, ::-1], col))
        return P

    def rudder(self, d, y0, y1, w, col=None, t=0.3):
        """A plate rudder hung at d on its post, w metres deep."""
        k = col or self.C["low"]; h = y1 - y0; ru = [(0, 0), (w * 0.8, 0.05 * h), (w, 0.2 * h), (w * 0.92, 0.5 * h), (w * 0.5, 0.85 * h), (w * 0.3, h), (0, h)]; n = len(ru); v = [(e, y0 + q, self.zd(d) - z) for e in (-t, t) for z, q in ru]
        return [self.F(Mesh(v, [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t_ for i in range(n) for j in [(i + 1) % n] for t_ in ((i, n + i, j), (j, n + i, n + j))], k), 1.6), self.F(box(0.6, h + 0.6, 0.9, k), 2).T(0, y0 - 0.4, self.zd(d - 0.5))]

    def twin(self, d, x, y, r, blades, sides=(-1, 1)):
        """Twin screws with their shafts, brackets and bosses. A side left out of `sides` has only the boss."""
        P = []; k = self.C["low"]
        for s in (-1, 1): P += [self.F(tube([(s * x, y, self.zd(d + 1.1)), (s * x, y, self.zd(d - 5)), (s * min(x, self.W(d - 16, y) + 0.4), y + 0.1, self.zd(d - 16))], 0.55, k, seg=10), 2.2), self.F(tube([(s * x, y, self.zd(d - 1.4)), (s * x * 0.4, y + r, self.zd(d - 1.8))], 0.32, k, seg=6), 1.6)] + ([screw(r, blades, self.C["brass"]).T(s * x, y, self.zd(d))] if s in sides else [self.F(cyl(0.4, 0.48, 0.9, k, seg=10)).R(math.pi / 2, 0, 0).T(s * x, y, self.zd(d) - 0.6)])
        return P

    def row(self, T, a, b, y, step, kind="porthole", s=(-1, 1), skip=None, sc=1.0, inside=False):
        """A row of round ports, copies of the baked piece, set on the shell."""
        for e in s:
            for d in np.arange(a, b, step):
                if skip and skip(d, e): continue
                yy = float(y(d)) if callable(y) else y; x, q, qi = self.port_at(d, yy, e); T.put(kind, d, x, yy, q=q, s=sc)
                if inside: T.put(kind, d, x - 0.08 * e, yy, q=qi, s=sc)

    def side(self, x, a, b, s): z = self.zd; return ((x, z(b)), (x, z(a))) if s > 0 else ((x, z(a)), (x, z(b)))

    def beams(self, a, b, y, step=1.7, deep=0.24, w=0.12, holes=(), x=None, col=None, n=4):
        """Deck beams under y(d), cut at the openings [(d0, d1, half width)]."""
        P = []; yy = y if callable(y) else (lambda d: y)
        for d in np.arange(a, b, step):
            h = (x(d) if x else self.W(d, float(yy(d)))) - 0.08; g = [q[2] for q in holes if q[0] < d < q[1]]; u = float(yy(d)) - 0.04
            for p, q in ([(-h, -max(g)), (max(g), h)] if g else [(-h, h)]):
                if q - p > 0.3: P.append(bar((p, u, self.zd(d)), (q, u, self.zd(d)), deep, w, col or self.C["black"], n if not g else 2))
        return P

    def level(self, a, b, y, holes=(), rot=0.05, seed=1, col=None, less=0.05, x=None, **k):
        yy = y if callable(y) else (lambda d: y); return self.Z(self.floor(a, b, yy, x or (lambda d: max(0.05, self.W(d, float(yy(d))) - less)), holes, col or self.C["deck"]), rot, seed, **({"fine": 1.2} | k))

    # ── fittings ─────────────────────────────────────────────────────────────
    def rail(self, pts, seed, gap=0.35, h=1.0, wires=(0.5, 1.0), col=None, post=1.6):
        c = col or self.C["sup"]
        if not self.NEW: return [railing(pts, int(abs(seed)), self.C["grey"], h=h, gap=gap, post=post, wire=0.038)]
        p = np.asarray(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; n = max(2, int(s[-1] / post) + 1)
        q = np.stack([np.interp(np.linspace(0, s[-1], n), s, p[:, k]) for k in range(3)], 1)
        return [tube([a - [0, 0.03, 0], a + [0, h, 0]], 0.03, c, seg=4) for a in q] + [tube(p + [0, h * k, 0], 0.024, c, seg=4) for k in wires]

    def edge(self, a, b, y, s, less=0.1, n=8): return [(s * (self.W(d, float(y(d) if callable(y) else y)) - less), float(y(d) if callable(y) else y), self.zd(d)) for d in np.linspace(a, b, n)]

    def ladder(self, a, b, w=0.5, col=None):
        a, b = np.asarray(a, float), np.asarray(b, float); col = col or self.C["grey"]; t = (b - a) / np.linalg.norm(b - a); s = np.cross(t, [0, 0, 1.0]); s = np.array([0, 0, 1.0]) if np.linalg.norm(s) > 0.2 else np.array([1.0, 0, 0])
        n = max(1, int(np.linalg.norm(b - a) / 0.42)); s = s * w / 2
        return [tube([a - s, b - s], 0.035, col, seg=4), tube([a + s, b + s], 0.035, col, seg=4)] + [tube([a + (b - a) * (k + 0.5) / n - s, a + (b - a) * (k + 0.5) / n + s], 0.022, col, seg=3) for k in range(n)]

    def grating(self, w, d, col=None):
        col = col or self.C["grey"]; n = max(3, int(w / 0.17))
        return merge([box(0.035, 0.05, d, col).T(x, 0, 0) for x in np.linspace(-w / 2, w / 2, n)] + [box(w, 0.06, 0.05, col).T(0, -0.02, z) for z in (-d / 2, 0, d / 2)])

    def mast(self, d, y0, y1, r, rake=0.0, x=0.0, col=None, tree=None, rungs=True, seg=12):
        """A mast with its rungs; rake: metres aft at the top; tree: (height over y0, half width) of a crosstree."""
        c = col or self.C["buff"]; h = y1 - y0; at = lambda k: np.array([x, y0 + h * k, self.zd(d + rake * k)])
        n = max(3, int(h / 2.2)); P = [self._pole([at(k) for k in np.linspace(0, 1, n + 1)], np.linspace(r, r * 0.55, n + 1), c, seg)]
        if rungs: P += self.ladder(at(0.03) + [0, 0, r + 0.1], at(0.92) + [0, 0, r * 0.62 + 0.1], 0.4)
        if tree: k = tree[0] / h; P += [self.F(box(2 * tree[1], 0.22, 0.5, c)).T(*at(k)), self.F(box(tree[1] * 0.9, 0.1, 1.5, c)).T(*at(k))]
        return P

    def _pole(self, p, r, col, seg=10):
        p = np.asarray(p, float); t = p[-1] - p[-2]; p = np.vstack([p, p[-1] + 0.12 * t / np.linalg.norm(t)]); r = np.r_[r, 0.01]
        m = tube(p, 1.0, col, seg=seg); c = np.repeat(p, seg, 0); m.v = c + (m.v - c) * np.repeat(r, seg)[:, None]
        return m

    def boom(self, a, b, r=0.15, col=None): a, b = np.asarray(a, float), np.asarray(b, float); return self.F(tube([a, (a + b) / 2, b], r, col or self.C["buff"], seg=7), 2.2)

    def coaming(self, a, b, hw, y, h=1.0, lids=True, col=None, open_end=False):
        c = col or self.C["grey"]; m = (a + b) / 2; P = [box(0.12, h, b - a, c).T(s * hw, y, self.zd(m)) for s in (-1, 1)] + [box(2 * hw, h, 0.12, c).T(0, y, self.zd(d)) for d in ((a,) if open_end else (a, b))]
        P += [box(0.3, h * 0.8, 0.07, c).T(s * (hw + 0.17), y, self.zd(d)) for s in (-1, 1) for d in np.arange(a + 1.2, b - 0.3, 2.4)]
        if self.NEW and lids: P += [box(2 * hw + 0.2, 0.16, b - a + 0.2, (0.42, 0.4, 0.32)).T(0, y + h, self.zd(m))]
        elif not self.NEW: P += [box(2 * hw, 0.3, 0.16, c).T(0, y + h - 0.34, self.zd(d)) for d in np.arange(a + 2.2, b - 1, 2.9)]
        return [self.F(m) for m in P]

    def funnel(self, d, y, rx, rz, h, rake=0.0, bands=(), rot=0.1, seed=71, pipe=True, col=None, seg=28):
        """An oval funnel; bands: [(from, to, colour)] in metres over y; the wreck's is open and holed."""
        c0 = col or self.C["fun"]; ys = sorted({0.0, h * 0.25, h * 0.5, h * 0.75, h - 0.3, h} | {q for b in bands for q in b[:2]} | {b[0] + 0.01 for b in bands}); t = np.linspace(0, 2 * math.pi, seg + 1)[:-1]; v, c = [], []
        for q in ys:
            k = 1.05 if q > h - 0.31 else 1.0; w = next((b[2] for b in bands if b[0] + 0.005 < q <= b[1]), c0); v += [(rx * k * math.sin(a), y + q, self.zd(d) + rz * k * math.cos(a) - rake * q / h) for a in t]; c += [w] * seg
        f = [w for i in range(len(ys) - 1) for j in range(seg) for q, r in [(i * seg + j, i * seg + (j + 1) % seg)] for w in ((q, r, q + seg), (r, r + seg, q + seg))]
        m = Mesh(v, f); m.c = np.array(c, float); P = [self.Z(m, rot, seed, cell=1.3, fine=0.7, where=lambda p: sstep(0.1 * h, h, p[:, 1] - y))]
        if self.NEW: P += [cyl(1, 1, 0.05, self.C["black"], seg=seg).S(rx * 0.97, 1, rz * 0.97).T(0, y + h - 0.35, self.zd(d) - rake)] if hasattr(Mesh, "S") else [Mesh(np.r_[[(0, y + h - 0.35, self.zd(d) - rake)], [(rx * .98 * math.sin(a), y + h - 0.35, self.zd(d) + rz * .98 * math.cos(a) - rake) for a in t]], [(0, 1 + j, 1 + (j + 1) % seg) for j in range(seg)], self.C["black"])]
        if pipe: P += [tube([(0, y, self.zd(d) + rz + 0.18), (0, y + h + 0.6, self.zd(d) + rz + 0.18 - rake)], 0.12, self.C["buff"] if self.NEW else self.C["grey"], seg=6)]
        return P

    def ports(self, a, b, y, step, r=0.2, s=(-1, 1), skip=None):
        """Round ports along the hull: a rim and a dark glass."""
        P = []
        for e in s:
            for d in np.arange(a, b, step):
                yy = float(y(d)) if callable(y) else y
                if skip and skip(d): continue
                x = float(self.skin(d, yy, e)); n = 0.4; g = math.atan2(self.W(d + n, yy) - self.W(d - n, yy), 2 * n)
                for q, dp, c in ((r * 1.3, 0.05, self.C["brass"] if "brass" in self.C else self.C["grey"]), (r, 0.075, (0.03, 0.035, 0.04))): P.append(cyl(q, q, dp, c, seg=10).R(0, 0, -math.pi / 2).R(0, -g if e > 0 else 0, 0).T(x - 0.02, yy, 0) if e > 0 else cyl(q, q, dp, c, seg=10).R(0, 0, -math.pi / 2).R(0, -g, 0).T(x - 0.02, yy, 0)); m = P[-1]; m.v[:, 2] += self.zd(d); 
                if e < 0:
                    for m in P[-2:]: m.v[:, 0] *= -1; m.f = m.f[:, ::-1].copy()
        return P

    def house(self, T, a, b, x, y0, y1, win=(0.62, 0.72, 1.5, 2.2), doors=(), fwin=None, bdoors=(), rot=0.05, seed=60, col=None, front=True, back=True, round_=False, sides=(-1, 1), wname="window", dh=1.95, y_at=None):
        """The walls of a deckhouse from a to b, ±x wide: windows (width, height, centre over y0, one every …) all along, doors at the given d.
        On the sailing ship the windows and doors are fittings; on the wreck, openings."""
        P = []; col = col or self.C["sup"]; ln = b - a; ww, wh, wc, step = win
        for s in sides:
            al = lambda d: (b - d) if s > 0 else (d - a); D = [q for q in doors if not isinstance(q, tuple)] + [q[0] for q in doors if isinstance(q, tuple) and q[1] == s]
            n = max(0, int((ln - 0.8) / step)) if step else 0; ws = [a + (k + 0.5) * ln / n for k in range(n)] if n else []; ws = [d for d in ws if all(abs(d - q) > (0.95 + ww) / 2 + 0.12 for q in D)]
            P.append(self.Z(wall(*self.side(s * x, a, b, s), y0, y1, [] if self.NEW else [(al(d), wc, ww, wh) for d in ws] + [(al(d), dh / 2 + 0.1, 0.85, dh) for d in D], col, 1.3), rot, seed + s))
            if self.NEW:
                for d in ws: self._win(T, P, d, s * (x + 0.02), y0 + wc, s * math.pi / 2, ww, wh, round_, wname)
                for d in D: T.put("door", d + 0.43 * s, s * (x + 0.02), y0 + 0.04, s * math.pi / 2)
        for on, d, sg, w in ((front, a, 1, fwin if fwin is not None else win), (back, b, -1, win)):
            if not on: continue
            n = max(0, int((2 * x - 0.8) / w[3])) if w and w[3] else 0; us = [(k + 0.5) * 2 * x / n for k in range(n)] if n else []; D = [q + x for q in bdoors] if sg < 0 else []; us = [u for u in us if all(abs(u - q) > (0.95 + w[0]) / 2 for q in D)]
            p = ((-x, self.zd(d)), (x, self.zd(d))) if sg > 0 else ((x, self.zd(d)), (-x, self.zd(d)))
            P.append(self.Z(wall(*p, y0, y1, [] if self.NEW else [(u, w[2], w[0], w[1]) for u in us] + [(u, dh / 2 + 0.1, 0.85, dh) for u in D], col, 1.3), rot * 0.8, seed + 3 + sg))
            if self.NEW:
                for u in us: self._win(T, P, d - 0.02 * sg, (-x + u) * sg, y0 + w[2], 0.0 if sg > 0 else math.pi, w[0], w[1], round_, wname)
                for u in D: T.put("door", d + 0.02, (x - u) + 0.43, y0 + 0.04, math.pi)
        return P

    def _win(self, T, P, d, x, y, yaw, w, h, round_, name):
        if round_: P.append(cyl(w / 2, w / 2, 0.06, (0.04, 0.05, 0.06), seg=10).R(math.pi / 2, 0, 0).R(0, yaw, 0).T(x, y, self.zd(d)))
        else: T.put(name, d, x, y - h / 2, yaw, s=(w / 0.8, h / 1.1, 1.0))

    def pipes(self, a, b, lines, drops=(), col=None):
        """Pipes along a machinery space: lines [(y, x, radius)], kept inside the hull, with drops at the given d."""
        P = []; col = col or self.C["grey"]
        for y, x, rad in lines:
            xx = lambda d: math.copysign(min(abs(x), self.W(d, y) - 0.45), x); ds = np.linspace(a, b, max(3, int((b - a) / 2.8))); P.append(tube([(xx(d), y, self.zd(d)) for d in ds], rad, col, seg=6))
            P += [cyl(rad * 1.9, rad * 1.9, 0.07, self.C["black"], seg=8).R(math.pi / 2, 0, 0).T(xx(d), y, self.zd(d)) for d in ds[1:-1]] + [tube([(xx(d), y, self.zd(d)), (xx(d) * 0.97, y - 1.5, self.zd(d)), (xx(d) * 0.75, y - 2.1, self.zd(d + 0.4))], rad * 0.8, col, seg=5) for d in drops]
        return P

    def cables(self, r, n, a, b, x, y, ln=(0.4, 1.6)):
        """Loose cables hanging from a ceiling at y(d)."""
        P = []
        for _ in range(n):
            d = r.uniform(a, b); w = x(d) if callable(x) else x; u = r.uniform(-w, w); q = r.uniform(*ln); e = r.normal(0, 0.12, 2); yy = float(y(d)) if callable(y) else y
            P.append(tube([(u, yy + 0.05, self.zd(d)), (u + e[0] * 0.5, yy - 0.5 * q, self.zd(d) + e[0]), (u + e[1], yy - q, self.zd(d) + e[1])], r.uniform(0.01, 0.022), self.C["black"], seg=4))
        return P

    def wedge(self, a, b, y0, w, seed, deep, s=1, col=(0.46, 0.4, 0.31)):
        """Silt filling the corner between a deck and the low wall (s: +1 port, -1 starboard), level once she leans."""
        yy = y0 if callable(y0) else (lambda d: y0); ds = np.linspace(a, b, max(3, int((b - a) / 0.9) + 1)); U = np.linspace(0, 1, 6); v = []
        for d in ds:
            k = deep * (0.55 + 0.9 * float(fbm(np.array([[d, 0, 0]]), 0.45, seed, 2)[0])) * min(1, 0.35 + min(d - a, b - d) / 1.5)
            for u in U: v.append((s * (w(d) - k * 1.25 * (1 - u)), float(yy(d)) + k * 1.1 * u + 0.07 * math.sin(7 * u + d), self.zd(d)))
        n = len(U); f = np.array([t for i in range(len(ds) - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + n, q + 1), (q + 1, q + n, q + n + 1))]); return Mesh(v, f if s > 0 else f[:, ::-1], col)

    def drift(self, a, b, y0, w, seed, deep=0.35, holes=(), step=1.3, col=(0.46, 0.4, 0.31)):
        """Silt spread over a floor of an upright ship, higher along the sides and in the corners."""
        yy = y0 if callable(y0) else (lambda d: y0); ds = np.linspace(a, b, max(3, int((b - a) / step) + 1)); n = 9; v = []
        for d in ds:
            h = w(d)
            for u in np.linspace(-1, 1, n): v.append((u * h, 0, self.zd(d)))
        v = np.array(v); u = np.tile(np.abs(np.linspace(-1, 1, n)), len(ds)); d = self.L / 2 - v[:, 2]; e = np.minimum(d - a, b - d)
        v[:, 1] = np.array([float(yy(q)) for q in d]) + deep * (0.15 + 1.5 * np.clip(fbm(v, 0.35, seed, 3) - 0.35, 0, 1) + 0.8 * u ** 4 + 0.6 * np.exp(-e / 0.9))
        f = [t for i in range(len(ds) - 1) for j in range(n - 1) for q in [i * n + j] if not any(h[0] < (ds[i] + ds[i + 1]) / 2 < h[1] and abs(v[q, 0] + v[q + 1, 0]) / 2 < h[2] for h in holes) for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))]
        return Mesh(v, f, col)

    def scraps(self, r, n, a, b, x, seed, y=0.5, size=(1.2, 4.0), cols=("hull", "deck", "grey"), frames=0.7):
        """Torn plates and bent frames lying about: d in a…b, x = (mean, spread)."""
        P = [self.F(torn_plate(r.uniform(*size), r.uniform(size[0] * 0.8, size[1] * 0.65), self.C[cols[k % len(cols)]], seed + k, r.uniform(0.2, 0.9), 2), 1.4).R(r.uniform(-0.25, 0.25), r.uniform(0, 6.28), r.uniform(-0.25, 0.25)).T(r.normal(*x), y, self.zd(r.uniform(a, b))) for k in range(n)]
        return P + [bent_frame(r.uniform(2, 6), r.uniform(-1.2, 1.2), self.C["black"], seed + 100 + k).R(r.uniform(-0.3, 0.3), r.uniform(0, 6.28), 0).T(r.normal(*x), y * 0.8, self.zd(r.uniform(a, b))) for k in range(int(n * frames))]


# ── Machinery and guns ───────────────────────────────────────────────────────
def engine(cyls, h, C, length=None, bed=3.0):
    """An inverted steam engine: cyls = radii of its cylinders, from forward aft; h: height to the top. Forward end at z = 0."""
    n = len(cyls); pitch = max(2.3 * max(cyls), 1.7); ln = length or pitch * n + 0.6; pitch = (ln - 0.6) / n; c, k = C["grey"], C["black"]; P = [refine(box(bed, 0.6, ln, k), 1.5).T(0, 0, -ln / 2)]
    hc = h * 0.3; y1 = h - hc
    for i, q in enumerate(cyls):
        z = -0.3 - pitch * (i + 0.5)
        for s in (-1, 1): P.append(refine(box(0.36, y1 - 0.45, 0.55, c), 1.4).T(0, -(y1 - 0.45) / 2, 0).R(0, 0, s * 0.17).T(s * bed * 0.3, 0.55 + (y1 - 0.45) / 2, z))
        P += [cyl(0.1, 0.1, y1 - 1.0, c, seg=7).T(0, 1.1, z), cyl(0.5, 0.5, 0.22, c, seg=12).R(math.pi / 2, 0, 0).T(0, 1.15, z), box(0.28, 0.8, 0.34, c).T(0.22 * (-1) ** i, 0.9, z)]
        P.append(lathe([(q + 0.1, 0), (q + 0.1, 0.14), (q, 0.17), (q, hc * 0.5), (q + 0.04, hc * 0.52), (q + 0.04, hc * 0.6), (q, hc * 0.62), (q, hc - 0.25), (q + 0.12, hc - 0.22), (q + 0.12, hc - 0.06), (q - 0.08, hc), (0, hc + 0.06)], c, seg=16).T(0, y1, z))
        P += [refine(box(0.6, hc * 0.75, 0.7, c), 1.2).T(q + 0.24, y1 + 0.1, z)] + [cyl(0.06, 0.06, 0.09, k, seg=5).T((q + 0.02) * math.cos(a), h - 0.02, z + (q + 0.02) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 11)[:-1]]
        if i: P.append(tube([(q + 0.35, h - 0.4, z), (q + 0.4, h + 0.25, z + pitch * 0.5), (cyls[i - 1] + 0.3, h - 0.4, z + pitch)], 0.15, c, seg=7))
    P += [cyl(0.2, 0.2, ln, c, seg=9).R(-math.pi / 2, 0, 0).T(0, 1.15, 0.0), refine(box(1.0, 1.9, ln * 0.6, c), 1.5).T(-bed * 0.5 - 0.2, 0.3, -ln / 2)] + [box(bed * 0.75, 0.24, 0.3, c).T(0, y1 - 0.2, -0.3 - pitch * i) for i in range(n + 1)]
    return keep(P)


def diesel(n, h, ln, C, w=2.6):
    """A large marine motor: bed, crankcase with its doors, the row of cylinders, heads with their valves and rockers, exhaust main. Forward end at z = 0."""
    c, k = C["grey"], C["black"]; p = (ln - 1.0) / n; r = min(0.42 * p, w * 0.3); y1, y2 = h * 0.5, h * 0.82; P = [refine(box(w * 1.25, 0.5, ln, k), 1.6).T(0, 0, -ln / 2), refine(box(w, y1 - 0.5, ln - 0.4, c), 1.6).T(0, 0.5, -ln / 2), refine(box(w * 1.1, 0.16, ln, c), 1.8).T(0, y1 - 0.05, -ln / 2)]
    for i in range(n):
        z = -0.5 - p * (i + 0.5); P.append(lathe([(r * 1.12, 0), (r * 1.12, 0.12), (r, 0.16), (r, y2 - y1 - 0.2), (r * 1.18, y2 - y1 - 0.12), (r * 1.18, y2 - y1 + 0.18), (r * 0.8, y2 - y1 + 0.24), (r * 0.8, h - y1 - 0.45), (0, h - y1 - 0.4)], c, seg=16).T(0, y1 + 0.1, z))
        P += [cyl(0.09, 0.07, 0.42, k, seg=7).T(e * r * 0.45, h - 0.46, z + q * r * 0.4) for e in (-1, 1) for q in (-1, 1)] + [box(r * 1.5, 0.09, 0.12, k).T(0, h - 0.12, z), cyl(0.05, 0.05, y2 - y1 + 0.5, k, seg=6).T(-w * 0.5, y1, z + 0.2)] + [box(0.05, 0.9, p * 0.55, k).T(s * (w * 0.5 + 0.02), 0.5 + (y1 - 1.5) / 2, z) for s in (-1, 1)]
        P += [cyl(0.05, 0.05, 0.07, k, seg=5).T(r * 1.0 * math.cos(a), y2 + 0.28, z + r * 1.0 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)[:-1]] + [tube([(r * 0.7, y2 + 0.5, z), (w * 0.52, y2 + 0.55, z), (w * 0.62, y2 + 0.2, z)], 0.17, c, seg=7)]
    P += [cyl(0.36, 0.36, ln - 0.6, c, seg=12).R(-math.pi / 2, 0, 0).T(w * 0.66, y2, -0.3), cyl(0.09, 0.09, ln - 0.8, c, seg=7).R(-math.pi / 2, 0, 0).T(-w * 0.5, y2 + 0.1, -0.4), lathe([(0.3, -0.25), (1.0, -0.2), (1.0, 0.2), (0.3, 0.25)], c, seg=20, axis="z").T(0, 1.15, -ln - 0.3), cyl(0.24, 0.24, 1.2, c, seg=9).R(-math.pi / 2, 0, 0).T(0, 1.15, -ln)] + [box(0.3, y2 - y1, 0.12, c).T(w * 0.62, y1, -0.5 - p * i) for i in range(n + 1)]
    return keep(P)


def screw(r, blades, col, hub=0.32):
    """A propeller, its axis along z."""
    P = [lathe([(0.12, 0.28 * r), (hub * r * 0.8, 0.2 * r), (hub * r * 0.9, 0), (hub * r * 0.8, -0.24 * r), (0, -0.3 * r)], col, seg=12, axis="z")]; u = np.linspace(0, 1, 7); q = np.linspace(-1, 1, 5)
    for k in range(blades):
        v = []
        for a in u:
            w = 0.42 * r * math.sin(math.pi * (0.16 + 0.80 * a)) ** 0.8; tw = 1.0 - 0.62 * a
            for b in q: v.append((b * w * math.cos(tw), hub * 0.7 * r + a * r * (1 - hub * 0.7), b * w * math.sin(tw) + 0.04 * r * (1 - b * b)))
        f = np.array([t for i in range(6) for j in range(4) for c in [i * 5 + j] for t in ((c, c + 5, c + 1), (c + 1, c + 5, c + 6))]); back = np.array(v) - [0, 0, 0.05 * r]
        P += [Mesh(v, f, col).R(0, 0, 2 * math.pi * k / blades), Mesh(back, f[:, ::-1], col).R(0, 0, 2 * math.pi * k / blades)]
    return merge(P)


def gun(C, length=6.5, bore=0.16, elev=0.15, shield=False, h=1.25):
    """An old naval gun on its pedestal, trained forward (+z)."""
    g, k = C["grey"], C["black"]; b = lathe([(0.0, -1.25), (bore * 1.9, -1.2), (bore * 2.1, -0.5), (bore * 2.1, 0.7), (bore * 1.75, 0.75), (bore * 1.6, length * 0.42), (bore * 1.2, length * 0.45), (bore * 0.95, length - 1.45), (bore * 1.15, length - 1.4), (bore * 1.1, length - 1.25), (bore * 0.6, length - 1.25), (bore * 0.55, length - 1.9), (0, length - 1.9)], g, seg=14, axis="z").R(-elev, 0, 0).T(0, h + 0.5, 0)
    P = [lathe([(0.95, 0), (0.95, 0.12), (0.62, 0.2), (0.45, h * 0.6), (0.5, h * 0.75)], g, seg=14), box(0.95, 0.3, 1.0, g).T(0, h * 0.72, 0), b, lathe([(0, -1.05), (0.12, -1.0), (0.14, 0.9), (0, 0.95)], g, seg=8, axis="z").R(-elev, 0, 0).T(0, h + 0.5 + bore * 2.6, 0)]
    P += [box(0.14, 0.75, 0.8, g).T(s * (bore * 2.1 + 0.1), h * 0.8, 0) for s in (-1, 1)] + [lathe([(0.24, -0.03), (0.28, 0), (0.24, 0.03)], k, seg=12, axis="x").T(0.72, h * 0.95, -0.2), tube([(0.45, h * 0.95, -0.2), (0.74, h * 0.95, -0.2)], 0.04, k, seg=5), box(0.4, 0.05, 0.4, k).T(-0.75, h * 0.6, -0.7), tube([(-0.4, h * 0.3, -0.3), (-0.75, h * 0.6, -0.7)], 0.05, k, seg=5)]
    if shield: P += [refine(box(1.0, 1.7, 0.07, g), 1.0).T(s * (0.35 + bore * 2.1 + 0.2), h * 0.7, 0.75) for s in (-1, 1)] + [box(2.6, 0.5, 0.07, g).T(0, h * 0.7 + 1.65, 0.75)] + [box(0.07, 0.12, 0.9, g).T(s * 0.5, h * 0.85, 0.35) for s in (-1, 1)]
    return keep(P)


def lattice(a, b, w0, w1, side, col, n=8, r=0.11):
    """A braced girder from a to b, its two chords apart along `side`."""
    a, b, u = (np.asarray(q, float) for q in (a, b, side)); P = [tube([a + u * s * w0, (a + b) / 2 + u * s * (w0 + w1) / 2, b + u * s * w1], r, col, seg=6) for s in (-1, 1)]
    for k in range(n): t, q = k / n, (k + 1) / n; s = 1 if k % 2 else -1; P.append(tube([a + (b - a) * t + u * s * (w0 + (w1 - w0) * t), a + (b - a) * q - u * s * (w0 + (w1 - w0) * q)], r * 0.6, col, seg=4))
    return P


def davit(x, y, z, s, col, h=3.6, out=1.9, r=0.13):
    """A round-bar davit at the deck's edge, its head turned out."""
    return tube([(x, y - 0.1, z), (x, y + h * 0.55, z), (x + s * out * 0.12, y + h * 0.82, z), (x + s * out * 0.5, y + h, z), (x + s * out * 0.9, y + h * 0.97, z), (x + s * out, y + h * 0.88, z)], r, col, seg=7)


class Nets:
    """Fishing nets over a wreck already laid on the seabed: cords in square meshes, one connected piece each."""

    def __init__(self, hull, cell=1.0, col=(0.3, 0.32, 0.27)):
        m = hull; self.c, self.col = cell, col; self.o = m.v.min(0) - 12; n = ((m.v.max(0) + 12 - self.o) / cell).astype(int) + 1; H = np.full((n[2], n[0]), 0.0); q = np.vstack([m.v, m.v[m.f].mean(1), (m.v[m.f[:, 0]] + m.v[m.f[:, 1]]) / 2, (m.v[m.f[:, 1]] + m.v[m.f[:, 2]]) / 2]); i = ((q - self.o) / cell).astype(int); np.maximum.at(H, (i[:, 2], i[:, 0]), q[:, 1])
        S = H.copy(); S[1:-1, 1:-1] = np.max([H[1 + a:H.shape[0] - 1 + a, 1 + b:H.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], 0); self.H = S

    def top(self, X, Z): i = np.clip(((np.asarray(Z, float) - self.o[2]) / self.c).astype(int), 0, self.H.shape[0] - 1); j = np.clip(((np.asarray(X, float) - self.o[0]) / self.c).astype(int), 0, self.H.shape[1] - 1); return self.H[i, j]

    def cords(self, G, seed, rot=0.38, w=0.055):
        """G: (n, m, 3) knots -> the mesh, eaten here and there."""
        n, m = G.shape[:2]; i, j = np.meshgrid(np.arange(n - 1), np.arange(m - 1), indexing="ij"); i, j = i.ravel(), j.ravel(); K = np.stack([G[i, j], G[i + 1, j], G[i + 1, j + 1], G[i, j + 1]], 1); c = K.mean(1); ok = fbm(c, 0.3, seed, 3) < 1 - rot; i, j, K, c = i[ok], j[ok], K[ok], c[ok]
        o = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], 1); base = n * m; q = base + np.arange(len(i))[:, None] * 4 + np.arange(4); inn = K + (c[:, None] - K) * (2 * w / np.maximum(np.linalg.norm(K[:, 0] - K[:, 2], axis=1), 0.2) * 1.4)[:, None, None]
        f = np.vstack([np.stack(t, 1) for k in range(4) for e in [(k + 1) % 4] for t in ((o[:, k], o[:, e], q[:, e]), (o[:, k], q[:, e], q[:, k]))]); M = Mesh(np.vstack([G.reshape(-1, 3), inn.reshape(-1, 3)]), f, self.col); u, inv = np.unique(M.f, return_inverse=True); return Mesh(M.v[u], inv.reshape(-1, 3), self.col)

    def drape(self, x, z, w, l, seed, cell=0.8, lift=0.12):
        a = np.linspace(-w / 2, w / 2, max(4, int(w / cell))); b = np.linspace(-l / 2, l / 2, max(4, int(l / cell))); X, Z = np.meshgrid(x + a, z + b, indexing="ij"); Y_ = self.top(X, Z).astype(float)
        for _ in range(2): Q = np.pad(Y_, 1, mode="edge"); Y_ = np.maximum(Y_, (Q[:-2, 1:-1] + Q[2:, 1:-1] + Q[1:-1, :-2] + Q[1:-1, 2:]) / 4)
        p = np.stack([X.ravel(), 0 * X.ravel(), Z.ravel()], 1); return self.cords(np.stack([X + 0.4 * (fbm(p, 0.4, seed + 5, 2).reshape(X.shape) - 0.5), Y_ + lift, Z], 2), seed)

    def curtain(self, a, b, h, seed, cell=0.8):
        """A net standing up from the wreck on its floats, from a to b (x, z)."""
        a, b = np.asarray(a, float), np.asarray(b, float); n = max(4, int(np.linalg.norm(b - a) / cell)); t = np.linspace(0, 1, n); X, Z = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t; p = np.stack([X, 0 * X, Z], 1); H = h * (0.55 + 0.7 * fbm(p, 0.15, seed, 2)); m = max(4, int(h / cell)); U = np.linspace(0, 1, m); y0 = self.top(X, Z)
        G = np.stack([np.stack([X[i] + 0.8 * np.sin(U * 2.6 + i * 0.25), y0[i] - 0.1 + H[i] * U, Z[i] + 0.3 * np.sin(U * 4 + i * 0.5)], 1) for i in range(n)]); top = G[:, -1]; P = [self.cords(G, seed, 0.3), tube(top, 0.045, (0.25, 0.22, 0.18), seg=4)]
        return merge(P + [lathe([(0, -0.17), (0.15, -0.1), (0.17, 0), (0.15, 0.1), (0, 0.17)], (0.6, 0.4, 0.2) if k % 3 else (0.66, 0.64, 0.56), seg=8).T(*q) for k, q in enumerate(top[::2])])


# ── On the sand ──────────────────────────────────────────────────────────────
class Lay:
    """How one piece lies: rolled by `roll` (+ = to port), turned by `yaw` about its middle d, moved; a little out of true everywhere."""

    def __init__(self, L, roll, yaw, d, seed, trim=0.0, warp=0.08): self.L, self.roll, self.yaw, self.d, self.seed, self.trim, self.warp, self.lift, self.to = L, roll, yaw, d, seed, trim, warp, 0.0, (0.0, 0.0)

    def __call__(self, v):
        v = np.asarray(v, float).copy(); o = v.copy(); z0 = self.L / 2 - self.d
        for c in (0, 1, 2): v[:, c] += (fbm(o, 0.12, self.seed + c, 2) - 0.5) * 2 * self.warp
        s, c = math.sin(self.roll), math.cos(self.roll); x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2] - z0; x, y = x * c + y * s, -x * s + y * c; y = y + z * math.tan(self.trim)
        q, p = math.cos(self.yaw), math.sin(self.yaw); return np.stack([x * q + z * p + self.to[0], y + self.lift, -x * p + z * q + z0 + self.to[1]], 1)

    @property
    def turn(self): return qmul(_q(self.yaw, 1), qmul(_q(-self.trim, 0), _q(-self.roll, 2)))

    def rest(self, pts, sink, q=0.7): self.lift = 0.0; self.lift = -np.percentile(self(pts)[:, 1], q) - sink; return self


class Fall(Lay):
    """A Lay that also gives way: `bend(o, d, v)` takes the points as built (o), their d, and where they lie (v); used once `on`."""
    on, bend = 0, None

    def __call__(self, v): o = np.asarray(v, float); w = super().__call__(o); return self.bend(o, self.L / 2 - o[:, 2], w) if self.on and self.bend else w


def part(m, cuts, L, rough=2.2):
    """What is missing where a ship has parted: cuts = [(d, half width)]."""
    from wreckkit import tear
    for q, w in cuts:
        f = lambda p: w + rough * (fbm(p, 0.24, 77 + int(q), 3) - 0.5) * 2 - np.abs(p[:, 2] - L / 2 + q); near = np.abs(m.v[:, 2] - L / 2 + q)[m.f].min(1) < 12
        m = merge([Mesh(m.v, m.f[~near], m.c), tear(refine(Mesh(m.v, m.f[near], m.c), 1.3, lambda p: np.abs(f(p)) < 0.8), f, thick=0.0)])
    return m


def things(K, TT, shapes=(), extra=None):
    """The baked pieces of several Things together. shapes: names to tie() so that nothing of them hangs loose."""
    import cargokit as CK
    sh = {k: CK.tie(K.part(k)) for k in shapes} | (extra or {}); by = {}
    for T in TT:
        for n, part, inst in T.out(K, sh): by.setdefault(n, [part, []])[1].append(inst)
    return [(n if j == 0 else f"{n}_{j}", part, q) for n, (part, I) in by.items() for j, q in enumerate(I)]
