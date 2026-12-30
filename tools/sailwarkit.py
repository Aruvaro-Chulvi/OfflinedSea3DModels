"""
sailwarkit — the great wooden warships, under sail and broken up on the bottom (on top of tools/woodkit.py; needs numpy).

    Y = Warship(…, tiers=[(d0, d1, r)], rows=[(r, [d…], w, h, gun length)])     castles and gunports
    Y.shell(…) Y.ports_(…) Y.guns_(…) Y.rig3(…) Y.flag(…) Y.glass_(…) lantern      the ship under sail
    Y.flank(…)     one side of the broken hull: planking with its ports, frames, inner planking, the stubs of the decks
    Heap           loose timbers and guns thrown on one another: every piece rests on what is already there

First used for the Mars and the Kronan. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
"""
from __future__ import annotations

import math

import numpy as np

from hullkit import _q, qmul
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from sailkit import cannon, gun_carriage, cannonball
from woodkit import Wooden, Copies, timber, spar, bent, crow, rope, shrouds, sail, quat, P2
from wreckkit import refine, tear
from yardkit import keep


class Warship(Wooden):
    def __init__(self, *a, tiers=(), rows=(), rail=1.2, **k):
        super().__init__(*a, **k); self.tiers, self.rows_, self.bul = list(tiers), list(rows), rail; e = sorted({0.0, self.L, *[q for t in tiers for q in t[:2]]}); self.segs = [(a, b, self.level((a + b) / 2)) for a, b in zip(e[:-1], e[1:])]
        self.top = lambda d: float(self.y_at(d, self.level(d) + self.bul))

    def level(self, d): return max([r for a, b, r in self.tiers if a - 1e-6 <= d <= b + 1e-6], default=self.MD)

    def at(self, d, r, s, off=0.0):
        """A point of the side and which way the side faces there (turn about y)."""
        y = float(self.y_at(d, r)); f = lambda q: float(self.skin(self.fair(q, y), y, s)); a = math.atan2(f(d + 0.4) - f(d - 0.4), 0.8); return np.array([s * (f(d) + off), y, self.zd(float(self.fair(d, y)))]), s * a

    # ── under sail ──
    def shell(self, cut=None, **k):
        P = []; C = self.C
        for a, b, r in self.segs:
            t = lambda d, r=r: float(self.y_at(d, r + self.bul)); P += self.sides(a, b, cut, top=t, **k); P += self.cap(a, b, 0.32, 0.13, C["rail"], n=max(4, int((b - a) / 1.2)), top=t); P += [timber(self.follow(a, b, r + 0.1, e, 0.06, max(4, int((b - a) / 1.4))), 0.12, 0.16, C["trim"]) for e in (-1, 1)]
        for a, b, r in self.segs: P.append(self.planks(max(a, 0.4), min(b, self.L - 0.25), lambda d, r=r: float(self.y_at(d, r)), step=1.6))
        for (a, b, r), (c, d, q) in zip(self.segs[:-1], self.segs[1:]):
            if abs(q - r) > 0.3: P.append(self.bulkhead(b, float(self.y_at(b, min(r, q))) - 0.02, float(self.y_at(b, max(r, q))) - 0.02, [], C["upper"]))
        return P

    def ports_(self, lid, dark, frame=None):
        P = []
        for r, ds, w, h, _ in self.rows_:
            for d in ds:
                for s in (-1, 1):
                    p, a = self.at(d, r, s); P.append(box(0.1, h, w, dark).R(0, a, 0).T(p[0] + s * 0.02, p[1] - h / 2, p[2])); P.append(box(0.07, h, w + 0.06, lid).T(0, -h, 0).R(0, 0, s * 1.75).R(0, a, 0).T(p[0] + s * 0.05, p[1] + h / 2 + 0.03, p[2]))
                    if frame is not None: P += [box(0.09, 0.09, w + 0.24, frame).R(0, a, 0).T(p[0] + s * 0.05, p[1] + q, p[2]) for q in (-h / 2 - 0.09, h / 2)]
        return P

    def guns_(self, Q, out=1.0):
        for r, ds, _, _, ln in self.rows_:
            for d in ds:
                for s in (-1, 1): p, a = self.at(d, r, s, out - 2.6 * ln); Q.q("gun", (p[0], p[1] - 0.05, p[2]), _q(s * P2 + a, 1), ln)
        return Q

    def channels(self, ds, r, n=5, sp=0.95):
        return [timber([self.at(d + a, r, s, 0.25)[0] for a in np.linspace(-0.6, sp * n, 5)], 0.6, 0.1, self.C["rib"]) for d in ds for s in (-1, 1)]

    def rig3(self, M, sprit, seed=3, flags=(), rib=0.03, brace=0.3):
        """M: masts [dict(d, top, tm, tg, yards=[(height, half)], lateen, chan)]; sprit: (d, y0, length, rise, half of the spritsail yard, [jibs])."""
        S, R, V = [], [], []; C = self.C; sp, rc, cl = C["spar"], C["rope"], C["cloth"]; P_ = []; zd = self.zd; ux = np.array([math.cos(brace), 0, -math.sin(brace)])
        for i, m in enumerate(M):
            d = m["d"]; y0 = float(self.y_at(d, self.level(d))); p = lambda q, y0=y0, d=d: np.array([0, y0 + q, zd(d + 0.012 * q)]); P_.append(p); f = np.array([0, 0, 0.42]); t, tm, tg = m["top"], m["tm"], m.get("tg"); k = m.get("r", 0.42)
            S += [spar(p(-0.1), p(t), k, k * 0.72, sp, 12, 7), crow(m.get("crow", 1.5), C["rib"], 0.16).T(*p(t - 1.6)), spar(p(t - 2.2) + f, p(tm) + f, k * 0.6, k * 0.36, sp, 9)] + ([crow(0.8, C["rib"], 0.12).T(*(p(tm - 1.4) + f)), spar(p(tm - 1.9) + 1.7 * f, p(tg) + 1.7 * f, k * 0.33, k * 0.14, sp, 7)] if tg else [])
            for e in (-1, 1):
                n = m.get("n", 6); ft = [self.at(d + a, m["chan"], e, 0.42)[0] for a in np.linspace(-0.4, 0.92 * n, n)]; R += shrouds(ft, p(t - 1.9) + (e * 0.25, 0, 0), rc, 0.5, deadeyes=C["black"]) + shrouds([p(t - 1.2) + (e * m.get("crow", 1.5) * 0.92, 0, z) for z in (0.6, 0.2, -0.2, -0.6)], p(tm - 1.6) + f + (e * 0.12, 0, 0), rc, 0.5, r=0.024)
            wd = [q[1] for q in m["yards"]]; c = [p(h) + (0, 0, z) for (h, _), z in zip(m["yards"], (k + 0.25, 0.75, 0.95, 1.0))]; S += [spar(q - ux * w, q + ux * w, 0.12 + 0.016 * w, 0.07, sp, 8, 9, mid=True) for q, w in zip(c, wd)]
            for j, (q, w) in enumerate(zip(c, wd)):
                if j == 0: b, w2 = np.array([0, y0 + m.get("foot", 3.0), q[2] + 0.5]), w * 0.94
                else: b, w2 = c[j - 1], wd[j - 1]
                if m.get("crossjack") and j == 0: continue
                V.append(sail([q + ux * w * 0.93 - (0, 0.16, -0.1), q - ux * w * 0.93 - (0, 0.16, -0.1), b - ux * w2 * 0.93 + (0, 0.35 if j else 0, 0.3), b + ux * w2 * 0.93 + (0, 0.35 if j else 0, 0.3)], cl, 0.12 * w + 0.4, 10, side=-1, seed=seed + 3 * i + j))
                hh = (t - 0.6, tm - 0.6, (tg or tm) - 0.4)[min(j, 2)]
                for e in (-1, 1): R += [rope([q + ux * e * w * 0.95, p(hh) + (0, 0, 0.4)], rc, 0.02), rope([q + ux * e * w * 0.97, P_[i + 1](4) if False else (np.array([e * 2.2, float(self.top(self.L - 3)), zd(self.L - 3)]) if i >= 1 else np.array([0, y0 + 4 + 5 * j, zd(M[1]["d"] - 0.6)]))], rc, 0.02, 0.4)]
            if m.get("lateen"):
                h, a, up = m["lateen"]; lo, hi = p(h) + (0.5, -up * 0.42, a * 0.42), p(h) + (0.5, up * 0.58, -a * 0.58); S.append(spar(lo, hi, 0.17, 0.07, sp, 8, 9, mid=True)); cw = np.array([0.6, y0 + 1.9, float(hi[2]) + 0.6]); V.append(sail([lo + (0, -0.05, 0), hi - (0, 0.1, 0), cw], cl, 0.6, 11, seed=seed + 20)); R.append(rope([cw, (0.2, float(self.top(self.L)) + 0.1, zd(self.L - 0.2))], rc, 0.025))
        d, y, ln, rise, half, jibs = sprit; a = np.array([0, y, zd(d)]); u = np.array([0, math.sin(rise), math.cos(rise)]); tip = a + u * ln; S.append(spar(a, tip, 0.36, 0.2, sp, 10)); q = a + u * ln * 0.72 - (0, 0.45, 0); S.append(spar(q - (half, 0, 0), q + (half, 0, 0), 0.17, 0.07, sp, 8, 9, mid=True)); lo = q - (0, 3.0, 0.3)
        V.append(sail([q + (half * 0.92, -0.15, 0), q - (half * 0.92, 0.15, 0), lo - (half * 0.88, 0, 0), lo + (half * 0.88, 0, 0)], cl, 0.6, 9, side=-1, seed=seed + 30)); f0 = P_[0]; m0 = M[0]
        R += [rope([tip, f0(m0["top"] - 1.4)], rc, 0.04), rope([tip + u * 0.1, f0(m0["tm"] - 1.0) + (0, 0, 0.5)], rc, 0.03), rope([a + u * ln * 0.8 - (0, 0.3, 0), (0, y - 5.0, zd(0.6))], rc, 0.05)]
        for i in (1, 2):
            if i < len(M): R += [rope([P_[i](M[i]["top"] - 1.4), P_[i - 1](1.0) - (0, 0, 0.6)], rc, 0.04), rope([P_[i](M[i]["tm"] - 1.0), P_[i - 1](M[i - 1]["top"] - 1.4) - (0, 0, 0.5)], rc, 0.03)]
        return S, R, V, P_

    def flag(self, p, w, h, paint, tails=0, seed=5, sway=0.35):
        """A flag streaming aft (towards -z) from the point p (its upper hoist corner); paint(u, v) -> colour, u along the fly, v downwards, both 0…1."""
        n, k = 25, 13; u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k), indexing="ij"); u, v = u.ravel(), v.ravel(); x = sway * u * np.sin(u * 7 + v * 0.8 + seed); q = np.stack([p[0] + x, p[1] - v * h - 0.12 * w * u ** 1.5, p[2] - u * w], 1)
        i, j = np.meshgrid(np.arange(n - 1), np.arange(k - 1), indexing="ij"); i = (i * k + j).ravel(); f = np.vstack([np.stack([i, i + k, i + 1], 1), np.stack([i + 1, i + k, i + k + 1], 1)]); c = np.array([paint(a, b) for a, b in zip(u, v)], float)
        if tails: fu, fv = u[f].mean(1), v[f].mean(1); f = f[~((fu > 0.72) & (np.abs((fv * tails) % 1 - 0.5) > 0.5 * (1 - (fu - 0.72) / 0.28) ** 0.8) & (fv > 0.08 * 0) & ((fv * tails > 0.5) & (fv * tails < tails - 0.5) | (fu > 0.98)))]
        return Mesh(q, f, c)

    def glass_(self, y, n, w, h, span, frame, glass, bar):
        """A row of windows across the stern."""
        P = []; z = self.zd(self.L - float(self.post(y))) - 0.03
        for x in np.linspace(-span, span, n): P += [box(w + 0.22, h + 0.22, 0.09, frame).T(x, y - 0.11, z), box(w, h, 0.12, glass).T(x, y, z - 0.02)] + [box(0.045, h, 0.05, bar).T(x + q * w, y, z - 0.09) for q in (-0.17, 0.17)] + [box(w, 0.045, 0.05, bar).T(x, y + q * h, z - 0.09) for q in (0.33, 0.66)]
        return P

    # ── on the bottom ──
    def portcut(self, p, s, miss=()):
        """> 0 in the gunports."""
        return np.max([self.port(p, d, r, w, h) for r, ds, w, h, _ in self.rows_ for d in ds] or [np.full(len(p), -9.0)], 0)

    def flank(self, s, a, b, cut, decks, stub, r0=0.4, inner=None, seed=1, step=1.05, rib=0.28, lids=(), fine=0.42):
        """One side of the broken hull from a to b. cut(p) > 0: gone. decks: heights r; stub(d, r): how much of its beam still stands out from the side."""
        C = self.C; P = []; f = lambda p, e=s: np.maximum(cut(p), self.portcut(p, e)); T = lambda d: self.level(d) + self.bul
        for u, v, r in self.segs:
            u, v = max(u, a), min(v, b)
            if v - u < 0.5: continue
            t = lambda d, r=r: float(self.y_at(d, r + self.bul)); P += self.sides(u, v, f, r0=r0, top=t, s=(s,), step=1.2, cell=2.4, fine=fine, thick=0.24); P += [tear(refine(m, 0.8), cut, thick=0.0) for m in self.cap(u, v, 0.32, 0.14, C["rail"], s=(s,), n=max(4, int((v - u) / 1.0)), top=t)]
        if inner: P += self.sides(a + 1, b - 1, lambda p, e: np.maximum(f(p), inner(p)), inset=0.34, r0=r0 + 0.3, top=lambda d: float(self.y_at(d, T(d) - 1.4)), s=(s,), col=C["in"], step=1.4, cell=2.6, fine=fine + 0.1, thick=0.1)
        g = np.random.default_rng(seed); ds = np.arange(a + 0.5, b - 0.3, step); near = lambda d: any(abs(d - q) < w / 2 + rib / 2 for _, D, w, _, _ in self.rows_ for q in D)
        for d in ds:
            rr = np.linspace(r0 + 0.1, T(d) - 0.15 + 0.7 * g.uniform(0, 1), 60); y = self.y_at(d, rr); pt = np.c_[s * self._w(d, y), y, np.full(60, self.zd(d))]; ok = cut(pt) < g.uniform(-0.1, 0.55); q = np.flatnonzero(ok)
            if near(d): d = d + 0.0; ok &= ~np.any([np.abs(rr - r) < h / 2 + 0.05 for r, D, w, h, _ in self.rows_ if any(abs(d - q_) < w / 2 + rib / 2 for q_ in D)], 0); q = np.flatnonzero(ok)
            for run in np.split(q, np.flatnonzero(np.diff(q) > 1) + 1):
                if len(run) > 7: P += self.ribs([d], rr[run[0]], rr[run[-1]], s=(s,), w=rib * g.uniform(0.85, 1.1), h=rib * g.uniform(0.8, 1.1), inset=0.04, n=max(3, len(run) // 6))
        for r in decks:
            for d in np.arange(a + 0.9, b - 0.4, 1.5):
                y = float(self.y_at(d, r)); x = float(self._w(d, y)); ln = stub(d, r)
                if r > self.level(d) + 0.1 or ln < 0.3 or cut(np.array([[s * x, y, self.zd(d)]]))[0] > -0.25: continue
                x1 = x - 0.1; P += self.beam(d, y, 0.3, 0.3, **({"x0": x1 - ln, "x1": x1} if s > 0 else {"x0": -x1, "x1": ln - x1}), less=0.1)
            lo = lambda d, r=r: self.W(d, float(self.y_at(d, r)))
            m = self.planks(a + 0.4, b - 0.4, lambda d, r=r: float(self.y_at(d, r)) + 0.02, step=1.5); w = lambda p, r=r: np.max([cut(np.c_[s * np.array([lo(q) for q in self.dist(p)]), p[:, 1:]]) + 0.2, (np.array([lo(q) for q in self.dist(p)]) - np.array([0.62 * stub(q, r) for q in self.dist(p)]) - s * p[:, 0] + 0.5 * self.plank_end(p, seed + int(r * 9), 0.3, 1.0)), (p[:, 1] - np.array([float(self.y_at(q, self.level(q))) for q in self.dist(p)]) - 0.3) * 5], 0)
            m = tear(refine(refine(m, 2.0), 0.6, lambda p: np.abs(w(p)) < 0.5), w, thick=0.1); P += [m] if len(m.f) else []
        for d, r, a_ in lids: p, q = self.at(d, r, s); P.append(box(0.09, 0.9, 0.95, C["hull"]).T(0, -0.9, 0).R(0, 0, s * a_).R(0, q, 0).T(p[0] + s * 0.06, p[1] + 0.5, p[2]))
        return P


def lantern(h, gold, glass): return keep([lathe([(0, 0), (0.1 * h, 0.02 * h), (0.05 * h, 0.12 * h), (0.2 * h, 0.2 * h), (0.23 * h, 0.24 * h)], gold, seg=8), lathe([(0.21 * h, 0.24 * h), (0.27 * h, 0.66 * h)], glass, seg=8), lathe([(0.3 * h, 0.66 * h), (0.29 * h, 0.72 * h), (0.14 * h, 0.86 * h), (0.05 * h, 0.9 * h), (0.06 * h, 1.0 * h), (0, 1.02 * h)], gold, seg=8)] + [tube([(0.215 * h * math.cos(t), 0.24 * h, 0.215 * h * math.sin(t)), (0.28 * h * math.cos(t), 0.67 * h, 0.28 * h * math.sin(t))], 0.03 * h, gold, seg=4) for t in np.arange(8) * math.pi / 4])


def pieces(Q, C, bronze=True, key="artefact"):
    """The kinds of loose timbers and guns of a broken warship."""
    r = C["rib"]
    for i in range(3): Q.add(f"plank{i}", bent(3.2 + 1.3 * i, 0.34, 0.11, 0.12 * (i - 1), C["hull"], 50 + i, 6))
    for i in range(2): Q.add(f"beam{i}", bent(4.6 + 2.6 * i, 0.34, 0.32, 0.1 * i, r, 60 + i, 5))
    a = np.linspace(0, 1, 7); Q.add("frame", timber(np.c_[(a - 0.5) * 3.6, 0 * a, 0.95 * (4 * (a - 0.5) ** 2 - 0.33)], 0.3, 0.27 * (0.7 + 0.3 * np.sin(a * 3)), r)); Q.add("knee", keep([timber([(-0.7, 0, 0.5), (0.1, 0, 0.42), (0.42, 0, 0.1), (0.5, 0, -0.75)], [0.2, 0.34, 0.34, 0.18], 0.24, r)]))
    g = cannon(2.6, 0.085, True); g.c = np.array((0.2, 0.215, 0.165) if bronze else (0.24, 0.2, 0.16)) * (0.75 + 0.5 * fbm(g.v, 2.4, 4, 3))[:, None]; g.v = g.v[:, [2, 1, 0]] * [1, 1, -1] - [1.3, 0, 0]; Q.add("gun", g, key)
    m = gun_carriage(2.6, r); m.v = m.v[:, [2, 1, 0]] * [1, 1, -1] - [0.83, 0.3, 0]; Q.add("carriage", m); Q.add("ball", cannonball(0.09), key); s = refine(box(0.5, 0.34, 0.4, (0.42, 0.4, 0.36)), 0.26); s.v *= 0.82 + 0.4 * fbm(s.v, 2.2, 3, 2)[:, None]; Q.add("stone", s, "artefact"); return Q


class World:
    """Points already in the coordinates of the wreck site (for the test photographs)."""
    lift = 0.0
    def __init__(self, L): self.L = L
    def __call__(self, v): return np.asarray(v, float)


class Heap:
    """What already lies on the bottom, as a height map (world coordinates), and pieces thrown on it one by one."""
    def __init__(self, x0, x1, z0, z1, cell=0.2): self.o, self.c = np.array([x0, z0]), cell; self.h = np.full((int((x1 - x0) / cell) + 1, int((z1 - z0) / cell) + 1), -0.04)

    def ij(self, x, z): return np.clip(((np.asarray(x) - self.o[0]) / self.c).astype(int), 0, self.h.shape[0] - 1), np.clip(((np.asarray(z) - self.o[1]) / self.c).astype(int), 0, self.h.shape[1] - 1)

    def under(self, m, top=99.0):
        """A mesh that is already there (only what is below `top`)."""
        a, b, c = (m.v[m.f[:, k]] for k in range(3)); ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1); n = np.clip((ar / (self.c * 0.6) ** 2).astype(int) + 1, 1, 600); i = np.repeat(np.arange(len(ar)), n); g = np.random.default_rng(1); u, v = g.random((2, len(i))); k = u + v > 1; u[k], v[k] = 1 - u[k], 1 - v[k]
        p = a[i] + (b[i] - a[i]) * u[:, None] + (c[i] - a[i]) * v[:, None]; p = p[p[:, 1] < top]; np.maximum.at(self.h, self.ij(p[:, 0], p[:, 2]), p[:, 1]); return self

    def drop(self, Q, kind, x, z, yaw, s=1.0, steep=0.55, sink=0.06, round_=None):
        """Lay one piece (long along its x) at x, z: it rests on the two highest points under it. Q must place in world coordinates."""
        round_ = kind.startswith(("gun", "ball", "stone", "rock", "amphora", "broken", "bowl")) if round_ is None else round_; m = Q.kinds[kind][0]; lo, hi = m.v.min(0) * s, m.v.max(0) * s; n = max(5, int((hi[0] - lo[0]) / self.c) + 1); t = np.linspace(lo[0], hi[0], n); w = max(abs(lo[2]), abs(hi[2])) if kind not in ("frame", "knee") else 0.2; ca, sa = math.cos(yaw), math.sin(yaw); ys = np.max([self.h[self.ij(x + t * ca + o * sa, z - t * sa + o * ca)] for o in (-w * 0.7, 0, w * 0.7)], 0)
        best = None
        for i in range(n // 2 + 1):
            for j in range(max(i + 1, n // 2 - 1), n):
                k = (ys[j] - ys[i]) / (t[j] - t[i]); l = ys[i] + k * (t - t[i])
                if (l >= ys - 0.03).all() and (best is None or l[n // 2] < best[0]): best = (l[n // 2], k, ys[i] - k * t[i])
        if best is None or abs(best[1]) > steep or (kind == "ball" and best[0] > 0.3): return False
        _, k, y0 = best; a = math.atan(k); Q.q(kind, (x, y0 - lo[1] * 0.9 / math.cos(a) - sink, z), qmul(_q(yaw, 1), _q(a, 2)), s); l = y0 + k * t + (hi[1] - lo[1]) * 0.85
        for o in np.arange(-w, w + 0.01, self.c * 0.8): q = self.ij(x + t * ca + o * sa, z - t * sa + o * ca); self.h[q] = np.maximum(self.h[q], l - (hi[1] - lo[1]) * (0.75 if round_ else 0.0) * min(1.0, (o / w) ** 2))
        return True
