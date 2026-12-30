"""
HMS Terror and HMS Erebus, the two bomb vessels of Franklin's last expedition: whole as they sailed in 1845, or as the wrecks of today. Used by Q141667_hms_terror.py and Q512615_hms_erebus.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After their published dimensions and the accounts of Parks Canada, not drawings: bluff ships strengthened for the ice, iron on the bows, barque-rigged, a small propeller in a well at the stern.
Which plank is missing, the heights of the stumps, the plan of the cabins and where each thing lies are approximate.
"""
import math

import numpy as np

from meshkit import Mesh, box, cyl, lathe, fbm, sstep
from timberkit import Barque, colours, ensign
from woodkit import spar, timber, pan, P2
from wreckkit import refine, tear
from yardkit import keep


class Bomb(Barque):
    """A bomb vessel fitted out for the ice."""
    AFT = 17.4                                                       # where the officers' passage begins

    def dress(self):
        C, L, zd, ud, new = self.C, self.L, self.zd, self.ud, self.NEW; P = []; ir = C["iron"]
        for e in (-1, 1):                                            # iron plates on the bows, over the planking
            for y in np.arange(1.2, self.MD - 0.5, 0.62):
                for d in np.arange(2.6 + 0.12 * y, 6.6, 1.05):
                    q = [(d, y), (d + 1.0, y), (d + 1.0, y + 0.57), (d, y + 0.57)]; v = [(e * (float(self.W(a, b)) + o), b, zd(a)) for o in (0.045, 0.0) for a, b in q]; f = [(0, 1, 2), (0, 2, 3), (0, 4, 1), (1, 4, 5), (1, 5, 2), (2, 5, 6), (2, 6, 3), (3, 6, 7), (3, 7, 0), (0, 7, 4)]
                    P.append(Mesh(v, f if e < 0 else [t[::-1] for t in f], ir))
        d, y = L - 1.0, 1.35; P += [box(0.16, 0.22, 0.5, ir).T(0, y, zd(d) - 0.1)] + [timber([(0.05 * k, y + 0.1, zd(d) - 0.3), (0.95 * k, y + 0.1, zd(d) - 0.42)], 0.34, 0.05, ir, up=(0, 1, 0.5 * k)) for k in (-1, 1)] if new else []
        if self.p.get("helm"): P += self.helm(self.p["helm"])
        return P

    def helm(self, d):
        """The double wheel and its drum."""
        from sailkit import wheel
        y = self.ud(d); wd, t = self.C["rib"], self.C["trim"]; z = self.zd(d); return [wheel(0.74, wd, t).T(0, y + 1.02, z + e * 0.5) for e in (-1, 1)] + [cyl(0.17, 0.17, 0.9, wd, seg=10).R(P2, 0, 0).T(0, y + 1.02, z - 0.45)] + [box(0.12, 1.1, 0.16, wd).T(0, y - 0.02, z + e * 0.3) for e in (-1, 1)]

    def cabins(self, Q, r, fallen=0.0):
        """The lower deck aft: a passage with the officers' cabins on both sides, and the captain's across the stern."""
        C, L, zd, ud, W = self.C, self.L, self.zd, self.ud, self.W; tw = self.g("tween_h", 2.0); y2 = lambda d: ud(d) - tw + 0.01; n, wd = C["in"], C["rib"]; P = []; cb = self.g("cabin"); h = tw - 0.14; hall = 0.72
        slab = lambda w, hh, dd, c, x, y, d: refine(box(w, hh, dd, c), 0.9).T(x, y, zd(d)); step = (cb - self.AFT) / 4
        for e in (-1, 1):
            for k in range(4):
                a, b = self.AFT + k * step, self.AFT + (k + 1) * step; m = (a + b) / 2; y = y2(m); x1 = float(W(m, y + 0.8)) - 0.42; dw = 0.34
                P += [slab(0.05, h, m - dw - a, n, e * hall, y, (a + m - dw) / 2), slab(0.05, h, b - m - dw, n, e * hall, y, (m + dw + b) / 2), slab(0.05, 0.2, 2 * dw, n, e * hall, y + h - 0.2, m), slab(x1 - hall, h, 0.05, n, e * (hall + x1) / 2, y, a + 0.03)]
                if r.random() < 0.7: P.append(refine(box(0.62, h - 0.24, 0.045, wd), 0.9).T(-0.31 * e, 0, 0).R(0, e * r.uniform(0.2, 0.9), 0).T(e * (hall - 0.03), y, zd(m + dw)))       # the doors stand open
                P += [slab(0.7, 0.5, step - 0.35, wd, e * (x1 - 0.42), y, m), slab(0.62, 0.1, step - 0.5, C["cloth"], e * (x1 - 0.42), y + 0.5, m), slab(0.05, 0.28, step - 0.35, wd, e * (x1 - 0.79), y + 0.5, m)] + [slab(0.6, 0.03, 0.02, C["trim"], e * (x1 - 0.42), y + 0.12 + 0.18 * i, a + 0.2) for i in range(2)]
                P += [slab(0.42, 0.75, 0.45, wd, e * (hall + 0.36), y, a + 0.36), slab(0.46, 0.04, 0.5, C["rail"], e * (hall + 0.36), y + 0.75, a + 0.36), slab(0.2, 0.03, 0.9, wd, e * (x1 - 0.16), y + 1.35, m)] + [lathe([(0.05, 0), (0.045, 0.13), (0.018, 0.17), (0.018, 0.24), (0, 0.24)], C["glass"] if i % 2 else C["white"], seg=9).T(e * (x1 - 0.16), y + 1.378, zd(m - 0.3 + 0.2 * i)) for i in range(4)]
            P.append(slab(float(W(cb, y2(cb) + 0.8)) - 0.45 - hall, h, 0.05, n, e * (hall + float(W(cb, y2(cb) + 0.8)) - 0.45) / 2, y2(cb), cb - 0.03))
        d = 7.4; y = y2(d); x = float(W(d, y + 1.0)) - 0.5                                                                                    # the shelves of the forecastle, with their plates and bottles
        for e in (-1, 1):
            for i in range(3): P += [slab(0.32, 0.035, 2.2, wd, e * (x - 0.05), y + 0.75 + 0.36 * i, d + 0.8)] + [(lathe([(0, 0), (0.07, 0.005), (0.125, 0.02), (0.12, 0.03), (0.06, 0.02), (0, 0.018)], C["white"], seg=14).R(0, 0, 0).T(e * (x - 0.07), y + 0.785 + 0.36 * i, zd(d - 0.1 + 0.28 * k)) if (i + k) % 3 else lathe([(0.045, 0), (0.045, 0.14), (0.016, 0.19), (0.016, 0.26), (0, 0.26)], C["glass"], seg=9).T(e * (x - 0.05), y + 0.785 + 0.36 * i, zd(d - 0.1 + 0.28 * k))) for k in range(7)]
        y = y2(self.AFT) + 1.2; P += [timber([(0, y + 0.18 * i, zd(self.AFT - 0.06) + 0.03), (0.95, y + 0.18 * i, zd(self.AFT - 0.06) + 0.03)], 0.05, 0.06, C["iron"]) for i in range(2)] + [refine(box(1.3, 1.0, 0.05, n), 0.8).T(0.48 + 0.72, y - 0.45, zd(self.AFT - 0.02))]     # two guns on the wall
        d = cb + 1.9; y = y2(d); P += [slab(1.25, 0.78, 0.6, wd, 0.0, y, d), slab(1.32, 0.05, 0.68, C["rail"], 0.0, y + 0.78, d)] + [slab(0.36, 0.18, 0.02, C["trim"], s * 0.38, y + 0.12 + 0.22 * i, d - 0.31) for s in (-1, 1) for i in range(3)]                              # his desk, the drawers shut
        P += [slab(0.55, 0.42, 0.55, C["red"] if not self.NEW else wd, 0.15, y - 0.1, d + 0.95), slab(0.55, 0.6, 0.1, wd, 0.15, y + 0.3, d + 1.2), refine(box(0.8, 0.05, 0.6, wd), 0.8).R(0, 0, 1.25).T(-1.35, y + 0.35, zd(d + 0.3))] + [timber([(1.5, y + 1.25, zd(d + 0.5)), (1.5 + 0.35 * math.cos(q), y, zd(d + 0.5) + 0.35 * math.sin(q))], 0.04, 0.04, C["rail"], up=(0, 0.1, 1)) for q in (0.3, 2.4, 4.5)]
        return P

    def inside(self, Q, r): return super().inside(Q, r) + self.cabins(Q, r)


def lines(L, B, MD, WL, tone, **k):
    new, old = colours(tone, low=(0.17, 0.16, 0.15), upper=(0.68, 0.56, 0.24), hull=(0.08, 0.075, 0.07))
    return Bomb(L, B, MD, WL, new, old, stem=lambda y: 1.5 * np.clip(1 - np.asarray(y, float) / 6.6, 0, 1) ** 1.6, post=lambda y: 0.8 * np.clip(1 - np.asarray(y, float) / 7.0, 0, 1), sheer=(0.8, 0.8), bow=(7.2, 4.0, 0.88, 0.5), bowy=(0.9, 4.2), stern=(9.6, 6.4, 0.04, 0.68, 1.1, 0.72),
                sterny=(2.0, 5.0), bilge=1.9, full=(1.7, 4.2), tumble=(4.4, 8.0, 0.09), rise=(0.9, 1.0, 0.13), strake=0.38, wales=((MD - 1.5, MD - 0.95), (MD - 0.1, MD + 0.12)), wale=0.1, **k)


def masts(a, b, c, s=(0, 0, 0)):
    return [dict(d=a, top=12.6, tm=20.6, tg=26.0, yards=[(11.0, 6.9), (18.8, 5.3), (24.4, 3.7)], stand=s[0]), dict(d=b, top=13.8, tm=22.4, tg=28.2, yards=[(12.2, 7.3), (20.4, 5.6), (26.4, 3.9)], stand=s[1]), dict(d=c, top=11.6, tm=20.2, gaff=(9.6, 5.8, 7.6), stand=s[2])]


def boat(ln, w, h, C, seed=5):
    """An open boat of the ship, hollow."""
    a = np.linspace(-1, 1, 15); q = np.linspace(-P2, P2, 11); V = []; F = []
    for inner in (0, 1):
        for u in a:
            k = (1 - abs(u) ** 2.6) ** 0.75; W = max(0.03, w * k) - 0.04 * inner; y0 = 0.12 * abs(u) ** 3 * h + 0.04 * inner
            V += [(W * math.sin(t), h * (1 + 0.16 * u * u) - (h * (1 + 0.16 * u * u) - y0) * math.cos(t) ** 0.8, u * ln / 2 * (1 - 0.01 * inner)) for t in q]
    n = len(q); f = lambda b, i, j: b * 15 * n + i * n + j
    for b in (0, 1):
        for i in range(14):
            for j in range(n - 1): t = [(f(b, i, j), f(b, i, j + 1), f(b, i + 1, j)), (f(b, i, j + 1), f(b, i + 1, j + 1), f(b, i + 1, j))]; F += t if b == 0 else [x[::-1] for x in t]
    for i in range(14):
        for j in (0, n - 1): t = [(f(0, i, j), f(0, i + 1, j), f(1, i, j)), (f(0, i + 1, j), f(1, i + 1, j), f(1, i, j))]; F += t if j == 0 else [x[::-1] for x in t]
    m = Mesh(V, F, C["rib"]); return keep([m] + [timber([(-w * 0.86, h * 0.72, z), (w * 0.86, h * 0.72, z)], 0.24, 0.04, C["rail"]) for z in (-ln * 0.2, 0.05, ln * 0.22)] + [timber([(0, h * 0.02, z) for z in np.linspace(-ln * 0.45, ln * 0.45, 5)], 0.07, 0.1, C["rib"])])


# ── Terror ─────────────────────────────────────────────────────────────────────────────────────────
def terror():
    Y = lines(31.1, 8.2, 5.4, 3.8, (0.4, 0.34, 0.25)).plan(hatch=[(8.8, 10.0, 0.75), (13.4, 15.2, 1.0), (21.4, 22.4, 0.65)], windlass=3.9, pumps=17.4, galley=11.6, helm=28.4, cabin=24.6, masts=masts(6.9, 16.3, 24.0, (3.4, 4.6, 2.2)), sprit=(1.4, 8.6, 0.42),
        boats=[(19.4, -1.3, 0.35, 0.56), (19.4, 1.3, 0.35, 0.56)], cargo=(("cask", "crate"), (0.55, 0.45)), silt=0.6)
    del Y.dress; Y.spots = ((29.4, 1.8, 0.8, 0.7), (12.4, -2.6, 0.9, 0.6))

    def cut(p, s):
        d = Y.dist(p); r = Y.r_of(d, p[:, 1]); n = fbm(p, 0.6, 31, 3) - 0.5; j = Y.ragged(p, 9, 0.6); H = ((7.6, 6.0, 1.7, 0.45, -1), (13.4, 6.1, 2.2, 0.42, 1), (20.6, 6.1, 1.7, 0.4, -1), (26.0, 6.1, 1.4, 0.4, 1))
        return np.max([(1 - np.hypot((d - a) / u + 0.4 * j / u, (r - b) / v) + 0.8 * n) * 2 for a, b, u, v, e in H if e == s], 0)
    Y.cut = cut

    def fallen(r, b, dk):
        c = Y.C["spar"]; d, ln, rs = Y.g("sprit"); at = lambda t: dk(0, 0.7 + ln * t * math.sin(rs) + 0.0, d - ln * t * math.cos(rs)); B = boat(7.0, 0.95, 0.85, Y.C); B.R(0, 0.12, 0).R(0, 0, 0.16); q = b(7.4, -0.05, 21.0); B.T(*q)
        return [spar(at(0), at(1.0), 0.27, 0.2, c, 11, 7), B, spar(b(5.8, 0.2, 9.0), b(11.6, 0.16, 15.6), 0.2, 0.12, c, 9, 6, broken=4), spar(b(-6.0, 0.16, 24.0), b(-9.6, 0.12, 13.0), 0.15, 0.07, c, 8, 7, mid=True), spar(dk(-1.4, 0.3, 18.6), dk(1.4, 0.35, 23.6), 0.14, 0.07, c, 8, 6), spar(b(-5.6, 0.2, 5.0), b(-12.8, 0.14, 9.4), 0.17, 0.08, c, 8, 6, broken=3)] + Y.hanging(r, dk, 8)
    return Y, lambda: Y.sink(np.random.default_rng(1848), roll=-2.0, sink=1.3, trim=0.004, fallen=fallen, loose=26), lambda K: Y.sail_(K, ensign((0.86, 0.85, 0.8), (0.62, 0.1, 0.08)))


# ── Erebus ─────────────────────────────────────────────────────────────────────────────────────────
class Broken(Bomb):
    """The stern gone: everything that was there goes with it."""
    def lost(self, p):
        d = self.dist(p); y = p[:, 1]; n = fbm(p, 0.4, 61, 3) - 0.5; j = self.ragged(p, 63, 1.0) + 1.6 * (fbm(np.c_[np.floor(p[:, 0] / 0.26) * 3.1, y * 0, y * 0], 1.0, 65, 2) - 0.5); return (d - (self.L - 5.2) - 0.9 * np.clip(3.4 - y, 0, 3) + 4.2 * n + 1.5 * j) * 0.6

    def torn(self, P):
        out = []
        for m in P:
            if m is None or not len(m.f): continue
            d = self.dist(m.v)
            if d.max() < self.L - 7.5: out.append(m); continue
            if d.max() - d.min() < 1.4:
                if self.lost(m.v.mean(0)[None])[0] < 0: out.append(m)
                continue
            t = tear(refine(m, 0.6), self.lost, thick=0.0)
            if len(t.f): out.append(t)
        return out

    def hull(self): P = super().hull(); return P if self.NEW else self.torn(P)
    def inside(self, Q, r): return self.torn(super().inside(Q, r))


def erebus():
    Y = lines(32.0, 8.8, 5.6, 3.9, (0.4, 0.35, 0.25)); Y.__class__ = Broken
    Y.plan(hatch=[(9.2, 10.4, 0.75), (13.8, 15.8, 1.05), (22.0, 23.0, 0.65)], windlass=4.4, pumps=17.9, galley=12.0, helm=0, wheel=29.4, cabin=25.4, masts=masts(7.2, 16.8, 24.8), sprit=(1.4, 8.8, 0.42), boats=[(20.0, -1.4, 0.35, 0.58), (20.0, 1.4, 0.35, 0.58)], cargo=(("cask", "crate"), (0.7, 0.3)), silt=0.8)
    del Y.dress; Y.spots = ((11.6, 2.0, 4.6, 1.7), (12.8, -2.4, 3.2, 1.1), (20.4, 0.6, 2.6, 2.3), (26.6, 0.2, 3.2, 3.0))

    def cut(p, s):
        d = Y.dist(p); r = Y.r_of(d, p[:, 1]); n = fbm(p, 0.5, 71, 3) - 0.5; j = Y.ragged(p, 12, 0.9); top = r - (Y.MD + 0.5 + 1.5 * (fbm(np.c_[p[:, 2], p[:, 2] * 0, np.full(len(p), 9.0 * s)], 0.16, 73, 2) - 0.5)) + 0.3 * j
        H = ((21.0, 5.4, 2.6, 1.1, 1), (11.0, 5.8, 2.6, 0.9, -1)); return np.maximum(top, np.max([(1 - np.hypot((d - a) / u + 0.4 * j / u, (r - b) / v) + 0.8 * n) * 2 for a, b, u, v, e in H if e == s], 0))
    Y.cut = cut

    def fallen(r, b, dk):
        C = Y.C; c = C["spar"]; P = [spar(b(6.4, 0.2, 8.0), b(12.0, 0.16, 17.0), 0.26, 0.17, c, 10, 7, broken=4), spar(b(-6.4, 0.18, 13.0), b(-12.0, 0.12, 21.0), 0.16, 0.07, c, 8, 6, mid=True)]
        gun = lambda: lathe([(0, 0), (0.06, 0.02), (0.05, 0.08), (0.13, 0.14), (0.15, 0.2), (0.13, 0.55), (0.11, 0.6), (0.09, 1.25), (0.115, 1.3), (0.115, 1.36), (0.045, 1.36), (0.04, 0.9), (0, 0.9)], C["gold"] if Y.NEW else (0.38, 0.42, 0.3), seg=14)
        P += [gun().R(P2 - 0.05, 0.7, 0).T(*b(-1.6, 0.16, 33.4)), timber([b(0.3, 0.12, 31.6), b(1.1, 0.2, 35.0)], 0.32, 0.36, C["rib"])]                                                                                                     # the brass gun left there, the stern post
        for i in range(34): x, d = r.normal(0, 3.0), 30.5 + abs(r.normal(0, 3.4)); a = r.uniform(0, 3.14); l = r.uniform(1.2, 4.6); q = b(x, 0.24 + 0.09 * (i % 4), d); u = np.array([math.cos(a), r.normal(0, 0.03), math.sin(a)]) * l / 2; u[1] = max(u[1], -0.03); P.append(timber([q - u, q, q + u], r.uniform(0.14, 0.3), r.uniform(0.07, 0.24), C["rib"] if i % 3 else C["deck"]))
        for i in range(11): d = 20.5 + 0.62 * i; P.append(timber([dk(-2.9 + r.normal(0, 0.3), 0.14 + 0.02 * i, d), dk(2.7 + r.normal(0, 0.3), 0.22 + 0.01 * i, d + r.normal(0, 0.4))], 0.24, 0.07, C["deck"])) if d < 26 else None                 # the slab of deck that the storm turned over
        return P
    return Y, lambda: Y.sink(np.random.default_rng(1847), roll=3.0, sink=1.7, trim=-0.006, fallen=fallen, loose=70), lambda K: Y.sail_(K, ensign((0.86, 0.85, 0.8), (0.62, 0.1, 0.08)))
