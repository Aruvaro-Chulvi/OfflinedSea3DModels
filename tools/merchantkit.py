"""
merchantkit — cargo ships, tankers and passenger ships from a description, whole or as wrecks one can go into (MIT).

    Y = Merchant(L, B, MD, WL, C_NEW, C_OLD, stem=…, rise=…, …).plan(raised=[(0, 16, 2.4)], hatch=[…], tiers=[…], funnels=[…], masts=[…], …)
    steel, TT = Y.sink(rng, [dict(a=0, b=L, roll=…, lie=…)], Y.spec, OUT)          # the wreck, piece by piece
    ship, fit = Y.sail(baked)                                                      # as she sailed
Coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel. What each ship has of her own is given in `extra(T, r)`
(outside) and `inner(T, r)` (inside). Author: Álvaro C. Chulvi (with AI assistance).
"""
import math
import os

import numpy as np

from hullkit import Things, corrode, bar, _q, qmul
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from warkit import Warship, boiler, turbines
from wreckkit import wall, refine, compact
from yardkit import Lay, keep, diesel, engine, screw, things

P2 = math.pi / 2
OUT = ("bitts", "anchor", "capstan", "winch", "cowl", "boat", "raft", "door", "window", "porthole", "binnacle", "windlass", "skylight", "bench")
WIN = (0.62, 0.72, 1.5, 2.2)


def palette(hull, sup, fun, low=(0.36, 0.11, 0.08), deck=(0.46, 0.37, 0.26), tone=(0.5, 0.45, 0.37), **k):
    """The colours of the ship and, from `tone`, those of her wreck."""
    n = dict(hull=hull, low=low, deck=deck, sup=sup, fun=fun, buff=k.pop("buff", (0.62, 0.48, 0.28)), black=(0.05, 0.05, 0.055), grey=(0.45, 0.46, 0.46), wood=(0.45, 0.32, 0.19), brass=(0.6, 0.47, 0.2), white=(0.86, 0.86, 0.82), iron=(0.4, 0.38, 0.34), glass=(0.08, 0.1, 0.12), tile=(0.7, 0.76, 0.76)); n["in"] = (0.8, 0.79, 0.72); n.update(k)
    t = np.array(tone); o = {q: tuple(np.round(np.clip(t * m, 0, 1), 3)) for q, m in dict(hull=(0.95, 0.93, 0.9), low=(0.9, 0.78, 0.7), deck=(0.92, 0.88, 0.8), sup=(1.1, 1.12, 1.12), fun=(0.95, 0.92, 0.88), buff=(1.0, 0.96, 0.88), black=(0.78, 0.72, 0.66), grey=(0.92, 0.93, 0.92), wood=(0.74, 0.65, 0.55), brass=(0.95, 0.9, 0.65), white=(1.12, 1.15, 1.16), iron=(0.85, 0.82, 0.78), glass=(0.32, 0.36, 0.42), tile=(1.05, 1.18, 1.28)).items()}; o["in"] = tuple(np.clip(t * (1.12, 1.17, 1.2), 0, 1))
    return n, o | {q: tuple(np.clip(0.35 * np.array(v) + 0.65 * t, 0, 1)) for q, v in k.items() if q not in o}


def scotch(C, r, ln, fires=3):
    """A cylindrical boiler, its fires towards +z."""
    g, k = C["grey"], C["black"]; P = [refine(lathe([(0, -ln / 2), (r * 0.96, -ln / 2), (r, -ln / 2 + 0.15), (r, ln / 2 - 0.15), (r * 0.96, ln / 2), (0, ln / 2)], g, seg=26, axis="z"), 1.8).T(0, r + 0.5, 0)] + [lathe([(r + 0.01, -0.07), (r + 0.06, 0), (r + 0.01, 0.07)], k, seg=26, axis="z").T(0, r + 0.5, z) for z in (-ln * 0.3, 0, ln * 0.3)]
    P += [refine(box(1.4 * r, 0.75, 0.6, k), 1.4).T(0, 0, z) for z in (-ln * 0.32, ln * 0.32)]
    for i in range(fires): a = (i - (fires - 1) / 2) * 0.62; x, y = 0.62 * r * math.sin(a), r + 0.5 - 0.55 * r * math.cos(a); P += [lathe([(0.52, -0.02), (0.56, 0.14), (0.44, 0.16), (0.44, 0.02)], k, seg=14, axis="z").T(x, y, ln / 2), box(0.62, 0.5, 0.07, k).T(x, y - 0.2, ln / 2 + 0.1)]
    return keep(P + [refine(box(1.7 * r, 0.9 * r, 0.8, k), 1.4).T(0, 1.2 * r + 0.5, ln / 2 + 0.36)] + [cyl(0.05, 0.05, 0.08, k, seg=5).R(P2, 0, 0).T(0.86 * r * math.cos(t), r + 0.5 + 0.86 * r * math.sin(t), ln / 2) for t in np.linspace(0, 6.28, 17)[:-1]])


def lifeboat(C, ln=8.0, w=1.35, h=1.25):
    """An open boat, its keel on y = 0: the planking, the gunwale and the thwarts."""
    t = np.linspace(-1, 1, 13); a = np.linspace(-1, 1, 9); f = lambda u: (1 - abs(u) ** 2.6) ** 0.7; v = [(w * f(u) * math.sin(q * 1.5), h * (1 - (f(u) * 0.55 + 0.45) * math.cos(q * 1.5) ** 0.7) + 0.22 * u * u, u * ln / 2) for u in t for q in a]
    q = [(i * 9 + j, i * 9 + j + 1, (i + 1) * 9 + j) for i in range(12) for j in range(8)] + [(i * 9 + j + 1, (i + 1) * 9 + j + 1, (i + 1) * 9 + j) for i in range(12) for j in range(8)]; m = Mesh(v, q, C["sup"]); g = [[v[i * 9 + e] for i in range(13)] for e in (0, 8)]
    return keep([m, Mesh(m.v, m.f[:, ::-1], m.c)] + [tube(p, 0.06, C["wood"], seg=5) for p in g] + [box(1.8 * w * f(u), 0.05, 0.28, C["wood"]).T(0, h * 0.62, u * ln / 2) for u in (-0.55, -0.2, 0.2, 0.55)])


def _label(n, e):
    """Connected components of n nodes with the edges e, by numpy alone."""
    l = np.arange(n)
    while True:
        a, b = l[e[:, 0]], l[e[:, 1]]; k = a != b
        if not k.any(): return np.unique(l, return_inverse=True)[1]
        lo, hi = np.minimum(a, b)[k], np.maximum(a, b)[k]; np.minimum.at(l, hi, lo)
        while True:
            q = l[l]
            if (q == l).all(): break
            l = q


def anchored(*M, cell=0.2, step=0.2):
    """The same meshes without what floats: pieces that touch nothing that leads to the largest one (torn decks leave plates in the air)."""
    v = np.vstack([m.v for m in M]); o = np.cumsum([0] + [len(m.v) for m in M]); f = np.vstack([np.asarray(m.f) + a for m, a in zip(M, o)]); w = np.unique(np.round(v, 3), axis=0, return_inverse=True)[1].ravel(); g = w[f]
    c = _label(int(w.max()) + 1, np.vstack([g[:, :2], g[:, 1:]])); tc = c[g[:, 0]]; t = v[f]; k = np.clip(np.ceil(np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) / step), 1, 60).astype(int); K, T = [], []
    for q in np.unique(k):
        b = np.array([(i / q, j / q, 1 - (i + j) / q) for i in range(q + 1) for j in range(q + 1 - i)])
        for s in np.array_split(np.nonzero(k == q)[0], 1 + int((k == q).sum() * len(b) / 4e6)): x = np.floor(np.einsum("bk,tkc->tbc", b, t[s]).reshape(-1, 3) / cell).astype(np.int64) + 5000; u = np.unique(np.c_[(x[:, 0] * 10000 + x[:, 1]) * 10000 + x[:, 2], np.repeat(tc[s], len(b))], axis=0); K.append(u[:, 0]); T.append(u[:, 1])
    K, T = np.concatenate(K), np.concatenate(T); i = np.argsort(K, kind="stable"); K, T = K[i], T[i]; u, first, inv = np.unique(K, return_index=True, return_inverse=True); E = [np.c_[T, T[first][inv]]]      # all in one cell
    for d in [x * 100000000 + y * 10000 + z for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]:
        if d > 0: j = np.searchsorted(u, u + d).clip(0, len(u) - 1); h = u[j] == u + d; E.append(np.c_[T[first][h], T[first][j[h]]])
    q = _label(int(c.max()) + 1, np.vstack(E))[tc]; ok = q == np.bincount(q).argmax(); print("floating faces taken away", int((~ok).sum()), "of", len(ok)); out = []; a = 0
    for m in M: out.append(compact(Mesh(m.v, m.f[ok[a:a + len(m.f)]], m.c))); a += len(m.f)
    return out


def held(*M, cell=0.35):
    """A test: is there any plating within some 0.4 m of this place?"""
    t = np.vstack([m.v[m.f] for m in M]); k = np.clip(np.ceil(np.linalg.norm(t - np.roll(t, 1, 1), axis=2).max(1) / cell), 1, 60).astype(int); K = set()
    for q in np.unique(k):
        b = np.array([(i / q, j / q, 1 - (i + j) / q) for i in range(q + 1) for j in range(q + 1 - i)])
        for s in np.array_split(np.nonzero(k == q)[0], 1 + int((k == q).sum() * len(b) / 4e6)): K.update(map(tuple, np.unique(np.floor(np.einsum("bk,tkc->tbc", b, t[s]).reshape(-1, 3) / cell).astype(int), axis=0).tolist()))
    N = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]
    return lambda p: any((c[0] + x, c[1] + y, c[2] + z) in K for c in [tuple(int(math.floor(float(q) / cell)) for q in p)] for x, y, z in N)


class Merchant(Warship):
    """The plan (every key is optional):
    raised   [(a, b, rise)] forecastle, bridge deck, poop: the sides and the deck go up by `rise`
    bulwark  [(a, b, height)]      hatch [(a, b, half width)] (coaming=height)      casing [(a, b, half width, y0, y1)] shafts through the houses
    tiers    [dict(a, b, x, y0, y1, ex, f, e, doors, win, fwin, bulge, round, rooms, cut, gone, rail)] the houses, from the lowest up
    funnels  [(d, y, rx, rz, h, rake, bands)] (h_old: how much stands on the wreck)   masts [dict(d, y, h, r, rake, tree, old)]   posts [dict(d, x, h, old, reach)]
    boats    [(d, x, y)]    cowls [(d, x, y, s)]    capstans/winches/bitts [(d, x)]    screws [(d, x, y, r, blades)]    rudder (d, y0, y1, w)    anchor (d, y)
    ports    [(a, b, y, step)]     er [dict(a, b, y, gal=[(y, x0)], kit=[(kind, x, d, args)], x)]     cut (p, s) openings in the sides;  up_cut (p) in the houses"""
    GL = Warship.GL | {"I": ".5,0,.5,1 0,0,1,0 0,1,1,1"}                                          # with serifs: a lone upright was lost against the plates

    def plan(self, **k):
        self.p = k; k.setdefault("coaming", 1.0); self.spec = k.get("spec", {}); R = k.get("raised", [])
        self.md = lambda d: float(self.deck_at(d)); self.rise_at = lambda d: next((h for a, b, h in R if a - 1e-6 <= d <= b + 1e-6), 0.0); self.fd = lambda d: self.md(d) + self.rise_at(d)
        self.top = lambda d: self.fd(d) + next((h for a, b, h in k.get("bulwark", ()) if a <= d <= b), 0.0) + 0.05
        if self.end: self.stations = [self.L - 0.02 - self.end * q for q in (1.0, 0.72, 0.48, 0.28, 0.13, 0.04)]
        boot = k.get("boot"); lv = k.get("levels", ())                                           # levels: [(y, colour)] over the water line, y may be a function of d
        def livery(d, y):
            d, y = np.asarray(d, float), np.asarray(y, float); c = np.where((y < self.WL - 0.2)[:, None], self.C["low"], self.C["hull"])
            if boot: c = np.where(((y >= self.WL - 0.2) & (y < self.WL + boot[0]))[:, None], self.C[boot[1]], c)
            for q, col in lv: c = np.where((y > (q(d) if callable(q) else q))[:, None], self.C[col], c)
            return c
        self.livery = livery; self.extra = lambda T, r: []; self.inner = lambda T, r: []; self.up_cut = None; return self

    def g(self, k, v=()): return self.p.get(k, v)
    def ub(self, d, y): return self.fd(d) if y is None else y                                    # what stands on the weather deck
    def clear(self, d, x, y): return not any(abs(d - q[0]) < q[2] + 0.4 and abs(y - q[1]) < q[3] + 0.4 and q[4] * x > 0 for q in self.g("open"))

    def opening(self, p, s):
        """The openings cut in the sides: [(d, y, half length, half height, side)], ragged if `rag`."""
        O = [q for q in self.g("open") if q[4] == s]; n = self.g("rag", 0.0) * (fbm(p, 0.45, 13, 3) - 0.5); d, y = self.dist(p), p[:, 1]
        if not O: return np.full(len(p), -9.0)
        return np.max([np.minimum(u - np.abs(d - a), v - np.abs(y - b)) for a, b, u, v, _ in O], 0) + n if not self.g("rag") else np.max([(1.0 - np.hypot((d - a) / u, (y - b) / v)) * min(u, v) for a, b, u, v, _ in O], 0) + n

    # ── outside ──────────────────────────────────────────────────────────────
    def build(self, T, r, a, b, cut=None):
        P = self.hull(a, b, self.g("rot", 0.05), 21, cut=cut, cell=self.g("cell", 2.7)); P += [self.transom()] if self.end and b > self.L - 1 else []; self.nh = len(P)
        P += self.weather(T, r) + self.gear(T, r)
        for i, t in enumerate(self.g("tiers")): P += self.tier(T, r, i, t)
        P += self.tops(T, r) + self.under(T)
        for u, v, y, e in self.g("ports"): self.row(T, u, v, y, e, sc=self.g("port_s", 0.9), skip=lambda d, s, y=y: not self.clear(d, s, float(y(d)) if callable(y) else y))
        return P + [m for m in self.extra(T, r) if m is not None]

    def weather(self, T, r):
        P = []; C = self.C; new = self.NEW; H = list(self.g("hatch")); cas = [] if new else [q[:3] for q in self.g("casing") if q[3] <= self.MD + 1]; R = sorted(self.g("raised")); e = 0.35; L = self.L; marks = [e] + [q for a, b, _ in R for q in (a, b) if e < q < L - e] + [L - e]
        for i, (a, b) in enumerate(zip(marks[:-1], marks[1:])):
            h = self.rise_at((a + b) / 2); P.append(self.plating(a, b, lambda d, h=h: self.md(d) + h, holes=H + cas, rot=self.g("deck_rot", 0.09), seed=31 + i, wounds=self.g("wounds")))
            if not new: P += self.beams(a + 0.6, b - 0.3, lambda d, h=h: self.md(d) + h, 1.8, 0.26, holes=H + cas, n=3)
        for a, b, h in R:                                                                        # the bulkheads where the deck steps, with their doors
            for d in (a, b):
                if e < d < L - e: x = self.W(d, self.MD) * 0.52; P.append(self.Z(self.cross(d, self.md(d) - 0.03, self.md(d) + h, [] if new or h < 1.9 else [(-x, -x + 0.95, self.md(d) + 0.12, self.md(d) + 2.05), (x - 0.95, x, self.md(d) + 0.12, self.md(d) + 2.05)], C["sup"]), 0.06, 40 + int(d)))
                if e < d < L - e and h > 1.9: P += [m for s in (-1, 1) for m in self.ladder((s * x * 0.35, self.md(d), self.zd(d + (1.5 if d == b else -1.5))), (s * x * 0.35, self.md(d) + h, self.zd(d + (0.1 if d == b else -0.1))), 0.7)]
        for a, b, w in self.g("hatch"): P += self.coaming(a, b, w, self.fd((a + b) / 2) - 0.02, self.p["coaming"])
        bw = [(a, b) for a, b, _ in self.g("bulwark")]
        for i, (a, b) in enumerate(zip(marks[:-1], marks[1:])):                                  # rails wherever there is no bulwark
            h = self.rise_at((a + b) / 2); n = max(2, int((b - a) / 3)); ds = np.linspace(a + 0.4, b - 0.2, n); run = []
            for s in (-1, 1):
                run = []
                for d in list(ds) + [None]:
                    if d is not None and not any(u <= d <= v for u, v in bw) and not any(t["a"] - 0.5 < d < t["b"] + 0.5 and t.get("flush") for t in self.g("tiers")): run.append((s * (self.W(d, self.md(d) + h) - 0.12), self.md(d) + h, self.zd(d)))
                    else: P += self.rail(run, 50 + 7 * i + s, self.g("rail_gap", 0.45)) if len(run) > 1 else []; run = []
        return P

    def gear(self, T, r):
        """Anchors, windlass, bitts, winches, posts and masts with their booms."""
        P = []; C = self.C; new = self.NEW; k = C["black"]; fd = self.fd
        if self.g("windlass"): d = self.g("windlass"); P += self.windlass(d, self.g("windlass_s", 1.0))
        for d, x in self.g("bitts"): [T.put("bitts", d, s * ((self.W(d, self.md(d)) - 0.8) if x is None else x), fd(d), 0.0, s=0.85) for s in (-1, 1)]
        for d, x in self.g("capstans"): [T.put("capstan", d, s * x, fd(d), 0.0, s=0.8) for s in ((-1, 1) if x else (1,))]
        for d, x in self.g("winches"): [T.put("winch", d, s * x, fd(d), P2, s=0.85) for s in ((-1, 1) if x else (1,))]
        for d, x, y, s_ in self.g("cowls"): [T.put("cowl", d, s * x, self.ub(d, y), 0.0, s=s_) for s in ((-1, 1) if x else (1,))]
        if self.g("anchor"):
            d, y = self.g("anchor")
            for s in (-1, 1): T.put("anchor", d, s * (self.W(d, y) + 0.25), y - 1.2, 0.0, s=self.g("anchor_s", 0.95)); P.append(self.F(lathe([(0.34, -0.12), (0.5, 0), (0.34, 0.14)], k, seg=12)).R(0, 0, P2).T(s * self.W(d, y + 1.2), y + 1.2, self.zd(d)))
        for i, m in enumerate(self.g("masts")): P += self.rigged(T, m, i)
        for i, q in enumerate(self.g("posts")):
            d, x, h = q["d"], q["x"], q["h"] * (1 if new else q.get("old", 1.0)); y = self.ub(d, q.get("y")); P += [self._pole([(s * x, y - 0.1 + (h + 0.1) * u, self.zd(d)) for u in np.linspace(0, 1, 7)], np.linspace(q.get("r", 0.4), q.get("r", 0.4) * 0.8, 7), C["buff"], 11) for s in (-1, 1)]
            if q.get("beam", True) and (new or q.get("old", 1.0) > 0.9): P += [self.F(box(2 * x + 0.4, 0.5, 0.55, C["buff"])).T(0, y + h - 0.9, self.zd(d))]
            P += self.booms(T, d, y, x, y + h - 0.5, q.get("reach", 8.5), q.get("dir", (-1, 1)), i)
        return P

    def windlass(self, d, s=1.0):
        C = self.C; g, k = C["grey"], C["black"]; y = self.fd(d); P = [self.F(box(3.6 * s, 0.35 * s, 1.7 * s, k)).T(0, y - 0.03, self.zd(d)), cyl(0.16 * s, 0.16 * s, 4.2 * s, g, seg=9).R(0, 0, P2).T(2.1 * s, y + 0.95 * s, self.zd(d))]
        for x in (-1.15, 1.15): P += [lathe([(0.32, -0.42), (0.62, -0.36), (0.42, -0.12), (0.42, 0.12), (0.62, 0.36), (0.32, 0.42)], g, seg=14, axis="x").S(s, s, s).T(x * s, y + 0.95 * s, self.zd(d)) if hasattr(Mesh, "S") else cyl(0.55 * s, 0.55 * s, 0.75 * s, g, seg=14).R(0, 0, P2).T(x * s + 0.37 * s, y + 0.95 * s, self.zd(d))]
        for x in (-1.95, 1.95): P.append(cyl(0.36 * s, 0.36 * s, 0.5 * s, g, seg=12).R(0, 0, P2).T(x * s + 0.25 * s, y + 0.95 * s, self.zd(d)))
        for x in (-0.55, 0.55, -1.7, 1.7): P.append(self.F(box(0.18 * s, 1.0 * s, 0.9 * s, k)).T(x * s, y + 0.2 * s, self.zd(d)))
        P.append(self.F(box(1.0 * s, 1.0 * s, 1.3 * s, g)).T(0, y + 0.1, self.zd(d + 1.0 * s)))
        if self.g("anchor"):
            for e in (-1, 1): a, h = self.g("anchor"); P.append(self.F(tube([(e * 1.15 * s, y + 1.4 * s, self.zd(d)), (e * 1.15 * s, y + 0.15, self.zd(d - 1.6 * s)), (e * min(1.4, self.W(a, h) + 0.2), y + 0.1, self.zd((d + a) / 2)), (e * (self.W(a, fd_ := self.fd(a)) - 0.25), fd_ + 0.08, self.zd(a))], 0.11 * s, k, seg=5), 1.4))
        return P

    def booms(self, T, d, y, x, top, reach, dirs, i):
        P = []; C = self.C; new = self.NEW
        for s in (-1, 1):
            for e in dirs:
                down = not new and (s * e * (-1) ** i > 0); a = np.array([s * x, y + 1.4, self.zd(d + 0.5 * e)]); b = np.array([s * (x + (1.2 if down else 0.3)), y + (self.p["coaming"] + 0.25 if down else 2.6 if new else 1.9), self.zd(d + reach * e)]); P.append(self.boom(a, b, 0.16))
                if new: P.append(tube([b, (s * x * 0.6, top, self.zd(d))], 0.026, C["black"], seg=3))
                T.put("winch", d + 1.9 * e, s * max(1.6, x * 0.7), y, P2, s=0.85)
        return P

    def rigged(self, T, m, i):
        P = []; C = self.C; new = self.NEW; d, r = m["d"], m.get("r", 0.42); y = self.ub(d, m.get("y")); h = m["h"] if new else m.get("old", m["h"])
        if h <= 0: return [cyl(r, r, 0.7, C["buff"], seg=12, caps=False).T(0, y - 0.05, self.zd(d))]
        tr = m.get("tree"); rk = m.get("rake", 0.0) * h / m["h"]; P += self.mast(d, y - 0.05, y + h, r, rk, tree=tr if tr and tr[0] < h - 0.5 else None)
        if m.get("house"): w, l, q = m["house"]; P += [self.F(box(2 * w, q, l, C["sup"]), 1.4).T(0, y - 0.04, self.zd(d)), self.F(box(2 * w + 0.5, 0.1, l + 0.5, C["deck"]), 1.4).T(0, y + q - 0.05, self.zd(d))]
        if m.get("reach"): P += self.booms(T, d, y + (m["house"][2] if m.get("house") else 0), 1.0, y + min(h - 0.5, 12), m["reach"], m.get("dir", (-1, 1)), i)
        if new and m.get("shrouds", True):
            at = min(h * 0.8, tr[0] if tr else h); P += [tube([(s * 0.2, y + at, self.zd(d + rk * at / h)), (s * (self.W(d + q, self.md(d)) - 0.1), self.fd(d + q) + 0.3, self.zd(d + q))], 0.028, C["black"], seg=3) for s in (-1, 1) for q in (0.8, 2.2, 3.6)]
        if m.get("nest"): a, w = m["nest"]; P += [refine(cyl(w, w * 0.8, 1.1, C["buff"], seg=12, caps=False), 1.0).T(0, y + a, self.zd(d + rk * a / h) + w * 0.7), cyl(w * 0.8, w * 0.8, 0.08, C["buff"], seg=12).T(0, y + a, self.zd(d + rk * a / h) + w * 0.7)] if a < h else []
        return P

    def fit(self, m, y=None):
        """Bring in what would stick out of the ship where she narrows."""
        d = self.dist(m.v); w = np.array(self.half(d, np.full(len(d), self.MD + 0.0))) - 0.03; m.v[:, 0] = np.clip(m.v[:, 0], -w, w); return m

    def tier(self, T, r, i, t):
        """One storey of a house: the walls with their windows and doors, the front rounded by `bulge` metres, the deck over it with its rails and pillars."""
        P = []; C = self.C; new = self.NEW; a, b, x, y0, y1 = t["a"], t["b"], t["x"], t["y0"], t["y1"]; win = t.get("win", WIN); n0 = {k: len(v) for k, v in T.I.items()}; seed = 200 + 20 * i
        if not new and t.get("gone"): return []
        Q = self.house(T, a, b, x, y0 - 0.05 - t.get("foot", 0.0), y1, win if win else (0.6, 0.6, 1.5, 0), t.get("doors", ()), t.get("fwin", win if win else (0.6, 0.6, 1.5, 0)), t.get("bdoors", ()), rot=t.get("rot", self.g("house_rot", 0.06)), seed=seed, round_=t.get("round", False), front=t.get("front", True), back=t.get("back", True), col=C[t.get("col", "sup")])
        g = lambda q: t.get("bulge", 0.0) * (1 - np.clip(np.abs(q) / x, 0, 1) ** 2.2); f, e = t.get("f", a - 0.3), t.get("e", b + 0.4); ex = t.get("ex", x + 0.5)
        Q = [m for m in Q if len(m.f)]
        ex_ = lambda d: max(0.05, min(ex, self.W(d, self.MD) - 0.04)); holes = [q[:3] for q in self.g("casing") if q[3] - 0.5 < y1 < q[4] - 0.1] if not new else []
        fl = self.floor(f, e, y1, ex_, holes + ([] if new else list(t.get("wells", ()))), C[t.get("deck", "deck")], step=2.2)
        if t.get("bulge"):
            for m in Q + [fl]: d = self.dist(m.v); q = np.clip(1 - (d - (a if m is not fl else f)) / 3.0, 0, 1) * (d < a + 3.0); m.v[:, 2] += g(m.v[:, 0]) * q
            for kind in ("window", "door"):
                E = T.I.get(kind, [])
                for j in range(n0.get(kind, 0), len(E)):
                    w = E[j]
                    if self.L / 2 - w[2] < a + 0.1 and abs(w[0]) < x - 0.05: yaw = math.atan2(float(g(w[0] - 0.1)) - float(g(w[0] + 0.1)), 0.2); E[j] = (w[0], w[1], w[2] + float(g(w[0])) + 0.02, qmul(_q(yaw, 1), w[3]), w[4])
        for kind in ("window", "door"):                                                          # what stands where the ship narrows comes in with its wall
            E = T.I.get(kind, [])
            for j in range(n0.get(kind, 0), len(E)): w = E[j]; q = self.W(self.L / 2 - w[2], self.MD) - 0.01; E[j] = (float(np.clip(w[0], -q, q)), *w[1:])
        Q = [self.fit(m) for m in Q]; cut = t.get("cut") or self.up_cut
        if not new and cut: Q = [corrode(m, 0.02, seed + 9 + k, cut=cut, fine=0.8) for k, m in enumerate(Q)]
        P += Q; P.append(fl if new else corrode(fl, t.get("rot", 0.08) + 0.03, seed + 8, cut=cut, fine=1.0)); y_top = y1
        if not new: B = self.beams(a + 1, e - 0.5, y1, 1.8, 0.18, holes=holes, x=ex_, n=2); P += [m for m in B if not cut or (cut(m.v) < 0).all()]
        ok = lambda *p: new or not cut or (cut(np.array(p, float)) < -0.3).all()
        if t.get("rail", True):
            for s in (-1, 1):
                pts = [(s * (ex_(d) - 0.07), y1, self.zd(d)) for d in np.linspace(f + (t.get("bulge", 0) and 1.2), e - 0.1, max(3, int((e - f) / 3.2)))]
                if ok(*pts): P += self.rail(pts, seed + s, 0.45 if not new else 0)
        if t.get("aft_rail", True) and ok((0, y1, self.zd(e))): P += self.rail([(-ex_(e) + 0.1, y1, self.zd(e - 0.1)), (ex_(e) - 0.1, y1, self.zd(e - 0.1))], seed + 5, 0.45)
        for s in (-1, 1):
            if ex > x + 0.6 and t.get("pillars", 3.4): P += [self.F(box(0.1, y1 - y0 + 0.02, 0.12, C["sup"]), 2).T(s * (ex_(d) - 0.12), y0 - 0.02, self.zd(d)) for d in np.arange(a + 1.6, e - 0.3, t.get("pillars", 3.4)) if ok((s * (ex_(d) - 0.12), y1 - 0.4, self.zd(d)), (s * (ex_(d) - 0.12), y0 + 0.2, self.zd(d)))]
            q = min(b - 3.0, a + 0.7 * (b - a)); w = min(x + 0.55, ex_(q) - 0.35)
            if ex > x + 0.9 and t.get("stairs", True) and ok((s * w, y0, self.zd(q))): P += self.ladder((s * w, y0, self.zd(q - 1.5)), (s * w, y1, self.zd(q + 0.3)), 0.65)
        return P

    def tops(self, T, r):
        """Funnels, boats in their davits, what stands on the houses."""
        P = []; C = self.C; new = self.NEW
        for i, q in enumerate(self.g("funnels")):
            d, y, rx, rz, h, rk = q[:6]; bands = [(a, b, C[c]) for a, b, c in q[6]] if len(q) > 6 else []; H = h if new else q[7] if len(q) > 7 else h
            if new: P += self.funnel(d, y, rx, rz, h, rk, bands=bands)
            elif H > 0.3: P += self.funnel(d, y, rx, rz, H, rk * H / h, bands=[], rot=0.14, seed=300 + i, pipe=False)
        for j, (d, x, y) in enumerate(self.g("boats")):
            for s in (-1, 1):
                bs = self.g("boat_s", 0.95); stay = new or (s * (-1) ** j) < 0
                P += [self.F(m, 1.4) for e in (-2.7 * bs, 2.7 * bs) if stay for m in [tube([(s * (x - 1.1), y - 0.05, self.zd(d + e)), (s * (x - 1.15), y + 1.9, self.zd(d + e)), (s * (x - 0.6), y + 2.9, self.zd(d + e)), (s * (x + 0.65), y + 3.15, self.zd(d + e))], 0.11, C["sup"], seg=6)]]
                if new: T.put("boat", d, s * (x + 0.15), y + 1.15, 0.0, s=bs); P += [tube([(s * (x + 0.5), y + 3.1, self.zd(d + e)), (s * (x + 0.2), y + 1.9, self.zd(d + e * 0.92))], 0.025, C["black"], seg=3) for e in (-2.7 * bs, 2.7 * bs)] + [box(0.9, 0.5, 0.14, C["grey"]).T(s * (x + 0.15), y - 0.02, self.zd(d + e)) for e in (-1.5, 1.5)]
        if new and self.g("binnacle"): d, y = self.g("binnacle"); T.put("binnacle", d, 0.0, y + 0.02, 0.0)
        for d, x, y, s in self.g("skylights"): P += self.skylight(d, x, self.ub(d, y), s)
        return P

    def skylight(self, d, x, y, s=1.0):
        C = self.C; w, h, l = 1.3 * s, 0.8 * s, 2.0 * s; v = [(-w, 0, -l), (w, 0, -l), (w, 0, l), (-w, 0, l), (-w, h * 0.7, -l), (w, h * 0.7, -l), (w, h * 0.7, l), (-w, h * 0.7, l), (0, h * 1.5, -l), (0, h * 1.5, l)]; f = [(3, 2, 6), (3, 6, 7), (1, 0, 4), (1, 4, 5), (2, 1, 5), (2, 5, 6), (0, 3, 7), (0, 7, 4), (7, 6, 9), (5, 4, 8)] + ([(6, 5, 8), (6, 8, 9), (4, 7, 9), (4, 9, 8)] if self.NEW else [])
        P = [self.F(Mesh(v, f, C["sup"])).T(x, y - 0.04, self.zd(d))]
        for e in (-1, 1): P += [bar((x + e * w * 0.98, y + h * 0.7, self.zd(d) + q), (x, y + h * 1.5, self.zd(d) + q), 0.08, 0.1, C["wood"], 2) for q in np.linspace(-l, l, 6)]
        return P

    def under(self, T):
        """Screws, shafts' ends, rudder."""
        P = []; C = self.C; k = C["low"]
        for d, x, y, r, n in self.g("screws"):
            if x: P += self.twin(d, x, y, r, n, self.g("screw_sides", (-1, 1)) if not self.NEW else (-1, 1))
            else:
                b = float(self.keel(d - 1.6)); P += [self.F(cyl(0.3, 0.55, 2.8, k, seg=12)).R(P2, 0, 0).T(0, y, self.zd(d - 1.9)), self.F(box(0.5, max(0.5, self.md(d) - 3 - 0.2), 0.7, k), 1.6).T(0, 0.25, self.zd(d - 1.3)), self.F(box(0.42, 0.42, r * 1.5 + 2.6, k)).T(0, 0.02, self.zd(d + r * 0.55))]
                if self.NEW or self.g("screw_sides", (1,)): P.append(screw(r, n, C["brass"]).T(0, y, self.zd(d)))
        if self.g("rudder"): P += self.rudder(*self.g("rudder"), t=0.18)
        return P

    # ── inside ───────────────────────────────────────────────────────────────
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = super().guts(T, r, sp, a, b, lie, seed)
        for e in self.g("er"):
            if e["b"] > a and e["a"] < b: P += self.machinery(T, r, e, lie)
        for i, t in enumerate(self.g("tiers")):
            if t["b"] > a and t["a"] < b and not t.get("gone"): P += self.rooms(T, r, i, t, lie)
        for u, v, w, y0, y1 in self.g("casing"):
            if v > a and u < b: P += [corrode(m, 0.06, 430 + int(u) + j, cut=self.up_cut) for j, m in enumerate([wall((-w, self.zd(u)), (w, self.zd(u)), y0, y1, [], self.C["in"], 2.0), wall((-w, self.zd(v)), (w, self.zd(v)), y0, y1, [], self.C["in"], 2.0)] + [wall(*self.side(s * w, u, v, s), y0, y1, [(min(2.5, (v - u) / 2), 1.05, 0.9, 1.95)], self.C["in"], 2.0) for s in (-1, 1)])]
        for c in self.g("cargo"): P += self.stow(r, lie, *c)
        return P + [m for m in self.inner(T, r) if m is not None]

    def machinery(self, T, r, e, lie):
        """An engine or boiler room: what stands in it, galleries with their rails and ladders, pipes, tanks, switchboard."""
        P = []; C = self.C; g, k = C["grey"], C["black"]; a, b, y = e["a"], e["b"], e.get("y", 1.4)
        for kind, x, d, *q in e.get("kit", ()):
            m = {"steam": lambda: engine(q[0], q[1], C, *(q[2:])), "diesel": lambda: diesel(q[0], q[1], q[2], C, *(q[3:])), "scotch": lambda: scotch(C, *q), "boiler": lambda: boiler(C, *q), "turbine": lambda: turbines(C, *q)}[kind](); P.append(m.T(x, y - 0.03, self.zd(d)))
        G = e.get("gal", ()); ys = [y] + [q[0] for q in G]
        for j, (yy, x0) in enumerate(G):
            for s in (-1, 1):
                for c in np.arange(a + 0.3, b - 2.6, 2.8):
                    w = min(e.get("walk", 1.7), self.W(c + 1.3, yy) - x0 - 0.3)
                    if w > 0.5: P += [self.grating(w, 2.75, C["iron"]).T(s * (x0 + w / 2), yy - 0.02, self.zd(c + 1.35)), bar((s * (x0 - 0.05), yy - 0.05, self.zd(c)), (s * (self.W(c, yy) - 0.04), yy - 0.05, self.zd(c)), 0.2, 0.1, k, 2)]
                P += self.rail([(s * x0, yy, self.zd(a + 0.4)), (s * x0, yy, self.zd(b - 0.4))], 440 + s + 3 * j + int(a), 0.2) + self.ladder((s * (x0 + 0.7), ys[j], self.zd(a + 1.0 + 2.5 * j)), (s * (x0 + 0.7), yy, self.zd(a + 2.6 + 2.5 * j)), 0.6)
            if e.get("cross", True): P += [m for d in (a + 0.8, b - 0.8) for m in [self.grating(2 * x0, 1.2, C["iron"]).T(0, yy - 0.02, self.zd(d)), bar((-x0 - 0.1, yy - 0.05, self.zd(d)), (x0 + 0.1, yy - 0.05, self.zd(d)), 0.18, 0.1, k, 3)]]
        h = (G[-1][0] if G else self.MD - 3) - 0.6; W0 = self.W((a + b) / 2, 3.5)
        P += self.pipes(a + 0.3, b - 0.3, ((h, W0 - 1.6, 0.14), (h - 0.5, 1.6 - W0, 0.14), (h + 0.3, W0 - 2.4, 0.09), (3.4, W0 - 0.6, 0.11), (3.5, 0.6 - W0, 0.1)), (a + 3, b - 3)) + self.cables(r, int((b - a) * 1.2), a + 1, b - 1, W0 * 0.75, lambda d: self.md(d) - 0.2)
        for s in (-1, 1): P += [self.F(lathe([(0, -1.2), (0.6, -1.15), (0.68, -1.0), (0.68, 1.0), (0.6, 1.15), (0, 1.2)], g, seg=12, axis="z")).T(s * (W0 - 1.5), y + 1.15, self.zd(d)) for d in (a + 2.2, b - 2.4)] + [self.F(box(1.0, 0.55, 1.8, k)).T(s * (W0 - 1.5), y - 0.03, self.zd(d)) for d in (a + 2.2, b - 2.4)]
        if e.get("board", True): P += [self.F(box(2.6, 1.9, 0.14, C["in"]), 0.9).T(0, y + 0.5, self.zd(a + 0.35))] + [cyl(0.12, 0.12, 0.08, C["brass"], seg=9).R(P2, 0, 0).T(-1 + 0.4 * i, y + 1.8, self.zd(a + 0.35) - 0.12) for i in range(6)] + [self.F(box(2.2, 0.5, 0.1, k)).T(0, y - 0.03, self.zd(a + 0.35))]
        return P

    def rooms(self, T, r, i, t, lie):
        """rooms: "cabins" (one corridor, or two if she is wide), "bridge", "saloon", "mess", "galley", None."""
        P = []; C = self.C; kind = t.get("rooms", "cabins"); a, b, x, y0, y1 = t["a"], t["b"], t["x"], t["y0"], t["y1"]; h = y1 - y0 - 0.03; seed = 460 + 20 * i; n = C["in"]; cut = t.get("cut") or self.up_cut; low = {2: 1, -2: -1}.get(lie, 0)
        zc = lambda m, rot, sd: corrode(m, rot, sd, cut=cut, cell=2.8, fine=1.2); W = lambda d: min(x, self.W(d, self.MD) - 0.05) - 0.08; cas = [q for q in self.g("casing") if q[3] - 0.5 <= y0 < q[4] - 0.5]; inn = lambda d, q=0.4: any(u - q < d < v + q for u, v, *_ in cas); ok = lambda d, x_, y: cut is None or cut(np.array([[x_, y, self.zd(d)]]))[0] < -0.8
        if kind is None: return P
        if kind == "bridge":
            y = y0 + 0.02; d = a + 1.9; T.put("liner_telegraph", d, 1.3, y, math.pi); T.put("liner_telegraph", d, -1.6, y, math.pi)
            P += [cyl(0.24, 0.3, 0.95, C["grey"], seg=12).T(0, y - 0.04, self.zd(d)), lathe([(0.4, -0.04), (0.48, 0), (0.4, 0.04)], C["brass"], seg=16, axis="z").T(0, y + 1.1, self.zd(d + 0.3)), tube([(0, y + 0.85, self.zd(d)), (0, y + 1.1, self.zd(d + 0.3))], 0.06, C["grey"], seg=6)]
            if b - a > 6: c = a + 4.2; P += [zc(wall((-W(c), self.zd(c)), (W(c), self.zd(c)), y0, y0 + h, [(W(c), 1.05, 0.9, 1.95)], n, 1.6), 0.06, seed), self.F(box(2.2, 0.95, 1.2, C["wood"])).T(-W(c) * 0.55, y0 - 0.03, self.zd(c + 1.1)), self.F(box(1.0, 1.1, 0.6, C["grey"])).T(W(c) * 0.6, y0 - 0.03, self.zd(c + 0.5))]
        elif kind in ("saloon", "mess"):
            P += [m for m in self.mess(r, a + 1, b - 1, y0, 0.9 if x < 6 else 1.6, x - 0.4, step=3.4, p=0.8 if lie == 0 else 0.45) if not inn(self.L / 2 - m.v[:, 2].mean(), 1.0)]
            for d in np.arange(a + 2.6, b - 1.5, 4.6):
                for s in (-1, 1):
                    if x > 4.5 and not inn(d) and ok(d, s * x * 0.45, y0 + 1): T.put("column", d, s * x * 0.45, y0, 0.0, s=(1, (y1 - y0) / 2.45, 1)); T.put("lamp", d + 2.0, s * x * 0.45, y1 - 0.25, 0.0)
        elif kind == "galley":
            P += [self.F(box(1.1, 0.95, 5.0, C["grey"]), 1.3).T(0, y0 - 0.03, self.zd((a + b) / 2))] + [self.F(box(0.8, 0.95, 2.6, C["grey"]), 1.3).T(s * (W(d) - 0.5), y0 - 0.03, self.zd(d)) for s in (-1, 1) for d in np.arange(a + 2.5, b - 2, 3.6)]
        else:
            c = t.get("corridor", 0.75 if x < 6 else x * 0.45); D = np.arange(a + 2.0, b - 1.2, 3.8)
            for s in (-1, 1):
                P.append(zc(self.partition(a + 0.2, b - 0.2, c, y0, h, D, s, seed + s, rot=0.02), 0.07, seed + 2 + s))
                for j, d in enumerate(D + 1.9):
                    if d > b - 1 or W(d) < c + 1.4: continue
                    P.append(zc(wall(*(((c, self.zd(d)), (W(d), self.zd(d))) if s > 0 else ((-W(d), self.zd(d)), (-c, self.zd(d)))), y0, y0 + h, [], n, 2.2), 0.09, seed + 5 + j + 9 * s))
                    if r.random() < 0.8 and ok(d - 1.4, s * (W(d) - 0.6), y0 + 1): T.put("bed", d - 1.5, s * (W(d) - 0.65), y0 + 0.03, 0.0) if low in (0, s) else None; T.put("washstand", d - 0.45, s * (c + 0.7), y0 + 0.03, 0.0)
            if x >= 6 and not cas: P += self.mess(r, a + 1, b - 1, y0, 0.4, c - 0.3, step=4.2, p=0.5 if lie == 0 else 0.3)
        P += [m for m in self.tubes(a + 0.5, b - 0.5, y1, (x * 0.6, -x * 0.55), 0.07) + self.cables(r, int((b - a) * 0.8), a + 0.6, b - 0.6, x * 0.8, lambda d: y1 - 0.08) if cut is None or (cut(m.v) < -0.1).all()]
        w = lambda d: W(d) - 0.02
        if lie in (2, -2): P.append(self.wedge(a + 0.2, b - 0.2, y0, w, seed + 11, 0.7, low))
        elif lie == 0: P.append(self.drift(a + 0.2, b - 0.2, y0 + 0.01, w, seed + 11, 0.16, [q[:3] for q in cas], step=2.4))
        return P

    def stow(self, r, lie, kind, a, b, y, n, w=0.8):
        """What is left of the cargo of a hold: crates, drums, sacks, pipes, bottles, plates, on the floor y between a and b."""
        P = []; C = self.C; yy = y if callable(y) else (lambda d: y)
        for _ in range(n):
            d = r.uniform(a, b); u = r.uniform(-1, 1); q = float(yy(d)); x = u * w * self.W(d, q + 1.0)
            if lie in (2, -2): x = (1 if lie > 0 else -1) * (self.W(d, q + 1.5) - r.uniform(0.6, 2.6)); q += r.uniform(0.0, 1.2)
            a_ = r.uniform(0, 6.28); s = r.uniform(0.8, 1.25)
            if kind == "crates": m = keep([self.F(box(1.0 * s, 0.7 * s, 0.8 * s, C["wood"]), 1.4)] + [box(1.04 * s, 0.09, 0.84 * s, C["wood"]).T(0, h * s, 0) for h in (0.06, 0.54)]).R(r.normal(0, 0.08), a_, r.normal(0, 0.08)).T(x, q, self.zd(d))
            elif kind == "drums": m = lathe([(0.0, 0), (0.29, 0.01), (0.31, 0.3), (0.29, 0.45), (0.31, 0.6), (0.29, 0.88), (0, 0.89)], C["grey"], seg=9); m = m.R(P2, a_, 0).T(x, q + 0.3, self.zd(d)) if r.random() < 0.6 else m.T(x, q, self.zd(d))
            elif kind == "sacks": m = lathe([(0, -0.4), (0.18, -0.34), (0.24, 0), (0.18, 0.34), (0, 0.4)], C["tile"], seg=8, axis="z"); m.v[:, 1] *= 0.55; m = m.R(0, a_, 0).T(x, q + 0.12 + 0.2 * r.integers(0, 3) * (abs(u) > 0.5), self.zd(d))
            elif kind == "pipes": m = tube([(0, 0, -2.2 * s), (0, 0, 2.2 * s)], 0.16, C["grey"], seg=8).R(r.normal(0, 0.03), r.normal(0, 0.25), 0).T(x, q + 0.17 + 0.3 * r.integers(0, 2), self.zd(np.clip(d, a + 2.6, b - 2.6)))
            elif kind == "plates": m = self.F(box(1.6 * s, 0.06, 3.2 * s, C["iron"]), 1.5).R(r.normal(0, 0.06), r.normal(0, 0.4), r.normal(0, 0.06)).T(x, q + 0.12 + 0.1 * r.integers(0, 4), self.zd(d))
            else: m = lathe([(0.0, 0), (0.05, 0.01), (0.055, 0.2), (0.02, 0.28), (0.02, 0.34)], C["glass"], seg=7).R(P2, a_, 0).T(x, q + 0.08, self.zd(d))
            P.append(m)
        return P

    # ── the wreck and the ship ───────────────────────────────────────────────
    def sink(self, r, pieces, out=OUT, extra=None):
        """pieces: [dict(a, b, lie, roll, yaw, trim, sink, to, ends, name, seed, warp)]. cut (p, side), gone (p), gone_up (p): what is missing of the sides, of the inside, of the decks and what stood on them.
        extra(r, sand): what lies about, with its Things. Returns the steel and the fittings."""
        self.mode(False); S, TT = [], []; L = self.L; many = len(pieces) > 1
        for j, p in enumerate(pieces):
            a, b = p.get("a", 0.0), p.get("b", L); lay = Lay(L, math.radians(p.get("roll", 0.0)), math.radians(p.get("yaw", 0.0)), (a + b) / 2, p.get("seed", 300 + j), trim=p.get("trim", 0.0), warp=p.get("warp", 0.1)); T = Things(L, lay, lay.turn, out)
            ends = p.get("ends") or ([(a, -1)] if a > 1 else []) + ([(b, 1)] if b < L - 1 else []); h, i = self.section(T, r, self.build, self.spec, a, b, p.get("lie", 0), p.get("cut") or (self.opening if self.g("open") else None), ends, gone=p.get("gone"))
            if p.get("gone_up"): h = compact(Mesh(h.v, h.f[~p["gone_up"](h.v[h.f].mean(1))], h.c))
            h, i = anchored(h, i); near = held(h, i); plate = held(h, cell=0.12) if T.I.get("porthole") else near; nt = sum(map(len, T.I.values()))
            for n in list(T.I): T.I[n] = [e for e in T.I[n] if (plate if n == "porthole" else near)(e[:3])]; T.I[n] or T.I.pop(n)
            print("fittings with nothing to hold them", nt - sum(map(len, T.I.values())))
            q = h.v[(self.dist(h.v) > a + 0.12 * (b - a)) & (self.dist(h.v) < b - 0.12 * (b - a)) & (h.v[:, 1] < p.get("under", self.MD + 1))]; lay.rest(q, p.get("sink", 1.0), 1.0); lay.to = p.get("to", (0.0, 0.0)); h.v, i.v = lay(h.v), lay(i.v); n = p.get("name", "hull" if not many else ("fore_section", "aft_section", "mid_section")[min(j, 2)])
            S += [(n, h), ("interior" + (f"_{j}" if j else ""), i)]; TT.append(T); print(n, "lift", round(lay.lift, 2))
        sand = Things(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0), out)
        if extra: g = keep(extra(r, sand)); S.append(("debris_field", g, "loose")); TT.append(sand)
        for n, m, *_ in S: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
        return S, TT

    def sail(self, K, out=OUT, seed=7, lines=()):
        """lines: where the paint of the sides changes (heights or functions of d), so that it ends clean."""
        self.mode(True); r = np.random.default_rng(seed); T = Things(self.L, lambda v: v, _q(0.0, 0), out); P = self.build(T, r, 0.02, self.L - 0.02); H = P[:self.nh]
        for y in sorted([self.WL - 0.2] + ([self.WL + self.g("boot")[0]] if self.g("boot") else []) + list(lines), key=lambda y: -(y(self.L / 2) if callable(y) else y)): H = self.waterline(H, y)
        m = keep(H + P[self.nh:]); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit


def publish(root, q, wreck, sail, depth, seed, life="tropical", dull=(0.74, 0.7, 0.6), dull_built=None, more=None, **k):
    """Write both models of the item q. wreck() -> (steel, plain, things); sail(baked) -> (mesh, fittings) or a list of parts and the fittings."""
    from cargokit import Baked, LINER, DECK
    from dresskit import dress_wreck, dress_built
    out = root / "models" / "item" / q / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("ONLY") != "built":
        K = Baked(root / "model_sources" / "baked" / "liner"); steel, plain, TT = wreck(); tint = {n: dull for n in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand", "column", "liner_bath")}
        dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT)}], depth=depth, kind="cargo", seed=seed, life=life, atlas=K.textures(tint, LINER), **({"lighten": 0.03, "rust": 0.6, "scraps": 6.0} | k))
    if os.environ.get("ONLY") != "wreck":
        KD = Baked(root / "model_sources" / "baked" / "deck"); ship, fit = sail(KD); dress_built(out.with_name("model_built.glb"), ship if isinstance(ship, list) else [("main", ship)], deck_colors=[], instanced=fit, atlas=KD.textures(dull_built or {n: (0.5, 0.5, 0.48) for n in ("winch", "capstan", "bitts")}, DECK))
