"""
timberkit — wooden merchantmen that stand on the bottom, men-of-war under sail, and what is left of a ship that broke up (needs numpy).

    Y = Barque(L, B, MD, WL, new, old, …).plan(hatch=[…], masts=[…], …)        a three-master with a flush deck
    steel, plain, TT, copies = Y.sink(r, roll=…, sink=…, fallen=…)              upright on the bottom, to go inside
    parts, fit = Y.sail_()                                                       as she sailed
    man_of_war(Y, …), rig_out(Y, …)                                              a gunned ship of tools/sailwarkit.py, whole
    floor_timbers(Y, …), ballast(…)                                              the bottom of a hull under its stones
    publish(root, q, wreck, sail, …)                                             write both models
Ship coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel. Author: Álvaro C. Chulvi (with AI assistance). MIT.
"""
import math
import os

import numpy as np

from hullkit import Things, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm
from sailwarkit import lantern, pieces
from woodkit import Wooden, Copies, timber, spar, bent, crow, rope, shrouds, sail, barrel, crate, anchor, windlass, pump, pan, P2
from wreckkit import refine, tear
from yardkit import Lay, keep, things


def colours(tone=(0.38, 0.32, 0.23), **k):
    """The colours of the ship and, from `tone`, those of her wreck."""
    n = dict(hull=(0.1, 0.095, 0.09), low=(0.55, 0.32, 0.19), upper=(0.1, 0.095, 0.09), wale=(0.07, 0.065, 0.06), deck=(0.6, 0.5, 0.35), rib=(0.42, 0.3, 0.18), rail=(0.5, 0.36, 0.2), trim=(0.8, 0.77, 0.68), spar=(0.58, 0.43, 0.25), rope=(0.2, 0.17, 0.13), cloth=(0.86, 0.82, 0.71), iron=(0.12, 0.115, 0.11), grey=(0.3, 0.28, 0.25), black=(0.06, 0.055, 0.05),
             glass=(0.12, 0.15, 0.17), red=(0.5, 0.15, 0.1), white=(0.84, 0.82, 0.75), brick=(0.5, 0.25, 0.16), gold=(0.85, 0.66, 0.24), blue=(0.12, 0.25, 0.5)); n["in"] = (0.55, 0.43, 0.27); n.update(k)
    t = np.array(tone); f = dict(low=(0.86, 1.02, 0.98), deck=(1.12, 1.14, 1.12), wale=(0.8, 0.8, 0.82), iron=(0.72, 0.66, 0.62), black=(0.62, 0.62, 0.62), glass=(0.4, 0.48, 0.6), cloth=(1.25, 1.3, 1.35), white=(1.2, 1.24, 1.26), brick=(1.15, 0.85, 0.8), spar=(0.98, 0.98, 1.0), rib=(1.03, 1.0, 0.94), rope=(0.8, 0.82, 0.84))
    return n, {q: tuple(np.round(np.clip(t * f.get(q, (1.0, 1.0, 1.0)), 0, 1), 3)) for q in n}


class Barque(Wooden):
    """The plan: hatch [(a, b, half width)], masts [dict(d, top, tm, tg, yards=[(height, half)], gaff, stand)] (stand: what is left of it over the deck), sprit (d, length, rise), windlass d,
    pumps d, galley d, house (a, b, half width, height), wheel d, tween (a, b) and its depth under the deck, cabin d (its forward bulkhead), boats [(d, x)], channels, name."""
    def plan(self, bul=0.95, **k):
        self.p = k; self.bul = bul; self.ud = lambda d: float(self.deck_at(d)); self.top = lambda d: self.ud(d) + bul; C = self.C

        def livery(d, y):
            r = self.r_of(d, y); C = self.C; w = np.zeros(len(r), bool)
            for a, b in self.wales: w |= (r > a) & (r < b)
            q = np.where((r < self.WL)[:, None], C["low"], np.where((r > self.MD + 0.3)[:, None], C["upper"], C["hull"])); return np.where(w[:, None], C["wale"], q)
        self.livery = livery; self.cut = lambda p, s: np.full(len(p), -9.0); self.spots = (); self.dress = lambda: []; self.stowage = None; return self

    def g(self, k, v=()): return self.p.get(k, v)

    def gone(self, p, seed=21):
        """Where the planks of the deck are missing."""
        if not self.spots: return np.full(len(p), -9.0)
        d = self.dist(p) + self.plank_end(p, seed, 0.28, 0.5); return np.max([(1 - np.hypot((d - a) / u, (p[:, 0] - b) / v) + 0.8 * (fbm(p, 0.7, seed, 3) - 0.5)) * 2 for a, b, u, v in self.spots], 0)

    def hull(self):
        new, C, L, zd, ud = self.NEW, self.C, self.L, self.zd, self.ud; wd, rl, ir = C["rib"], C["rail"], C["iron"]; cut = None if new else self.cut; tp = self.top; H = list(self.g("hatch"))
        P = self.sides(0, L, cut, step=1.1, cell=2.2, fine=0.5, thick=0.18) + [self.close(0.05, tp(L) - 0.02, n=22)]
        P += [timber([(0, float(y), zd(float(self.stem(y)) - 0.15)) for y in np.linspace(0.0, tp(0) + 0.2, 13)], 0.32, 0.46, wd, up=(0, 0, 1)), timber([(0, -0.15, zd(d)) for d in (float(self.stem(0.0)) + 0.2, L / 2, L - 0.8)], 0.38, 0.44, C["low"]), timber([(0, float(y), zd(L - float(self.post(y)) + 0.13)) for y in (-0.3, self.MD * 0.55, self.MD + 0.2)], 0.34, 0.38, wd, up=(0, 0, 1))]
        P += [timber([(0, self.MD * 0.72, zd(-0.1)), (0, self.MD + 0.5, zd(-1.2)), (0, tp(0) + 0.25, zd(-2.3))], 0.22, [0.9, 0.7, 0.3], C["hull"] if new else wd, up=(0, 0, 1))] + [timber([(e * self.W(1.6, tp(1.6) - 0.3), tp(1.6) - 0.3, zd(1.4)), (e * 0.5, tp(0) - 0.5, zd(-0.8)), (e * 0.07, tp(0) + 0.1, zd(-2.2))], 0.1, 0.15, C["trim"]) for e in (-1, 1)]
        P += [self.planks(0.35, L - 0.2, ud, H, None if new else self.gone, step=1.3)] + self.beams_(1.0, L - 0.7, ud, 1.3, holes=H, w=0.22, h=0.22, less=0.3)
        P += self.ribs(np.arange(1.5, L - 0.5, 1.1), lambda d: self.MD - 0.1, lambda d: self.MD + self.bul - 0.06, w=0.14, h=0.16, n=3, skip=None if new else lambda d, e: self.cut(np.array([[e * self.W(d, ud(d) + 0.5), ud(d) + 0.6, zd(d)]]), e)[0] > -0.1)
        for e in (-1, 1): P += [m if new else tear(refine(m, 0.7), lambda p, e=e: self.cut(p - [0, 0.2, 0], e), thick=0.08) for m in self.cap(0, L, 0.28, 0.1, rl, s=(e,), n=int(L / 0.9), top=tp)]
        for a, b, w in H:
            m = (a + b) / 2; h = 0.42; P += [box(0.12, h, b - a + 0.12, wd).T(e * w, ud(m) - 0.05, zd(m)) for e in (-1, 1)] + [box(2 * w + 0.12, h, 0.12, wd).T(0, ud(m) - 0.05, zd(q)) for q in (a, b)] + ([refine(box(2 * w, 0.1, b - a, C["deck"]), 1.2).T(0, ud(m) + h - 0.13, zd(m))] if new else [])
        if self.g("windlass"): d = self.g("windlass"); P += [windlass(3.2, wd, ir, 0.26).T(0, ud(d) - 0.01, zd(d))]
        if self.g("pumps"): d = self.g("pumps"); P += [pump(wd).R(0, 0 if e > 0 else math.pi, 0).T(0.45 * e, ud(d) - 0.02, zd(d)) for e in (-1, 1)]
        if self.g("galley"): d = self.g("galley"); P += [refine(box(1.9, 1.75, 1.8, C["trim"] if new else C["in"]), 1.2).T(0, ud(d) - 0.03, zd(d)), refine(box(2.1, 0.1, 2.0, C["deck"]), 1.2).T(0, ud(d) + 1.7, zd(d)), cyl(0.12, 0.12, 0.8, ir, seg=8).T(0.5, ud(d) + 1.76, zd(d)), box(0.7, 1.5, 0.05, C["black"]).T(-0.3, ud(d) + 0.02, zd(d - 0.92))]
        if self.g("house"): P += self.deckhouse(*self.g("house"))
        if self.g("wheel") and new:
            d = self.g("wheel"); from sailkit import wheel
            P += [wheel(0.72, wd, C["trim"]).T(0, ud(d) + 1.0, zd(d)), box(0.5, 1.0, 0.5, wd).T(0, ud(d) - 0.02, zd(d + 0.45)), box(0.45, 1.1, 0.45, wd).T(0, ud(d - 1.6) - 0.02, zd(d - 1.6))]
        for e in (-1, 1):
            y = ud(2.2); x = self.W(2.2, y + 0.5); P += [timber([(e * (x - 0.6), y + 1.0, zd(2.2)), (e * (x + 0.8), y + 1.2, zd(1.7))], 0.22, 0.24, wd), anchor(2.9, ir, wd).R(0, P2, 0).R(0, 0, e * 0.1).T(e * (self.W(4.2, self.MD - 0.6) + 0.42), self.MD - 1.9, zd(4.4))]
            for m in self.g("masts"): P.append(timber([(e * (float(self._w(m["d"] + a, ud(m["d"]) + 0.2)) + 0.18), ud(m["d"]) + 0.2, zd(m["d"] + a)) for a in (-0.7, 1.0, 2.8)], 0.42, 0.09, wd))
            P += [box(0.13, 0.36, 0.55, wd).T(e * (self.W(d, ud(d) + 0.5) - 0.32), ud(d) + 0.3, zd(d)) for d in np.arange(5.5, L - 2, 5.7)]
        y = self.MD + 0.0; z = lambda y: zd(L - float(self.post(y))) - 0.03; w = self.W(L, y)
        for x in (-0.5 * w, 0.5 * w): P += [box(0.95, 0.8, 0.08, C["trim"]).T(x, y - 0.1, z(y)), box(0.75, 0.6, 0.1, C["glass"]).T(x, y, z(y) - 0.015), box(0.04, 0.6, 0.05, C["trim"]).T(x, y, z(y) - 0.07)]
        zz = lambda y: zd(L - float(self.post(y)) + 0.32); P += [timber([(0, y, zz(y) - q) for y, q in ((-0.1, 0.6), (self.MD * 0.45, 0.5), (self.MD * 0.85, 0.28), (self.MD + 0.6, 0.15))], 0.17, [1.35, 1.15, 0.65, 0.42], C["low"], up=(0, 0, 1))]
        return P + [m for m in self.dress() if m is not None]

    def deckhouse(self, a, b, w, h):
        """A small house on the deck, a door forward and windows along it."""
        C = self.C; y = self.ud((a + b) / 2) - 0.04; new = self.NEW; k = C["trim"] if new else C["in"]; from wreckkit import wall
        P = [wall((-w, self.zd(a)), (w, self.zd(a)), y, y + h, [(w, 1.0, 0.8, 1.75)], k, 1.2), wall((-w, self.zd(b)), (w, self.zd(b)), y, y + h, [], k, 1.2)] + [wall((e * w, self.zd(a)), (e * w, self.zd(b)), y, y + h, [(q, 1.15, 0.6, 0.55) for q in np.arange(1.1, b - a - 0.6, 1.8)], k, 1.2) for e in (-1, 1)]
        return P + [refine(box(2 * w + 0.3, 0.1, b - a + 0.3, C["deck"]), 1.2).T(0, y + h - 0.02, self.zd((a + b) / 2))] + [timber([(e * w, y, self.zd(d)), (e * w, y + h, self.zd(d))], 0.14, 0.14, C["rib"], up=(0, 0, 1)) for e in (-1, 1) for d in (a, b)]

    def inside(self, Q, r):
        """The hold with its stowage, the deck between, the cabin aft and the forecastle."""
        P = []; C, L, zd, ud, W = self.C, self.L, self.zd, self.ud, self.W; n, wd = C["in"], C["rib"]; FL = 0.8; H = list(self.g("hatch")); tw = self.g("tween_h", 2.0); a, b = self.g("tween", (2.4, L - 1.4)); y2 = lambda d: ud(d) - tw; cb = self.g("cabin", L - 9); ceil = lambda d: ud(d) - 0.03
        P += self.sides(2.6, L - 1.8, lambda p, s: self.cut(p, s) + 0.35, inset=0.3, r0=0.5, top=ceil, col=n, step=1.5, thick=0.08, cell=2.6, fine=0.7) + self.ribs(np.arange(3.0, L - 2, 0.8), 0.6, lambda d: self.MD - 0.12, w=0.2, h=0.2, inset=0.03, n=6)
        hh = [(u - 0.1, v + 0.1, w + 0.1) for u, v, w in H if u > a and v < b]; P += [self.planks(3.2, L - 3.0, FL, less=0.28, step=1.6), self.planks(a, b, y2, hh, lambda p: self.gone(p - [0, 0, 0], 33) - 0.6, less=0.3, step=1.4)] + self.beams_(a + 0.6, b - 0.3, y2, 1.4, holes=hh, w=0.2, h=0.2, less=0.32, knees=False)
        P += [self.bulkhead(cb, y2(cb), ceil(cb), [(0.4, 1.2, y2(cb) + 0.05, ceil(cb) - 0.15)], n), self.bulkhead(5.2, y2(5.2), ceil(5.2), [(-0.45, 0.45, y2(5.2) + 0.05, ceil(5.2) - 0.15)], n), self.bulkhead(4.2, FL, y2(4.2), [], n)]
        P += [timber([(0, FL, zd(d)), (0, ud(d) - 0.2, zd(d))], 0.22, 0.22, wd, up=(0, 0, 1)) for d in np.arange(9.0, cb, 5.2) if not any(u - 0.4 < d < v + 0.4 for u, v, _ in H)] + [cyl(0.3, 0.3, ud(m["d"]) - FL, C["spar"], seg=12).T(0, FL, zd(m["d"])) for m in self.g("masts")]
        for u, v, w in hh: P += self.ladder((w - 0.4, FL, zd(v - 0.9)), (w - 0.4, y2(v) + 0.1, zd(v - 0.45)), 0.5, wd)
        K, mix = self.g("cargo", (("cask", "crate"), (0.6, 0.4)))
        for d in np.arange(5.4, L - 6.0, 1.0):
            for h, k in ((FL + 0.34, 0), (FL + 0.92, 1), (FL + 1.5, 2)):
                for x in np.arange(-4.2, 4.21, 0.74):
                    x = x + 0.37 * (k % 2)
                    if abs(x) > W(d, h - 0.1) - 0.75 or abs(x) < 1.15 or r.random() < (0.1, 0.3, 0.62)[k] or y2(d) - h < 0.62: continue
                    q = r.choice(K, p=mix); Q.put(q, d - (0.47 if q == "cask" else 0) + r.normal(0, 0.03), x, h - (0 if q == "cask" else 0.33), (P2 if q == "cask" else 0) + r.normal(0, 0.05), 0, r.normal(0, 0.03))
        for d in np.arange(7.0, cb - 1.5, 1.7):                                                     # on the deck between: chests and casks along the sides
            for e in (-1, 1):
                if r.random() < 0.6 and not any(u - 0.5 < d < v + 0.5 for u, v, _ in H): Q.put(r.choice(["crate", "cask"]), d, e * (W(d, y2(d) + 0.4) - 1.0 - 0.5 * r.random()), y2(d) + (0.0 if False else 0.02), r.uniform(-0.3, 0.3)) if r.random() < 0.7 else Q.put("cask", d, e * (W(d, y2(d) + 0.4) - 1.1), y2(d) + 0.34, P2)
        for e in (-1, 1):
            for d in np.arange(cb + 1.4, L - 3.2, 2.3): x = W(d, y2(d) + 0.7) - 0.75; P += [timber([(e * x, y2(d) + 0.6, zd(d - 0.95)), (e * x, y2(d) + 0.6, zd(d + 0.95))], 0.75, 0.07, wd), timber([(e * (x - 0.36), y2(d) + 0.75, zd(d - 0.95)), (e * (x - 0.36), y2(d) + 0.75, zd(d + 0.95))], 0.05, 0.32, wd), refine(box(0.05, 1.7, 0.06, n), 1).T(e * (x - 0.4), y2(d), zd(d + 1.1))]
            P += [timber([(e * (W(d0, y2(3) + 0.6) - 0.5), y2(3) + h, zd(d0)) for d0 in (3.0, 4.9)], 0.6, 0.06, wd) for h in (0.5, 1.25)]
        d = (cb + L - 2) / 2; P += [pan(0.95, 1.9, 0.75, wd).T(0.0, y2(d), zd(d)), box(0.5, 0.45, 0.5, wd).T(-0.9, y2(d), zd(d - 0.6)), cyl(0.22, 0.26, 0.7, C["iron"], seg=10).T(1.0, y2(cb + 1.2), zd(cb + 1.0))]
        return P + [self.drift(u, v, y0, lambda d, y0=y0: W(d, (y0(d) if callable(y0) else y0) + 0.1) - 0.32, 190 + i, q, h_, step=1.0) for i, (u, v, y0, q, h_) in enumerate(((4.6, L - 3.4, FL, self.g("silt", 0.2), []), (a + 0.3, b - 0.3, y2, 0.1, hh)))]

    def kinds(self, Q):
        C = self.C
        for i in range(3): Q.add(f"plank{i}", bent(2.4 + 0.6 * i, 0.26, 0.1, 0.08 * (i - 1), C["rib"], 50 + i, 5))
        return Q.add("cask", barrel(0.94, 0.33, C["rib"], C["iron"]).R(0, 0, -P2)).add("crate", crate(col=C["rib"])).add("beam", bent(3.4, 0.22, 0.22, 0.1, C["rib"], 60, 5)).add("block", keep([lathe([(0, -0.07), (0.13, -0.07), (0.16, 0), (0.13, 0.07), (0, 0.07)], C["rib"], seg=9, axis="z")]))

    # ── on the bottom ──
    def sink(self, r, roll=0.0, sink=1.0, trim=0.0, fallen=None, seed=300, warp=0.07, loose=40, inside=None):
        self.mode(False); C, zd, ud, L = self.C, self.zd, self.ud, self.L; lay = Lay(L, math.radians(roll), 0.0, L / 2, seed, trim=trim, warp=warp); Q = self.kinds(Copies(L, lay, lay.turn)); G = self.kinds(Copies(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0))); M = []
        for m in self.g("masts"):
            h = m.get("stand", 0); y = ud(m["d"])
            if h <= 0: M.append(spar((0, y - 0.1, zd(m["d"])), (0, y + 0.55, zd(m["d"])), 0.32, 0.31, C["spar"], 12, 3, broken=int(m["d"]))); continue
            M.append(spar((0, y - 0.1, zd(m["d"])), (0, y + h, zd(m["d"] + 0.012 * h)), 0.32, 0.22, C["spar"], 12, 7, broken=0 if h >= m["top"] else 7))
            if h >= m["top"]: M += [crow(0.95, C["rib"], 0.14).T(0, y + h - 1.4, zd(m["d"] + 0.012 * h)), box(0.42, 0.3, 0.9, C["rib"]).T(0, y + h - 0.2, zd(m["d"] + 0.012 * h - 0.1))]
        h = keep(self.hull()); i = keep(self.inside(Q, r)); q = self.dist(h.v); lay.rest(h.v[(h.v[:, 1] < 1.2) & (q > 5) & (q < L - 5)], sink, 1.0); h.v, i.v = lay(h.v), lay(i.v); print("lift", round(float(lay.lift), 2)); self.lay = lay
        for _ in range(loose): e = r.choice([-1, 1]); d = r.uniform(-2, L + 2); G.flat(r.choice(["plank0", "plank1", "plank2", "beam", "block"], p=[0.27, 0.25, 0.22, 0.14, 0.12]), d, e * (self.W(min(max(d, 1), L - 1), 3) + 1.0 + abs(r.normal(0, 2.2))), -0.02, r.uniform(0, 6.28), r.normal(0, 0.04), s=r.uniform(0.7, 1.15))
        for _ in range(16):
            d = r.uniform(2, L - 3); x = r.uniform(-1, 1) * max(0.2, self.W(d, ud(d)) - 0.8)
            if any(a - 0.6 < d < b + 0.6 and abs(x) < w + 0.5 for a, b, w in self.g("hatch")) or self.gone(np.array([[x, ud(d), zd(d)]]))[0] > -0.6 or any(abs(d - q) < 1.8 for q in (self.g("galley", -9), self.g("windlass", -9), self.g("pumps", -9), *[m["d"] for m in self.g("masts")])) or (self.g("house") and self.g("house")[0] - 1.5 < d < self.g("house")[1] + 1.5): continue
            Q.flat(r.choice(["plank0", "plank1"]), d, x, ud(d), r.normal(P2, 0.6), r.normal(0, 0.03), s=r.uniform(0.6, 0.85))
        g = fallen(r, lambda x, h, d: np.array([x, h, zd(d)]), lambda x, h, d: lay(np.array([[x, ud(min(max(d, 0), L)) + h, zd(d)]]))[0]) if fallen else []; out = [("hull_section", h), ("hull_inside", i)] + ([("debris_field", keep(g), "loose")] if g else []); plain = []
        m = keep(M); m.v = lay(m.v); m.c = np.clip(m.c * (0.75 + 0.4 * fbm(m.v * [3, 0.3, 3], 1.0, 8, 3))[:, None], 0, 1); plain = [("masts", m, "artefact")]
        for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
        return out, plain, (), Q.list("inside_") + G.list("loose_")

    def hanging(self, r, dk, n=12):
        """Ropes over the side."""
        P = []
        for i in range(n):
            e = -1 if i % 2 else 1; d = r.uniform(4, self.L - 4); q = dk(e * (self.W(d, self.ud(d) + 0.5) - 0.1), self.bul + 0.1, d); g = np.array([[q[0] - e * 0.5, q[1] - 0.7, q[2]], q + [0, 0.05, 0]] + [[q[0] + e * (0.2 + 0.02 * k * k), max(0.06, q[1] - k), q[2] + 0.14 * k * (1 if i % 3 else -1)] for k in np.arange(0.6, r.uniform(1.4, 3.6), 0.7)]); P.append(tube(g, 0.032, self.C["rope"], seg=4))
        return P

    # ── under sail ──
    def rig(self, flag=None):
        S, R, V = [], [], []; C, zd, ud, L = self.C, self.zd, self.ud, self.L; sp, rc, cl = C["spar"], C["rope"], C["cloth"]; F = []; M = self.g("masts"); br = 0.3; ux = np.array([math.cos(br), 0, -math.sin(br)])
        for i, m in enumerate(M):
            d, t, tm, tg = m["d"], m["top"], m["tm"], m.get("tg"); y = ud(d); p = lambda q, y=y, d=d: np.array([0, y + q, zd(d + 0.012 * q)]); F.append(p); f = np.array([0, 0, 0.36]); S += [spar(p(-0.1), p(t), 0.32, 0.22, sp, 12, 7), crow(1.05, C["rib"]).T(*p(t - 1.5)), spar(p(t - 2.0) + f, p(tm) + f, 0.2, 0.11, sp, 9)] + ([spar(p(tm - 1.6) + 1.6 * f, p(tg) + 1.6 * f, 0.11, 0.05, sp, 7)] if tg else [])
            for e in (-1, 1):
                ft = [(e * (float(self._w(d + a, y + 0.2)) + 0.36), y + 0.35, zd(d + a)) for a in np.linspace(-0.3, 2.6, 5)]; R += shrouds(ft, p(t - 1.9) + (e * 0.2, 0, 0), rc, 0.45, deadeyes=C["black"]) + shrouds([p(t - 1.2) + (e * 0.95, 0, z) for z in (0.4, 0.0, -0.4)], p(tm - 1.7) + f + (e * 0.1, 0, 0), rc, 0.45, r=0.02); R.append(rope([ft[-1], p((tg or tm) - 0.6)], rc, 0.02))
            Yd = m.get("yards", ()); c = [p(h) + (0, 0, z) for (h, _), z in zip(Yd, (0.55, 0.7, 0.75, 0.75))]; W = [w for _, w in Yd]; S += [spar(q - ux * w, q + ux * w, 0.08 + 0.014 * w, 0.06, sp, 8, 9, mid=True) for q, w in zip(c, W)]
            for j, (q, w) in enumerate(zip(c, W)):
                b, w2 = (np.array([0, y + 2.6, q[2] + 0.4]), w * 0.92) if j == 0 else (c[j - 1], W[j - 1]); V.append(sail([q + ux * w * 0.93 - (0, 0.15, -0.1), q - ux * w * 0.93 - (0, 0.15, -0.1), b - ux * w2 * 0.92 + (0, 0.3 if j else 0, 0.25), b + ux * w2 * 0.92 + (0, 0.3 if j else 0, 0.25)], cl, 0.1 * w + 0.25, 10, side=-1, seed=5 + 3 * i + j))
                for e in (-1, 1): R += [rope([q + ux * e * w * 0.94, p(min((tg or tm) - 0.3, Yd[j][0] + 2.6)) + (0, 0, 0.3)], rc, 0.018), rope([q + ux * e * w * 0.96, np.array([0, ud(M[i + 1]["d"]) + Yd[j][0] * 0.75, zd(M[i + 1]["d"] - 0.5)]) if i + 1 < len(M) else np.array([e * 1.8, ud(L - 2) + 0.9, zd(L - 2)])], rc, 0.018, 0.3)]
            if m.get("gaff"):
                h, gl, bl = m["gaff"]; j = p(h) - (0, 0, 0.35); pk = j + (0, gl * 0.55, -gl * 0.83); bm = p(2.2) - (0, 0, 0.35); ck = bm + (0, 0.35, -bl); S += [spar(j, pk + (0, 0.1, -0.2), 0.12, 0.06, sp, 7), spar(bm, ck + (0, 0, -0.3), 0.15, 0.08, sp, 8)]; V.append(sail([j - (0, 0.12, 0), pk - (0, 0.12, 0), ck + (0.3, 0.15, 0), bm + (0, 0.15, 0)], cl, 0.5, 11, seed=31)); R += [rope([pk, p(tm - 0.5)], rc, 0.02), rope([ck, (0.4, ud(L - 1) + 0.5, zd(L - 1.0))], rc, 0.024)]
                if flag is not None: V.append(flag(pk + (0, -0.1, -0.25)))
        d, ln, rs = self.g("sprit"); a = np.array([0, ud(d) + 0.7, zd(d)]); u = np.array([0, math.sin(rs), math.cos(rs)]); S += [spar(a, a + u * ln, 0.27, 0.19, sp, 10), spar(a + u * ln * 0.55 + (0, 0.28, 0), a + u * ln * 1.5 + (0, 0.3, 0), 0.13, 0.06, sp, 8)]; q = lambda t: a + u * ln * t + (0, 0.25, 0); f, m = F[0], M[0]
        for t, h in ((0.6, m["top"] - 1.5), (0.97, m["top"] - 1.2), (1.22, m["tm"] - 1.4), (1.47, (m.get("tg") or m["tm"]) - 1.0)): R.append(rope([q(t), f(h) + (0, 0, 0.35)], rc, 0.03))
        for t, h, k in ((0.95, m["top"] - 1.6, 0.0), (1.2, m["tm"] - 2.2, 1.2), (1.46, (m.get("tg") or m["tm"]) - 2.4, 2.6)): b, v = q(t), f(h) + (0, 0, 0.35); V.append(sail([b + (v - b) * 0.86, np.array([0.7, ud(3) + 1.9 + k * 0.7, zd(4.0 - k)]), b + (v - b) * 0.05], cl, 0.4, 9, seed=41 + int(k)))
        R += [rope([q(0.95) - (0, 0.4, 0), (0, self.MD * 0.5, zd(0.6))], rc, 0.04)]
        for i in range(1, len(M)): R += [rope([F[i](M[i]["top"] - 1.5), F[i - 1](1.0) - (0, 0, 0.4)], rc, 0.034), rope([F[i](M[i]["tm"] - 1.2), F[i - 1](M[i - 1]["top"] - 1.0) - (0, 0, 0.3)], rc, 0.025)]
        return S, R, V

    def sail_(self, K=None, flag=None):
        self.mode(True); T = Things(self.L, lambda v: v, _q(0.0, 0)); P = self.hull(); S, R, V = self.rig(flag)
        for d, x, y, s in self.g("boats"): T.put("boat", d, x, self.ud(d) + y, 0.0, s=s)
        fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] if K is not None else []; m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], fit


def ensign(ground, cross, w=3.4, h=1.8, union=True):
    """A British ensign (or a plain field with a cross): a function of its hoist corner, for rig(flag=…)."""
    def f(p):
        n, k = 25, 13; u, v = (q.ravel() for q in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, k), indexing="ij")); m = Mesh(np.stack([p[0] + 0.25 * u * np.sin(7 * u + v), p[1] - v * h - 0.15 * w * u ** 1.5, p[2] - u * w], 1), [t for i in range(n - 1) for j in range(k - 1) for a in [i * k + j] for t in ((a, a + k, a + 1), (a + 1, a + k, a + k + 1))], ground); c = np.tile(np.array(ground, float), (len(u), 1))
        if union: q = (u < 0.45) & (v < 0.5); c[q] = (0.1, 0.17, 0.4); a, b = u / 0.45, v / 0.5; c[q & ((np.abs(a - 0.5) < 0.16) | (np.abs(b - 0.5) < 0.2) | (np.abs(a - b) < 0.12) | (np.abs(a + b - 1) < 0.12))] = (0.86, 0.84, 0.78); c[q & ((np.abs(a - 0.5) < 0.09) | (np.abs(b - 0.5) < 0.1))] = cross
        else: c[(np.abs(u - 0.5) < 0.08) | (np.abs(v - 0.5) < 0.12)] = cross
        m.c = c; return m
    return f


# ── Men-of-war under sail ────────────────────────────────────────────────────
def man_of_war(Y, Q, stern=((9.4, 7),), out=0.9, lanterns=1, hatch=(), chan=(), lid="red", band="trim", gallery=None, beak=True, lion=True):
    """The hull of a gunned ship: stern = [(height, windows)]; gallery = (d0, y, h, tiers) quarter galleries; chan = (places of the shrouds, r)."""
    C, L, zd, B = Y.C, Y.L, Y.zd, Y.B; g, wd, ir, k = C[band], C["rib"], C["iron"], L / 53.0; T = Y.top(L); P = Y.shell() + [Y.close(0.05, T - 0.02, n=30)] + Y.ports_(C[lid], C["black"], C.get("portframe")) + (Y.channels(chan[0], chan[1], 6) if chan else [])
    zs = lambda y: zd(L - float(Y.post(y))) - 0.03; W = lambda y: float(Y.skin(L, y, 1)); hi = float(Y.top(1.0))
    P += [timber([(0, float(y), zd(float(Y.stem(y)) - 0.2)) for y in np.linspace(0.0, hi, 14)], 0.45 * k + 0.05, 0.7 * k, C["low"], up=(0, 0, 1)), timber([(0, -0.2, zd(d)) for d in (float(Y.stem(0.0)) + 0.2, L / 2, L - 1.5)], 0.5 * k, 0.6 * k, C["low"]), timber([(0, float(y), zd(L - float(Y.post(y)) + 0.16)) for y in np.linspace(-0.4, Y.MD * 0.85, 6)], 0.45 * k, 0.5 * k, C["low"], up=(0, 0, 1))]
    for y, n in stern: w = W(y); P += Y.glass_(y, n, 0.52, min(1.05, 0.2 * B * k), w - 0.6, g, C["glass"], C["white"]) + [timber([(x, y - 0.3, zs(y) - 0.12), (x, y + 1.35, zs(y) - 0.12)], 0.14, 0.18, g, up=(0, 0, 1)) for x in np.linspace(-(w - 0.22), w - 0.22, n + 1)] + [box(2 * w + 0.1, 0.2, 0.32, g).T(0, y + q, zs(y) - 0.1) for q in (-0.42, 1.42)]
    P += [timber([(x, T + 0.05 + 0.7 * k * (1 - (x / W(T)) ** 2), zs(T) - 0.05) for x in np.linspace(-W(T), W(T), 11)], 0.3, 0.28, g, up=(0, 0, 1)), refine(box(1.9 * W(T), 0.7 * k + 0.05, 0.12, C["upper"]), 9).T(0, T - 0.1, zs(T))]
    P += [lantern(2.2 * k, g, (0.82, 0.74, 0.46)).T(x, T + 0.75 * k, zs(T) - 0.3) for x in ((0,) if lanterns == 1 else (-0.55 * W(T), 0, 0.55 * W(T)))] if lanterns else []
    if gallery:
        d0, y0, h, n = gallery
        for e in (-1, 1):
            for t in range(n):
                y = y0 + t * h
                for d in np.arange(d0, L - 0.6, 1.6 * k): p, a = Y.at(d, float(Y.r_of(d, y + h / 2)), e); P += [box(0.7, h, 1.62 * k, C["upper"]).R(0, a, 0).T(p[0] + e * 0.1, y, p[2]), box(0.1, h * 0.56, 0.95 * k, g).R(0, a, 0).T(p[0] + e * 0.44, y + h * 0.22, p[2]), box(0.1, h * 0.45, 0.76 * k, C["glass"]).R(0, a, 0).T(p[0] + e * 0.48, y + h * 0.275, p[2]), box(0.9, 0.18, 1.66 * k, g).R(0, a, 0).T(p[0] + e * 0.1, y - 0.09, p[2])]
            p, a = Y.at((d0 + L) / 2 - 0.4, float(Y.r_of(L - 2, y0 + n * h)), e); P.append(box(0.85, 0.2, L - d0 + 0.6, g).R(0, a, 0).T(p[0] + e * 0.05, y0 + n * h - 0.05, p[2]))
    zz = lambda y: zd(L - float(Y.post(y)) + 0.42); m = Y.MD; P.append(timber([(0, y, zz(y) - q * k) for y, q in ((-0.3, 0.8), (m * 0.3, 0.65), (m * 0.6, 0.4), (m * 0.92, 0.2))], 0.22 * k + 0.02, [1.8 * k, 1.5 * k, 0.95 * k, 0.6 * k], C["low"], up=(0, 0, 1)))
    y1 = float(Y.y_at(1.0, Y.MD)) + 0.5
    if beak:
        q = lambda x, y, d: (x * k, y1 + y * k, zd(d * k)); P += [timber([q(e * a, y, d) for a, y, d in s], 0.2 * k, [0.34 * k, 0.3 * k, 0.26 * k, 0.22 * k], g) for e in (-1, 1) for s in (((1.9, 0.4, 1.2), (1.35, -0.8, -1.2), (0.7, -1.0, -3.6), (0.12, -0.2, -5.9)), ((1.8, -1.0, 1.2), (1.2, -1.9, -1.1), (0.6, -1.9, -3.4), (0.12, -1.0, -5.7)))] + [timber([q(e * a, -1.8 + 0.1 * i, d), q(e * (a + 0.06), 0.1 - 0.12 * i, d)], 0.14 * k, 0.2 * k, C["upper"], up=(0, 0, 1)) for e in (-1, 1) for i, (a, d) in enumerate(((1.35, -0.3), (1.12, -1.4), (0.85, -2.5), (0.6, -3.6)))]
        P += [timber([q(0, -4.6, -0.4), q(0, -3.0, -2.6), q(0, -1.4, -5.6)], 0.36 * k, [1.9 * k, 1.3 * k, 0.6 * k], wd, up=(0, 0, 1))] + [timber([q(-1.3 + 0.13 * i, -0.8, -0.2 - 0.6 * i), q(1.3 - 0.13 * i, -0.8, -0.2 - 0.6 * i)], 0.32 * k, 0.08, C["deck"]) for i in range(8)]
        if lion: P += [lathe([(0, -0.35 * k), (0.28 * k, -0.25 * k), (0.34 * k, 0), (0.26 * k, 0.26 * k), (0, 0.34 * k)], g, seg=10).T(*q(0, 0.7, -6.3)), timber([q(0, -0.9, -5.2), q(0, -0.2, -5.8), q(0, 0.4, -6.1)], 0.42 * k, [0.6 * k, 0.55 * k, 0.4 * k], g, up=(0, 0, 1))]
    yd = lambda d: float(Y.y_at(d, Y.level(d)))
    for a, b, w in hatch: c = (a + b) / 2; P += [box(2 * w, 0.32, b - a, wd).T(0, yd(c) - 0.05, zd(c))] + [box(0.07, 0.08, b - a - 0.2, ir).T(x, yd(c) + 0.25, zd(c)) for x in np.arange(-w + 0.25, w - 0.1, 0.3)] + [box(2 * w - 0.2, 0.08, 0.07, ir).T(0, yd(c) + 0.26, zd(c) + q) for q in np.arange(-(b - a) / 2 + 0.25, (b - a) / 2 - 0.1, 0.3)]
    for (a, b, r), (_, d1, q) in zip(Y.segs[:-1], Y.segs[1:]):
        if abs(q - r) < 0.3: continue
        u, f = (q, 1) if q > r else (r, -1); lo = min(q, r); x = min(1.7, Y.W(b, yd(b)) * 0.4); P += [box(0.8, min(1.7, abs(q - r) - 0.25), 0.08, C[lid]).T(e * x, float(Y.y_at(b, lo)) + 0.02, zd(b) + f * 0.04) for e in (-1, 1)] + Y.ladder((x * 1.9, float(Y.y_at(b, lo)), zd(b - 1.3 * f)), (x * 1.9, float(Y.y_at(b, u)) + 0.1, zd(b) + f * 0.05), 0.65, wd)
    P += [anchor(4.4 * k, ir, wd).R(0, P2, 0).R(0, 0, e * 0.1).T(e * (Y.W(5.6 * k, Y.MD * 0.9) + 0.6), Y.MD * 0.75, zd(5.6 * k)) for e in (-1, 1)]
    Y.guns_(Q, out); return P


def rig_out(Y, M, sprit, paint, ens=(6.0, 3.0), seed=5, tails=0, jack=True):
    """Masts, rigging, sails and flags."""
    C = Y.C; S, R, V, H = Y.rig3(M, sprit, seed); T = Y.top(Y.L); L = Y.L; k = L / 53
    for p, m in zip(H, M): h = (m.get("tg") or m["tm"]) - 0.2; V.append(Y.flag(p(h) + (0, 0.0, 0.8), 3.4 * k + 0.6, 0.9 * k + 0.2, paint, 2, seed=h))
    S.append(spar((0, T - 1.0, Y.zd(L - 1.0)), (0, T + ens[1] * 2.1, Y.zd(L + 0.7)), 0.12, 0.06, C["spar"], 8)); V.append(Y.flag(np.array([0, T + ens[1] * 2.05, Y.zd(L + 0.8)]), ens[0], ens[1], paint, tails, seed=2, sway=0.5)); return S, R, V


# ── What is left of a ship that broke up ─────────────────────────────────────
def floor_timbers(Y, a, b, r1, seed, cut=None, ceiling=0.8, step=0.72, gap=0.12):
    """The bottom of the hull between a and b up to the strake r1: planking, floors that end raggedly, keel, keelson and part of the ceiling."""
    g = np.random.default_rng(seed); C = Y.C; f = lambda p, s: np.max([p[:, 1] - r1 + 0.6 * (fbm(p, 0.35, seed, 3) - 0.5) * r1 + 0.12 * Y.ragged(p, seed, 1.2), a - Y.dist(p) + Y.ragged(p, seed + 1, 1.3), Y.dist(p) - b + Y.ragged(p, seed + 2, 1.3)] + ([cut(p, s)] if cut else []), 0)
    P = Y.sides(max(0, a - 2), min(Y.L, b + 2), f, r0=0.0, top=lambda d: r1 + 0.7, step=1.0, cell=1.8, fine=0.4, thick=0.14); P += [timber([(0, -0.18, Y.zd(d)) for d in np.linspace(a - 1.2, b + 0.8, 8)], 0.42, 0.42, C["rib"]), timber([(0, 0.5, Y.zd(d)) for d in np.linspace(a + 1, b - 1.5, 8)], 0.4, 0.34, C["rib"])]
    for d in np.arange(a, b, step):
        if g.random() < gap: continue
        P += [m for s in (-1, 1) for m in Y.ribs([d + g.normal(0, 0.04)], 0.12, r1 * g.uniform(0.45, 1.12), s=(s,), w=0.26, h=0.26, inset=0.02, n=6)]
    return P + Y.sides(a + 1, b - 1, lambda p, s: f(p, s) + 0.5 + 1.2 * (fbm(p, 0.3, seed + 5, 3) - ceiling + 0.2), inset=0.3, r0=0.35, top=lambda d: r1, col=C["in"], step=1.2, cell=1.8, fine=0.45, thick=0.08)


def pave(m, tone=(0.4, 0.39, 0.35), seed=7):
    """A mound of stones under the loose ones, so that no sand shows through."""
    m.c = np.array(tone) * (0.6 + 0.75 * fbm(m.v, 1.8, seed, 3))[:, None]; return m


def mound(x, z, a, b, h, yaw=0.0, n=26, seed=3, tone=(0.4, 0.39, 0.35)):
    """An oval heap a x b metres (half lengths), h high."""
    u, v = (q.ravel() for q in np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n), indexing="ij")); p = np.stack([u * a, 0 * u, v * b], 1); r = np.hypot(u, v) + 0.3 * (fbm(p, 0.5, seed, 3) - 0.5); p[:, 1] = h * np.clip(1.05 - r, -0.35, 1) ** 1 * (0.75 + 0.5 * fbm(p, 0.9, seed + 1, 3)); p[:, 1] = np.where(r > 1.05, -0.3 - 0.4 * h * (r - 1.05), p[:, 1])
    return pave(refine(Mesh(p, [t for i in range(n - 1) for j in range(n - 1) for q in [i * n + j] for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))], tone), 0.7), tone).R(0, yaw, 0).T(x, 0, z)


def jars(Q, C, clay=(0.42, 0.33, 0.24), china=(0.62, 0.66, 0.68)):
    """Pottery: olive jars, bowls, bottles."""
    from hullkit import qmul  # noqa: F401
    pot = lathe([(0, 0), (0.1, 0.01), (0.2, 0.14), (0.24, 0.32), (0.2, 0.48), (0.08, 0.57), (0.1, 0.62), (0.07, 0.62), (0.05, 0.56)], clay, seg=14); bowl = lathe([(0, 0.0), (0.035, 0), (0.04, 0.02), (0.085, 0.05), (0.1, 0.09), (0.094, 0.09), (0.03, 0.03), (0, 0.028)], china, seg=14); btl = lathe([(0, 0), (0.07, 0.0), (0.085, 0.05), (0.075, 0.12), (0.025, 0.17), (0.022, 0.26), (0, 0.26)], C["glass"], seg=10)
    return Q.add("amphora", pot.T(0, -0.31, 0).R(0, 0, -P2), "artefact").add("bowl", bowl, "artefact").add("bottle", btl, "artefact")


def settle(H, Q, statics, order, cell=0.05, sink=0.05, most=1.5):
    """Lower every piece of Q (thrown with H, world coordinates), kind by kind in `order`, until it touches what lies under it: the statics, the pieces settled before, or the sand."""
    x0, z0 = H.o; nx, nz = (np.array(H.h.shape) * H.c / cell).astype(int) + 2; h = np.full(nx * nz, -0.04); g = np.random.default_rng(2)
    def samples(v, f, k):
        a, b, c = (v[f[:, i]] for i in range(3)); ar = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1); n = np.clip((ar / (cell * 0.6) ** 2 * k).astype(int) + 1, 1, 4000); i = np.repeat(np.arange(len(ar)), n); u, w = g.random((2, len(i))); q = u + w > 1; u[q], w[q] = 1 - u[q], 1 - w[q]
        return np.vstack([v, a[i] + (b[i] - a[i]) * u[:, None] + (c[i] - a[i]) * w[:, None]])
    at = lambda p: np.clip(((p[:, 0] - x0) / cell).astype(int), 0, nx - 1) * nz + np.clip(((p[:, 2] - z0) / cell).astype(int), 0, nz - 1)
    for m in statics: p = samples(m.v, m.f, 1.0); np.maximum.at(h, at(p), p[:, 1])
    n = 0
    for k in order:
        if k not in Q.kinds: continue
        m = Q.kinds[k][0]; E = Q.I.get(k, []); B = samples(m.v, m.f, 1.5)
        for i in sorted(range(len(E)), key=lambda i: E[i][1]):
            x, y, z, q, s = E[i]; t = 2 * np.cross(q[:3], B * s); p = B * s + q[3] * t + np.cross(q[:3], t) + [x, y, z]; j = at(p); d = float((p[:, 1] - h[j]).min()) + sink
            if 0 < d < most: E[i] = (x, y - d, z, q, s); p[:, 1] -= d; n += 1
            np.maximum.at(h, j, p[:, 1])
    print("settled", n); return Q


def cobble(Q, tone=(0.36, 0.35, 0.31)):
    """Round ballast stones instead of the square ones of tools/sailwarkit.py."""
    m = lathe([(0, -0.17), (0.14, -0.14), (0.23, -0.04), (0.23, 0.05), (0.15, 0.14), (0, 0.17)], tone, seg=8); m.v *= [1.05, 0.95, 0.85]; m.v *= 0.72 + 0.56 * fbm(m.v, 3.1, 3, 2)[:, None]; m.c = np.array(tone) * (0.65 + 0.7 * fbm(m.v, 4.0, 5, 2))[:, None]; Q.add("stone", m, "artefact"); return Q


def publish(root, q, wreck, sail, depth, seed, life="normal", deck=(0.6, 0.5, 0.35), scraps=1.0, **k):
    """Write both models of the item q. wreck() -> (steel, plain, things, copies); sail(baked) -> (parts, fittings)."""
    from cargokit import Baked, LINER, DECK
    from dresskit import dress_wreck, dress_built
    out = root / "models" / "item" / q / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("ONLY") != "built":
        K = Baked(root / "model_sources" / "baked" / "liner"); steel, plain, TT, copies = wreck(); cargo = things(K, TT) if TT else []
        dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": cargo, "copies": copies}], depth=depth, kind="cargo", seed=seed, wood=True, life=life, atlas=K.textures({}, LINER) if cargo else None, **({"lighten": 0.02, "rust": 0, "scraps": scraps} | k))
    if os.environ.get("ONLY") != "wreck":
        KD = Baked(root / "model_sources" / "baked" / "deck"); parts, fit = sail(KD); atlas = KD.textures({"capstan": (0.4, 0.34, 0.26), "bitts": (0.4, 0.34, 0.26)}, DECK) if any(e[2] == "cargo" for e in fit) else None
        dress_built(out.with_name("model_built.glb"), parts, deck_colors=[deck], instanced=fit, atlas=atlas)
