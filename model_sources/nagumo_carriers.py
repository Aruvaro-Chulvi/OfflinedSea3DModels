"""
The two big Japanese carriers of Midway, Akagi and Kaga, by code: whole (mode(True)) as in June 1942, or as wrecks. Used by Q320967_ship.py (Akagi) and Q726146_ship.py (Kaga).
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Both had been laid down as something else, a battlecruiser and a battleship, and were built up in two tiers of closed hangars over the old hull, with the flight deck standing on pillars at both ends,
a funnel turned down over the starboard side and 20 cm guns in casemates low down aft. The plans follow the published dimensions and photographs of 1935-1942, not drawings; the lesser fittings and all that is
inside are a reconstruction. Ship coordinates as in tools/hullkit.py: d from the bow, x (+ = port), y over the keel.
"""
import math

import numpy as np

from carrierkit import Carrier, gun, warbird, downtake, plate, strokes
from hullkit import Things, bar, facing, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep, crumple
from warkit import mount, lamp, rangefinder, steel_doors, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, lattice

C_NEW = dict(hull=(0.36, 0.39, 0.4), low=(0.36, 0.12, 0.09), boot=(0.1, 0.1, 0.1), deck=(0.45, 0.375, 0.285), iron=(0.34, 0.36, 0.37), sup=(0.42, 0.45, 0.46), black=(0.09, 0.09, 0.1), grey=(0.36, 0.38, 0.39), wood=(0.45, 0.33, 0.2), fun=(0.38, 0.41, 0.42), brass=(0.66, 0.5, 0.2),
             bag=(0.55, 0.52, 0.45), glass=(0.1, 0.12, 0.14), shell=(0.5, 0.45, 0.25), white=(0.84, 0.84, 0.8), red=(0.62, 0.1, 0.07))
C_NEW["in"] = (0.7, 0.71, 0.66); C_NEW["buff"] = C_NEW["sup"]
C_OLD = dict(hull=(0.42, 0.4, 0.36), low=(0.42, 0.32, 0.26), boot=(0.29, 0.26, 0.23), deck=(0.44, 0.36, 0.27), iron=(0.42, 0.37, 0.31), sup=(0.48, 0.46, 0.41), black=(0.31, 0.27, 0.22), grey=(0.42, 0.4, 0.35), wood=(0.38, 0.3, 0.21), fun=(0.45, 0.43, 0.38), brass=(0.56, 0.45, 0.22),
             bag=(0.34, 0.31, 0.26), glass=(0.16, 0.17, 0.17), shell=(0.44, 0.38, 0.24), white=(0.58, 0.57, 0.5), red=(0.45, 0.28, 0.2))
C_OLD["in"] = (0.53, 0.52, 0.45); C_OLD["buff"] = C_OLD["sup"]
OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole")


class Ship(Carrier):
    """cf: BD hull's upper deck; H2 floor of the upper hangar; five: [(d, s)] twin heavy guns, their kind, height, half width; aa: [(d, s)] twin 25 mm; case: ds of the casemates and their height; isl: (d, s); fun: (d, length, path)."""
    INNER = ()

    def setup(self, cf):
        self.cf = cf; self.BD, self.H2 = cf["BD"], cf["H2"]; L, WL = self.L, self.WL; C = self.C; _h = self._half; e = cf["round"]; self.stations = self.sterns = [L - 0.02 - e * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
        self.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (L - e)) / e, 0, 1) ** 2, 0, 1)), 0.002)
        self.top = lambda d: float(self.deck_at(d)) + 0.05; self.UP = lambda d: float(self.deck_at(d))
        self.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.4)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.6)[:, None], C["boot"], C["hull"]))
        a, b = cf["deck"]; w0, w1, m = cf["wide"]; edge = lambda d: float(np.interp(d, [a, a + 34, b - 40, b], [w0, m, m, w1])); side = lambda d: min(self.W(d, self.BD) - 0.35, cf["wall"])
        fy = lambda d: cf["FD"] - 0.5 * float(np.clip((a + 4 - d) / 4, 0, 1)) ** 2 - 1.0 * float(np.clip((d - b + 6) / 6, 0, 1)) ** 2
        self.near = lambda d, s, y: False; return self.fit(self.H2, cf["FD"], (a, b), edge, edge, side, cf["hang"], cf["lifts"], fy)

    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        cf = self.cf; h0, h1 = cf["hang"]; BD, H2, FD = self.BD, self.H2, self.FD; wells = [(u, v, p, q) for u, v, p, q in self.lifts]; C = self.C
        U = [self.plating(h0 + 0.2, h1 - 0.2, H2, holes=wells, rot=0.05, seed=180, col=C["iron"], x=lambda d: self.wall_(d) - 0.05, cell=4.0, fine=1.5, wounds=cf.get("w2", ()))] + self.beams(h0 + 1, h1 - 1, H2, 3.0, 0.3, x=lambda d: self.wall_(d), holes=[(u, v, max(abs(p), abs(q))) for u, v, p, q in wells], n=3)
        for i, (u, v, p, q) in enumerate(wells):                                   # the trunks of the lifts through the lower hangar
            U += [refine(box(0.3, H2 - BD, 0.3, C["black"]), 3).T(x, BD, self.zd(d)) for x in (p, q) for d in (u, v)]
        U += self.hangar(r, BD + 0.02, H2, h0 + 0.3, h1 - 0.3, cf["fires"], seed=200, junk=55) + self.hangar(r, H2 + 0.02, FD - 0.4, h0 + 0.3, h1 - 0.3, cf["fires"], seed=260, wells=wells, junk=55)
        return super().guts(T, r, cf["spec"], a, min(b, self.L - 14), lie, seed) + self.lose(U)

    def crest(self):
        """The chrysanthemum on her stem."""
        y = self.BD - 0.4 + (float(self.deck_at(0)) - self.BD) * 0.6; g = self.C["brass"]; P = [lathe([(0, 0.2), (0.16, 0.16), (0.2, 0.02)], g, seg=12, axis="z"), refine(cyl(0.6, 0.6, 0.06, self.C["black"], seg=20).R(P2, 0, 0), 1)] + [lathe([(0, -0.1), (0.095, -0.05), (0.11, 0.05), (0, 0.1)], g, seg=6, axis="z").S(1, 3.0, 1).T(0, 0.36, 0.06).R(0, 0, a) for a in np.linspace(0, 2 * math.pi, 17)[:-1]]
        return keep(P).R(0.3, 0, 0).T(0, y, self.zd(float(self.stem(y))) + 0.12)

    def pieces(self, Q):
        C, new = self.C, self.NEW; m = "metal" if new else "steel"; h = mount(C, "twin127"); h.v *= self.cf["gun"][1]; Q.add("heavy", h, m).add("d25", gun(C, "d25"), m).add("case", gun(C, "case20"), m).add("director", gun(C, "dir"), m)
        if new:
            g, w = (0.6, 0.62, 0.56), (0.62, 0.63, 0.6)
            Q.add("zero", warbird("zero", g, w, mark="jp", cowl=(0.07, 0.08, 0.1)), "paint").add("val", warbird("val", g, w, mark="jp", cowl=(0.08, 0.08, 0.1)), "paint").add("kate", warbird("kate", (0.2, 0.28, 0.2), w, mark="jp", fold=True, cowl=(0.07, 0.08, 0.1)), "paint")
        return Q

    def hull_(self, T, r, a, b, cut=None, Q=None, wounds=(), pits=()):
        cf, C, W, zd, new = self.cf, self.C, self.W, self.zd, self.NEW; BD, H2, FD, UP = self.BD, self.H2, self.FD, self.UP; k = C["iron"]; h0, h1 = cf["hang"]; L = self.L; side = self.wall_
        P = self.hull(a, min(b, L - 0.02), 0.045, 21, cut=cut, cell=3.8); P += [self.transom(12), self.crest(), self.plating(1.4, L - 0.8, UP, rot=0.03, seed=33, col=k, wounds=() if new else cf.get("w1", ()))]; P += [] if new else self.beams(6, L - 4, UP, 3.0, 0.32, n=3)
        U = self.flight(wounds, 31, pits, shut=new, rot=0.04) + self.brackets(h0 + 3, h1 - 1, 6.0, 1.0); w = lambda d: [min(W(d, UP(d)) - 0.8, 11.0)]
        U += self.posts(np.linspace(cf["deck"][0] + 6, h0 - 1.2, cf["posts"][0]), w, UP, w=0.8) + self.posts(np.linspace(h1 + 1.2, cf["deck"][1] - 5, cf["posts"][1]), w, UP, w=0.8)
        for s in (-1, 1):
            D = [(d, d + 0.95, y + 0.1, y + 2.1) for y in (BD, H2) for d in np.arange(h0 + 9 + 4 * (y > BD), h1 - 6, 19.0)] + [(d, d + 2.6, y0, y0 + 1.5) for y0 in (BD + 2.6, H2 + 2.6) for d in np.arange(h0 + 16, h1 - 8, 19.0)]
            U += [self.sheet(s, h0, h1, BD - 0.02, FD - 0.5, [] if new else D, side, C["hull"], 40 + s), self.gallery(s, h0 + 1, h1 - 1, side, H2 - 0.1, 1.3, shield=0, step=6.0)]
            for y0 in (BD, H2):
                for d in np.arange(h0 + 5, h1 - 4, 4.8):
                    if s == cf["fun"][0] and abs(d - cf["fun"][1]) < cf["fun"][2] / 2 + 1: continue
                    if any(u - 1.0 < d < v + 1.0 and p < y0 + 3.6 < q for u, v, p, q in D): continue
                    if new or r.random() < 0.8: T.put("porthole", d, s * (side(d) + 0.03), y0 + 3.6, q=facing([s, 0, 0]), s=1.1)
            U += self.rail(self.edge(1.6, h0 - 0.6, UP, s, 0.15, n=9), 70 + s, 0.35, post=2.2) + self.rail(self.edge(h1 + 0.6, L - 2.2, UP, s, 0.15, n=9), 74 + s, 0.35, post=2.2)
            for u, v in cf["cats"][s]: U += self.gallery(s, u, v, self.wide[s], FD - 1.4, 1.2, shield=0, foot=side)
            for d in (24.0, 32.0, L - 22.0): T.put("bitts", d, s * (W(d, UP(d)) - 1.3), UP(d), 0.0, s=1.1)
            T.put("capstan", 20.0, s * 2.5, UP(20), 0.0, s=1.3); P.append(refine(tube([(s * 2.5, UP(19) + 0.5, zd(19.0)), (s * 2.3, UP(15) + 0.16, zd(15.0)), (s * 2.4, UP(10.5) + 0.16, zd(10.5))], 0.17, C["black"], seg=7), 1.6)); T.put("anchor", 12.0, s * (W(12.0, BD - 2.6) + 0.3), BD - 4.2, 0.0, s=1.6)
            for y, p, q, e in cf["ports"]: self.row(T, p, q, y, e, sc=1.0, s=(s,), skip=lambda d, s_: self.near(d, s_, y))
        g2 = [m for m in U if isinstance(m, list)]; U = [m for m in U if not isinstance(m, list)] + [m for q in g2 for m in q]
        kind, _, gy, gx = cf["gun"]
        for d, s in cf["five"]: x = max(gx, side(d) + 3.0); U += self.tub(d, s, x, gy, 3.2, min(W(d, BD) if gy < H2 else side(d), x - 1), shield=0.0 if new else 0.9); Q.put("heavy", d, s * x, gy + 0.02, s * P2 if new else s * P2 + r.normal(0, 0.4))
        for d, s in cf["aa"]: x = self.wide[s](d) + 1.7; U += self.tub(d, s, x, FD - 2.0, 1.95, side(d)); Q.put("d25", d, s * x, FD - 1.96, s * (P2 if new else P2 + r.normal(0, 0.6)))
        for d, s in cf["dirs"]: x = self.wide[s](d) + 1.5; U += self.tub(d, s, x, FD - 2.4, 1.7, side(d), shield=0.0); Q.put("director", d, s * x, FD - 2.38, s * P2)
        ds, cy = cf["case"]
        for s in (-1, 1):                                                          # the casemates: a shelf, a roof, the drums between them
            u, v = min(ds) - 5.0, max(ds) + 5.0; x = lambda d: W(d, cy) - 0.12
            for y, w_ in ((cy, 2.6), (cy + 3.15, 2.2)): P += self.gallery(s, u, v, x, y, w_, shield=0.35 if y == cy else 0.12, foot=x if y > cy else (lambda d: W(d, cy - 2.4)))
            P += [refine(box(2.0, 3.1, 0.14, C["hull"]), 2.2).T(s * (x(d) + 1.0), cy, zd(d)) for d in (u + 0.1, v - 0.1)] + [refine(box(0.35, 3.1, 0.35, C["hull"]), 2.2).T(s * (x(d) + 1.9), cy, zd(d)) for d in np.arange(min(ds) + (ds[1] - ds[0]) / 2, max(ds), ds[1] - ds[0])]
            for d in ds: Q.put("case", d, s * (x(d) + 0.5), cy + 0.02, s * (P2 + (0.45 if new else r.normal(0.1, 0.35))))
        dr = lambda y, h: [(-5.0, 5.0, y + 0.1, y + 4.2), (-h + 0.9, -h + 1.85, y + 0.1, y + 2.1), (h - 1.85, h - 0.9, y + 0.1, y + 2.1)]
        for d, f in ((h0, True), (h1, False)): U.append(self.across(d, BD, FD - 0.5, side(d), dr(BD, side(d)) + dr(H2, side(d)), C["hull"], 46 + int(f), f)); U += [refine(box(2 * side(d), 0.16, 1.6, k), 3).T(0, H2 - 0.16, zd(d - 0.8 if f else d + 0.8))] + self.rail([(x, H2, zd(d - 1.5 if f else d + 1.5)) for x in np.linspace(-side(d), side(d), 6)], 78 + f, 0.3, post=2.2)
        s, d, ln, path, th = cf["fun"]; U += downtake(self, d, path, th, ln, 80, s=s) + [bar((s * side(d + e), H2 - 1.0, zd(d + e)), (s * path[2][0], path[2][1] - th / 2 + 0.1, zd(d + e)), 0.4, 0.3, k, 3) for e in (-ln * 0.35, 0, ln * 0.35)] + cf["extra"](self)
        d, s, ln = cf["isl"]; x0 = self.wide[s](d) + 0.9; SQ, WD = (0.8, 0.75, 1.6, 1.2), (0.45, 0.45, 1.6, 2.6); IS, In = self.tower(T, [(d - ln / 2, d + ln / 2, 1.7, FD - 2.6, FD + 0.1, WD, WD), (d - ln / 2 + 0.4, d + ln / 2 - 0.4, 1.7, FD + 0.1, FD + 2.8, WD, WD), (d - ln / 2 + 0.6, d + ln / 2 - 1.6, 1.7, FD + 2.8, FD + 5.4, SQ, SQ)], s * x0, 60, r=r, wings=0.9)
        U += IS + [refine(box(3.6, 0.3, ln + 1.5, k), 2.6).T(s * x0, FD - 2.86, zd(d))] + [bar((s * side(d + e), FD - 7.0, zd(d + e)), (s * (x0 + 1.4), FD - 2.8, zd(d + e)), 0.42, 0.3, k, 3) for e in (-ln * 0.4, 0, ln * 0.4)] + [rangefinder(C, 1.05, 1.5, 2.2, 0.26).T(s * x0, FD + 5.45, zd(d - ln / 2 + 2.6)), lamp(C, 0.4).T(s * x0, FD + 5.45, zd(d + ln / 2 - 2.6))]
        if new:                                                                   # hammocks lashed round the bridge against splinters, the mast
            U += [refine(cyl(0.24, 0.24, 0.95, C["bag"], seg=7), 1).T(s * x0 + e * 2.72, FD + 2.86, zd(q)) for e in (-1, 1) for q in np.arange(d - ln / 2 + 0.4, d + ln / 2 - 1.2, 0.5)] + [refine(cyl(0.24, 0.24, 0.95, C["bag"], seg=7), 1).T(s * x0 + q, FD + 2.86, zd(d - ln / 2 - 0.35)) for q in np.arange(-2.4, 2.6, 0.5)]
        top = FD + (15.0 if new else 9.5); U += self.mast(d + 0.8, FD + 5.3, top, 0.3, x=s * x0, tree=(6.4, 2.4) if new else None, rungs=new, seg=8) + [tube([(s * x0 + e * 1.2, FD + 5.3, zd(d + 2.6)), (s * x0 + e * 0.15, FD + 9.4, zd(d + 1.0))], 0.16, C["sup"], seg=6) for e in (-1, 1)]
        P += self.bilge_keels(L * 0.32, L * 0.68) + self.twin(L - 24.0, 4.4, 3.1, 2.1, 3) + self.twin(L - 38.0, 8.4, 2.9, 2.1, 3) + self.rudder(L - 13.0, 1.6, 8.0, 5.0, t=0.45); self.INNER = self.lose(In)
        return P + self.lose(U)

    def as_built(self, K, paint, seed):
        self.mode(True); L = self.L; self.lost = None; r = np.random.default_rng(seed); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = self.pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = self.hull_(T, r, 0.02, L, Q=Q); P = self.waterline(self.waterline(P[:2], self.WL - 0.4), self.WL + 0.6) + P[2:]; C, zd, FD = self.C, self.zd, self.FD; y = FD + 0.03
        a, b = self.cf["deck"]; out = lambda d: not any(h[0] - 5 < d < h[1] for h in self.lifts); P += [bar((0, y, zd(d)), (0, y, zd(d + 5)), 0.05, 0.36, C["white"], 2) for d in np.arange(a + 40, b - 10, 9.0) if out(d)] + [bar((x, y, zd(a + 44)), (x * 0.92, y, zd(b - 8)), 0.05, 0.25, C["white"], 40) for x in (-9.6, 9.6)]
        P += [cyl(7.6, 7.6, 0.05, C["white"], seg=48).T(0, y - 0.02, zd(a + 26)), cyl(7.2, 7.2, 0.09, C["red"], seg=48).T(0, y - 0.02, zd(a + 26))] + [bar((3.6 * math.sin(q), y, zd(a + 9) + 3.6 * math.cos(q)), (0.5 * math.sin(q), y, zd(a + 9) + 0.5 * math.cos(q)), 0.05, 0.22, C["white"], 1) for q in np.arange(8) * math.pi / 4]
        P += [bar((x, y - 0.12, zd(b - 5.2)), (x * 0.98, y - 0.3, zd(b - 2.6)), 0.06, 1.0, C["white" if i % 2 else "red"], 2) for i, x in enumerate(np.arange(-9.0, 9.1, 1.05))] + [bar((-12.5, y + 0.06, zd(d)), (12.5, y + 0.06, zd(d)), 0.05, 0.1, C["black"], 4) for d in np.arange(b - 74, b - 20, 9.0)] + strokes(paint, (9.4, y, zd(b - 18)), (-1, 0, 0), (0, 0, 1), 5.2, C["white"], 0.14)
        for i, d in enumerate(self.cf["range"]): Q.put(("zero", "zero", "val", "val", "kate", "kate", "kate")[min(6, i)], d, 5.0, y, 0.05); Q.put(("zero", "val", "val", "kate", "kate", "kate", "kate")[min(6, i)], d + 5.0, -5.6, y, -0.05)
        P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit

    def deck_piece(self, w, ln, seed, bent=1.2):
        """A piece of a flight deck torn off, with its girders."""
        from wreckkit import torn_plate
        C = self.C; m = refine(torn_plate(w, ln, C["deck"], seed, 0.18, 0, cell=1.6), 2.4); P = [m] + [refine(box(w * 0.82, 0.9, 0.22, C["iron"]), 2.4).T(0, -0.95, z) for z in np.arange(-ln * 0.38, ln * 0.4, 4.6)] + [refine(box(0.22, 0.5, ln * 0.78, C["iron"]), 2.6).T(x, -0.55, 0) for x in (-w * 0.3, 0, w * 0.3)]; m = keep(P); crumple(m, bent, 0.1, seed + 1); return m


def torp(p, dist, H, n):
    d, y = dist(p), p[:, 1]; return np.max([(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.4 * n) * 2.4 for a, b, u, v in H] + [np.full(len(p), -3.0)], 0)
