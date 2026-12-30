"""
The aircraft carrier Graf Zeppelin: whole (mode(True)) as she lay unfinished about 1940, or as the wreck. Used by Q156962_graf_zeppelin.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The ship after her published dimensions and photographs, not drawings: launched in 1938 and never finished, so she has neither her aircraft nor most of her guns; plated up to the flight deck, two closed hangars one over the other, three lifts, a long low
island to starboard, the empty casemates of her heavy guns at the four corners. No emblem of the time is drawn. The wreck after what was published of the survey of the Polish navy in 2006: upright with a list to starboard, some 87 m down, whole but holed,
part of the island gone. The angle, the holes (she was sunk with charges, bombs and torpedoes in 1947), the inside: approximate. Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from carrierkit import Carrier, slab_funnel
from hullkit import Things, bar, _q
from meshkit import Mesh, box, cyl, tube, fbm, sstep
from warkit import crane, steel_doors, P2
from wreckkit import refine
from yardkit import keep, Fall
from yorktown_class import C_NEW, C_OLD

L, B, WL, LD, HD, FD, TOP = 262.5, 31.5, 7.6, 11.2, 17.2, 23.6, 23.0          # lower and upper hangar decks, flight deck
D0, D1, H0, H1 = 10.0, 254.0, 44.0, 222.0; LIFTS = [(56.0, 69.0, -7.0, 7.0), (118.0, 131.0, -7.0, 7.0), (196.0, 209.0, -7.0, 7.0)]; IX = -13.4
C_NEW, C_OLD = dict(C_NEW), dict(C_OLD); C_NEW.update(hull=(0.5, 0.53, 0.54), sup=(0.55, 0.58, 0.59), fun=(0.55, 0.58, 0.59), deck=(0.42, 0.34, 0.25), low=(0.38, 0.13, 0.1), iron=(0.42, 0.44, 0.45))
CASE = (30.0, 40.0, 226.0, 236.0); DK = [14.2, 8.4, 5.6]; w_ = (0.5, 0.5, 1.6, 3.0); q_ = (0.9, 0.8, 1.6, 1.4)
SPEC = dict(top=lambda d: TOP, bottom=1.6, decks=[(HD, 9, 252), (LD, 10, 248), (DK[1], 14, 240), (DK[2], 20, 86), (DK[2], 200, 230), (1.6, 26, 228)], bulks=[(d, 0.6, TOP, [HD, LD, DK[1], 1.6]) for d in (20, 34, 230)] + [(d, 0.6, LD, [DK[1], DK[2], 1.6]) for d in (50, 68, 86, 200, 216)] + [(d, 0.6, LD, [DK[1], 1.6]) for d in (104, 122, 140, 158, 178)],
            longs=[(88, 198, 8.8, 1.7, 8.3)], cabins=[(21, 43, 4.0, HD), (21, 43, 4.0, LD), (223, 246, 4.0, HD), (223, 244, 4.0, LD)], mess=[(88, 198, DK[1], 2.0, 11.0), (36, 86, DK[1], 3.0, 9.0), (202, 236, DK[1], 3.0, 9.0)], boilers=[(d, x, 5.0, 5.8, 5.2) for d in (96, 113, 131, 149) for x in (-5.4, 0.0, 5.4)][:8], turbines=[(d, x, 5.2, 5.0, 9.6) for d in (168, 189) for x in (-4.4, 4.4)], shafts=[(196, 236, 4.6, 3.0), (196, 236, -4.6, 3.0)])


class Ship(Carrier):
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = super().guts(T, r, SPEC, a, min(b, 250.0), lie, seed); lo = lambda d: side(d) - 1.6
        P += self.hangar(r, HD + 0.02, FD - 0.4, H0 + 0.3, H1 - 0.3, [(96.0, 6.4), (164.0, 6.4)], seed=200, junk=40) + self.hangar(r, LD + 0.02, HD - 0.3, H0 + 6, H1 - 10, [(96.0, 6.4), (164.0, 6.4)], seed=240, junk=30, x=lo)
        return P + [self.sheet(s, H0, H1, HD, FD - 0.5, [(d, d + 0.95, HD + 0.1, HD + 2.1) for d in np.arange(50, 218, 17.0)], side, C["in"], 140 + s) for s in (-1, 1)] + [self.sheet(s, H0 + 6, H1 - 10, LD, HD - 0.1, [(d, d + 0.95, LD + 0.1, LD + 2.1) for d in np.arange(56, 208, 17.0)], lo, C["in"], 150 + s) for s in (-1, 1)] + [self.across(d, y, z, f(d), [(-3.2, 3.2, y + 0.1, y + 3.8)], C["in"], 146 + int(d), u) for d, y, z, f, u in ((H0, HD, FD - 0.5, side, True), (H1, HD, FD - 0.5, side, False), (H0 + 6, LD, HD - 0.1, lo, True), (H1 - 10, LD, HD - 0.1, lo, False))]


Y = Ship(L, B, TOP, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.6, 3.6, 7.6, 13, 18, 23.0], [10.0, 5.6, 5.0, 6.4, 4.4, 2.2, 0.0]), rise=(0.86, 0.985, 6.2), sheer=(0.0, 0.0), ent=(118, 78), entp=(1.12, 0.62), enty=(2.5, 22.0), run=(0.6, 2.0, 0.26, 0.5), runy=(3.4, 12.0), bilge=(4.0, 1.5), full=(1.8, 8.0), rows=[0, 1.8, 3.7, 5.7, 7.6, 9.4, 11.2, 13.2, 15.2, 17.2, 19.2, 21.2, 23.2], plate=8.4)
_h = Y._half; Y.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (L - 13)) / 13, 0, 1) ** 2, 0, 1)), 0.002); Y.stations = Y.sterns = [L - 0.02 - 13 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist; Y.top = lambda d: TOP; Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.3)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.5)[:, None], C["boot"], C["hull"]))
port = lambda d: min(W(max(d, 3.0), TOP) + 0.4, 13.6); stbd = lambda d: port(d) + 3.0 * float(sstep(96, 104, d) * sstep(196, 188, d)); side = lambda d: min(W(d, HD) - 1.0, 11.6); fy = lambda d: FD - 0.8 * float(np.clip((D0 + 6 - d) / 6.0, 0, 1)) ** 2 - 1.4 * float(np.clip((d - D1 + 9) / 9.0, 0, 1)) ** 2
Y.fit(HD, FD, (D0, D1), port, stbd, side, (H0, H1), LIFTS, fy); OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole")


def rect(d, y, a, b, u, v, q=0.5): cx, cy, hx, hy = (a + b) / 2, (u + v) / 2, (b - a) / 2, (v - u) / 2; px, py = np.abs(d - cx) - hx + q, np.abs(y - cy) - hy + q; return q - np.hypot(np.maximum(px, 0), np.maximum(py, 0)) - np.minimum(np.maximum(px, py), 0)
def holes(p, s): d, y = dist(p), p[:, 1]; return np.maximum(np.max([rect(d, y, c - 2.7, c + 2.7, 12.2, 15.6, 1.0) for c in CASE] + [rect(d, y, a, a + 9.0, 18.4, 20.8) for a in (62.0, 84.0, 106.0, 150.0, 172.0, 194.0)], 0), -3.0)


BLOWS = {1: ((92, 6.8, 6.0, 4.2), (24, 9.0, 3.4, 3.0), (142, 15.0, 5.0, 3.0), (208, 8.0, 4.2, 3.2)), -1: ((74, 7.2, 5.2, 3.8), (128, 7.0, 6.6, 4.4), (182, 14.0, 4.2, 3.0), (246, 10.0, 4.0, 3.4))}
def cut(p, s): d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; return np.max([holes(p, s)] + [(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.6 * n) * 2.2 for a, b, u, v in BLOWS[s]], 0)
near = lambda d, s, y: any(abs(d - c) < 4 for c in CASE) and 11 < y < 17 or 17.4 < y < 21.8 and 60 < d < 206
LEVELS = [(100.0, 190.0, 2.3, FD, FD + 2.7, w_, w_), (102.0, 176.0, 2.2, FD + 2.7, FD + 5.4, w_, w_), (103.0, 124.0, 2.2, FD + 5.4, FD + 8.0, w_, w_), (104.0, 116.0, 2.4, FD + 8.0, FD + 10.5, q_, q_)]


def island(T, r):
    """The long low island: bridge ahead, the broad funnel, a pole mast; the wreck keeps its fore half and only the first storey aft."""
    new = Y.NEW; g = C["grey"]; lv = LEVELS if new else [(100.0, 152.0, *LEVELS[0][2:]), (102.0, 138.0, *LEVELS[1][2:]), (103.0, 120.0, *LEVELS[2][2:])]; P, I = Y.tower(T, lv, IX, 60, r=r, wings=0.9)
    if new: P += slab_funnel(Y, 146.0, IX, FD + 5.4, 8.0, 2.1, 13.0, 80, rake=0.0, cap=1.0, uptakes=4) + [Y._pole([(IX, FD + 10.4, zd(114.0)), (IX, FD + 25.0, zd(114.6))], np.array([0.4, 0.16]), g, 9), refine(box(7.0, 0.13, 0.13, g), 2.4).T(IX, FD + 18.0, zd(114.3))]
    return P + [crane(C, 5.0, 12.0, 0.4 if new else -0.2, 0.6).R(0, math.pi, 0).T(IX, FD, zd(194.0))], I


INNER = []
def hull(T, r, a, b, cut=None):
    new = Y.NEW; k, g = C["iron"], C["grey"]; P = Y.hull(a, min(b, L - 0.02), 0.05, 21, cut=cut or holes, cell=4.0); P += [Y.transom(12), Y.plating(1.4, L - 1.0, lambda d: HD, rot=0.05, seed=33, col=k)]; WN = () if new else ((36, 3.0, 3.0), (90, -5.0, 3.6), (92, -1.0, 2.6), (160, 6.0, 3.4), (164, 8.6, 2.4), (224, -4.0, 2.8), (242, 3.0, 2.0)); U = Y.flight(WN, 31, () if new else (1,), shut=new)
    U += Y.posts([16.0, 24.0, 32.0], lambda d: [min(W(d, HD) - 0.8, 8.0)], lambda d: HD, w=0.5) + Y.posts([230.0, 238.0, 246.0], lambda d: [min(W(d, HD) - 0.8, 9.0)], lambda d: HD, w=0.5)
    for s in (-1, 1):
        for c in CASE:                                                                              # the casemates: a floor, a back wall, the ring where the mount was to turn
            fl = Y.sheet_floor(s, c - 3.6, c + 3.6, 12.0, max(1.5, W(c, 12.0) - 5.0), lambda q: W(q, 12.0) - 0.03, k, 330 + int(c)); P += [fl, Mesh(fl.v - [0, 0.12, 0], fl.f[:, ::-1], k), refine(tube([(s * (W(c, 12) - 2.6) + 1.7 * math.cos(t), 12.06, zd(c) + 1.7 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 21)], 0.12, g, seg=6), 1.6), refine(box(0.12, 4.0, 7.2, C["in"]), 2.4).T(s * (max(1.5, W(c, 12.0) - 5.0) + 0.05), 11.9, zd(c))]
        for d, x in ((20.0, 2.2),): T.put("capstan", d, s * x, HD, 0.0, s=1.2); T.put("bitts", d + 7, s * (W(d, HD) - 1.4), HD, 0.0)
        for d in (236.0, 248.0): T.put("bitts", d, s * (W(d, HD) - 1.4), HD, 0.0)
        T.put("anchor", 9.6, s * (W(9.6, 16.0) + 0.3), 14.2, 0.0, s=1.4)
        for y, p, q, e in ((14.0, 12, 250, 4.4), (10.4, 16, 246, 4.8), (21.6, 14, 56, 4.4), (21.6, 212, 248, 4.4)): Y.row(T, p, q, y, e, sc=0.9, s=(s,), skip=lambda d, s_, y=y: near(d, s_, y) or (not new and bool(cut_at(d, s, y))))
        P += Y.gallery(s, 48, 92, Y.wide[s], FD - 1.6, 1.8, shield=1.0, foot=lambda d: W(d, TOP - 2)) + Y.gallery(s, 200, 236, Y.wide[s], FD - 1.6, 1.8, shield=1.0, foot=lambda d: W(d, TOP - 2))
        if new: P += [refine(box(0.22, 0.12, 60.0, g), 4).T(s * 1.2, FD + 0.03, zd(44.0))]                # the tracks of the catapults
    P += Y.bilge_keels(84, 186) + Y.twin(240.0, 4.8, 3.2, 2.2, 3) + Y.rudder(251.0, 1.4, 6.6, 4.2, t=0.35); U2, In = island(T, r); global INNER; INNER = In; return P + U + U2


cut_at = lambda d, s, y: cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.0


class List(Fall):
    def bend(self, o, d, v):
        """The flight deck sagging a little where the charges went off."""
        f = (1.6 * np.exp(-((d - 91) / 10) ** 2) + 1.3 * np.exp(-((d - 162) / 9) ** 2)) * np.clip((o[:, 1] - HD) / (FD - HD), 0, 1); w = v.copy(); w[:, 1] -= f; return w


LAY = List(L, math.radians(-13.0), 0.0, L / 2, 300, trim=0.004, warp=0.14)


def wreck():
    Y.mode(False); r = np.random.default_rng(1947); LAY.on = 1; T = Things(L, LAY, LAY.turn, OUT); h, i = Y.section(T, r, hull, dict(slim=0.03, web=0), 0.02, L, 0, cut, []); i = keep([i] + INNER); LAY.rest(h.v[h.v[:, 1] < 6], 2.6, 1.0); LAY.on = 1; h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(float(LAY.lift), 2))
    m = keep(Y.house(Things(L, lambda v: v, _q(0.0, 0), ()), 120, 140, 2.2, 0, 2.7, w_, (124.0,), rot=0.16, seed=790) + [Y.floor(120, 140, 2.7, lambda d: 3.0, (), C["iron"], step=2.4)] + slab_funnel(Y, 131.0, 0, 2.6, 5.0, 2.0, 11.0, 84, rot=0.2)).R(0, 0, 1.3); m.v[:, 2] -= zd(130.0); m.R(0, 0.35, 0); m.v[:, 1] -= np.percentile(m.v[:, 1], 4) + 0.5; m.T(-27.0, 0, zd(166.0))
    P = Y.scraps(r, 34, 60, 220, (-26, 6), 700, 0.35, (1.2, 5.0), ("sup", "hull", "deck"), 0.8) + Y.scraps(r, 20, 20, 240, (23, 5), 740, 0.35, (1.2, 4.4), ("hull", "deck"), 0.8); out = [("hull", h), ("inside", i), ("island_piece", m, "loose"), ("debris_field", keep(P), "loose")]
    for n, q, *_ in out: print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return out, [], [T], []


def sail(K):
    Y.mode(True); r = np.random.default_rng(1947); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r, 0.02, L); P = Y.waterline(Y.waterline(P[:2], WL - 0.3), WL + 0.5) + P[2:]; P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); print("sailing", len(m.f)); return m, [(n, part, "cargo", inst) for n, part, inst in T.out(K)]
