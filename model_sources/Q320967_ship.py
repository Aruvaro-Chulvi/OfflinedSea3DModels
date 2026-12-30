"""
The Akagi: whole (mode(True)) as in June 1942, or as the wreck. Used by Q320967_akagi.py; what she shares with the Kaga is in nagumo_carriers.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what was published of the dives of 2019 and 2023 (Vulcan, Ocean Exploration Trust and NOAA): on her keel, sunk in the sediment; the chrysanthemum still on the stem; the fore end of the flight
deck gone and the bow open; the deck sloping down to starboard where the funnel was; abaft amidships a long stretch destroyed; the small island standing on the port side; guns of the port quarter in their
casemates; the field of debris to port. The exact limits of each part, the damage and everything inside are approximate.
"""
import math

import numpy as np

from hullkit import Things, bar
from meshkit import Mesh, merge, box, cyl, tube, fbm, sstep
from nagumo_carriers import Ship, C_NEW, C_OLD, OUT, torp, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall

L, B, WL, BD, H2, FD = 260.7, 31.3, 8.7, 14.8, 21.6, 28.2


def second(Y):
    """The smaller funnel, abaft the great one, turned up."""
    z = Y.zd(133.5); return [refine(tube([(-12.6, 24.6, z), (-15.4, 25.0, z), (-17.2, 26.4, z), (-17.8, 28.2, z)], 1.3, Y.C["fun"], seg=14), 2.4)]


SPEC = dict(top=lambda d: BD, bottom=1.6, decks=[(11.8, 8, 248), (8.9, 14, 240), (6.0, 18, 74), (6.0, 200, 236), (1.6, 24, 232)], bulks=[(d, 0.6, BD, [11.8, 8.9, 6.0, 1.6]) for d in (18, 34, 50, 66, 206, 222)] + [(d, 0.6, BD, [11.8, 8.9, 1.6]) for d in (80, 96, 112, 128, 144, 160, 176, 192)],
            longs=[(80, 192, 9.0, 1.7, 8.8)], cabins=[(18, 78, 4.4, 11.8), (194, 240, 4.4, 11.8), (30, 78, 4.2, 8.9)], mess=[(80, 192, 11.8, 2.0, 13.0), (18, 78, 11.8, 4.8, 12.0), (194, 238, 11.8, 4.8, 11.0), (80, 192, 8.9, 2.0, 12.0)],
            boilers=[(d, x, 4.9, 5.4, 6.0) for d in (88, 104, 120, 136) for x in (-5.6, 0, 5.6)], turbines=[(d, x, 5.4, 5.2, 10.0) for d in (152, 169) for x in (-4.4, 4.4)], shafts=[(175, 228, 4.0, 3.1), (175, 228, -4.0, 3.1)], rounds=[(d, s * 4.2, 6.0, 8, 5, 0.2, 1.1) for d in (58, 212) for s in (-1, 1)])
CF = dict(BD=BD, H2=H2, FD=FD, round=12.0, deck=(5.0, 254.2), wide=(9.6, 9.8, 15.25), wall=12.7, hang=(46.0, 222.0), lifts=[(64.0, 77.0, -8.0, 3.8), (119.0, 132.0, -5.9, 5.9), (186.0, 194.4, -6.4, 6.4)], fires=[(98.0, 7.0), (154.0, 7.0)], spec=SPEC, posts=(5, 4),
          gun=("twin127", 0.95, 17.6, 15.9), five=[(d, s) for d in (72.0, 82.0, 92.0) for s in (1, -1)], aa=[(56.0, 1), (62.0, 1), (140.0, 1), (148.0, 1), (156.0, 1), (196.0, 1), (204.0, 1), (56.0, -1), (62.0, -1), (148.0, -1), (156.0, -1), (164.0, -1), (196.0, -1), (204.0, -1)], dirs=[(100.0, 1), (142.0, -1)],
          cats={1: [(66, 104), (160, 192), (208, 236)], -1: [(66, 100), (168, 192), (208, 236)]}, case=([198.0, 209.0, 220.0], 10.2), fun=(-1, 114.0, 18.0, [(11.6, 23.4), (14.2, 24.0), (16.6, 24.0), (18.8, 23.0), (20.2, 21.0), (20.7, 18.8), (20.8, 17.0)], 4.8), isl=(118.0, 1, 12.0), extra=second,
          ports=((13.3, 16, 192, 4.8), (10.4, 20, 190, 5.2)), range=[166, 175.6, 197, 206.6, 216.2, 225.8, 235.4])
Y = Ship(L, B, BD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.4, 3.6, 8.7, 14.8, 17], [15.0, 11.0, 9.4, 7.4, 1.2, 0.0]), rise=(0.80, 0.965, 7.8), sheer=(1.7, 0.0), ent=(102, 66), entp=(1.1, 0.72), enty=(2.5, 15.0),
         run=(0.62, 2.0, 0.34, 0.44), runy=(4.0, 10.5), bilge=(3.6, 1.5), full=(1.8, 8.0), rows=[0, 1.7, 3.5, 5.3, 7.1, 8.9, 10.6, 12.3, 14.0, 17.0], plate=7.8).setup(CF)
C, W, zd, dist, UP = Y.C, Y.W, Y.zd, Y.dist, Y.UP


class Slope(Fall):
    def bend(self, o, d, v):
        """The flight deck falls to starboard where the funnel was, and towards its broken ends."""
        u = np.clip((o[:, 1] - BD) / (FD - BD), 0, 1); f = 7.6 * sstep(86, 104, d) * sstep(146, 130, d) * sstep(4, -13, o[:, 0]) + 3.6 * sstep(78, 62, d) + 3.0 * sstep(136, 150, d) + 3.4 * sstep(190, 200, d) * sstep(-10, 8, o[:, 0])
        w = v.copy(); w[:, 1] -= f * u ** 1.4; w[:, 0] += -0.12 * f * u + 0.13 * f * np.sin(u * math.pi) * np.sign(o[:, 0]); return w


LAY = Slope(L, math.radians(1.6), 0.0, L / 2, 300, trim=0.003, warp=0.14)


def cut(p, s):
    n = fbm(p, 0.3, 41, 3) - 0.5; return torp(p, dist, ((96, 7.6, 5.4, 4.2), (172, 8.4, 7.0, 5.2), (186, 12.0, 6.0, 3.6)) if s < 0 else ((160, 8.6, 6.4, 4.8), (118, 7.6, 4.2, 3.4)), n)


def gone(p):
    """What is left above the hull: the hangars from about 64 to 148 m, torn at both ends; behind, stumps, and higher ones under the after end."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.16, 47, 3) - 0.5; q = fbm(p, 0.6, 48, 2) - 0.5; e = 9 * n + 3 * q; stump = np.where(d < 60, BD + 0.7, np.where(d < 192, BD + 1.6, np.where(d < 224, H2 + 0.5, BD + 1.4))) + 7.0 * n + 2.2 * q
    keep_ = np.minimum(d - (63.0 + e), 149.0 + e - d); f = np.where(keep_ > 0, -np.minimum(keep_, 5), np.minimum(y - stump, np.maximum(-keep_, 0.01))); f = np.where(y < BD + 0.4, -3.0, f); return np.where((p[:, 0] < -13.4) & (np.abs(d - 116) < 23) & (y > 16.0), 3.0, f)


def wreck():
    Y.mode(False); r = np.random.default_rng(1927); Y.near = lambda d, s, y: bool(cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.2); CF["w1"] = ((170, -4, 5.0), (184, 5, 3.4), (54, 3, 1.6)); CF["w2"] = ((108, 4, 2.6), (140, -5, 3.0)); LAY.on = 1; Y.lost = gone
    T = Things(L, LAY, LAY.turn, OUT); Q = Y.pieces(Copies(L, LAY, LAY.turn)); h, i = Y.section(T, r, Y.hull_, dict(slim=0.05), 0.0, L, 0, cut, (), Q=Q, wounds=((104, 3.0, 3.4), (142, -4.0, 2.6), (88, 7.0, 1.8)), pits=(0,)); i = merge([i, keep(Y.INNER)])
    heap = Y.scraps(r, 60, 150, 192, (0, 6.5), 900, BD + 0.9, (2.4, 7.0), ("hull", "deck", "iron", "sup"), 1.0) + Y.scraps(r, 26, 196, 222, (0, 6.0), 960, BD + 0.8, (2.0, 6.0), ("hull", "deck", "iron"), 1.0) + Y.scraps(r, 14, 48, 64, (0, 5.0), 990, BD + 0.7, (1.6, 4.5), ("hull", "deck"), 0.8) + [Y.deck_piece(15, 22, 61).R(0.1, 0.25, 0.22).T(2.0, BD + 4.0, zd(163)), Y.deck_piece(13, 17, 62).R(-0.12, -0.3, -0.2).T(-3.0, BD + 3.6, zd(182))]
    pr = [bar((e * 5, BD, zd(d)), (e * 4 + 1, BD + 4.0, zd(d + 1)), 0.5, 0.4, C["iron"], 4) for d in (156, 164, 170, 178, 186) for e in (-1, 1)]; h = merge([h, keep(heap + pr)]); Y.seated(Q, [h, i]); LAY.rest(h.v[h.v[:, 1] < 6], 5.6, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(LAY.lift, 2)); Y.lost = None
    g = Y.scraps(r, 58, 30, 235, (34, 11), 700, 0.35, (1.6, 6.4), ("hull", "deck", "grey", "sup"), 0.9) + Y.scraps(r, 16, 20, 240, (-27, 6), 740, 0.35, (1.2, 4.4), ("sup", "hull", "deck"), 0.7) + [Y.deck_piece(16, 24, 71).R(0.03, 0.8, 0.08).T(40, 1.2, zd(150)), Y.deck_piece(11, 15, 72).R(-0.05, 2.0, 0.1).T(48, 1.2, zd(196)), Y.deck_piece(12, 18, 73).R(0.04, 0.2, -0.1).T(34, 1.1, zd(44))]
    out = [("hull", h), ("interior", i), ("debris_field", keep(g), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (T,), Q.list()


def sail(K): return Y.as_built(K, "a", 1942)
