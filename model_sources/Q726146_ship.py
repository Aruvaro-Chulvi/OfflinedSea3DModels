"""
The Kaga: whole (mode(True)) as in June 1942, or as the wreck. Used by Q726146_kaga.py; what she shares with the Akagi is in nagumo_carriers.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what was published of the dives of 2019 and 2023 (Vulcan, Ocean Exploration Trust and NOAA): upright, buried almost to the height of the casemates, the bow deepest; the hangars and the flight deck
all but gone, stumps of walls and heaps of plates on the upper deck; the stern broken open to starboard; 20 cm guns still in their casemates; the field of debris to starboard, with what may be flight deck.
The exact limits of each part, the damage and everything inside are approximate.
"""
import math

import numpy as np

from carrierkit import gun
from hullkit import Things, bar
from meshkit import Mesh, merge, box, cyl, tube, fbm, sstep
from nagumo_carriers import Ship, C_NEW, C_OLD, OUT, torp, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall

L, B, WL, BD, H2, FD = 247.65, 32.5, 9.5, 16.4, 23.7, 31.0
SPEC = dict(top=lambda d: BD, bottom=1.7, decks=[(13.4, 8, 236), (10.5, 12, 230), (7.4, 18, 72), (7.4, 192, 224), (1.7, 24, 222)], bulks=[(d, 0.6, BD, [13.4, 10.5, 7.4, 1.7]) for d in (18, 34, 50, 66, 198, 212)] + [(d, 0.6, BD, [13.4, 10.5, 1.7]) for d in (78, 94, 110, 126, 142, 158, 172, 186)],
            longs=[(78, 186, 9.4, 1.8, 10.4)], cabins=[(18, 76, 4.4, 13.4), (188, 228, 4.4, 13.4), (30, 76, 4.2, 10.5)], mess=[(78, 186, 13.4, 2.0, 13.6), (18, 76, 13.4, 4.8, 12.6), (188, 228, 13.4, 4.8, 12.0), (78, 186, 10.5, 2.0, 12.6)],
            boilers=[(d, x, 6.0, 6.2, 6.4) for d in (86, 102, 118) for x in (-5.0, 5.0)] + [(134, 0, 6.0, 6.2, 6.4)], turbines=[(d, x, 5.6, 5.4, 10.0) for d in (150, 165) for x in (-4.6, 4.6)], shafts=[(171, 216, 4.2, 3.2), (171, 216, -4.2, 3.2)], rounds=[(d, s * 4.4, 7.4, 8, 5, 0.2, 1.1) for d in (58, 204) for s in (-1, 1)])
CF = dict(BD=BD, H2=H2, FD=FD, round=13.0, deck=(0.6, 246.9), wide=(9.4, 11.6, 15.25), wall=13.2, hang=(38.0, 212.0), lifts=[(52.0, 64.0, -5.75, 5.75), (118.0, 133.8, -5.3, 5.3), (184.0, 193.2, -6.4, 6.4)], fires=[(92.0, 7.0), (150.0, 7.0)], spec=SPEC, posts=(5, 5),
          gun=("twin127", 1.0, 24.6, 17.6), five=[(64.0, 1), (76.0, 1), (146.0, 1), (158.0, 1), (62.0, -1), (138.0, -1), (150.0, -1), (162.0, -1)], aa=[(48.0, 1), (92.0, 1), (100.0, 1), (134.0, 1), (172.0, 1), (180.0, 1), (48.0, -1), (74.0, -1), (128.0, -1), (174.0, -1), (182.0, -1)], dirs=[(110.0, 1), (192.0, -1)],
          cats={1: [(104, 128), (186, 224)], -1: [(198, 224), (22, 42)]}, case=([184.0, 193.0, 202.0, 211.0, 220.0], 11.4), fun=(-1, 109.0, 15.0, [(12.0, 25.0), (14.6, 25.6), (17.2, 25.4), (19.2, 24.0), (20.4, 21.8), (20.8, 19.4)], 4.8), isl=(88.0, -1, 11.0), extra=lambda Y: [],
          ports=((14.9, 16, 176, 4.8), (12.0, 20, 174, 5.2)), range=[160, 169.6, 179.2, 197, 206.6, 216.2, 225.8])
Y = Ship(L, B, BD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.4, 3.6, 9.5, 16.4, 18.2], [13.0, 9.4, 8.0, 6.4, 1.4, 0.0]), rise=(0.80, 0.965, 8.2), sheer=(1.6, 0.0), ent=(88, 58), entp=(1.05, 0.68), enty=(2.5, 16.0),
         run=(0.64, 2.0, 0.32, 0.46), runy=(4.0, 11.5), bilge=(3.4, 1.5), full=(1.8, 8.0), rows=[0, 1.8, 3.7, 5.6, 7.5, 9.4, 11.2, 13.0, 14.8, 18.5], plate=7.6).setup(CF)
C, W, zd, dist, UP = Y.C, Y.W, Y.zd, Y.dist, Y.UP


class Slump(Fall):
    def bend(self, o, d, v):
        """What stands above the hull leans outwards; the starboard quarter has given way."""
        u = np.clip((o[:, 1] - BD) / (FD - BD), 0, 1); w = v.copy(); w[:, 0] += 5.0 * u * np.sign(o[:, 0]) * (0.4 + fbm(o, 0.05, 9, 2)); w[:, 1] -= 3.0 * u + 2.6 * sstep(196, 226, d) * sstep(2, -10, o[:, 0]) * np.clip((o[:, 1] - 6) / 8, 0, 1); return w


LAY = Slump(L, math.radians(-2.2), 0.0, L / 2, 300, trim=-0.022, warp=0.16)


def cut(p, s):
    n = fbm(p, 0.3, 41, 3) - 0.5; return torp(p, dist, ((216, 12.0, 9.0, 6.0), (232, 13.0, 7.0, 5.0), (128, 13.6, 3.2, 2.0)) if s < 0 else ((78, 14.4, 3.4, 2.2), (166, 14.2, 3.0, 1.8)), n)


def gone(p):
    """The upperworks but for stumps; a taller remnant forward and another abaft amidships."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.12, 47, 3) - 0.5; q = fbm(p, 0.55, 48, 2) - 0.5; h = BD + 1.7 + 9.0 * n + 3.0 * q + 5.4 * np.exp(-((d - 72) / 16) ** 2) + 4.4 * np.exp(-((d - 160) / 14) ** 2); h = np.where((d < 36) | (d > 214), BD + 0.7 + 3 * q, h); return np.where(y < BD + 0.4, -3.0, y - h)


def wreck():
    Y.mode(False); r = np.random.default_rng(1928); Y.near = lambda d, s, y: bool(cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.2); CF["w1"] = ((112, -4, 5.0), (140, 5, 4.4), (58, 0, 4.0), (188, -5, 5.0), (90, 6, 2.6)); LAY.on = 1; Y.lost = gone; case = None
    T = Things(L, LAY, LAY.turn, OUT); Q = Y.pieces(Copies(L, LAY, LAY.turn)); h, i = Y.section(T, r, Y.hull_, dict(slim=0.05), 0.0, L, 0, cut, (), Q=Q, pits=(0, 1)); i = merge([i, keep(Y.INNER)])
    heap = Y.scraps(r, 130, 40, 210, (0, 7.0), 900, BD + 0.8, (2.4, 7.6), ("hull", "deck", "iron", "sup"), 1.1) + [Y.deck_piece(w, l, 60 + j).R(a, b, c).T(x, BD + y, zd(d)) for j, (w, l, d, x, y, a, b, c) in enumerate(((16, 24, 74, 2, 4.6, 0.1, 0.2, 0.16), (14, 20, 102, -3, 3.4, -0.08, -0.3, -0.14), (15, 22, 134, 1, 3.4, 0.1, 0.4, 0.12), (17, 24, 162, -1, 4.6, -0.1, -0.1, -0.18), (13, 16, 194, 3, 3.0, 0.12, 0.6, 0.1)))]
    pr = [bar((e * 5, BD, zd(d)), (e * 4 + 1, BD + 4.4, zd(d + 1)), 0.5, 0.4, C["iron"], 4) for d in np.arange(68, 200, 7.0) for e in (-1, 1)]; h = merge([h, keep(heap + pr)]); Y.seated(Q, [h, i]); Q.I["case"] = [e for e in Q.I["case"] if not (e[0] < 0 and L / 2 - e[2] > 205)]
    LAY.rest(h.v[h.v[:, 1] < 6], 8.4, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(LAY.lift, 2)); Y.lost = None
    g = Y.scraps(r, 70, 20, 235, (-34, 11), 700, 0.35, (1.6, 6.6), ("hull", "deck", "grey", "sup"), 0.9) + Y.scraps(r, 18, 20, 240, (28, 6), 740, 0.35, (1.2, 4.4), ("sup", "hull", "deck"), 0.7) + [Y.deck_piece(17, 26, 81).R(0.03, 0.5, -0.08).T(-41, 1.3, zd(196)), Y.deck_piece(12, 18, 82).R(-0.05, 1.6, 0.1).T(-46, 1.2, zd(150)), Y.deck_piece(13, 15, 83).R(0.05, 2.4, 0.06).T(-36, 1.1, zd(92))]
    tub = keep(Y.tub(0, 1, 0, 1.0, 1.95, 0.6) + [gun(C, "d25").T(0, 1.02, zd(0))]); tub.v -= [0, 0, zd(0)]; g += [tub.copy().R(0.5, 1.0, 0.7).T(-54, 0.4, zd(120)), tub.copy().R(-0.9, 0.2, 0.3).T(-58, 0.6, zd(112))]
    out = [("hull", h), ("interior", i), ("debris_field", keep(g), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (T,), Q.list()


def sail(K): return Y.as_built(K, "k", 1942)
