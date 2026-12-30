"""
The USS Yorktown (CV-5): whole (mode(True)) as in the first half of 1942, or as the wreck. Used by Q311245_uss_yorktown.py; the ship itself is in yorktown_class.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what was published of the dives of 1998, 2023 and 2025: upright and whole, leaning to starboard, deep in the sediment; the fore end of the flight deck fallen to starboard;
the island standing with its crane abaft it; two of the 5-inch guns of the port side gone (they were cut loose to right her); her port side torn open by the torpedoes; in the hangar
aeroplanes, a wood-sided car and a painted chart of her cruises. Where each thing stands, how far the deck has fallen and everything else inside are approximate.
"""
import math

import numpy as np

import yorktown_class as V
from hullkit import Things, _q, bar
from meshkit import Mesh, merge, box, fbm, sstep
from warkit import steel_doors
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall
from yorktown_class import L, HD, FD, GD, WL, IX, Y, C, W, zd, dist, side, LIFTS

OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole", "winch")


class Slump(Fall):
    def bend(self, o, d, v):
        """The fore end of the flight deck has come down, more to starboard; the after end a little."""
        u = np.clip((o[:, 1] - HD) / (FD - HD), 0, 1); far = 1 - sstep(HD + 1, HD + 3, np.abs(o[:, 1])) * 0; f = 6.9 * sstep(50, 14, d) * (0.35 + 0.65 * sstep(9, -13, o[:, 0])) * far + 1.6 * sstep(226, 246, d) * (0.6 + 0.4 * sstep(9, -9, o[:, 0]))
        f = f + 0.8 * (fbm(o * [0.5, 0, 1], 0.09, 5, 2) - 0.5) * u; w = v.copy(); w[:, 1] -= f * u; w[:, 0] += -0.28 * f * u + 0.16 * f * np.sin(u * math.pi) * np.sign(o[:, 0]); return w


LAY = Slump(L, math.radians(-9.0), 0.0, L / 2, 300, trim=0.004, warp=0.14)


def cut(p, s):
    """Two torpedoes to port on the day of the attack; two more to starboard from the submarine."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 41, 3) - 0.5; H = ((104, 8.6, 6.4, 4.6), (121, 8.2, 5.6, 4.4)) if s > 0 else ((112, 7.4, 5.0, 3.6), (150, 7.6, 4.6, 3.4))
    return np.max([(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.4 * n) * 2.4 for a, b, u, v in H], 0)


def wreck():
    Y.mode(False); r = np.random.default_rng(1942); V.CFG["hornet"] = False; Y.clear = [(-1, 104.0, 116.6)]; V.near = lambda d, s: bool(cut(np.array([[s * W(d, 12), y, zd(d)] for y in (12.1, 14.9)]), s).max() > -1.2)
    LAY.on = 1; T = Things(L, LAY, LAY.turn, OUT); Q = V.pieces(Copies(L, LAY, LAY.turn)); WN = ((152, -7.0, 2.4), (62, -8.4, 2.2), (226, 5.0, 1.6), (90, 7.0, 1.5), (172, 9.0, 1.4))
    h, i = Y.section(T, r, V.hull, dict(slim=0.05), 0.0, L, 0, cut, (), Q=Q, wounds=WN, pits=(0,))
    i = merge([i, keep(V.INNER)]); chart, car = keep(V.chart(-side(112) + 0.46, 104.0, 116.6, HD + 0.9)), V.woody().R(0, 0.5, 0).T(6.6, HD + 0.03, zd(157.0))
    for d, x, a in ((161, 3.6, 0.5), (172, -3.8, -0.4), (201.5, 0.6, 2.7)): Q.put("sbd", d, x, HD + 0.04, a)
    Q.I["five"] = [e for e in Q.I["five"] if not (e[0] > 0 and e[2] < 0) and not (e[0] > 0 and e[2] > 0 and V.CFG.get("fore"))]; Y.seated(Q, [h, i])
    LAY.rest(h.v[h.v[:, 1] < 6], 5.4, 1.0); LAY.on = 1; h.v, i.v, chart.v, car.v = LAY(h.v), LAY(i.v), LAY(chart.v), LAY(car.v); print("lift", round(LAY.lift, 2))
    g = keep(Y.scraps(r, 16, 10, 240, (-26, 6), 700, 0.35, (1.2, 4.4), ("hull", "deck", "grey"), 0.7) + Y.scraps(r, 12, 20, 240, (24, 5), 740, 0.35, (1.2, 4.0), ("sup", "hull", "deck"), 0.7))
    out = [("hull", h), ("interior", i), ("debris_field", g, "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [("chart", chart, "artefact"), ("car", car, "artefact")], (T,), Q.list()


def ranged(Q, r):
    """Aeroplanes ranged aft on the flight deck, a few forward."""
    y = FD + 0.02
    for i, d in enumerate(np.arange(196, 243, 9.4)): Q.put("sbd" if i % 2 else "tbd", d, 5.4, y, 0.08); Q.put("sbd", d + 4.4, -6.0, y, -0.06)
    for i, d in enumerate((160, 169.6, 179)): Q.put("f4f", d, 5.6 - 0.3 * i, y, 0.05); Q.put("f4f", d + 4, -6.6, y, -0.05)
    for d, x in ((92, 5.6), (24, -5.0)): Q.put("f4f", d, x, y, 0.1)


def sail(K, hornet=False):
    V.CFG["hornet"] = hornet; Y.mode(True); r = np.random.default_rng(1942); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = V.pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = V.hull(T, r, 0.02, L, Q=Q); P = Y.waterline(Y.waterline(P[:2], WL - 0.4), WL + 0.6) + P[2:]; y = FD + 0.03; w = (0.42, 0.47, 0.52)
    P += [bar((0, y, zd(d)), (0, y, zd(d + 5)), 0.05, 0.3, w, 2) for d in np.arange(14, 240, 10.0) if not any(h[0] - 5 < d < h[1] for h in LIFTS)] + [bar((-11.8, y + 0.05, zd(d)), (11.8, y + 0.05, zd(d)), 0.05, 0.1, C["black"], 4) for d in (168, 176, 200, 206, 212, 218, 224, 230)]
    ranged(Q, r); P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit
