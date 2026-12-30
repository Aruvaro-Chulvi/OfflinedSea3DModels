"""
The USS Hornet (CV-8): whole (mode(True)) as in 1942, or as the wreck. Used by Q838125_uss_hornet_cv8.py; the ship itself is in yorktown_class.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what was published of the dive of January 2019: upright, well preserved; the end of the stern broken away and lying near her, and the signal bridge too; holes in the hull; 5-inch, 1.1-inch and
20 mm guns in place; a tractor standing in the hangar; aeroplanes on the bottom, one of them a Wildcat with its wings folded. The place of each piece about her, and everything inside, are approximate.
"""
import math

import numpy as np

import yorktown_class as V
from carrierkit import warbird
from hullkit import Things
from meshkit import Mesh, merge, box, fbm, sstep, crumple
from warkit import mount
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall
from yorktown_class import L, HD, FD, GD, Y, C, W, zd, dist
from Q311245_ship import OUT, sail as _sail

BRK = 221.0                                                             # where the stern parted


class Hang(Fall):
    def bend(self, o, d, v):
        """The flight deck sags towards the break, and a little at the bow."""
        u = np.clip((o[:, 1] - HD) / (FD - HD), 0, 1); f = 4.2 * sstep(196, 222, d) + 1.8 * sstep(30, 8, d) + 1.0 * (fbm(o * [0.5, 0, 1], 0.09, 7, 2) - 0.5); w = v.copy(); w[:, 1] -= f * u; w[:, 0] += 0.12 * f * np.sin(u * math.pi) * np.sign(o[:, 0]); return w


LAY = Hang(L, math.radians(2.6), 0.0, L / 2, 300, trim=-0.012, warp=0.14)
STERN = Fall(L, math.radians(-24), 1.9, 236.0, 320, trim=0.05, warp=0.14); STERN.to = (44.0, 4.0)


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 43, 3) - 0.5; H = ((134, 6.6, 5.6, 4.2), (152, 7.0, 5.0, 4.0), (60, 9.0, 3.0, 2.2)) if s < 0 else ((118, 8.8, 4.4, 3.4), (92, 11.4, 2.4, 1.9), (186, 8.4, 4.8, 3.6))
    return np.max([(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.4 * n) * 2.4 for a, b, u, v in H], 0)


def bridge_gone(p):
    """The top of the island, with the signal bridge and the foremast, broken off."""
    d = dist(p); n = fbm(p, 0.35, 47, 3) - 0.5; return np.where((p[:, 0] < -10) & (p[:, 1] > FD + 2.8), np.minimum(p[:, 1] - (FD + 7.0 + 2.6 * n), 112.0 - d + 5 * n), -5.0)


def wreck():
    Y.clear = (); V.CFG["hornet"] = True; Y.mode(False); r = np.random.default_rng(1943); V.near = lambda d, s: bool(cut(np.array([[s * W(d, 12), y, zd(d)] for y in (12.1, 14.9)]), s).max() > -1.2)
    WN = ((44, 6.0, 2.6), (74, -6.0, 2.0), (168, 7.0, 2.2), (206, -4.0, 2.6), (100, 3.0, 1.6)); out, TT, QQ = [], [], []
    for n, lay, a, b, ends, sink in (("hull", LAY, 0.0, BRK, [(BRK, 1)], 3.6), ("stern_section", STERN, BRK + 2, L, [(BRK + 2, -1)], 2.4)):
        lay.on = 1; T = Things(L, lay, lay.turn, OUT); Q = V.pieces(Copies(L, lay, lay.turn)); Y.lost = bridge_gone
        h, i = Y.section(T, r, V.hull, dict(slim=0.05, web=60), a, b, 0, cut, ends, Q=Q, wounds=WN, pits=(1,) if a == 0 else ()); i = merge([i, keep(V.INNER)]) if a == 0 else i
        if a == 0: Q.add("tug", V.tug(), "steel"); Q.put("tug", 66.0, 6.4, HD + 0.03, 1.4); Q.put("f4f", 158.0, 3.0, HD + 0.03, 0.4); Q.put("f4f", 172.0, -5.0, HD + 0.03, -0.7)
        for k in Q.I: Q.I[k] = [e for e in Q.I[k] if a + 1 < L / 2 - e[2] < b - 1]
        Y.seated(Q, [h, i]); lay.rest(h.v[h.v[:, 1] < 6.5], sink, 1.0); h.v, i.v = lay(h.v), lay(i.v); out += [(n, h), (n.split("_")[0] + "_inside", i)]; TT.append(T); QQ += [(f"{e[0]}_{n[:3]}", *e[1:]) for e in Q.list()]
        if a == 0: print("lift", round(lay.lift, 2))
    Y.lost = None; up, lo = (0.4, 0.44, 0.44), (0.52, 0.53, 0.5); g = keep(Y.scraps(r, 22, 10, 240, (-28, 8), 700, 0.35, (1.4, 5.0), ("hull", "deck", "grey"), 0.8) + Y.scraps(r, 20, 20, 250, (28, 9), 740, 0.35, (1.2, 4.6), ("sup", "hull", "deck"), 0.8))
    from yardkit import Things as _T
    t = _T(L, lambda v: v, (0, 0, 0, 1)); b, _ = Y.tower(t, [(97, 109, 2.4, 0.0, 2.6, (0.85, 0.8, 1.6, 1.25), (0.85, 0.8, 1.6, 1.25)), (98, 107, 2.1, 2.6, 5.2, (0.85, 0.8, 1.6, 1.25), (0.85, 0.8, 1.6, 1.25))], 0.0, 160, r=r); b = keep(b); b.v -= [0, 0, zd(103)]; crumple(b, 0.35, 0.3, 77); b.R(0.25, 0.7, 0.35); b.T(-38, -b.v[:, 1].min() - 0.5, zd(118))
    a = warbird("f4f", up, lo, fold=True, mark="us"); crumple(a, 0.07, 0.6, 5); a.R(-0.5, 0, 0.18); a.T(-34, -a.v[:, 1].min() - 0.5, zd(66)); a.v = a.v; q = warbird("sbd", up, lo, mark="us", lost=("stbd", "glass")); crumple(q, 0.08, 0.6, 6); q.R(0.06, 2.0, 0.1); q.T(37, -q.v[:, 1].min() - 0.5, zd(92))
    out += [("debris_field", merge([g, b]), "loose")]; plain = [("aircraft", merge([a, q]), "artefact")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, plain, TT, QQ


def sail(K): return _sail(K, True)
