"""
The battleship Musashi: whole (sail) or as she lies in the Sibuyan Sea (wreck). Used by Q1127368_musashi.py; the ship itself is her sister's, in Q215010_ship.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the published accounts and pictures of the 2015 expedition: bow section upright, torn off before the barbette of turret No. 1, with torpedo holes low on it; stern
section upside down; between them only pieces, the turrets, the tower, the funnel, the catapults. How many pieces of the middle, their size, and every place and heading are
approximate, and the inside is a reconstruction. A war grave: nothing of her crew is shown.
"""
import math

import numpy as np

import Q215010_ship as A
from hullkit import Things
from meshkit import merge, tube, crumple, fbm, sstep
from wreckkit import refine
from yardkit import keep, screw
from warkit import Site, thin, stalk, catapult, P2

L, C, Y, C_NEW, UP, SH, zd, dist = A.L, A.C, A.Y, A.C_NEW, A.UP, A.SH, A.zd, A.dist
G_ = Site(290.0); BOW, STERN = 70.0, 208.0; h_ = math.radians(290)
BOWL = G_.lay(L, math.radians(8), 35.0, 290, 96.5 * math.sin(h_), 96.5 * math.cos(h_), 400, trim=-0.05, warp=0.16)
STL = G_.lay(L, math.pi + 0.06, 235.0, 95, 430, -160, 420, trim=0.03, warp=0.2)
# the pieces of the middle: from, to, east, north, heading, roll, how the silt lies, sink
MIDS = ((92, 122, 140, -60, 250, 1.35, 2, 3.0), (128, 158, 225, -175, 40, 3.0, 1, 2.0), (165, 196, 315, -70, 160, 0.2, 0, 4.0))
MIDL = [G_.lay(L, q, (a + b) / 2, h, e, n, 440 + 20 * i, trim=0.05 * (i - 1), warp=0.25) for i, (a, b, e, n, h, q, _, _) in enumerate(MIDS)]
M0, M1, M2 = MIDL; LAY = BOWL
HOLES = ((22.0, 6.5, 4.4, 3.2, -1), (41.0, 5.5, 5.4, 3.4, -1))                               # torpedo holes: d, y, half length, half height, side


def bow_cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.35, 41, 3) - 0.5; q = [(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.5 * n) * 3 for a, b, u, v, e in HOLES if e == s]; return np.max(q, 0) if q else np.full(len(p), -9.0)


def stern_cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.3, 47, 3) - 0.5; return (1 - ((d - 221) / 5.0) ** 2 - ((y - 7.5) / 3.0) ** 2 + 1.5 * n) * 3 if s > 0 else np.full(len(p), -9.0)


def mid_cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.16, 53, 3) - 0.5; return 4.0 * n - 1.1


def wreck():
    Y.mode(False); r = np.random.default_rng(1944); A.SPEC["cell"] = 5.6; A.SPEC["web"] = 32; A.SPEC["slim"] = 0.08; T = [Things(L, l, l.turn, A.OUT) for l in (BOWL, STL, *MIDL)]; out = []
    bh, bi = A.section(T[0], r, 0.0, BOW, 0, bow_cut, [(BOW, 1)]); BOWL.rest(bh.v, 3.6, 0.5); sh, si = A.section(T[1], r, STERN, L, 1, stern_cut, [(STERN, -1)], screws=((-1, 1), (1,))); STL.rest(sh.v, 2.2, 0.5)
    for n, h, i, l in (("bow", bh, bi, BOWL), ("stern", sh, si, STL)): h.v, i.v = l(h.v), l(i.v); out += [(n + "_section", h), (n + "_inside", i)]
    for k, ((a, b, *_, lie, sink), l) in enumerate(zip(MIDS, MIDL)):
        h, i = A.section(T[2 + k], r, a, b, lie, mid_cut, [(a, -1), (b, 1)])
        i.v[:, 0] *= 0.975; i.v[:, 1] = 7 + (i.v[:, 1] - 7) * 0.95
        for m in (h, i): crumple(m, 1.6, 0.1, 600 + k)
        crumple(h, 0.12, 0.3, 610 + k)
        T[2 + k].I.pop("porthole", None)                                                 # crushed plating: a port set on it would hang loose
        l.rest(h.v, sink, 0.5); h.v, i.v = l(h.v), l(i.v); out += [(f"middle_{k + 1}", h), (f"middle_{k + 1}_inside", i)]
    print("lift", [round(l.lift, 2) for l in (BOWL, STL, *MIDL)])
    tur = [G_.put(A.fallen(51, (0.1, 0.12, 0.08), 9.0, 0.05, sink=1.8), -60, -95, 160), G_.put(A.fallen(52, (0.05, 0.1, 0.2), 9.0, -0.07, tilt=0.3, sink=2.4), 95, -150, 70), G_.put(A.fallen(54, (0.1, 0.06, 0.1), 8.0, 0.05, sink=2.6, side=True), 360, -230, 210)]
    s1, s2 = (merge([A.sec_turret(splay=(0.1, 0.08, 0.1)), stalk(C, 3.7, 5.0, 61 + i)]) for i in (0, 1)); f = keep(Y.funnel(L / 2, 0, 3.3, 4.5, 12.0, 0, rot=0.3, seed=330, pipe=False)); f.v[:, 0] *= 0.55; crumple(f, 0.8, 0.2, 811); tw = A.tower(False); crumple(tw, 1.0, 0.2, 21)
    big = [G_.put(s1.R(0, 0, math.pi).T(0, 2.2, 0), 200, -20, 30), G_.put(s2.R(0, 0, 1.45).T(0, 3.9, 0), 270, -260, 300), G_.put(tw.R(P2 - 0.08, 0, 0).R(0, 0, 0.3).T(0, 3.6, 0), 180, -110, 120), G_.put(f.R(P2 - 0.1, 0, 0).T(0, 2.0, 0), 250, -100, 200),
           G_.put(catapult(C, 19.5).R(0, 0, 0.3), 395, -60, 30, 0.3), G_.put(catapult(C, 19.5).R(0, 0, 0.9), 410, -235, 140, 0.6), G_.put(screw(2.5, 3, C["brass"]).R(0.6, 0, 0.3), 484, -108, 300, 1.3), G_.put(A.after_tower().R(0, 0, 1.45).T(0, 3.0, 0), 330, -150, 60)]
    big += [G_.put(Y.mound(r, q, 700 + 60 * i, [], n=26), e, n, 0) for i, (e, n, q) in enumerate(((120, -140, 14), (205, -60, 13), (290, -190, 15), (350, -120, 11)))]
    spot = A.cloud(r, [(1, 140, -60, 26, 26), (1, 225, -175, 26, 26), (1, 315, -70, 26, 26), (1, 180, -110, 30, 26), (1, 290, -190, 26, 26), (1, 350, -120, 26, 26), (1, 430, -160, 34, 26), (1, 20, -10, 50, 40), (2, 210, -120, 150, 70)]); lit = keep(Y.litter(G_, r, spot, 115, 1000, 80))
    out += [("main_turrets", merge(tur)), ("debris_field", keep(big), "loose"), ("litter", lit, "loose")]
    for n, q, *_ in out: print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return thin(out, 0.07), T


def sail(K): return A.sail(K, sister=True)
