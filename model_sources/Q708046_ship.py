"""
Kormoran: whole as in 1941, disguised as a merchant ship, or as the wreck off Western Australia. Used by Q708046_kormoran.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings; her guns are hidden, as the disguise meant, and her colours are supposed. The wreck after the final report of the Finding Sydney Foundation (2008): the forward part upright, with
the gun of the forecastle behind its flap and another in the second hold trained aft to starboard; two large pieces of what is perhaps the after hull and the stern (in truth 1.4 and 2 km away; here beside it). What those pieces are, how they
lie and everything inside are approximate. A war grave: nothing of the crews is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, shielded, broken_masts
from meshkit import box, tube
from wreckkit import refine

L, B, SH, WL = 164.0, 20.2, 12.4, 8.2; NEW, OLD = colours((0.15, 0.16, 0.17), (0.72, 0.68, 0.56), fun=(0.2, 0.2, 0.21)); NEW["in"] = (0.7, 0.69, 0.62); FC = SH + 2.6; HOLDS = ((28.0, 36.0, 2.9), (43.0, 53.0, 3.2), (57.0, 65.0, 3.0), (101.0, 110.0, 3.2), (117.0, 126.0, 3.2), (133.0, 141.0, 2.9)); D1, D2, D3 = SH + 2.5, SH + 5.0, SH + 7.5


def extra(Y, T):
    C = Y.C; zd = Y.zd; P = []; s_ = C["grey"]
    for u, v, w in HOLDS:
        P += [refine(box(0.16, 1.0, v - u + 0.3, s_), 1.6).T(e * (w + 0.1), SH - 0.03, zd((u + v) / 2)) for e in (-1, 1)] + [refine(box(2 * w + 0.3, 1.0, 0.16, s_), 1.6).T(0, SH - 0.03, zd(q)) for q in (u - 0.1, v + 0.1)]
        if Y.NEW: P.append(refine(box(2 * w + 0.4, 0.14, v - u + 0.4, (0.42, 0.4, 0.33)), 2).T(0, SH + 0.97, zd((u + v) / 2)))
    for d, ds in ((39.5, (-1, 1)), (55.0, (1,)), (113.5, (-1, 1)), (129.5, (-1, 1))):
        for e in (-1, 1):
            P.append(refine(tube([(e * 3.4, SH, zd(d)), (e * 3.4, SH + 11.0, zd(d))], 0.4, C["sup"], seg=10), 2.4))
            for o in ds: P.append(refine(tube([(e * 3.4, SH + 2.0, zd(d) - o * 0.5), (e * 2.6, SH + 5.6, zd(d) - o * 11.0)], 0.17, C["sup"], seg=7), 2.6)); P += [tube([(e * 3.4, SH + 10.8, zd(d)), (e * 2.6, SH + 5.6, zd(d) - o * 11.0)], 0.03, C["black"], seg=3)] if Y.NEW else []
    return P


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5, 10, 16], [7.4, 4.4, 3.4, 2.0, 0.0]), rise=(0.86, 0.97, 7.0), ent=(48, 34), entp=(0.95, 0.68), enty=(2.0, 13.0), run=(0.7, 2.1, 0.4, 0.42), runy=(3.4, 9.6), bilge=(2.6, 1.3), full=(1.8, 6.0), end=7.0, rows=[0, 1.5, 3.1, 4.7, 6.3, 7.9, 9.4, 10.9, 12.4, 15.0], plate=6.6).plan(
    steps=[(0, 24.0, 2.6), (147.0, 172.0, 2.4)], rise_=(1.2, 0.4), decks=(9.8, 7.0), ports=[(13.5, 7, 22, 2.6), (11.2, 68, 98, 2.6), (13.4, 150, 160, 2.6)], houses=[(68, 98, 8.8, SH, D1), (69, 95, 7.6, D1, D2), (70, 82, 7.0, D2, D3, "bridge"), (71, 78, 5.0, D3, D3 + 2.4, "bridge")], funnels=[(89.0, D2, 2.3, 3.0, 8.6)],
    masts=[dict(d=39.5, y=SH, top=36.0, r=0.42, tops=((24.0, 1.0),), head=(129.5, 34.0)), dict(d=129.5, y=SH, top=34.0, r=0.42), dict(d=79.6, y=D3, top=31.0, r=0.2)], boats=[(74.0 + 11, 7.6, D2, 1.0), (93.0, 7.6, D2, 0.95)], guns=[], made={"case": shielded, "aa": lambda C: __import__("warkit").mount(C, "m20", 0.4)}, screws=[(152.0, 3.4, 2.6, 2.3)], rudders=[(158.0, 0.0, 0.8, 7.0, 4.4)],
    anchor=9.0, capstan=17.0, vents=((38.0, 6.0), (66.0, 7.0), (112.0, 6.4)), extra=extra, boilers=(), turbines=[(80, -4.2), (80, 4.2), (91, -4.2), (91, 4.2)], frame=14.0)


def wreck():
    fore = dict(wells=HOLDS, guns=[("case", 18.0, 5.2, SH + 0.05, 1.35), ("case", 48.0, 0.0, 9.9, -2.35), ("aa", 66.4, 7.0, SH + 1.4, 1.0)]); aft = dict(wells=HOLDS, guns=[("case", 121.0, 0.0, 9.9, 0.6)]); cut = broken_masts(L, (0, 38.0, 22.0), (38.0, 45.0, 23.5), (45.0, 82.0, 23.0), (82.0, 126.0, 21.0), (126, 170, 22.0))
    H = [(18.0, -8.6, 13.6, 3.0, 3.0, 1.25), (18.0, 8.6, 13.6, 2.8, 3.0, 1.2), (78.0, 9.4, 6.0, 3.0, 4.0, 2.6), (62.0, -9.6, 8.6, 2.2, 3.0, 1.6)]
    return Y.lie([dict(name="hull_section", b=92.0, roll=-2.0, sink=2.4, trim=0.004, lie=0, holes=H, rough=0.1, stump=cut, p=fore), dict(name="engineering_section", a=97.0, b=140.0, roll=16.0, sink=2.6, yaw=48.0, to=(17.0, -21.0), lie=0, holes=[(110.0, 8.0, 7.0, 5.0, 6.0, 4.0), (130.0, -8.0, 8.0, 4.0, 5.0, 3.0)], rough=0.6, stump=cut, p=aft), dict(name="stern_section", a=142.0, roll=78.0, sink=1.6, yaw=-60.0, to=(-28.0, -18.0), lie=2, holes=[(154.0, -5.0, 8.0, 2.4, 3.0, 2.0)], rough=0.3, stump=cut)], seed=1938, scraps=150, spread=(22.0, 13.0))


def sail(K): return Y.sail_(K)
