"""
USS Samuel B. Roberts (DE-413): whole as in 1944, or as the wreck off Samar. Used by Q787851_uss_samuel_b_roberts.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the published dimensions and photographs of the John C. Butler class, not drawings; her camouflage pattern is not drawn. The wreck after the published accounts of the dives of 2022: in two pieces on a slope, some ten metres apart, the
stern badly battered, the mast fallen, the fore part with its gun and its bridge. Where each shell struck and everything inside are approximate. A war grave: nothing of the crew is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, broken_masts, tubes_

L, B, SH, WL = 93.3, 11.2, 6.0, 3.6; NEW, OLD = colours((0.4, 0.44, 0.49)); G5 = dict(n=1, gap=0, ln=4.6, bore=0.0635, w=1.85, l=4.4, h=2.7, hood=False); D1, D2, D3 = SH + 2.3, SH + 4.5, SH + 6.7; BK = 58.5


def extra(Y, T): return [m for s in (-1, 1) for m in Y.name("413", 7.4, lambda d: float(Y.deck(d)) - 2.7, 1.6, s, (0.86, 0.86, 0.84) if Y.NEW else (0.66, 0.65, 0.6), 0.07, 0.17)]


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.0, 3.4, 6, 10], [5.6, 3.7, 2.4, 1.3, 0.0]), rise=(0.86, 0.97, 3.0), ent=(44, 34), entp=(1.1, 0.78), enty=(1.4, 7.0), run=(0.62, 2.0, 0.5, 0.5), runy=(2.0, 4.8), bilge=(1.9, 1.3), full=(1.8, 5.0), end=4.6, rows=[0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.6], plate=5.2).plan(
    rise_=(2.5, 0.0), decks=(4.0,), turrets=[dict(d=18.5, r=1.7, up=0.3, gun=G5), dict(d=78.0, r=1.7, up=0.3, yaw=math.pi, gun=G5)], ports=[(4.9, 9, 26, 2.6), (4.8, 68, 86, 2.7)],
    houses=[(23.0, 43.0, 2.9, SH, D1), (27.0, 38.0, 2.6, D1, D2, "few"), (28.4, 36.6, 2.4, D2, D3, "bridge"), (46.0, 71.0, 2.2, SH, D1, "few")], funnels=[(45.4, D1 - 0.1, 1.25, 2.0, 6.6, 0.4)], masts=[dict(d=37.6, y=D2, top=26.5, r=0.24, yard=(21.6, 2.8), head=(72.0, 10.4))],
    directors=[(33.2, D3, 1.1, 1.7, 1.4)], lamps=[(56.6, 1.5, D1 + 2.2)], boats=[(41.4, 4.2, SH, 0.6)], guns=[("tub", 52.0, 0.0, D1, 1.57), ("d25", 24.6, 0.0, D1 + 0.3, 0.0), ("d25", 69.0, 0.0, D1 + 0.4, math.pi), ("o20", 34.0, 3.6, D1, 1.5), ("o20", 39.6, 3.4, D1, 1.5), ("o20", 60.0, 4.4, SH, 1.5), ("o20", 64.0, 4.4, SH, 1.5)], made={"tub": lambda C: tubes_(C, 3)},
    screws=[(82.6, 2.4, 1.4, 1.35)], rudders=[(87.0, 1.3, 0.6, 3.2, 2.2)], anchor=5.4, capstan=11.0, vents=((14.0, 1.7), (72.6, 2.4)), extra=extra, boilers=[(d, 0) for d in (39, 53)], boiler=(4.8, 3.5, 4.8), turbines=[(46, -1.7), (59.5, 1.7)], frame=7.0)

Y.GL = Y.GL | {"4": "0,1,0,.42 0,.42,1,.42 .8,1,.8,0", "1": "0.5,1,.5,0 .28,.82,.5,1", "3": "0,1,.8,1 .8,1,1,.8 1,.8,1,.62 1,.62,.6,.52 .6,.52,1,.4 1,.4,1,.18 1,.18,.8,0 .8,0,0,0"}


def wreck():
    T = Y.p["turrets"]; fore = dict(turrets=[T[0] | dict(yaw=0.5), T[1] | dict(yaw=math.pi - 0.5)], wells=((14.0, 15.2, 0.8),))
    H = [(d, x, y, u, 2.0, h) for d, x, y, u, h in ((15.0, 3.6, 5.6, 0.9, 0.7), (24.0, -4.6, 4.6, 1.1, 0.8), (31.0, 5.2, 5.0, 1.4, 1.0), (38.0, 5.6, 3.0, 2.0, 1.4), (44.0, -5.6, 4.8, 1.6, 1.1), (50.0, -5.6, 3.0, 2.2, 1.6), (54.0, 5.6, 4.6, 1.5, 1.1))]
    cut = broken_masts(L, (0, 36.8, 15.6), (36.8, 44.0, 12.6), (44.0, 47.4, 11.6), (47.4, 100, 10.8))
    return Y.lie([dict(name="hull_section", b=BK, roll=-6.0, sink=1.2, trim=0.03, lie=0, holes=H, rough=0.4, stump=cut, p=fore), dict(name="stern_section", a=BK + 2, roll=24.0, sink=1.3, yaw=-28.0, to=(-9.0, -11.0), lie=2, holes=[(66.0, 4.0, 3.6, 3.4, 5.0, 2.2), (72.0, -4.6, 4.0, 3.0, 4.0, 2.0), (85.0, 3.0, 4.0, 2.4, 4.0, 1.7)], rough=1.1, stump=cut)], seed=413, scraps=80, spread=(14.0, 8.0))


def sail(K): return Y.sail_(K)
