"""
USS Johnston (DD-557): whole as in 1944, or as the wreck off Samar. Used by Q5229080_uss_johnston.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the published dimensions and photographs of the Fletcher class, not drawings; her camouflage pattern is not drawn. The wreck after the accounts of the dives of 2021: the forward two thirds upright and whole, full of shell holes, the
number 557 on the bow; the after third broken up (in truth higher on the slope; here beside her). Where each shell struck, the shape of the after part and everything inside are approximate. A war grave: nothing of the crew is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, broken_masts, tubes_

L, B, SH, WL = 114.8, 12.0, 6.8, 4.2; NEW, OLD = colours((0.4, 0.44, 0.49)); G5 = dict(n=1, gap=0, ln=4.6, bore=0.0635, w=1.85, l=4.4, h=2.7, hood=False); D1, D2, D3 = SH + 2.4, SH + 4.7, SH + 7.0; BK = 76.0


def extra(Y, T): return [m for s in (-1, 1) for m in Y.name("557", 9.0, lambda d: float(Y.deck(d)) - 3.0, 1.9, s, (0.86, 0.86, 0.84) if Y.NEW else (0.66, 0.65, 0.6), 0.07, 0.17)]


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 4, 7, 11], [6.0, 4.0, 2.6, 1.4, 0.0]), rise=(0.86, 0.97, 3.6), ent=(54, 42), entp=(1.1, 0.78), enty=(1.6, 8.0), run=(0.62, 2.0, 0.5, 0.5), runy=(2.4, 5.4), bilge=(1.9, 1.3), full=(1.8, 5.0), end=5.0, rows=[0, 1.1, 2.2, 3.4, 4.6, 5.7, 6.8, 9.4], plate=5.6).plan(
    rise_=(2.6, 0.0), decks=(4.5,), turrets=[dict(d=21.0, r=1.7, up=0.3, gun=G5), dict(d=29.0, r=1.7, up=2.6, gun=G5), dict(d=71.5, r=1.7, up=2.6, yaw=math.pi, gun=G5), dict(d=84.0, r=1.7, up=2.6, yaw=math.pi, gun=G5), dict(d=92.0, r=1.7, up=0.3, yaw=math.pi, gun=G5)], ports=[(5.5, 10, 34, 2.4), (5.4, 84, 108, 2.5)],
    houses=[(26.5, 43, 3.0, SH, D1), (32.5, 41.5, 2.7, D1, D2, "few"), (33.4, 41, 2.6, D2, D3, "bridge"), (44, 66, 2.3, SH, D1, "few"), (68.6, 88, 2.6, SH, D1, "few")], funnels=[(46.5, D1, 1.2, 1.9, 8.4, 0.9), (59.5, D1, 1.2, 1.9, 8.4, 0.9)], masts=[dict(d=42.2, y=D2, top=30.0, r=0.26, yard=(25.0, 3.2), head=(88.0, 12.0))],
    directors=[(36.4, D3, 1.3, 1.9, 1.7)], lamps=[(63.4, 1.6, D1 + 2.6)], boats=[(48.0, 4.6, SH, 0.6)], guns=[("tub", 53.0, 0.0, D1, 1.57), ("tub", 65.0, 0.0, D1, 1.45), ("d25", 43.4, 2.4, D1, 1.4), ("d25", 78.4, 0.0, D1 + 0.5, math.pi), ("o20", 39.0, 4.7, SH, 1.5), ("o20", 45.0, 4.8, SH, 1.5), ("o20", 74.0, 4.6, SH, 1.5)], made={"tub": lambda C: tubes_(C, 5)},
    screws=[(102.0, 3.0, 1.6, 1.6)], rudders=[(107.4, 0.0, 0.5, 3.6, 3.0)], anchor=6.0, capstan=13.0, vents=((17.0, 1.8), (98.0, 2.6)), extra=extra, boilers=[(d, 0) for d in (42, 55)], boiler=(5.4, 3.9, 5.4), turbines=[(49, -1.9), (49, 1.9), (62, -1.9), (62, 1.9)], frame=8.0)

Y.GL = Y.GL | {"5": "1,1,0,1 0,1,0,.55 0,.55,.8,.55 .8,.55,1,.4 1,.4,1,.15 1,.15,.8,0 .8,0,0,0", "7": "0,1,1,1 1,1,.35,0"}

def wreck():
    T = Y.p["turrets"]; fore = dict(turrets=[T[0] | dict(yaw=-0.35), T[1] | dict(yaw=-0.9), T[2] | dict(yaw=math.pi + 0.7)] + T[3:], wells=((15.0, 16.2, 0.8),))
    H = [(d, x, y, u, 2.0, h) for d, x, y, u, h in ((18.0, 4.0, 6.4, 0.9, 0.7), (31.0, -5.0, 5.0, 1.1, 0.8), (38.0, 5.6, 5.6, 1.4, 1.0), (47.0, -6.0, 4.6, 1.8, 1.2), (52.0, 6.0, 5.4, 1.2, 0.9), (58.0, 6.0, 3.2, 2.2, 1.6), (64.0, -6.0, 5.4, 1.5, 1.0), (70.0, 5.8, 5.0, 1.8, 1.1), (25.0, 4.6, 4.4, 0.9, 0.8))]
    cut = broken_masts(L, (0, 41.0, 17.5), (41.0, 52.0, 14.5), (52.0, 120, 12.0))
    return Y.lie([dict(name="hull_section", b=BK, roll=-3.0, sink=1.4, trim=0.01, lie=0, holes=H, rough=0.2, stump=cut, p=fore), dict(name="stern_section", a=BK + 2, roll=52.0, sink=1.2, yaw=42.0, to=(20.0, -10.0), lie=2, holes=[(88.0, -4.0, 4.0, 3.6, 5.0, 2.6), (100.0, 4.0, 4.0, 2.4, 4.0, 1.8)], rough=0.9, stump=cut)], seed=557, scraps=90, spread=(15.0, 9.0))


def sail(K): return Y.sail_(K)
