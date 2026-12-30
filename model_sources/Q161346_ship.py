"""
Blücher: whole as in 1940, or as the wreck of the Drøbak Sound. Used by Q161346_blucher.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck: upside down at some 90 m, with the holes of two torpedoes and of the shells on her port side. The exact angle, the size of the holes and everything
inside are approximate. A grave of several hundred men: nothing of them is shown. The emblems of the time are left out.
"""
import math

import numpy as np

from dreadkit import Capital, colours, tubes_
from meshkit import box
from warkit import catapult, floatplane
from wreckkit import refine

L, B, SH, WL = 203.2, 21.3, 12.4, 6.6; NEW, OLD = colours((0.52, 0.54, 0.55), (0.6, 0.62, 0.63)); G20 = dict(n=2, gap=1.08, ln=10.2, bore=0.1015, w=3.6, l=9.8, h=2.6, rf=4.4); G2 = G20 | dict(rf=None)
D1, D2, D3, D4 = SH + 2.6, SH + 5.0, SH + 7.4, SH + 9.8; D5 = D4 + 9.6


def extra(Y, T):
    C = Y.C; P = [refine(box(10.4, 4.0, 12.0, C["sup"]), 2.4).T(0, D1, Y.zd(127.0))]
    return P + ([catapult(C, 15.0, 1.4, 1.0, 1.0).R(0, math.pi / 2, 0).T(0, D1, Y.zd(117.0)), floatplane(C, 12.4, 11.0).R(0, math.pi / 2, 0).T(0, D1 + 2.2, Y.zd(117.0))] if Y.NEW else [])


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5.5, 10, 16], [10.0, 6.4, 4.6, 2.4, 0.0]), rise=(0.84, 0.97, 5.6), ent=(88, 70), entp=(1.1, 0.76), enty=(2.0, 12.4), run=(0.62, 2.0, 0.42, 0.42), runy=(3.4, 8.8), bilge=(3.0, 1.5), full=(1.8, 7.5), end=8.0, rows=[0, 1.4, 2.9, 4.4, 5.9, 7.4, 9.0, 10.6, 12.4, 15.6], plate=6.8).plan(
    rise_=(2.6, 0.7), belt=(44, 160, 4.8, 8.4), decks=(9.8, 7.3, 4.8), turrets=[dict(d=43.0, r=3.6, up=0.6, gun=G2), dict(d=54.5, r=3.6, up=3.3, gun=G20), dict(d=150.0, r=3.6, up=3.3, yaw=math.pi, gun=G20), dict(d=161.5, r=3.6, up=0.6, yaw=math.pi, gun=G2)], ports=[(11.2, 10, 40, 2.6), (10.8, 62, 144, 2.8), (10.8, 146, 194, 2.6), (8.8, 168, 190, 2.8)],
    houses=[(62, 144, 6.4, SH, D1), (64, 94, 4.8, D1, D2, "few"), (65, 91, 4.2, D2, D3, "bridge"), (75, 88, 3.4, D3, D4, "few"), (78, 85, 2.4, D4, D4 + 5.0, "few"), (77.5, 85.5, 2.8, D4 + 5.0, D4 + 7.3, "bridge"), (78.4, 84.6, 2.1, D4 + 7.3, D5, "few"), (134, 143, 3.6, D1, D2 + 2.0, "few")], funnels=[(103.0, D1, 2.7, 4.6, 15.4, 1.4)],
    masts=[dict(d=87.0, y=D4, top=50.0, r=0.3, yard=(42.0, 4.0), head=(139.0, 46.0)), dict(d=139.0, y=D2 + 2.0, top=46.0, r=0.4, yard=(36.0, 5.0))], conn=(66.0, D3, 1.9, 2.6), directors=[(81.5, D5, 2.0, 2.2, 5.0), (71.0, D3, 1.8, 2.0, 3.6), (137.0, D2 + 2.0, 1.8, 2.0, 3.6)], lamps=[(99.0, 3.8, D1 + 8.0)], boats=[(112.0, 7.4, D1, 0.95), (104.5, 5.6, D1, 0.8)],
    guns=[("twin105", d, x, D1, 1.35) for d, x in ((84.0, 8.0), (113.0 + 11, 8.6), (140.0, 7.6))] + [("twin37", 95.0, 6.0, D1, 1.2), ("twin37", 146.0, 4.0, D1, 1.6), ("tub", 98.0, 8.6, SH, 1.57), ("tub", 131.0, 8.6, SH, 1.57)], made={"tub": lambda C: tubes_(C, 3)}, screws=[(187.0, 5.4, 2.6, 2.0)], mid=(195.5, 2.4, 2.0), rudders=[(198.0, 0.0, 1.0, 6.0, 4.6)],
    anchor=9.0, capstan=22.0, vents=((33.0, 3.4), (170.0, 5.0), (180.0, 3.4)), extra=extra, boilers=[(d, x) for d in (80, 88, 96, 104) for x in (-4.2, 4.2)], turbines=[(118, -4.4), (118, 4.4), (130, 0)], frame=11.0)


def wreck():
    H = [(97.0, 10.0, 4.4, 5.6, 5.0, 3.6), (118.0, 10.0, 4.6, 5.0, 5.0, 3.4), (128.0, 10.6, 9.6, 2.6, 2.4, 1.6), (76.0, 10.6, 9.2, 2.2, 2.4, 1.5), (150.0, -6.0, 2.0, 2.8, 3.4, 2.2)]
    return Y.lie([dict(name="hull", roll=172.0, sink=1.8, trim=0.004, holes=H, rough=0.05)], seed=1940, scraps=60)


def sail(K): return Y.sail_(K)
