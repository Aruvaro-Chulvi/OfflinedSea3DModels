"""
HMAS Sydney: whole as in 1941, or as the wreck off Western Australia. Used by Q1031986_sydney.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck after the final report of the Finding Sydney Foundation (2008): the hull upright, the stern buckled, A turret wrecked, B turret without its roof, X and Y trained to
port, shell holes along the starboard side and the bridge; the bow, broken off by the torpedo, upside down (in truth some 450 m away; here beside the hull); boats, tubes, catapult and director in the debris. The rest and everything inside are
approximate. A war grave: nothing of her crew is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, broken_masts, tubes_
from meshkit import cyl
from warkit import catapult, floatplane, crane, rangefinder
from wreckkit import refine

L, B, SH, WL = 171.4, 17.3, 9.2, 5.9; NEW, OLD = colours((0.45, 0.48, 0.5)); FC = SH + 2.3; BK = 29.0; G6 = dict(n=2, gap=1.07, ln=7.4, bore=0.076, w=2.9, l=7.0, h=2.4, hood=False); D1, D2, D3, D4 = FC + 2.4, FC + 4.8, FC + 7.2, FC + 9.5


def extra(Y, T):
    C = Y.C
    if not Y.NEW: return []
    return [catapult(C, 15.0, 1.4, 1.0, 1.2).R(0, 0.6, 0).T(0, FC, Y.zd(84.5)), floatplane(C, 13.0, 10.4, twin=False, biplane=True).R(0, 0.6, 0).T(0, FC + 2.3, Y.zd(84.5)), crane(C, 8.0, 11.0, 0.7).R(0, 0.5, 0).T(6.2, FC, Y.zd(78.0))]


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5, 8, 14], [8.6, 5.4, 3.8, 2.4, 0.0]), rise=(0.84, 0.97, 5.0), ent=(76, 60), entp=(1.1, 0.76), enty=(2.0, 10.4), run=(0.62, 2.0, 0.42, 0.44), runy=(3.2, 7.4), bilge=(2.5, 1.4), full=(1.8, 7.0), end=6.0, rows=[0, 1.3, 2.6, 3.9, 5.2, 6.5, 7.8, 9.2, 11.5, 13.4], plate=6.2).plan(
    steps=[(0, 110.0, 2.3)], rise_=(1.6, 0.3), belt=(56, 124, 3.8, 7.2), decks=(7.0, 4.8), turrets=[dict(d=35.5, r=2.7, up=0.4, gun=G6), dict(d=45.0, r=2.7, up=2.8, gun=G6), dict(d=128.0, r=2.7, up=2.8, yaw=math.pi, gun=G6), dict(d=137.5, r=2.7, up=0.4, yaw=math.pi, gun=G6)], ports=[(10.2, 9, 50, 2.6), (10.0, 56, 108, 2.8), (7.9, 112, 164, 2.6), (7.9, 9, 52, 2.8)],
    houses=[(41.5, 69, 4.2, FC, D1), (51, 66, 4.0, D1, D2, "few"), (52, 64.5, 3.8, D2, D3, "bridge"), (54, 63, 3.0, D3, D4, "bridge"), (92, 109.4, 3.6, FC, D1, "few"), (111, 131.6, 3.4, SH, SH + 2.4, "few"), (112, 122, 2.8, SH + 2.4, SH + 4.7, "few")], funnels=[(73.0, FC, 1.8, 2.9, 12.8), (97.5, D1, 1.7, 2.3, 9.8)],
    masts=[dict(d=65.0, y=D2, top=41.0, r=0.38, legs=(3.6, 2.6, 28.0), yard=(35.0, 4.4), head=(107.0, 37.0)), dict(d=107.0, y=D1, top=37.0, r=0.36, legs=(3.0, 2.2, 25.0), yard=(32.0, 3.4))], directors=[(58.5, D4, 1.6, 1.9, 2.4), (116.0, SH + 4.7, 1.5, 1.8, 2.2)], lamps=[(103.0, 2.4, D1 + 1.6)], boats=[(77.0, 5.8, FC, 0.8), (91.0, 5.0, FC, 0.75)],
    guns=[("twin4", d, 6.4, FC, 1.55) for d in (95.0, 103.5)] + [("tub", 116.5, 6.0, SH, 1.57), ("m20", 69.0, 4.4, D1, 1.4)], made={"tub": tubes_}, screws=[(146.0, 5.2, 2.1, 1.6), (154.0, 2.6, 2.3, 1.6)], rudders=[(161.0, 0.0, 0.7, 4.9, 4.2)], anchor=9.0, capstan=20.0, vents=((29.6, 3.0), (145.0, 4.0), (156.0, 3.0)), extra=extra, boilers=[(d, x) for d in (68, 94) for x in (-3.0, 3.0)], boiler=(4.6, 4.4, 5.0), turbines=[(80, -3.0), (80, 3.0), (106, -3.0), (106, 3.0)], frame=10.5)


def debris(r):
    C = Y.C; zd = Y.zd; f = lambda x, d, a, h: refine(cyl(1.7, 1.8, h, C["fun"], seg=20, caps=False), 1.6).S(1, 1, 0.55).R(math.pi / 2, 0, 0).R(0, a, 0).T(x, 0.75, zd(d))
    return [tubes_(C).R(0.08, 0.7, 0.25).T(-19.0, 0.1, zd(46.0)), catapult(C, 15.0, 1.4, 1.0, 0.6).R(0.0, 1.0, 0.12).T(-20.0, 0.0, zd(72.0)), rangefinder(C, 1.6, 1.9, 2.4, 0.4).R(0.5, 0.4, 0.3).T(17.0, 0.0, zd(40.0)), refine(cyl(0.38, 0.2, 20.0, C["grey"], seg=10), 3).R(math.pi / 2, 0, 0).R(0, 0.8, 0).T(18.0, 0.35, zd(58.0)), f(16.0, 88, 0.5, 9.0), f(-17.0, 104, 2.4, 7.0)]


def wreck():
    T = Y.p["turrets"]; tilt = dict(turrets=[T[0] | dict(yaw=0.3), T[1] | dict(yaw=-0.4), T[2] | dict(yaw=math.pi / 2), T[3] | dict(yaw=math.pi / 2 + 0.2)], wells=((113.0, 114.6, 1.0),))
    H = [(d, -7.8, y, u, 2.4, h) for d, y, u, h in ((60.0, 8.4, 1.6, 1.2), (68.0, 6.4, 1.2, 0.9), (76.0, 9.6, 1.9, 1.2), (86.0, 7.4, 1.4, 1.1), (99.0, 9.4, 1.7, 1.2), (112.0, 7.4, 1.5, 1.1), (122.0, 6.0, 1.2, 1.0))] + [(82.0, 7.8, 8.6, 2.0, 2.6, 1.5), (45.0, 0.0, 16.3, 3.2, 2.6, 0.9), (36.0, 1.0, 14.0, 3.0, 2.6, 1.0), (156.0, 0.0, 9.4, 3.0, 4.0, 1.2)]
    return Y.lie([dict(name="hull_section", a=BK, roll=-3.0, sink=2.0, trim=0.004, lie=0, holes=H, rough=0.2, stump=broken_masts(L, (0, 69.0, 21.0), (69.0, 80.0, 14.4), (80.0, 110, 15.6), (110, 175, 16.4)), p=tilt), dict(name="bow_section", b=BK - 1, roll=178.0, sink=1.4, yaw=40.0, to=(27.0, 8.0), holes=[(18.0, 3.0, 4.0, 1.8, 3.0, 1.6)], rough=0.2)], seed=1941, scraps=110, debris=debris, spread=(20.0, 11.0))


def sail(K): return Y.sail_(K)
