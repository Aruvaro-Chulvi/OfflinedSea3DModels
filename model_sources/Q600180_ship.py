"""
USS Indianapolis (CA-35): whole as in 1945, or as the wreck of the Philippine Sea. Used by Q600180_uss_indianapolis.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings; her dazzle pattern is not drawn. The wreck: the pictures released show what lies there, not how it lies: that the hull is upright, the bow torn off and laid beside it (in truth
it lies far away), the damage and everything inside are approximate. A war grave: nothing of the crew is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, broken_masts, fallen_turret
from meshkit import box, cyl
from warkit import catapult, floatplane, crane
from wreckkit import refine

L, B, SH, WL = 185.9, 20.1, 10.4, 6.6; NEW, OLD = colours((0.42, 0.46, 0.5)); FC = SH + 2.4; BK = 34.0; G8 = dict(n=3, gap=1.17, ln=11.2, bore=0.1015, w=3.9, l=9.4, h=2.6)
D1, D2, D3, D4 = FC + 2.4, FC + 4.8, FC + 7.2, FC + 9.6


def extra(Y, T):
    C = Y.C; z = Y.zd; P = [catapult(C, 17.0, 1.4, 1.0, 1.0).R(0, s * 0.35 + (math.pi if s < 0 else 0), 0).T(s * 6.4, FC, z(95.0)) for s in (-1, 1)]
    if Y.NEW: P += [floatplane(C, 11.0, 9.6, twin=False, biplane=True).R(0, 0.35, 0).T(6.4, FC + 2.2, z(95.0))] + [crane(C, 8.5, 11.0, 0.8).R(0, s * 0.6, 0).T(s * 7.0, FC, z(101.5)) for s in (-1, 1)]
    return P


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5, 9, 16], [8.6, 5.6, 4.2, 2.4, 0.0]), rise=(0.84, 0.97, 5.4), ent=(82, 66), entp=(1.1, 0.76), enty=(2.0, 11.6), run=(0.62, 2.0, 0.4, 0.42), runy=(3.4, 8.2), bilge=(2.8, 1.5), full=(1.8, 7.5), end=7.0, rows=[0, 1.4, 2.8, 4.2, 5.7, 7.2, 8.8, 10.4, 12.8, 15.4], plate=6.4).plan(
    steps=[(0, 118.0, 2.4)], rise_=(1.8, 0.3), decks=(8.0, 5.6), turrets=[dict(d=45.0, r=3.4, up=0.5, gun=G8), dict(d=56.0, r=3.4, up=2.9, gun=G8), dict(d=144.0, r=3.4, up=0.6, yaw=math.pi, gun=G8)], ports=[(11.4, 9, 40, 2.6), (11.2, 62, 116, 2.8), (8.8, 120, 178, 2.7), (8.8, 9, 60, 2.8)],
    houses=[(61, 82, 5.0, FC, D1), (62, 76, 4.4, D1, D2, "few"), (62.5, 75, 4.0, D2, D3, "bridge"), (64, 73, 3.0, D3, D4, "bridge"), (102, 117.6, 6.6, FC, D2 + 0.4, "few"), (119, 134, 4.8, SH, SH + 2.4), (121, 132, 3.6, SH + 2.4, SH + 4.8, "few")], funnels=[(86.0, FC, 2.1, 3.3, 14.6, 0.6), (108.0, D2 + 0.4, 2.0, 2.7, 9.6, 0.4)],
    masts=[dict(d=77.5, y=D1, top=46.0, r=0.42, legs=(4.0, 3.2, 31.0), tops=((31.0, 1.7),), yard=(41.0, 4.6), head=(120.0, 38.0)), dict(d=120.0, y=SH + 2.4, top=38.0, r=0.36, yard=(33.0, 3.4))], directors=[(68.5, D4, 1.6, 1.8, 2.7), (126.0, SH + 4.8, 1.6, 1.8, 2.7)], lamps=[(90.5, 2.4, FC + 7.0), (112.0, 4.0, D2 + 1.6)], boats=[(113.0, 4.6, D2 + 0.45, 0.8)],
    guns=[("us525", d, 8.0, FC, 1.55) for d in (68.0, 77.0, 105.0, 113.0)] + [("q40", 60.0, 5.6, D1, 1.3), ("q40", 92.0 - 8, 5.0, D1 + 0.6, 1.5), ("q40", 129.0, 5.4, SH + 2.4, 1.6), ("q40", 177.0, 0.0, SH, math.pi), ("o20", 100.0, 8.4, FC, 1.6), ("o20", 152.0, 7.4, SH, 1.6), ("o20", 157.0, 7.0, SH, 1.6)],
    screws=[(158.0, 6.2, 2.2, 1.8), (168.0, 3.0, 2.5, 1.8)], rudders=[(175.6, 0.0, 0.7, 5.4, 4.6)], anchor=9.5, capstan=23.0, vents=((38.0, 3.4), (151.0, 4.4), (165.0, 3.4)), extra=extra, boilers=[(d, x) for d in (76, 84, 100, 108) for x in (-3.8, 3.8)], boiler=(5.0, 4.6, 5.0), turbines=[(92, -3.8), (92, 3.8), (117, -3.8), (117, 3.8)], frame=11.0)


def debris(r):
    C = Y.C; zd = Y.zd; f = lambda x, d, a, h: refine(cyl(2.1, 2.2, h, C["fun"], seg=22, caps=False), 1.6).S(1, 1, 0.55).R(math.pi / 2, 0, 0).R(0, a, 0).T(x, 0.95, zd(d))
    return [f(-19.0, 92, 0.5, 10.0), f(20.0, 112, 2.0, 8.0), floatplane(C, 11.0, 9.6, twin=False).R(0.05, 1.1, 0.35).T(19.0, 1.2, zd(74.0)), refine(box(2.4, 1.1, 1.3, C["grey"]), 1.4).R(0.1, 0.4, 0.05).T(-15.5, -0.1, zd(70.0)), refine(cyl(0.4, 0.2, 21.0, C["grey"], seg=10), 3).R(math.pi / 2, 0, 0).R(0, 2.7, 0).T(-17.0, 0.35, zd(122.0))]


def wreck():
    main = dict(turrets=[Y.p["turrets"][0] | dict(yaw=0.12), Y.p["turrets"][1] | dict(yaw=-0.5), Y.p["turrets"][2] | dict(yaw=math.pi + 0.35)], wells=((111.0, 113.0, 1.4), (149.0, 151.0, 1.2)))
    H = [(80.0, -9.0, 5.0, 6.0, 5.0, 3.6), (96.0, -9.6, 9.0, 3.0, 3.0, 2.0), (133.0, 8.0, 7.0, 2.2, 3.0, 1.6), (104.0, 2.0, 12.6, 3.4, 4.0, 1.4)]
    return Y.lie([dict(name="hull_section", a=BK, roll=4.0, sink=3.0, trim=0.006, lie=0, holes=H, rough=0.1, stump=broken_masts(L, (0, 77.0, 24.0), (77.0, 94.0, 19.0), (94.0, 118, 20.0), (118, 190, 18.0)), p=main), dict(name="bow_section", b=BK - 1, roll=-68.0, sink=1.6, yaw=38.0, to=(-31.0, -6.0), lie=0, holes=[(20.0, 4.0, 6.0, 2.6, 4.0, 2.4)], rough=0.3)], seed=1945, scraps=90, debris=debris, spread=(20.0, 10.0))


def sail(K): return Y.sail_(K)
