"""
HMS Hampshire: whole as in 1916, or as the wreck off Marwick Head. Used by Q1060785_hms_hampshire.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck after the published surveys: upside down, torn by the mine forward, her stern shattered, the rudder on the seabed, one bronze screw still in place, a wide
field of debris. The exact angle, the size of the damage and everything inside are approximate. A war grave: nothing of those who died is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, casemate, fallen_turret
from warkit import boiler
from wreckkit import refine
from meshkit import cyl

L, B, SH, WL = 144.3, 20.9, 12.0, 7.4; NEW, OLD = colours((0.4, 0.42, 0.44)); FC = SH + 2.4
G75 = dict(n=1, gap=0, ln=7.6, bore=0.095, w=2.9, l=7.2, h=2.3, hood=False); C6 = dict(ln=5.0, bore=0.076, r=1.3)
Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4.5, 8, 15], [6.0, 2.0, 0.0, 1.6, 2.4]), rise=(0.85, 0.97, 6.4), ent=(58, 42), entp=(1.0, 0.72), enty=(2.0, 11.0), run=(0.66, 2.1, 0.42, 0.4), runy=(3.4, 9.0), bilge=(3.0, 1.5), full=(1.8, 7.0), end=8.0, rows=[0, 1.4, 2.9, 4.4, 5.9, 7.4, 9.0, 10.6, 12.2, 14.6], plate=6.0).plan(
    steps=[(0, 34.0, 2.4)], rise_=(0.8, 0.2), belt=(8, 104, 5.2, 9.0), decks=(9.4, 7.0, 4.6), turrets=[dict(d=26.0, r=2.9, up=0.5, gun=G75), dict(d=43.0, x=7.2, r=2.8, up=0.6, gun=G75), dict(d=43.0, x=-7.2, r=2.8, up=0.6, gun=G75), dict(d=118.0, r=2.9, up=0.5, yaw=math.pi, gun=G75)], cases=[(50.5, SH - 0.1, 0.2, C6), (50.5, SH - 2.6, 0.2, C6), (102.0, SH - 0.1, -0.2, C6)],
    ports=[(10.0, 8, 47, 2.5), (10.0, 54, 99, 2.7), (10.0, 105, 138, 2.5), (12.6, 9, 32, 2.6)], houses=[(35, 41.5, 4.4, SH, SH + 2.4, "few"), (35.5, 41, 3.8, SH + 2.4, SH + 4.8, "bridge"), (36, 40.6, 3.2, SH + 4.8, SH + 7.1, "bridge"), (47, 98, 3.6, SH, SH + 2.3, "few"), (103.5, 112, 3.6, SH, SH + 2.4)],
    funnels=[(d, SH + 2.1, 1.55, 2.0, 14.2) for d in (54.5, 65.5, 76.5, 87.5)], masts=[dict(d=42.6, y=SH, top=43.0, r=0.42, tops=((25.0, 1.5),), yard=(33.0, 5.0), head=(107.0, 43.0)), dict(d=107.0, y=SH + 2.4, top=43.0, r=0.4, tops=((25.0, 1.5),), yard=(33.0, 4.5))], conn=(34.2, FC, 1.7, 2.6), lamps=[(38.5, 2.8, SH + 7.1), (98.5, 2.4, SH + 2.3)],
    boats=[(60.0, 5.6, SH, 0.85), (71.0, 5.6, SH, 0.85), (82.0, 5.6, SH, 0.75)], guns=[("p12", d, 8.4, SH, 1.45) for d in (57.0, 68.0, 79.0, 90.0)] + [("p3", 115.0, 0.0, SH + 2.4 - 2.4, 3.14)], made={"p12": lambda C: __import__("yardkit").gun(C, 3.4, 0.038, 0.15), "p3": lambda C: __import__("yardkit").gun(C, 2.4, 0.038, 0.6)},
    screws=[(133.0, 4.2, 2.6, 2.2)], rudders=[(138.4, 0.0, 0.8, 5.8, 4.6)], fin=(122.0, 138.0, 4.0), anchor=9.0, capstan=17.0, vents=((21.0, 2.8), (100.0, 5.0), (126.0, 3.0)), boilers=[(d, x) for d in (55, 62, 69, 76, 83) for x in (-4.6, 0, 4.6)], boiler=(4.4, 4.0, 4.8), turbines=[(96, -3.8), (96, 3.8)], frame=11.0)


def debris(r):
    C = Y.C; ru = Y.rudder(L / 2, 0, 5.0, 4.6, t=0.28)[0]; P = [ru.R(0, 0, 1.5).R(0, 0.6, 0).T(9.0, 0.35, Y.zd(146)), fallen_turret(Y, 0, -15.0, Y.zd(20), 0.8, 2.7, 4.5), fallen_turret(Y, 3, 13.0, Y.zd(120), 2.6, 2.5, 4.5)]
    P += [casemate(C, **C6).R(1.3, 0.4, 0).T(16.0, 0.9, Y.zd(52)), casemate(C, **C6).R(-1.2, 2.0, 0.2).T(-17.0, 0.9, Y.zd(104))] + [refine(cyl(1.6, 1.7, 7.0, C["fun"], seg=20, caps=False), 1.6).S(1, 1, 0.7).R(math.pi / 2, 0, 0).R(0, a, 0).T(x, 1.0, Y.zd(d)) for x, d, a in ((-17, 66, 0.5), (18, 82, 2.0))] + [boiler(C, 4.0, 4.4, 4.8).R(0.2, 0.7, 0.1).T(-14.0, -0.5, Y.zd(34))]; return P


def wreck():
    H = [(30.0, -3.0, 1.0, 9.0, 8.0, 5.5), (39.0, 7.0, 4.0, 4.0, 5.0, 3.4), (78.0, 6.0, 1.0, 4.0, 4.0, 2.4), (136.0, 1.0, 5.0, 5.5, 5.0, 3.2), (110.0, -7.0, 3.0, 3.6, 3.6, 2.4)]; p = dict(Y.p); Y.p = p | dict(rudders=[], have=(1,), fin=())
    try: return Y.lie([dict(name="hull", roll=176.0, sink=1.4, trim=0.004, holes=H, rough=0.25)], seed=1916, scraps=110, debris=debris, spread=(10.0, 9.0))
    finally: Y.p = p


def sail(K): return Y.sail_(K)
