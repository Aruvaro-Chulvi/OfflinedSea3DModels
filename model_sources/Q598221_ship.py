"""
Yamashiro: whole as in 1944, or as the wreck of the Surigao Strait. Used by Q598221_yamashiro.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck: upside down, with the holes of the torpedoes. The exact angle, the size and place of the holes and everything inside are approximate. A war grave: nothing of
her crew is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours
from warkit import catapult, floatplane

L, B, SH, WL = 212.0, 30.6, 13.6, 9.6; NEW, OLD = colours((0.36, 0.39, 0.41)); FC = SH + 2.5; G36 = dict(n=2, gap=1.15, ln=13.6, bore=0.178, w=4.5, l=11.6, h=2.9); R36 = G36 | dict(rf=4.4); C15 = dict(ln=6.0, bore=0.076, r=1.35)
H_ = [FC + 2.5 + 2.45 * i for i in range(11)]; PAG = [(66, 82, 5.6), (67, 81, 4.8), (68.5, 80.5, 4.3), (68, 80, 4.0), (69.5, 79.5, 3.5), (69, 79, 3.8), (70.5, 78.5, 3.0), (70, 78, 3.4), (71, 77.5, 2.6), (70.6, 77, 2.9)]


def extra(Y, T):
    C = Y.C; return [catapult(C, 19.0).R(0, 0.12, 0).T(5.6, SH + 0.5, Y.zd(196.0)), floatplane(C, 11.0, 9.5, twin=False).R(0, 0.12, 0).T(5.6, SH + 2.9, Y.zd(196.0))] if Y.NEW else []


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5, 10, 17], [9.0, 5.0, 3.2, 1.6, 0.0]), rise=(0.83, 0.965, 7.8), ent=(84, 62), entp=(1.05, 0.74), enty=(2.5, 14.0), run=(0.66, 2.0, 0.4, 0.42), runy=(4.0, 10.6), bilge=(3.4, 1.7), full=(1.8, 8.0), end=8.0, rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.2, 13.6, 16.4], plate=7.4).plan(
    steps=[(0, 155.0, 2.5)], rise_=(1.6, 0.3), bulge=(34, 178, 1.6, 0.8, 9.8), decks=(11.0, 8.4, 5.8), turrets=[dict(d=43.0, r=4.7, up=0.7, gun=G36), dict(d=56.0, r=4.7, up=3.7, gun=R36), dict(d=95.0, r=4.7, up=1.0, yaw=math.pi, gun=G36), dict(d=127.5, r=4.7, up=3.4, yaw=math.pi, gun=R36), dict(d=161.0, r=4.7, up=5.8, yaw=math.pi, gun=R36), dict(d=174.0, r=4.7, up=0.8, yaw=math.pi, gun=G36)],
    cases=[(d, SH - 0.1, o, C15) for d, o in ((63.0, 0.5), (71.0, 0.35), (79.0, 0.2), (87.0, 0.05), (112.0, -0.05), (120.0, -0.2), (128.0, -0.35))], ports=[(12.0, 9, 40, 2.7), (12.0, 158, 204, 2.7), (14.6, 14, 60, 2.8), (9.9, 182, 200, 2.8)],
    houses=[(62, 84, 6.4, FC, H_[0])] + [(a, b, x, H_[i], H_[i + 1], "bridge" if i % 2 else "few") for i, (a, b, x) in enumerate(PAG)] + [(103, 121, 5.4, FC, H_[0], "few"), (136, 152, 5.0, FC, H_[0], "few"), (137, 150, 4.0, H_[0], H_[1], "few"), (138, 148, 3.4, H_[1], H_[2], "bridge")], funnels=[(110.5, H_[0], 2.8, 4.0, 14.6)],
    masts=[dict(d=78.6, y=H_[8], top=54.0, r=0.25, yard=(50.0, 4.4), head=(144.0, 47.0)), dict(d=144.0, y=H_[2], top=47.0, r=0.42, legs=(5.0, 3.0, 36.0), tops=((36.0, 1.6),), yard=(42.0, 4.5))], directors=[(74.0, H_[10], 1.8, 2.0, 4.4), (142.0, H_[2], 1.5, 1.7, 2.6)], lamps=[(106.0, 4.0, H_[0] + 6.0), (115.0, 4.0, H_[0] + 6.0)], boats=[(134.5, 8.0, FC, 0.9), (118.0, 6.0, H_[0], 0.8)],
    guns=[("twin127", 86.5, 8.0, H_[0] + 0.6, 1.5), ("twin127", 133.0 + 6, 6.6, H_[0] + 0.4, 1.5), ("t25", 100.5, 7.8, FC, 1.5), ("t25", 121.0, 7.4, H_[0], 1.5), ("t25", 183.0, 6.0, SH, 1.5)], screws=[(190.0, 7.6, 2.6, 2.0), (196.0, 3.2, 3.2, 2.0)], rudders=[(200.0, x, 1.4, 7.6, 5.0) for x in (-2.1, 2.1)], anchor=11.0, capstan=27.0, vents=((36.0, 4.4), (152.0, 9.0), (187.0, 5.4)), extra=extra,
    boilers=[(d, x) for d in (104, 111, 118) for x in (-5.4, 0, 5.4)], turbines=[(138, -6.6), (138, 0), (138, 6.6), (149, -5), (149, 5)], frame=12.0)


def wreck():
    H = [(98.0, 14.0, 5.0, 6.0, 6.0, 4.0), (142.0, 14.0, 5.0, 5.0, 6.0, 3.8), (124.0, -14.0, 5.4, 5.0, 6.0, 3.6), (176.0, 11.0, 4.6, 4.6, 6.0, 3.6), (58.0, 9.0, 1.4, 3.0, 4.0, 2.2)]
    return Y.lie([dict(name="hull", roll=177.0, sink=2.0, trim=0.003, holes=H, rough=0.05)], seed=1944, scraps=70)


def sail(K): return Y.sail_(K)
