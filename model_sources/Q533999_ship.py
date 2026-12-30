"""
SMS Scharnhorst (1907): whole as in 1914, or as the wreck off the Falklands. Used by Q533999_sms_scharnhorst.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck after the published accounts of 2019: upright, battle-scarred, beside her crater, her guns pointing in all directions. Where each shell struck, what fell of the masts and
funnels, the trains of the guns and everything inside are approximate. A war grave: nothing of the 860 men is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours, broken_masts, fallen_turret
from meshkit import cyl
from wreckkit import refine

L, B, SH, WL = 144.6, 21.6, 12.6, 8.2; NEW, OLD = colours((0.52, 0.54, 0.55), (0.6, 0.62, 0.62)); D1, D2, D3 = SH + 2.4, SH + 4.7, SH + 7.0
G21 = dict(n=2, gap=0.95, ln=7.0, bore=0.105, w=3.3, l=8.2, h=2.4); C21 = dict(ln=6.6, bore=0.105, r=1.7, h=2.3); C15 = dict(ln=5.0, bore=0.075, r=1.25)
Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4.5, 8.5, 15], [6.4, 2.2, 0.0, 1.6, 2.6]), rise=(0.85, 0.97, 7.0), ent=(56, 40), entp=(1.0, 0.7), enty=(2.0, 11.6), run=(0.67, 2.1, 0.42, 0.4), runy=(3.6, 9.4), bilge=(3.0, 1.6), full=(1.8, 7.0), end=8.0, rows=[0, 1.5, 3.0, 4.6, 6.2, 7.8, 9.4, 11.0, 12.6, 14.4], plate=6.0).plan(
    rise_=(1.0, 0.3), belt=(16, 122, 6.2, 10.0), decks=(10.0, 7.5, 5.0), turrets=[dict(d=29.0, r=3.4, up=2.6, gun=G21), dict(d=117.0, r=3.4, up=2.4, yaw=math.pi, gun=G21)], cases=[(47.0, SH - 0.1, 0.35, C21), (98.0, SH - 0.1, -0.35, C21), (54.0, SH - 2.7, 0.25, C15), (72.5, SH - 2.7, 0.0, C15), (91.0, SH - 2.7, -0.25, C15)],
    ports=[(11.0, 8, 44, 2.5), (11.0, 102, 138, 2.5), (8.9, 124, 136, 2.6)], houses=[(41, 104, 6.6, SH, D1, "few"), (39.5, 51, 4.4, D1, D2, "few"), (40, 49, 4.0, D2, D3, "bridge"), (95, 103, 3.8, D1, D2, "few")], funnels=[(d, D1 - 0.3, 1.6, 2.2, 13.0) for d in (56.0, 65.8, 75.6, 85.4)],
    masts=[dict(d=48.6, y=D2, top=44.0, r=0.42, tops=((26.0, 1.7),), yard=(35.0, 5.0), head=(99.0, 43.0)), dict(d=99.0, y=D2, top=43.0, r=0.4, tops=((25.0, 1.6),), yard=(34.0, 4.5))], conn=(39.6, D2, 1.9, 2.8), lamps=[(52.5, 3.4, D2 + 2.6), (92.0, 3.6, D2 + 1.0)], boats=[(d, 5.2, D1, 0.85) for d in (61.0, 70.8, 80.6)], guns=[("s88", d, 9.3, SH, 1.45) for d in (58.0, 66.0, 80.0, 88.0)],
    made={"s88": lambda C: __import__("yardkit").gun(C, 3.0, 0.044, 0.15)}, screws=[(131.0, 5.0, 2.6, 2.1)], mid=(135.5, 2.6, 2.1), rudders=[(138.4, 0.0, 0.9, 6.0, 4.4)], fin=(124.0, 137.0, 3.4), anchor=9.5, capstan=18.0, vents=((22.0, 2.8), (124.0, 4.4), (130.0, 3.0)), boilers=[(d, x) for d in (54, 61, 68, 75, 82) for x in (-4.8, 0, 4.8)], boiler=(4.6, 4.2, 5.0), turbines=[(95, -4.6), (95, 0), (95, 4.6)], frame=11.0)


def debris(r):
    C = Y.C; f = lambda x, d, a, h=11.0: refine(cyl(1.65, 1.7, h, C["fun"], seg=20, caps=False), 1.6).S(1, 1, 0.6).R(math.pi / 2, 0, 0).R(0, a, 0).T(x, 0.8, Y.zd(d)); return [f(17.0, 58, 0.6), f(-18.5, 80, 2.2), f(21.0, 92, 1.2, 8.0)] + [refine(cyl(0.38, 0.22, 24.0, C["buff"], seg=10), 3).R(math.pi / 2, 0, 0).R(0, a, 0).T(x, 0.3, Y.zd(d)) for x, d, a in ((-16.0, 48, 0.4), (17.0, 112, 2.5))]


def wreck():
    tilt = dict(turrets=[Y.p["turrets"][0] | dict(yaw=-0.7), Y.p["turrets"][1] | dict(yaw=math.pi + 1.0)], cases=[(47.0, SH - 0.1, 0.9, C21), (98.0, SH - 0.1, -0.8, C21), (54.0, SH - 2.7, 0.6, C15), (72.5, SH - 2.7, -0.3, C15), (91.0, SH - 2.7, -0.6, C15)], wells=((106.0, 108.4, 1.2), (34.4, 36.0, 1.0)))
    H = [(63.0, 10.6, 9.0, 2.6, 3.0, 1.9), (84.0, 10.6, 10.4, 3.0, 3.0, 1.6), (104.0, 10.0, 9.0, 2.4, 3.0, 2.0), (38.0, 9.0, 10.0, 2.2, 3.4, 1.6), (52.0, -10.4, 9.4, 2.6, 3.0, 1.8), (77.0, -10.8, 7.6, 3.2, 3.0, 2.2), (122.0, -8.0, 10.6, 2.8, 4.0, 1.8), (90.0, 2.0, 13.0, 3.0, 4.0, 1.6)]
    return Y.lie([dict(name="hull", roll=5.0, sink=3.4, trim=0.006, lie=0, holes=H, rough=0.1, stump=broken_masts(L, (0, 51.5, 23.0), (51.5, 60.6, 17.4), (60.6, 70.6, 24.5), (70.6, 80.4, 19.0), (80.4, 94.0, 16.2), (94.0, 145, 18.0)), p=tilt)], seed=1914, scraps=80, debris=debris, spread=(16.0, 9.0))


def sail(K): return Y.sail_(K)
