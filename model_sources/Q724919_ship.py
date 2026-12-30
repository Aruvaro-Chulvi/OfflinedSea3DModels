"""
HMS Prince of Wales: whole as in 1941, or as the wreck off Kuantan. Used by Q724919_hms_prince_of_wales.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings; the pattern of her camouflage is not drawn. The wreck: upside down, with torpedo holes, the port outer shaft torn away, and the openings of the illegal breakers.
The exact angle, the size and place of the holes and everything inside are approximate. A war grave: nothing of her crew is shown.
"""
import math

import numpy as np

from dreadkit import Capital, colours
from meshkit import box
from warkit import crane, floatplane
from wreckkit import refine

L, B, SH, WL = 227.1, 31.4, 15.0, 9.8; NEW, OLD = colours((0.4, 0.43, 0.45)); Q14 = dict(n=4, gap=2.44, ln=14.2, bore=0.178, w=6.6, l=14.6, h=3.4, rf=6.4); T14 = dict(n=2, gap=1.22, ln=14.2, bore=0.178, w=4.9, l=13.4, h=3.2, rf=6.0); G5 = dict(n=2, gap=1.2, ln=5.6, bore=0.0667, w=2.5, l=5.4, h=2.9, hood=False)
D1, D2, D3, D4, D5, D6 = SH + 2.6, SH + 5.2, SH + 7.7, SH + 10.2, SH + 12.6, SH + 15.0


def extra(Y, T):
    C = Y.C; P = [refine(box(3.6, 6.0, 12.0, C["sup"]), 2.4).T(e * 8.0, D1 - 0.05, Y.zd(106.0)) for e in (-1, 1)]
    return P + ([floatplane(C, 13.0, 10.5, twin=False, biplane=True).R(0, math.pi / 2, 0).T(0, SH + 1.6, Y.zd(118.5))] + [crane(C, 8.0, 11.0, 0.7).R(0, e * 0.4, 0).T(e * 9.6, D1, Y.zd(126.0)) for e in (-1, 1)] if Y.NEW else [])


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.8, 7, 11, 18], [8.0, 4.4, 3.2, 2.0, 0.0]), rise=(0.83, 0.965, 7.8), ent=(92, 72), entp=(1.05, 0.74), enty=(2.5, 14.8), run=(0.64, 2.0, 0.34, 0.44), runy=(4.0, 11.0), bilge=(3.4, 1.8), full=(1.8, 8.0), end=8.0, rows=[0, 1.7, 3.5, 5.3, 7.1, 9.0, 11.0, 13.0, 15.0, 17.6], plate=7.6).plan(
    rise_=(1.2, 0.6), belt=(46, 180, 5.6, 12.4), decks=(12.2, 9.6, 7.0), turrets=[dict(d=53.0, r=6.0, up=0.8, gun=Q14), dict(d=70.5, r=5.0, up=4.0, gun=T14), dict(d=171.0, r=6.0, up=0.8, yaw=math.pi, gun=Q14)] + [dict(d=d, x=e * 11.4, r=2.4, up=u, yaw=e * math.pi / 2, gun=G5) for d, u in ((90.0, 2.4), (100.0, 0.3), (137.0, 0.3), (147.0, 2.4)) for e in (-1, 1)],
    ports=[(13.4, 10, 44, 2.7), (13.4, 182, 218, 2.7), (11.0, 186, 212, 2.8)], houses=[(77, 112, 7.0, SH, D1), (124, 160, 7.0, SH, D1), (78, 96, 6.0, D1, D2, "few"), (79, 94, 5.4, D2, D3, "few"), (79.5, 93, 5.0, D3, D4, "bridge"), (80, 92, 4.6, D4, D5, "bridge"), (81, 91, 4.0, D5, D6, "bridge"), (138, 158, 4.6, D1, D2, "few"), (142, 154, 3.4, D2, D3, "few")],
    funnels=[(104.0, D1, 2.7, 3.7, 15.6), (131.0, D1, 2.7, 3.7, 15.0)], masts=[dict(d=95.0, y=D2, top=52.0, r=0.5, legs=(4.0, 3.6, 38.0), tops=((38.0, 1.8),), yard=(44.0, 6.0), head=(140.0, 50.0)), dict(d=140.0, y=D2, top=50.0, r=0.48, legs=(4.0, 3.4, 36.0), tops=((36.0, 1.6),), yard=(43.0, 5.0))],
    directors=[(85.0, D6, 1.8, 2.0, 3.4), (150.0, D3, 1.8, 2.0, 3.2)], lamps=[(99.0, 4.2, D1 + 7.0), (127.0, 4.4, D1 + 4.0)], boats=[(134.0, 9.0, D1, 0.9), (113.0, 6.0, SH, 0.9)], guns=[("pompom", 100.0, 6.0, D2 + 0.6, 1.4), ("pompom", 135.0, 4.6, D2 + 0.6, 1.4), ("pompom", 70.5, 0.0, SH + 7.3, 0.0), ("m20", 182.0, 6.0, SH, 1.6)],
    screws=[(202.0, 8.6, 3.0, 2.2), (209.0, 3.4, 3.4, 2.2)], rudders=[(214.0, 0.0, 1.6, 7.8, 5.8)], anchor=12.0, capstan=29.0, vents=((41.0, 4.4), (186.0, 7.0), (198.0, 5.0)), extra=extra, boilers=[(d, x) for d in (94, 101, 122, 129) for x in (-6.0, 6.0)], turbines=[(111, -6.0), (111, 6.0), (140, -6.0), (140, 6.0)], frame=12.5)


def wreck():
    H = [(196.0, 9.0, 4.0, 6.0, 6.0, 3.6), (146.0, 14.0, 5.0, 5.4, 6.0, 3.8), (206.0, 0.0, 5.0, 4.6, 5.0, 3.6), (44.0, -8.0, 5.0, 5.0, 6.0, 4.0), (124.0, -14.0, 5.0, 5.0, 6.0, 3.6), (158.0, -13.0, 5.4, 4.6, 6.0, 3.4), (100.0, 4.0, 0.6, 8.0, 5.6, 2.8), (74.0, -5.0, 0.6, 5.0, 5.0, 2.6)]
    return Y.lie([dict(name="hull", roll=-174.0, sink=1.6, trim=-0.003, holes=H, rough=0.2, p=dict(have=(-1,)))], seed=1941, scraps=110, spread=(24.0, 10.0))


def sail(K): return Y.sail_(K)
