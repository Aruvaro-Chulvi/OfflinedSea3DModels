"""
The Atlanta class of light cruisers (USS Atlanta, USS Juneau), as completed. Used by Q281442_ship.py and Q2003934_ship.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0. After the published dimensions and photographs, not drawings.
"""
import math

import numpy as np

from dreadkit import Capital, colours, tubes_

L, B, SH, WL = 165.0, 16.2, 9.6, 6.2; G5 = dict(n=2, gap=1.07, ln=4.9, bore=0.0635, w=2.25, l=5.0, h=3.0, hood=False); D1, D2, D3, D4 = SH + 2.4, SH + 4.8, SH + 7.2, SH + 9.5


def ship(hull=(0.4, 0.44, 0.49)):
    NEW, OLD = colours(hull)
    return Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5, 9, 14], [8.0, 5.2, 3.8, 1.8, 0.0]), rise=(0.84, 0.97, 5.0), ent=(74, 58), entp=(1.1, 0.76), enty=(2.0, 10.4), run=(0.62, 2.0, 0.42, 0.44), runy=(3.2, 7.6), bilge=(2.5, 1.4), full=(1.8, 7.0), end=6.0, rows=[0, 1.3, 2.6, 3.9, 5.3, 6.7, 8.1, 9.6, 12.0], plate=6.0).plan(
        rise_=(2.6, 0.3), belt=(52, 112, 4.0, 7.4), decks=(7.2, 4.9), turrets=[dict(d=d, r=2.3, up=u, yaw=y, gun=G5) for d, u, y in ((33.0, 0.4, 0), (41.5, 2.8, 0), (50.0, 5.2, 0), (112.0, 5.2, math.pi), (120.5, 2.8, math.pi), (129.0, 0.4, math.pi))] + [dict(d=102.0, x=e * 5.5, r=2.2, up=0.3, yaw=math.pi - e * 0.5, gun=G5) for e in (-1, 1)],
        ports=[(8.4, 9, 48, 2.6), (8.2, 54, 112, 2.8), (8.2, 116, 158, 2.7)], houses=[(38, 98, 4.6, SH, D1), (46.5, 71, 4.2, D1, D2, "few"), (54, 68, 3.8, D2, D3, "bridge"), (56, 66, 3.0, D3, D4, "bridge"), (106, 124.6, 3.4, SH, D1, "few"), (107, 116, 3.0, D1, D2, "few")], funnels=[(75.0, D1, 1.7, 2.7, 11.4, 0.9), (92.0, D1, 1.7, 2.7, 10.6, 0.9)],
        masts=[dict(d=69.0, y=D2, top=37.0, r=0.36, legs=(3.0, 2.4, 25.0), yard=(33.0, 4.0), head=(99.5, 33.0)), dict(d=99.5, y=SH + 0.4, top=33.0, r=0.32, yard=(28.0, 3.0))], directors=[(60.0, D4, 1.5, 1.8, 2.3), (108.6, D2, 1.5, 1.8, 2.3)], lamps=[(83.5, 2.8, D1 + 3.4)], boats=[(81.0, 6.2, SH, 0.75)],
        guns=[("tub", 88.0, 6.0, SH, 1.57), ("d25", 70.0, 5.2, D1, 1.4), ("d25", 124.0 + 11, 0.0, SH, math.pi), ("o20", 63.0, 4.9, D2, 1.5), ("o20", 97.0, 3.6, D1, 1.5), ("o20", 143.0, 5.4, SH, 1.6)], made={"tub": tubes_}, screws=[(150.0, 3.6, 2.3, 1.8)], rudders=[(155.6, 0.0, 0.7, 5.0, 4.2)], anchor=8.5, capstan=19.0, vents=((27.0, 2.6), (137.0, 3.6), (148.0, 2.8)),
        boilers=[(d, x) for d in (68, 90) for x in (-2.9, 2.9)], boiler=(4.6, 4.4, 5.0), turbines=[(79, 0), (101, 0)], frame=10.0)
