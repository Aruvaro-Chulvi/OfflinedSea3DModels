"""
Admiral Graf Spee: whole as in 1939, or as the wreck off Montevideo. Used by Q154115_graf_spee.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck: upright, deep in the mud of the estuary in some 11 m of water, the after part wrecked by the charges, the upperworks cut down by the breakers of 1942-43 and what
was raised in 2004 missing. How deep she lies, what is left on the deck and everything inside are approximate. The emblems of the time are left out.
"""
import math

import numpy as np

from dreadkit import Capital, colours, shielded, tubes_, broken_masts
from meshkit import fbm
from warkit import catapult, floatplane, rangefinder

L, B, SH, WL = 186.0, 21.6, 12.0, 6.9; NEW, OLD = colours((0.55, 0.57, 0.58), (0.62, 0.64, 0.65)); G28 = dict(n=3, gap=1.75, ln=12.0, bore=0.142, w=5.0, l=11.4, h=3.1, rf=5.4)
D1, D2, D3, D4, D5 = SH + 2.5, SH + 5.0, SH + 7.4, SH + 9.8, SH + 20.0


def extra(Y, T):
    C = Y.C
    if not Y.NEW: return []
    return [catapult(C, 14.0, 1.4, 1.0, 1.0).R(0, 0.35, 0).T(0, D1, Y.zd(109.0)), floatplane(C, 12.4, 11.0).R(0, 0.35, 0).T(0, D1 + 2.2, Y.zd(109.0))]


Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 6, 10, 15], [9.0, 5.6, 4.0, 2.4, 0.0]), rise=(0.84, 0.97, 5.6), ent=(80, 62), entp=(1.1, 0.76), enty=(2.0, 12.0), run=(0.62, 2.0, 0.42, 0.42), runy=(3.4, 8.6), bilge=(3.0, 1.5), full=(1.8, 7.5), end=8.0, rows=[0, 1.4, 2.9, 4.4, 5.9, 7.4, 9.0, 10.6, 12.2, 15.0], plate=6.6).plan(
    rise_=(2.4, 0.5), belt=(46, 142, 4.8, 8.6), decks=(9.4, 7.0, 4.6), turrets=[dict(d=47.0, r=4.6, up=1.0, gun=G28), dict(d=135.0, r=4.6, up=0.6, yaw=math.pi, gun=G28)], ports=[(10.4, 10, 44, 2.6), (10.2, 60, 124, 2.8), (10.4, 144, 178, 2.6)],
    houses=[(58, 124, 5.6, SH, D1), (61, 92, 4.6, D1, D2, "few"), (62, 82, 3.8, D2, D3, "bridge"), (69, 79, 2.6, D3, D4, "few"), (70, 78, 2.1, D4, D4 + 5.0, "few"), (70.4, 77.6, 2.5, D4 + 5.0, D4 + 7.2, "bridge"), (71, 77, 1.9, D4 + 7.2, D5, "few"), (112, 123, 3.6, D1, D2, "few")], funnels=[(95.0, D1, 2.2, 3.7, 13.4, 0.8)],
    masts=[dict(d=79.6, y=D4, top=48.0, r=0.3, yard=(41.0, 4.0), head=(97.6, 38.0)), dict(d=99.6, y=D1, top=38.0, r=0.32, yard=(31.0, 4.0))], conn=(64.0, D3, 1.9, 2.6), directors=[(74.0, D5, 2.0, 2.2, 5.3), (118.0, D2, 1.9, 2.0, 4.6)], lamps=[(88.0, 4.4, D2 + 3.0), (104.0, 3.4, D1 + 4.0)], boats=[(101.0, 6.2, D1, 0.95), (110.0, 7.0, D1, 0.75)],
    guns=[("s15", d, 8.5, SH, 1.45) for d in (68.0, 80.0, 104.0, 116.0)] + [("twin105", 90.0, 6.6, D1, 1.3), ("twin105", 126.5, 0.0, SH, math.pi), ("twin37", 84.0, 5.6, D2, 1.2), ("tub", 158.0, 5.4, SH, 1.5)], made={"s15": shielded, "tub": tubes_}, screws=[(171.5, 4.8, 2.4, 1.9)], rudders=[(177.0, 0.0, 0.8, 5.6, 5.0)], anchor=9.0, capstan=24.0, vents=((36.0, 3.4), (146.0, 6.2), (165.0, 3.0)), extra=extra, boilers=(), turbines=[(d, x) for d in (84, 95, 106, 117) for x in (-4.4, 4.4)], frame=11.0)


def gone(p):
    """The breakers cut her down to stumps; the charges opened the after part."""
    d = Y.dist(p); h = np.interp(d, [0, 56, 64, 82, 96, 120, 128, 186], [3.6, 3.6, 3.4, 3.2, 2.4, 2.2, 3.6, 2.6]); return p[:, 1] - np.array(Y.deck_at(d)) - h + 2.6 * (fbm(p, 0.28, 23, 3) - 0.5)


def wreck():
    H = [(152.0, 6.0, 9.5, 6.0, 9.0, 5.0), (166.0, -5.0, 10.0, 6.0, 7.0, 4.5), (97.0, -10.0, 9.0, 4.0, 4.0, 2.6), (72.0, 10.0, 9.4, 3.0, 4.0, 2.0), (22.0, -5.0, 11.0, 3.0, 4.0, 2.4)]
    tilt = dict(turrets=[Y.p["turrets"][0] | dict(yaw=0.25, up=0.2), Y.p["turrets"][1] | dict(yaw=math.pi - 0.4)], wells=((112.0, 116.0, 2.0), (30.0, 32.0, 1.2)), guns=[], masts=[], directors=[], lamps=[])
    return Y.lie([dict(name="hull", roll=-4.0, sink=5.8, trim=-0.004, lie=0, holes=H, rough=0.3, stump=gone, p=tilt)], seed=1939, scraps=60)


def sail(K): return Y.sail_(K)
