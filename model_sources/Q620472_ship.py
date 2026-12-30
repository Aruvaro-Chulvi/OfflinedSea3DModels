"""
HMS Royal Oak: whole as in 1939, or as the wreck of Scapa Flow. Used by Q620472_hms_royal_oak.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and photographs, not drawings. The wreck after the published surveys: almost upside down on her starboard side, the upperworks crushed under her, the torpedo holes on her starboard
side, the bow hurt by the first hit. The exact angle, the size of the holes and everything inside are approximate. A war grave: nothing of her crew is shown.
"""
import numpy as np

from dreadkit import Capital, colours

L, B, SH, WL = 189.0, 27.0, 14.0, 9.4; NEW, OLD = colours((0.36, 0.38, 0.4)); FC = SH + 2.5
G15 = dict(n=2, gap=1.22, ln=13.2, bore=0.19, w=4.75, l=12.6, h=3.0, rf=4.6)
Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 6, 10, 18], [6.0, 3.0, 1.6, 1.0, 0.0]), rise=(0.83, 0.97, 7.6), ent=(74, 56), entp=(1.05, 0.75), enty=(2.5, 14.0), run=(0.66, 2.0, 0.36, 0.42), runy=(4.0, 10.5), bilge=(3.4, 1.7), full=(1.8, 8.0), end=7.0, rows=[0, 1.6, 3.4, 5.2, 7.0, 8.8, 10.6, 12.4, 14.0, 16.0, 18.4], plate=7.0).plan(
    steps=[(0, 122.0, 2.5)], rise_=(1.6, 0.4), belt=(38, 146, 7.0, 11.2), bulge=(36, 150, 2.05, 0.6, 9.6), decks=(11.2, 8.6, 6.0),
    turrets=[dict(d=39.5, r=4.7, up=0.8, gun=G15), dict(d=52.5, r=4.7, up=3.9, gun=G15), dict(d=130.5, r=4.7, up=4.2, yaw=np.pi, gun=G15), dict(d=143.5, r=4.7, up=0.8, yaw=np.pi, gun=G15)],
    cases=[(d, SH - 0.15, o, dict(ln=5.6, bore=0.076)) for d, o in ((60.0, 0.5), (66.5, 0.35), (73.0, 0.2), (79.5, 0.1), (86.0, 0.0), (92.5, -0.1))], ports=[(12.0, 9, 38, 2.7), (12.2, 148, 180, 2.7), (15.0, 14, 56, 2.8)],
    houses=[(60, 118, 6.6, FC, FC + 2.6), (61, 76, 5.6, FC + 2.6, FC + 5.2, "few"), (62, 75, 4.8, FC + 5.2, FC + 7.6, "bridge"), (63, 74, 4.3, FC + 7.6, FC + 9.9, "bridge"), (64, 72.5, 3.7, FC + 9.9, FC + 12.2, "bridge"), (102, 116, 4.6, FC + 2.6, FC + 5.0), (104, 113, 3.4, FC + 5.0, FC + 7.2, "few")],
    funnels=[(84.0, FC + 2.6, 2.6, 5.0, 14.6)], masts=[dict(d=70.0, y=FC + 2.6, top=49.0, r=0.55, legs=(6.0, 4.4, 35.0), tops=((32.0, 3.0), (36.0, 2.6)), yard=(41.0, 6.0), head=(107.0, 47.0)), dict(d=107.0, y=FC + 5.0, top=47.0, r=0.45, legs=(5.0, 3.2, 29.0), tops=((29.0, 2.0),), yard=(38.0, 4.5))],
    conn=(59.5, FC - 0.1, 2.2, 4.6), directors=[(68.0, FC + 12.2, 1.6, 1.8, 3.4), (110.0, FC + 7.2, 1.5, 1.7, 3.2)], lamps=[(92.0, 4.0, FC + 7.0), (78.0, 4.6, FC + 5.2)], guns=[("twin4", 98.0, 7.6, FC + 2.6, 1.57), ("twin4", 111.0, 7.0, FC + 2.6, 1.57), ("pompom", 80.0, 6.4, FC + 5.0, 1.3)], boats=[(93.0, 4.8, FC + 2.6, 0.95), (100.0, 5.2, FC + 2.6, 0.8)],
    screws=[(169.5, 6.6, 2.5, 1.9), (174.5, 2.5, 3.1, 1.9)], rudders=[(178.5, 0.0, 1.6, 7.4, 5.4)], anchor=12.0, capstan=26.0, vents=((33.0, 4.0), (124.5, 7.0), (156.0, 4.6), (164.0, 3.2)), boilers=[(d, x) for d in (72, 79, 86) for x in (-7.6, -2.6, 2.6, 7.6)], turbines=[(98, -7.4), (98, 0), (98, 7.4), (109, -5), (109, 5)])
S = -1


def wreck():
    H = [(9.0, S * 1.5, 7.0, 5.0, 5.0, 3.4), (76.0, S * 14.5, 5.4, 7.0, 6.0, 4.2), (97.0, S * 14.5, 5.0, 7.6, 6.0, 4.4), (118.0, S * 14.0, 5.6, 6.0, 6.0, 3.8)]
    return Y.lie([dict(name="hull", roll=-162.0, sink=2.6, trim=0.004, holes=H, rough=0.0)], seed=1939, scraps=50)


def sail(K): return Y.sail_(K)
