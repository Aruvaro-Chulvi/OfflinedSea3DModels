"""
The battleships of the König class: whole as in 1914-19, or upturned as the wrecks of Scapa Flow. Used by Q470400_ship.py (Kronprinz Wilhelm) and Q481485_ship.py (Markgraf). Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After their published dimensions and public-domain photographs, not drawings: five twin turrets, the third between the funnels, fourteen 15 cm guns in casemates, two funnels, two masts. What is inside is a reconstruction.
"""
import numpy as np

from dreadkit import Capital, colours

L, B, SH, WL = 175.4, 29.5, 12.6, 9.0; FC = SH + 2.5
G30 = dict(n=2, gap=1.15, ln=11.4, bore=0.1525, w=4.4, l=10.8, h=2.8)
G15 = dict(ln=5.2, bore=0.075, r=1.3)


def ship(tripod=False):
    NEW, OLD = colours((0.5, 0.52, 0.53), (0.62, 0.64, 0.64)); mast = dict(d=62.0, y=FC + 2.4, top=46.0, r=0.62, tops=((27.0, 2.4), (33.0, 2.0)), yard=(37.0, 5.0), head=(119.0, 44.0))
    if tripod: mast |= dict(r=0.8, legs=(5.0, 3.6, 25.0))
    return Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 5, 9, 17], [7.0, 2.6, 0.0, 1.2, 1.9]), rise=(0.84, 0.97, 7.2), ent=(70, 48), entp=(1.0, 0.7), enty=(2.5, 13.0), run=(0.68, 2.1, 0.4, 0.4), runy=(4.0, 10.0), bilge=(3.2, 1.7), full=(1.8, 8.0), end=9.0, rows=[0, 1.5, 3.1, 4.8, 6.4, 8.0, 9.6, 11.2, 12.8, 14.6, 17.0], plate=6.5).plan(
        steps=[(0, 128.5, 2.5)], rise_=(1.2, 0.2), belt=(34, 146, 6.6, 11.2), decks=(10.0, 7.5, 5.0), turrets=[dict(d=39.0, r=4.4, up=0.7, gun=G30), dict(d=50.5, r=4.4, up=3.5, gun=G30), dict(d=86.0, r=4.4, up=0.7, yaw=np.pi, gun=G30), dict(d=122.5, r=4.4, up=0.9, yaw=np.pi, gun=G30), dict(d=134.0, r=4.4, up=0.7, yaw=np.pi, gun=G30)],
        cases=[(d, SH - 0.1, o, G15) for d, o in ((57.0, 0.55), (64.0, 0.35), (71.0, 0.2), (78.0, 0.05), (92.0, -0.05), (99.0, -0.2), (106.0, -0.35))], ports=[(11.6, 9, 34, 2.6), (10.8, 142, 168, 2.6), (13.6, 12, 54, 2.7), (8.9, 146, 164, 2.8)],
        houses=[(55, 76, 5.4, FC, FC + 2.4, "few"), (56.5, 67, 4.4, FC + 2.4, FC + 4.8, "bridge"), (57.5, 65, 3.6, FC + 4.8, FC + 7.1, "bridge"), (95, 117, 5.0, FC, FC + 2.4, "few"), (109, 116.5, 3.6, FC + 2.4, FC + 4.6, "few")], funnels=[(71.5, FC + 2.0, 2.0, 3.0, 13.6), (100.5, FC + 2.0, 2.0, 3.0, 13.6)],
        masts=[mast, dict(d=113.5, y=FC + 4.6, top=44.0, r=0.42, tops=((26.0, 1.6),), yard=(35.0, 4.0))], conn=(55.5, FC + 2.3, 2.1, 3.6), lamps=[(68.0, 3.4, FC + 6.6), (104.5, 3.4, FC + 6.6)], boats=[(76.5, 5.4, FC, 0.75), (107.0, 4.0, FC + 2.4, 0.75)], guns=[("m88", 115.0, 6.4, FC, 1.4)], made={"m88": lambda C: __import__("yardkit").gun(C, 4.2, 0.044, 0.4)},
        screws=[(158.0, 5.8, 2.6, 1.9)], mid=(161.0, 2.9, 1.9), rudders=[(164.5, x, 1.6, 7.0, 4.6) for x in (-2.0, 2.0)], anchor=10.5, capstan=24.0, vents=((31.0, 4.2), (92.5, 7.4), (127.0, 8.0), (144.0, 5.0), (152.0, 3.6)), boilers=[(d, x) for d in (62, 69, 76, 97) for x in (-6.6, 0.0, 6.6)], turbines=[(107, -6.6), (107, 0), (107, 6.6)], caps=False)
