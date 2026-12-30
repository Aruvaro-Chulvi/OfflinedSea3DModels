"""
SMS Szent István: whole as in 1918, or as the wreck off Premuda. Used by Q642429_sms_szent_istvan.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After her published dimensions and public-domain photographs, not drawings: four triple turrets, twelve 15 cm guns in casemates, two funnels, two screws, twin rudders. The wreck after the published descriptions: upside down, the
bow broken off beside the rest of the hull. The angle of the bow, the size of the holes and everything inside are approximate. Eighty-nine men died: nothing of them is shown.
"""
import numpy as np

from dreadkit import Capital, colours
from warkit import lamp

L, B, SH, WL = 152.2, 27.3, 13.6, 8.6; NEW, OLD = colours((0.44, 0.48, 0.45)); BK = 27.0; G30 = dict(n=3, gap=1.65, ln=9.6, bore=0.1525, w=5.1, l=11.0, h=2.9); C15 = dict(ln=5.4, bore=0.075, r=1.3)
Y = Capital(L, B, SH, WL, NEW, OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.5, 4.5, 8.5, 16], [6.0, 2.0, 0.0, 1.4, 2.0]), rise=(0.84, 0.97, 7.0), ent=(60, 42), entp=(1.0, 0.68), enty=(2.5, 12.0), run=(0.67, 2.1, 0.4, 0.4), runy=(4.0, 9.6), bilge=(3.2, 1.7), full=(1.8, 8.0), end=8.0, rows=[0, 1.5, 3.1, 4.7, 6.3, 7.9, 9.5, 11.1, 12.6, 14.8], plate=6.0).plan(
    rise_=(1.0, 0.2), belt=(27, 126, 6.2, 10.4), decks=(11.0, 8.4, 5.8), turrets=[dict(d=33.5, r=4.7, up=0.7, gun=G30), dict(d=46.0, r=4.7, up=3.6, gun=G30), dict(d=103.0, r=4.7, up=3.6, yaw=np.pi, gun=G30), dict(d=115.5, r=4.7, up=0.7, yaw=np.pi, gun=G30)],
    cases=[(d, SH - 2.45, o, C15) for d, o in ((54.0, 0.45), (61.0, 0.3), (68.0, 0.1), (75.0, 0.0), (82.0, -0.15), (89.0, -0.35))], ports=[(11.8, 8, 28, 2.6), (11.8, 122, 146, 2.6), (9.5, 126, 142, 2.8)], houses=[(51, 98, 5.2, SH, SH + 2.4, "few"), (52, 62, 4.8, SH + 2.4, SH + 4.8, "few"), (52.5, 61, 4.2, SH + 4.8, SH + 7.1, "bridge"), (90, 97, 3.8, SH + 2.4, SH + 4.7, "few")],
    funnels=[(68.0, SH + 2.2, 1.7, 2.9, 14.0), (80.0, SH + 2.2, 1.7, 2.9, 14.0)], masts=[dict(d=61.6, y=SH + 4.8, top=45.0, r=0.5, tops=((27.0, 2.0),), yard=(36.0, 5.0), head=(93.0, 43.0)), dict(d=93.0, y=SH + 4.7, top=43.0, r=0.45, tops=((26.0, 1.7),), yard=(35.0, 4.0))], conn=(51.8, SH + 4.7, 2.0, 3.0), lamps=[(64.0, 3.4, SH + 7.0), (85.0, 3.6, SH + 5.0)],
    boats=[(72.0, 7.4, SH, 0.95), (83.0, 7.4, SH, 0.85)], guns=[("s7", d, 10.6, SH, 1.4) for d in (58.0, 66.0, 78.0, 90.0)], made={"s7": lambda C: __import__("yardkit").gun(C, 3.4, 0.035, 0.3)}, screws=[(139.0, 5.4, 2.6, 2.0)], rudders=[(144.0, x, 1.4, 6.6, 4.4) for x in (-1.8, 1.8)], anchor=9.5, capstan=19.0, vents=((26.0, 4.0), (99.0, 8.6), (124.0, 4.6), (131.0, 3.4)),
    boilers=[(d, x) for d in (58, 65, 72, 79) for x in (-6.6, 0, 6.6)], turbines=[(91, -5.2), (91, 5.2)])


def debris(r): return [lamp(Y.C, 0.75).R(0.9, 0.5, 0.3).T(17.0, 0.1, Y.zd(70.0))]


def wreck():
    H = [(66.0, -13.0, 4.6, 5.0, 6.0, 3.8), (74.0, -13.0, 4.6, 4.6, 6.0, 3.6), (98.0, 8.0, 1.2, 3.4, 4.0, 2.4)]
    return Y.lie([dict(name="hull_section", a=BK, roll=178.0, sink=0.6, trim=0.002, holes=H, rough=0.1), dict(name="bow_section", b=BK, roll=158.0, sink=1.0, yaw=24.0, to=(-7.0, 2.5), holes=[(12.0, 3.0, 5.0, 2.4, 3.0, 2.0)], rough=0.2)], seed=1918, scraps=70, debris=debris)


def sail(K): return Y.sail_(K)
