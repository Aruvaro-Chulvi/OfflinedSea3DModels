"""
The Maldive Victory: whole, or as the wreck by the airport island of Hulhulé. Used by Q1255918_maldive_victory.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

No drawing of her was found and the dive guides disagree about her length (80, 83 or 110 m) and her age: she is drawn as a cargo ship of some 83 m of about 1960 with the engines and
the house aft and three holds forward. The wreck after divers' accounts: upright on the sand at 35 m, the wheelhouse and cabins battered by anchors. The rest is a reconstruction.
"""
import numpy as np

from meshkit import box, tube, fbm
from merchantkit import Merchant, palette

L, B, MD, WL = 83.0, 13.0, 7.6, 5.4
NEW, OLD = palette((0.09, 0.13, 0.2), (0.86, 0.85, 0.8), (0.74, 0.5, 0.2), low=(0.4, 0.12, 0.09), deck=(0.38, 0.22, 0.17), tone=(0.5, 0.46, 0.38))
T0 = MD + 2.3 + 0.2; HS = [T0, T0 + 2.45, T0 + 4.9, T0 + 7.3]
bat = lambda p: np.maximum(p[:, 1] - HS[2] - 1.9 + 2.6 * (fbm(p, 0.35, 71, 3) - 0.42) + 0.6 * (Y.dist(p) < 66), 1.0 - np.hypot((Y.dist(p) - 72.0) / 3.2, (p[:, 1] - HS[2]) / 1.7) - 5 * (p[:, 0] < 1.0) + 0.9 * (fbm(p, 0.5, 72, 2) - 0.5))
Y = Merchant(L, B, MD, WL, NEW, OLD, stem=lambda y: 4.6 * np.clip(1 - np.asarray(y, float) / 11.5, 0, 1) ** 1.1, rise=(0.88, 0.985, 4.6), sheer=(1.5, 0.6), ent=(24, 15), entp=(1.05, 0.62), enty=(1.8, 9.0), run=(0.7, 2.1, 0.25, 0.55), runy=(3.0, 6.6), bilge=(3.4, 1.4), full=(1.8, 7.0), end=6.0,
             rows=[0, 1.1, 2.3, 3.5, 4.7, 5.9, 7.1, 8.3, 9.8, 12.2], plate=6.2).plan(
    raised=[(0, 10.6, 2.3), (59.6, L, 2.3)], bulwark=[(0, 9.6, 0.95), (11.2, 59.0, 1.05)], hatch=[(13.4, 21.6, 3.1), (28.6, 37.6, 3.3), (44.6, 55.8, 3.3)], coaming=1.15,
    casing=[(67.6, 75.0, 2.1, MD, HS[2])],
    tiers=[dict(a=61.4, b=78.2, x=5.0, y0=T0, y1=HS[1], ex=6.2, doors=(66.0, 74.5), bdoors=(-1.8, 1.8), rooms="cabins", corridor=2.6, win=(0.5, 0.55, 1.5, 1.9)),
           dict(a=62.0, b=76.4, x=4.7, y0=HS[1], y1=HS[2], ex=6.0, e=78.0, doors=(72.6,), bdoors=(0.0,), rooms="cabins", corridor=2.6, win=(0.5, 0.55, 1.5, 1.9)),
           dict(a=62.6, b=69.6, x=4.4, y0=HS[2], y1=HS[3], ex=4.9, f=62.0, doors=(68.4,), bdoors=(), win=(0.85, 0.85, 1.45, 1.3), fwin=(0.85, 0.85, 1.45, 1.1), bulge=0.8, rooms="bridge", cut=lambda p: bat(p))],
    funnels=[(73.0, HS[2], 1.5, 2.2, 5.4, 0.7, ((3.9, 5.4, "black"), (2.9, 3.4, "white")), 4.6)],
    masts=[dict(d=25.0, h=15.5, r=0.42, tree=(9.5, 1.8), old=14.0, house=(3.0, 2.6, 2.1), reach=9.0), dict(d=41.0, h=15.5, r=0.42, tree=(9.5, 1.8), old=11.0, house=(3.0, 2.6, 2.1), reach=9.5)],
    posts=[dict(d=58.4, x=3.4, h=8.5, dir=(-1,), reach=8.5, r=0.3)], boats=[(74.6, 5.3, HS[2])], boat_s=0.8,
    bitts=[(4.6, 2.2), (12.4, None), (40.0, None), (80.0, 3.0)], capstans=[(80.4, 0.0)], windlass=6.4, windlass_s=0.9, cowls=[(70.6, 2.4, HS[2], 0.8), (24.0, 4.4, None, 0.9), (42.4, 4.4, None, 0.9)], anchor=(5.4, 8.4), anchor_s=0.8,
    screws=[(L - 5.0, 0, 2.2, 1.75, 4)], rudder=(L - 3.1, 0.5, 5.2, 2.0), ports=[(4.0, 11, lambda d: float(Y.deck_at(d)) - 1.0, 2.0), (60.4, 79, lambda d: float(Y.deck_at(d)) + 1.25, 2.1), (62, 77, lambda d: float(Y.deck_at(d)) - 1.2, 2.4)], port_s=0.85, binnacle=(65.0, HS[3]), skylights=[(75.6, 0.0, HS[2], 0.8)],
    open=[(19.0, 3.0, 4.2, 1.8, 1), (30.0, 1.9, 2.4, 1.1, 1), (72.0, 4.4, 1.2, 0.9, -1)], rag=0.9, wounds=[(77.0, 3.0, 1.0)], up=1,
    er=[dict(a=62.0, b=77.0, y=1.2, gal=[(3.7, 2.1), (6.2, 2.3)], walk=1.6, kit=[("diesel", 0.0, 65.0, 7, 4.6, 8.6, 1.9), ("diesel", -3.6, 64.0, 4, 1.7, 2.8, 0.8), ("diesel", 3.6, 64.0, 4, 1.7, 2.8, 0.8)])],
    cargo=[("crates", 14, 24, 1.25, 26, 0.7), ("bottles", 14, 40, 1.3, 60, 0.7), ("sacks", 28, 40, 1.25, 40, 0.75), ("pipes", 44, 57, 1.25, 16, 0.6), ("plates", 45, 57, 1.25, 10, 0.5), ("drums", 26, 58, 1.25, 16, 0.8), ("crates", 13, 27, 4.7, 10, 0.8)],
    spec=dict(top=lambda d: float(Y.deck_at(d)), bottom=1.2, first=4, decks=[(4.6, 3.6, 27.0), (4.9, 77.2, 81.6)], holes=[(13.4, 21.6, 3.1)], bulks=[(d, 0.6, lambda d: float(Y.deck_at(d)), h) for d, h in ((9.8, [4.6]), (26.8, []), (42.6, []), (59.6, [1.2]), (77.2, [4.9]))], shafts=[(73.6, 78.6, 0.0, 2.2)], slim=0.012, web=0))
C, W, zd, md = Y.C, Y.W, Y.zd, Y.md


def inner(T, r):
    P = [Y.drift(a, b, 1.2, lambda d: W(d, 2.0) - 0.1, 620 + int(a), 0.8, step=1.8) for a, b in ((10.2, 26.4), (27.2, 42.2), (43.0, 59.2))]
    y = md(68) - 0.0                                                                              # rooms of the poop: galley, stores and mess on the main deck
    for s in (-1, 1): P += [Y.partition(61.0, 80.0, 2.5, y, 2.25, np.arange(63, 79, 4.4), s, 640 + s)] + [box(0.8, 0.95, 2.4, C["grey"]).T(s * (W(70, md(70)) - 0.7), y, zd(d)) for d in (64.4, 72.8)]
    return P + Y.mess(r, 76.0, 81.0, y, 0.5, 4.2) + Y.cables(r, 20, 61, 80, 4.6, lambda d: md(d) + 2.2)


def extra(T, r):
    P = [box(5.6, 0.12, 2.2, C["deck"]).T(0, HS[3], zd(66.4))] if Y.NEW else []
    if Y.NEW: P += Y.mast(66.6, HS[3], HS[3] + 7.0, 0.16, 0.2, tree=(4.6, 1.5), rungs=False) + [box(1.8, 0.2, 0.2, C["white"]).T(0, HS[3] + 5.0, zd(66.2))]
    for s in (-1, 1): P += Y.name("MALDIVE VICTORY", 2.4, lambda d: md(d) + 1.35, 0.5, s, C["white"], 0.12) if Y.NEW else []
    return P


Y.inner, Y.extra = inner, extra


def litter(r, S):
    P = Y.scraps(r, 14, 58, 80, (10.5, 2.4), 660, 0.3, (0.8, 2.6), ("sup", "deck"), 0.6) + Y.scraps(r, 12, 6, 60, (-10.5, 2.4), 690, 0.3, (0.8, 2.6), ("hull", "low", "grey"), 0.7) + Y.stow(r, 0, "drums", 12, 56, 0.0, 0) + [Y.boom((-8.2, 0.3, zd(33)), (-13.0, 0.3, zd(42)), 0.17)]
    S.put("anchor", 63.0, 11.4, 0.4, 0.8, rx=1.4); t = np.linspace(0, 1, 26); P.append(tube([(11.4 - 4.0 * u + 0.8 * np.sin(9 * u), 0.2 + (u > 0.97) * 0.0, zd(63.5 + 24 * u)) for u in t], 0.12, C["black"], seg=5)); return P


def wreck():
    S, T = Y.sink(np.random.default_rng(1981), [dict(roll=7, trim=-0.008, sink=1.0)], extra=litter); return S, [], T


def sail(K): return Y.sail(K)
