"""
The Queen Anne's Revenge: whole as in 1718, or as her site was in Beaufort Inlet while it was dug. Used by Q247567_queen_annes_revenge.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

No drawing of her survives: a small frigate of some 27 m, with her published measures and the look of French merchant frigates of about 1710. The site after the state's archaeologists: a low heap of ballast stones and
iron guns grown together, anchors, and under them a piece of the bottom of the hull. Most of it is now ashore; what is drawn is the site as it was recorded. How the pieces lie is approximate.
"""
import math

import numpy as np

from hullkit import _q
from meshkit import Mesh, fbm
from sailwarkit import Warship, Heap, pieces
from timberkit import colours, man_of_war, rig_out, floor_timbers, cobble, settle, mound
from woodkit import Copies, anchor, timber, P2
from yardkit import keep

L, B, MD, WL = 27.4, 7.6, 4.7, 3.1
NEW, OLD = colours((0.4, 0.33, 0.23), hull=(0.45, 0.31, 0.17), low=(0.72, 0.69, 0.58), upper=(0.38, 0.16, 0.1), trim=(0.78, 0.6, 0.24))
Y = Warship(L, B, MD, WL, NEW, OLD, tiers=[(0, 4.6, MD + 1.5), (17.4, L, MD + 1.95), (23.2, L, MD + 3.5)], rows=[(MD + 0.68, list(np.arange(4.9, 25.4, 2.15)), 0.6, 0.55, 0.72), (MD + 2.55, [18.9, 20.7, 22.5], 0.45, 0.42, 0.5)], rail=0.95, stem=lambda y: 3.0 * np.clip(1 - np.asarray(y, float) / 6.2, 0, 1) ** 1.8,
            post=lambda y: 0.9 * np.clip(1 - np.asarray(y, float) / 5.4, 0, 1), sheer=(0.7, 1.1), bow=(8.0, 4.4, 0.9, 0.5), bowy=(0.9, 3.6), stern=(9.0, 7.0, 0.04, 0.6, 1.1, 0.8), sterny=(1.9, 4.6), bilge=2.2, full=(2.0, 4.0), tumble=(3.6, 9.0, 0.26), rise=(0.9, 1.0, 0.18), strake=0.34, wales=((3.0, 3.25), (4.3, 4.5)), wale=0.08)
C = Y.C


def livery(d, y):
    r = Y.r_of(d, y); w = np.any([(r > a) & (r < b) for a, b in Y.wales], 0); return np.where(w[:, None], C["wale"], np.where((r < WL - 0.15)[:, None], C["low"], np.where((r > MD + 1.7)[:, None], C["upper"], C["hull"])))


Y.livery = livery


def sail(K):
    from sailkit import cannon
    Y.mode(True); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C); g = cannon(2.6, 0.085, True); g.c = np.tile((0.09, 0.09, 0.09), (len(g.v), 1)); Q.add("gun", g, "metal"); P = man_of_war(Y, Q, stern=((6.6, 5),), out=0.62, lanterns=1, hatch=((8.0, 9.4, 0.7), (12.4, 14.6, 0.9)), chan=((5.0, 12.2, 20.2), MD + 0.2), gallery=(24.8, 6.1, 1.5, 1))
    M = [dict(d=4.9, top=10.6, tm=18.0, tg=22.6, yards=[(8.8, 5.6), (16.2, 4.0), (21.2, 2.6)], chan=MD + 0.2, foot=1.4, n=5, r=0.28, crow=0.9), dict(d=12.2, top=13.0, tm=21.6, tg=26.8, yards=[(11.0, 6.4), (19.6, 4.6), (25.2, 3.0)], chan=MD + 0.2, foot=2.4, n=6, r=0.32, crow=1.05), dict(d=20.6, top=8.8, tm=14.6, yards=[(8.0, 3.6), (13.4, 2.7)], crossjack=True, chan=MD + 0.4, n=4, r=0.22, crow=0.75, lateen=(6.2, 9.4, 7.0))]
    S, R, V = rig_out(Y, M, (2.4, Y.top(2) + 0.1, 9.6, 0.5, 3.3, []), lambda u, v: (0.06, 0.055, 0.055), ens=(3.4, 1.9)); m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


def crusted(m, k, seed):
    """Iron grown over with sand and shells."""
    n = m.v / np.maximum(np.linalg.norm(m.v * [0, 1, 1], axis=1, keepdims=True), 0.05) * [0, 1, 1]; m.v = m.v + n * (k * (fbm(m.v, 2.6, seed, 3) - 0.15))[:, None]; m.c = np.array((0.31, 0.29, 0.25)) * (0.6 + 0.8 * fbm(m.v, 2.0, seed + 1, 3))[:, None]; return m


def wreck():
    Y.mode(False); r = np.random.default_rng(1718); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C, bronze=False); cobble(Q)
    from wreckkit import refine
    g = crusted(refine(Q.kinds["gun"][0], 0.3), 0.16, 3); Q.add("gun", g, "artefact")
    h = keep(floor_timbers(Y, 6.0, 15.4, 1.5, 61)); h = h.R(0.0, 0.0, 0.1).T(1.4, 0.06, -2.4); M = [mound(-0.6, 2.4, 3.4, 5.4, 0.85, 0.1, 30, 5), mound(1.2, -5.6, 2.2, 2.6, 0.5, 0.5, 20, 9)]
    H = Heap(-24, 24, -34, 34, 0.12); H.under(h); [H.under(m) for m in M]
    A = [anchor(3.7, C["iron"], C["rib"], False).R(P2 - 0.1, 0, 0).R(0, a, 0).T(x, y, z) for x, y, z, a in ((-1.9, 0.72, 3.4, 0.5), (1.3, 0.85, 1.0, 2.5), (5.2, 0.2, 20.4, 1.2))] + [anchor(2.2, C["iron"], C["rib"], False).R(P2 - 0.06, 0, 0).R(0, 2.0, 0).T(-3.4, 0.14, -17.4)]; A = [crusted(m, 0.06, 40 + i) for i, m in enumerate(A)]; [H.under(m) for m in A]
    pile = 0
    for i in range(260):
        if pile > 12: break
        if H.drop(Q, "gun", r.normal(-0.6, 1.7), r.normal(1.6, 3.0), r.normal(0.5 if i % 3 else 1.9, 0.35), r.choice([0.62, 0.78, 0.94]), 0.4, 0.1): pile += 1
    for x, z, a in ((4.6, 6.8, 0.3), (-5.4, -1.6, 1.4), (3.9, -4.2, 2.4), (-4.4, 9.6, 0.9), (2.6, 11.8, 1.7), (-6.6, 5.2, 2.8), (5.8, -9.4, 0.7), (-2.2, -9.6, 1.2), (0.8, -13.2, 2.2), (6.8, 2.0, 1.1), (-7.4, -6.4, 0.2), (1.6, 16.0, 0.6)): H.drop(Q, "gun", x, z, a, r.choice([0.62, 0.78, 0.94]), 0.5, 0.12)
    for _ in range(330): u = r.random() < 0.7; H.drop(Q, "stone", r.normal(-0.6, 2.3) if u else r.normal(0, 5), r.normal(1.6, 3.8) if u else r.normal(-1, 9), r.uniform(0, 6), r.uniform(0.45, 1.05), 1.2, 0.2)
    for k, n in dict(plank0=16, plank1=8, frame=9, knee=5, ball=34).items():
        for _ in range(n): H.drop(Q, k, r.normal(0.6, 4.4), r.normal(-2, 8), r.uniform(0, 6), r.uniform(0.6, 0.9), 0.4 if k != "ball" else 2, 0.13)
    settle(H, Q, [h, *M, *A], ["gun", "beam0", "beam1", "frame", "knee", "plank2", "plank1", "plank0", "carriage", "stone", "amphora", "bottle", "bowl", "ball"]); print("lift", 0.0); out = [("hull_section", h), ("ballast", keep(M), "loose"), ("anchors", keep(A), "loose")]; return out[:1], [("ballast", keep(M), "artefact"), ("anchors", keep(A), "artefact")], (), Q.list("loose_")
