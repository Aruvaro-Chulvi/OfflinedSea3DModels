"""
U-85 (Type VIIB): the wreck and the boat of April 1942. Used by Q571310_u85.py. The shapes: uboat.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the nomination of the site to the US National Register of Historic Places (2015; public domain): on her starboard side, listing about 80°, in some 30 m; very little of the outer plating left, the four bow
tubes bare, some with their torpedoes; the port bow plane off and on the sand, the capstan bare, the anchor windlass broken off beside the bow; the 88 mm gun in place, swung a little to port; the bridge's plating gone round the
conning tower; behind it the hole of the Roper's gun, since enlarged; every hatch open; the saddle tanks open to the sea; an air flask, the steering quadrant and a pair of bitts on the sand.
"""
import math

import numpy as np

import uboat as U
from hullkit import Things, _q
from meshkit import box, lathe, tube, crumple
from warkit import P2
from woodkit import Copies
from wreckkit import refine
from subkit import foil
from yardkit import keep, Fall

Y = U.build(66.5); L = Y.L; LAY = Fall(L, -1.396, 0.0, 33.0, 300, trim=0.006, warp=0.05)


def wreck():
    U.set_mode(Y, False); r = np.random.default_rng(85); C, zd = Y.C, Y.zd
    h = keep(U.wreck_hull(Y, holes=((36.6, 0.75, 1.5, 0.95),), casing=0.3, ends=0.22, saddles=0.55, seed=8, pgone=("p",), gunpos=(0, 0.35, 0), bare=0.85)); i = keep(U.inside(Y, None, r, -2)); LAY.rest(h.v, 0.75, 2.0); h.v, i.v = LAY(h.v), LAY(i.v); s = 1.0 if h.v[:, 0].max() > -h.v[:, 0].min() else -1.0
    lo, hi = float(h.v[:, 0].min()), float(h.v[:, 0].max()); up = 1 if float(LAY(np.array([[0, 6, 0.]]))[0, 0]) > float(LAY(np.array([[0, 0, 0.]]))[0, 0]) else -1; e = hi if up > 0 else lo; print("deck to", up, "x", round(lo, 1), round(hi, 1), "lift", round(float(LAY.lift), 2))
    P = [refine(foil(1.5, 1.3, 0.95, 0.16, C["low"], 0.25), 0.7).R(0.1, 0.8, 0.05).T(e + up * 1.0, 0.12, zd(6.5)), refine(lathe([(0, 1.7), (0.17, 1.6), (0.23, 1.4), (0.23, -1.4), (0.17, -1.6), (0, -1.7)], C["grey"], seg=12, axis="z"), 1).R(0, 0.7, 0).T(e + up * 2.2, 0.1, zd(39)), keep([refine(box(0.8, 0.4, 0.9, C["grey"]), 0.8), lathe([(0.3, -0.5), (0.3, 0.5)], C["grey"], seg=12, axis="x").T(0, 0.5, 0)]).R(0.3, 0.5, 0.4).T(e + up * 1.6, -0.05, zd(3.6)),
         keep([lathe([(0.55, -0.05), (0.62, 0), (0.55, 0.05)], C["grey"], seg=14), box(1.1, 0.07, 0.12, C["grey"]).T(0, -0.03, 0)]).R(0.12, 0, 0.1).T(e + up * 1.5, 0.08, zd(60.5)), keep([box(0.3, 0.1, 0.8, C["grey"])] + [lathe([(0.1, 0.1), (0.1, 0.4), (0.13, 0.42), (0, 0.45)], C["grey"], seg=9).T(0, 0, q) for q in (-0.25, 0.25)]).R(0.1, 1.1, 0.5).T(e + up * 2.4, 0.05, zd(57))]
    P += Y.scraps(r, 20, 4, 62, (e + up * 1.8, 1.4), 700, 0.06, (0.5, 1.7), ("hull", "deck", "low"), 0.6) + Y.scraps(r, 9, 6, 60, (lo - 1.2 if up > 0 else hi + 1.2, 0.7), 760, 0.06, (0.4, 1.2), ("hull", "low"), 0.6)
    out = [("hull", h), ("inside", i), ("debris_field", keep(P), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], [], []


def sail(K): return U.sail(Y, K)
