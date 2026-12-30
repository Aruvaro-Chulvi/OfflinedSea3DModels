"""
U-352 (Type VIIC): the wreck and the boat of May 1942. Used by Q32804_u352.py. The shapes: uboat.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the nomination of the site to the US National Register of Historic Places (2015; public domain): in one piece in some 34 m, listing 45° to starboard, partly buried; the outer plating mostly gone, the bow
tubes, the port bow plane and the windlass in view; the gun blown off its mount; the conning tower some three metres above the hull without most of its plating, its hatch open; every hatch open; saddle tanks partly rotted;
the port shaft without its screw (taken in 1979), the port rudder and plane in view, those to starboard buried.
"""
import math

import numpy as np

import uboat as U
from yardkit import keep, Fall

Y = U.build(67.1); L = Y.L; LAY = Fall(L, -math.pi / 4, 0.0, 33.0, 310, trim=-0.004, warp=0.05)


def wreck():
    U.set_mode(Y, False); r = np.random.default_rng(352); zd = Y.zd
    h = keep(U.wreck_hull(Y, holes=((13.2, -0.9, 0.95, 0.8),), casing=0.2, ends=0.25, saddles=0.6, seed=15, gone=("pscrew",), bare=0.62)); i = keep(U.inside(Y, None, r, -1)); LAY.rest(h.v, 1.15, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); lo, hi = float(h.v[:, 0].min()), float(h.v[:, 0].max()); print("x", round(lo, 1), round(hi, 1), "lift", round(float(LAY.lift), 2))
    up = 1 if float(LAY(np.array([[0, 6, 0.]]))[0, 0]) > float(LAY(np.array([[0, 0, 0.]]))[0, 0]) else -1; e = hi if up > 0 else lo
    P = Y.scraps(r, 22, 4, 63, (e - up * 0.2, 1.5), 700, 0.06, (0.5, 1.8), ("hull", "deck", "low"), 0.6) + Y.scraps(r, 10, 6, 60, (lo - 0.6 if up > 0 else hi + 0.6, 0.8), 760, 0.06, (0.4, 1.2), ("hull", "low"), 0.6)
    out = [("hull", h), ("inside", i), ("debris_field", keep(P), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], [], []


def sail(K): return U.sail(Y, K)
