"""
K-278 Komsomolets: the wreck and the boat of 1984. Used by Q499298_k278_komsomolets.py. The shapes: nuke.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what the Soviet, Russian and Norwegian expeditions have published: upright and whole, the outer hull torn at the bow over the torpedo compartment, whose tubes and holes were covered in 1994 and were still so
in 2019; the recess of the escape capsule empty in the sail; the ventilation pipe from which the leak was filmed; rubber tiles gone in patches. She is shut: there is no way in, nor is one drawn. The list, the size of the
wounds and the lines of the hull are approximate.
"""
import math

import numpy as np

import nuke as N
from hullkit import corrode, bar
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep
from subkit import ring
from warkit import P2
from wreckkit import refine
from yardkit import keep, both

OLD = dict(N.OLD); OLD.update(hull=(0.3, 0.3, 0.305), low=(0.29, 0.29, 0.29), sup=(0.3, 0.3, 0.305)); TI = np.array((0.62, 0.63, 0.62))
Y = N.build(117.5, 10.7, 13.0, 40.0, aft=0.5, blunt=0.42, tip=0.7, old=OLD); L = Y.L; SD = 45.0; SAIL = (25.0, 3.1, 3.9)


def bare(Y, seed, much=0.62):
    """Where the rubber has come away: whole tiles, thicker in some parts (positive = gone)."""
    def f(p): d = Y.dist(p); q = np.c_[np.floor(d / 0.9), np.floor(np.arctan2(p[:, 0], p[:, 1] - Y.R) * Y.R / 0.9), np.zeros(len(d))]; return (0.75 * fbm(p, 0.13, seed, 3) + 0.25 * fbm(q, 0.7, seed + 1, 2) - much) * 9
    return f


def tail(lost=()):
    C = Y.C; P = [N.after(Y, 103.5, (4.4, 3.9, 4.6), 5.6, 3.4, 0.5, 7, 5.2, 0.9, lost=lost, hub=1.2)]; P.append(refine(lathe([(0, 3.4), (0.5, 3.1), (0.85, 2.2), (0.95, 0.6), (0.8, -1.6), (0.35, -3.0), (0, -3.3)], C["hull"], seg=18, axis="z"), 1.3).T(0, Y.R + 6.5, Y.zd(106.8))); return P


def wreck():
    Y.mode(False); r = np.random.default_rng(278); C, zd = Y.C, Y.zd; top = lambda d: Y.R + float(Y.ro(d)); lay = N.put(Y, L / 2, -0.07, 0.0, 0, 0, 1, trim=0.008, warp=0.06)
    holes = ((9.5, -0.95, 3.2, 1.7), (14.5, 0.55, 2.4, 1.2), (6.5, 0.9, 1.5, 0.9), (20.5, -0.35, 1.6, 0.7), (62, 1.1, 1.3, 0.6)); wounds = N.spots(Y, holes, 61, 1.5); off = bare(Y, 9, 0.565)
    h = N.shell(Y, 0.001, L - 0.05, 5, lambda p: np.maximum(wounds(p), off(p)), 0.0, n=48, step=1.2, cell=1.5, fine=0.6); C0 = Y.C; Y.C = dict(C0, hull=TI, low=TI * 0.9); under = N.shell(Y, 0.001, L - 0.1, 6, wounds, 0.0, n=44, step=1.4, cell=1.8, fine=0.7, dent=0.01); under.v[:, :2] = [0, Y.R] + (under.v[:, :2] - [0, Y.R]) * 0.985; Y.C = C0; h = keep([h, under])
    P = [h]; inn = lambda d, th: ((np.maximum(Y.ro(d) - 0.95, 0.05)) * np.sin(th), Y.R - np.maximum(Y.ro(d) - 0.95, 0.05) * np.cos(th)); P.append(ring(zd, inn, 3.2, 68, tuple(TI * 0.8), 7, False, n=36, step=1.6, rot=0.0, plate=5.0, cell=2.6, fine=1.2, dent=0.015)); P += Y.ribs(4.0, 24, 1.0, g=0.05, deep=0.8, w=0.07, col=C["black"]) + Y.ribs(60, 64, 1.0, g=0.05, deep=0.8, w=0.07, col=C["black"])
    # what was put over the tubes and the holes in the torpedo compartment
    for d, t, u, v in ((9.8, -1.0, 1.0, 0.9), (14.2, 0.55, 0.9, 0.7)): x, y = (Y.ro(d) - 0.88) * math.sin(t), Y.R + (Y.ro(d) - 0.88) * math.cos(t); P += [refine(box(2 * v, 0.06, 2 * u, C["grey"]), 0.8).R(0, 0, -t).T(x, y, zd(d))] + [cyl(0.04, 0.04, 0.1, C["black"], seg=6).T(e * v * 0.85, 0.05, q).R(0, 0, -t).T(x, y, zd(d)) for e in (-1, 1) for q in np.linspace(-0.85 * u, 0.85 * u, 5)]
    for i, (t, d) in enumerate(((0.55, 3.0), (-0.55, 3.0), (0.95, 3.4), (-0.95, 3.4), (1.35, 3.9), (-1.35, 3.9))): P.append(both(Mesh(*N.skinpatch(Y, d, d + 1.1, t - 0.09, t + 0.09, 0.05), C["deck"])))
    # the sail: the well of the capsule open on top, forward
    zc = 5.6; s = N.fin(SAIL[0], SAIL[1], SAIL[2], C["sup"], full=1.35, top=0.86, crown=0.7); s = corrode(refine(s, 1.3), 0.0, 71, cell=1.3, fine=0.5, thick=0.06, cut=lambda p: np.where(p[:, 1] > SAIL[2] * 0.7, np.maximum(1.0 - np.hypot(p[:, 0] / 1.05, (p[:, 2] - zc) / 1.9), 0.42 - np.min([np.hypot(p[:, 0], p[:, 2] - q) for q in (1.4, 0.1, -1.4)], 0)), -3) * 1.0)
    W = [refine(cyl(1.02, 1.02, 3.0, C["deck"], seg=22, caps=False), 0.9).S(1, 1, 1.85), refine(cyl(1.02, 1.02, 0.06, C["deck"], seg=22), 0.9).S(1, 1, 1.85), lathe([(0.45, 0.05), (0.45, 0.25), (0.36, 0.25), (0.36, 0.05)], C["grey"], seg=16)] + [box(0.12, 0.35, 0.3, C["grey"]).T(0.85 * math.sin(a), 0.05, 1.6 * math.cos(a)) for a in np.linspace(0.4, 6.0, 7)]; W = keep([N.both(W[0])] + W[1:]).T(0, SAIL[2] - 3.35, zc); M = [refine(cyl(0.24, 0.2, SAIL[2] - 0.35, C["grey"], seg=12), 1.2).T(0, 0, q) for q in (1.4, 0.1, -1.4)]
    P.append(keep([s, W] + M).T(0, top(SD) - 0.45, zd(SD)))
    # the ventilation pipe behind the sail, a trunk's hatch, what is left of the rails
    P += [refine(tube([(1.1, top(62) - 1.1, zd(62)), (1.15, top(62) - 0.1, zd(62)), (1.3, top(62) + 0.25, zd(62.4)), (1.7, top(62) + 0.28, zd(62.7))], 0.2, C["grey"], seg=10), 0.8), lathe([(0.27, 0), (0.27, 0.12), (0.18, 0.12), (0.18, 0)], C["grey"], seg=12).T(1.13, top(62) - 0.18, zd(62))] + [q for d in (27.0, 78.0) for q in (lathe([(0.52, 0), (0.55, 0.08), (0.42, 0.12), (0, 0.13)], C["deck"], seg=18).T(0, top(d) - 0.05, zd(d)), )] + tail()
    h = keep(P); lay.rest(h.v, 2.0, 0.4); h.v = lay(h.v); out = [("hull", h)]
    D = [box(0.78, 0.07, 0.78, (0.12, 0.12, 0.125)).R(r.normal(0, 0.2), r.uniform(0, 6.28), r.normal(0, 0.2)).T(r.choice([-1, 1]) * (5.2 + abs(r.normal(0, 4))), 0.06, r.uniform(-52, 56)) for _ in range(170)] + Y.scraps(r, 16, 2, 30, (-8, 2.5), 700, 0.1, (0.6, 2.4), ("hull", "deck", "low"), 0.8) + Y.scraps(r, 8, 30, 90, (8, 3), 740, 0.1, (0.5, 1.6), ("hull", "deck"), 0.5) + N.debris(Y, r, (-9, 4, 34, 60), 6, 0, 10); out.append(("debris_field", keep(D), "loose")); return N.report(out), [], []


def sail():
    Y.mode(True); Y.C = dict(Y.C, hull=(0.27, 0.27, 0.28), low=(0.25, 0.25, 0.26), sup=(0.29, 0.29, 0.3)); C, zd = Y.C, Y.zd; top = lambda d: Y.R + float(Y.ro(d)); s = refine(N.fin(SAIL[0], SAIL[1], SAIL[2], C["sup"], full=1.35, top=0.86, crown=0.7), 3.5); P = [N.shell(Y, 0.001, L - 0.05, 1), s.T(0, top(SD) - 0.45, zd(SD))]; y = top(SD) - 0.45 + SAIL[2]
    P += [lathe([(1.0, 0), (1.0, 0.04), (0, 0.06)], C["deck"], seg=24).S(1, 1, 1.8).T(0, y + 0.0, zd(SD) + 5.6)] + [refine(cyl(0.2, 0.17, h, C["grey"], seg=12), 1.5).T(0, y - 0.2, zd(SD) + q) for q, h in ((1.4, 3.2), (0.1, 2.3), (-1.4, 1.5))] + [box(0.5, 0.35, 0.04, C["deck"]).T(e * 0.45, y - 1.0, zd(SD) + SAIL[0] / 2 - 0.75) for e in (-1, 1)] + tail()
    P += N.fittings(Y, (27.0, 63.0, 78.0), [(d, 0.75, s * t - 0.05, s * t + 0.05) for t in (0.95, 2.35) for d in np.arange(16, 92, 2.2) for s in (-1, 1)], cleats=(18, 30, 62, 74, 88)) + N.nose_lines(Y, 3, (0.55, 0.95, 1.35), 3.2, 1.0, 0.06); P += [N.plane(2.6, 2.4, 1.7, 0.32, C["hull"], s).T(s * (float(Y.ro(17)) - 0.35), Y.R + 0.9, zd(16)) for s in (-1, 1)]
    return N.weathered(P)
