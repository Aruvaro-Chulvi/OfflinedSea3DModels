"""
ARA San Juan (S-42): the wreck and the boat of 2017. Used by Q5653859_ara_san_juan.py. The shapes: nuke.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what the Argentine Navy said of the first photographs (November 2018): the hull burst inwards by the pressure; the bow in one piece, some 25 m long, dished in, its torpedo tubes without their outer doors and the
light plating of the ballast tanks gone; the cone of the stern with its shaft and propeller, half buried; the sail, torn off; everything within some 80 by 100 m. How each piece lies and what is inside is approximate.
"""
import math

import numpy as np

import nuke as N
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm
from warkit import P2
from wreckkit import refine
from yardkit import keep, both

BLACK = dict(N.NEW); BLACK.update(hull=(0.17, 0.173, 0.18), low=(0.16, 0.162, 0.168), sup=(0.18, 0.183, 0.19), deck=(0.24, 0.24, 0.245)); Y = N.build(66.0, 7.3, 8.0, 22.0, aft=0.55, blunt=0.45, tip=0.42, new=BLACK); L = Y.L; SD = 25.5; SAIL = (9.2, 1.85, 5.0)
TUBE = [(0.62, 4.75), (-0.62, 4.75), (1.75, 4.6), (-1.75, 4.6), (0.62, 3.2), (-0.62, 3.2)]


def tubes(Y, a=2.6, ln=5.2):
    P = []
    for x, y in TUBE: P += [refine(lathe([(0.33, 0), (0.33, ln)], Y.C["grey"], seg=16, axis="z"), 1.3).T(x, y, Y.zd(a + ln)), lathe([(0.41, -0.09), (0.41, 0.09), (0.28, 0.09), (0.28, -0.5)], Y.C["grey"], seg=16, axis="z").T(x, y, Y.zd(a)), lathe([(0.27, -0.75), (0, -0.7)], Y.C["black"], seg=14, axis="z").T(x, y, Y.zd(a))]
    return P


def wreck():
    Y.mode(False); r = np.random.default_rng(42); C, zd = Y.C, Y.zd; out = []
    def lay(name, h, g, l, sink, q=0.8): l.rest(h.v, sink, q); h.v = l(h.v); out.append((name + "_section", h)); (g is not None and len(g.f)) and (g.__setattr__("v", l(g.v)), out.append((name + "_inside", g)))
    # the bow: the pressure hull from the tubes to 26 m, dished in, bare of its light plating but for rags
    e = [(26, 1)]; dome = lambda d, th, f=N.outer(Y, -0.28): f(d, th); from subkit import ring, disc
    bare = lambda p: np.maximum(N.torn(Y, e, 3)(p), (fbm(p, 0.3, 9, 3) - 0.40) * 9 * (1 - 0.0)); skin = N.shell(Y, 0.6, 29, 5, bare, 0.03); body = ring(zd, dome, 5.0, 29, C["low"], 6, False, n=40, step=1.2, rot=0.015, cut=N.torn(Y, e, 3), plate=4.0, rows=8, cell=1.9, fine=0.7, dent=0.02); front = disc(zd, dome, 5.02, C["low"], 1, new=False, seed=7, rot=0.02, m=6)
    h = keep([skin, body, front] + tubes(Y)); g = N.guts(Y, r, 5.6, 26, "machinery", 1, 100, decks=(1.7, 3.95), ends=e, k=0.7)
    dish = lambda v: np.c_[v[:, 0] * (1 + 0.1 * np.exp(-((Y.dist(v) - 15) / 5) ** 2)), v[:, 1] - np.clip((v[:, 1] - Y.R) / Y.R, 0, 1) ** 0.8 * (2.0 * np.exp(-((Y.dist(v) - 15.5) / 4.5) ** 2) + 1.3 * np.exp(-((Y.dist(v) - 24) / 3) ** 2)), v[:, 2]]
    for m in (h, g): m.v = N.pinch(Y, 26, 5, 0.86, 0.8)(dish(m.v))
    crumple(h, 0.22, 0.3, 8); lay("bow", h, g, N.put(Y, 14, 0.28, 0.5, 6, 14, 1, trim=-0.05), 1.3)
    # the after part of the pressure hull, crushed
    e = [(32, -1), (49, 1)]; h = N.shell(Y, 29, 52, 21, lambda p: np.maximum(N.torn(Y, e, 23, 2.6)(p), N.spots(Y, [(41, 0.8, 2.6, 1.8)], 24)(p)), 0.03); g = N.guts(Y, r, 32, 48, "engine", -1, 200, decks=(1.7, 3.95), ends=e, k=0.72)
    for m in (h, g): m.v = N.pinch(Y, 47, 6, 0.75, 0.62)(N.pinch(Y, 33, 5, 1.05, 0.66)(m.v))
    crumple(h, 0.3, 0.28, 25); lay("hull", h, g, N.put(Y, 41, -0.5, -0.75, -20, -10, 2), 2.0)
    # the cone of the stern
    h = keep([N.shell(Y, 51, L - 0.05, 31, N.torn(Y, [(54, -1)], 33, 1.6), 0.02), N.after(Y, 57.8, (3.0, 2.6, 2.9), 2.6, 1.7, 0.32, 5, 3.6, 0.4, bare=(2,))]); crumple(h, 0.12, 0.4, 34); lay("stern", h, N.guts(Y, r, 54, 57, "none", 1, 300, decks=(), ends=[(54, -1)]), N.put(Y, 60, 0.6, 2.2, 28, -30, 3, trim=0.12), 1.7)
    s = N.sail(Y, *SAIL, None, masts=5, cut=lambda p: (fbm(p, 0.45, 71, 3) - 0.5) * 3.2 - 0.9 + 1.7 * (p[:, 1] < 0.8), seed=71); s.v[:, 1] -= SAIL[2] / 2; crumple(s, 0.14, 0.4, 72); s.R(0, 0, 1.42).R(0.05, -1.0, 0); s.T(-22, -np.percentile(s.v[:, 1], 1.5) - 0.3, 26); out.append(("sail_section", s))
    A = (0, 17, -38, 42); D = N.panels(Y, r, 16, 26, 50, A, 500) + N.debris(Y, r, A, 60, 110, 50); out.append(("debris_field", keep(D), "loose")); return N.report(out), [], [N.rim(28, -30, 2.2, 5, 8, 0.9, 1)]


def sail():
    Y.mode(True); C, zd = Y.C, Y.zd; y = Y.R + float(Y.ro(SD)); w = 1.2; P = [N.shell(Y, 0.001, L - 0.05, 1), N.sail(Y, *SAIL, None, masts=5, full=1.12).T(0, y - 0.25, zd(SD)), N.after(Y, 57.8, (3.0, 2.6, 2.9), 2.6, 1.7, 0.32, 5, 3.6, 0.4)]
    P += N.fittings(Y, (13.0, 36.5, 49.0), [(d, 0.6, s * 2.6 - 0.1, s * 2.6 + 0.1) for d in np.arange(5, 13, 1.2) for s in (-1, 1)] + [(d, 0.5, s * 0.62 - 0.05, s * 0.62 + 0.05) for d in np.r_[np.arange(6, 20, 1.6), np.arange(32, 48, 1.6)] for s in (-1, 1)], cleats=(8, 18, 34, 46))
    P += [N.plane(1.9, 1.7, 1.2, 0.24, C["hull"], s).T(s * (float(Y.ro(6.2)) - 0.3), Y.R - 0.7, zd(5.4)) for s in (-1, 1)]
    for x, yy in TUBE:                                                                       # the outlines of the doors of the tubes, on the bow
        t = math.atan2(x, yy - Y.R); rr = math.hypot(x, yy - Y.R); d = next(q for q in np.linspace(0.01, 6, 400) if float(Y.ro(q)) >= rr); a = 0.36 / max(rr, 0.5); P.append(both(Mesh(*N.skinpatch(Y, d, d + 0.35, t - a, t + a, 0.012), C["black"])))
    return N.weathered(P)
