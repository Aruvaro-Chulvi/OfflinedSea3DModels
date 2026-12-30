"""
USS Thresher (SSN-593): the wreck and the boat of 1963. Used by Q2164015_uss_thresher.py. The shapes: nuke.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what the US Navy has published: the pressure hull burst and the boat broken in major sections (bow, sonar dome, operations spaces, engineering spaces, tail, and the sail, upside down) amid a wide field of
debris. How each piece lies, how it is crushed and how far apart they are is approximate: they are drawn closer together than they really are.
"""
import math

import numpy as np

import nuke as N
from meshkit import box, cyl, lathe, tube, crumple, fbm
from warkit import P2
from wreckkit import refine
from yardkit import keep, both

Y = N.build(84.9, 9.65, 9.0, 34.0, aft=0.45, blunt=0.52, tip=0.55); L = Y.L; SD = 23.0; SAIL = (5.8, 1.55, 4.4); SPL = (0.7, 2.3, 3.0, 2.3, 1.5)


def sphere(C, r=2.3):
    """The sonar sphere: its transducers in rows."""
    P = [refine(lathe([(r * math.sin(a), -r * math.cos(a)) for a in np.linspace(0.02, math.pi - 0.02, 13)], C["grey"], seg=24), 1.3)]
    for a in np.linspace(0.5, 2.5, 11):
        n = int(26 * math.sin(a))
        for k in range(n): t = 2 * math.pi * k / n; P.append(cyl(0.13, 0.12, 0.12, C["black"], seg=6).T(0, r - 0.02, 0).R(a, 0, 0).R(0, t, 0))
    return keep(P)


def wreck():
    Y.mode(False); r = np.random.default_rng(593); C, zd = Y.C, Y.zd; out = []
    def piece(name, a, b, kind, roll, yaw, x, z, sink, sq, seed, extra=(), trim=0.0, closed=False, lie=1, decks=(2.3, 4.7, 7.0), holes=(), dents=0.25):
        e = ([] if a < 1 else [(a, -1)]) + ([] if closed else [(b, 1)]); cut = N.torn(Y, e, seed, 2.6); hp = N.spots(Y, holes, seed) if holes else None; h = N.shell(Y, max(0.001, a - 3), min(L - 0.05, b + 3), seed, (lambda p: np.maximum(cut(p), hp(p))) if hp else cut, 0.025)
        g = N.guts(Y, r, max(a, 2.5), min(b, 68.0), kind, lie, seed * 10, decks=decks, ends=e, k=0.85); h = keep([h, *extra]); lay = N.put(Y, (a + b) / 2, roll, yaw, x, z, seed, trim, 0.2)
        for q in sq: h.v, g.v = q(h.v), q(g.v)
        crumple(h, dents, 0.22, seed + 3); lay.rest(h.v, sink, 0.8); h.v, g.v = lay(h.v), lay(g.v); out.extend([(name + "_section", h)] + ([(name + "_inside", g)] if len(g.f) else []))
    piece("operations", 27, 45, "operations", 0.62, -0.6, -28, -4, 1.7, [N.pinch(Y, 28, 6, 1.06, 0.62), N.pinch(Y, 45, 5, 0.7, 0.92)], 21, holes=((36, 0.5, 2.6, 2.0),))
    piece("bow", 0, 9.5, "machinery", 0.2, 0.35, 2, 44, 1.5, [N.pinch(Y, 9.5, 3.5, 0.9, 0.78)], 11, trim=-0.08, decks=(2.6, 5.2))
    piece("engineering", 50, 67, "engine", -0.45, 2.75, 27, -46, 1.8, [N.pinch(Y, 50, 6, 0.74, 0.9), N.pinch(Y, 60, 5, 1.0, 0.9)], 31, lie=-1, holes=((57, -0.6, 2.4, 1.6),))
    piece("stern", 70.5, L, "none", -1.0, 1.25, 64, -76, 0.9, [N.pinch(Y, 70.5, 3, 0.85, 0.85)], 41, extra=[N.after(Y, 75.6, (4.2, 3.4, 3.9), 3.2, 2.1, 0.4, 5, 4.7, 0.5, bare=(3,))], closed=True, lie=-1, decks=(), dents=0.12)
    s = N.sail(Y, *SAIL, SPL, masts=4, cut=lambda p: 1.5 * (fbm(p, 0.5, 71, 3) - 0.5) * 2 - 1.1 + 1.6 * (p[:, 1] < 0.7), seed=71); crumple(s, 0.16, 0.5, 72); s.R(0, 0, math.pi - 0.14).R(0.06, 1.95, 0); s.T(-46, -np.percentile(s.v[:, 1], 1.5) - 0.45, 34); out.append(("sail_section", s))
    q = sphere(C); q.v[:, 1] *= 0.86; crumple(q, 0.18, 0.4, 5); q.R(0.5, 0.3, 0.2); q.T(-22, -q.v[:, 1].min() - 0.7, 62); d = N.shell(Y, 0.001, 6.5, 81, N.torn(Y, [(4.2, 1)], 82, 2.2), 0.05); d.v[:, 1] -= Y.R; d.v[:, 2] -= zd(3); crumple(d, 0.35, 0.3, 83); d.R(-0.9, 0, 0).R(0, 2.2, 0); d.T(-31, -np.percentile(d.v[:, 1], 2) - 0.8, 68); out.append(("sonar_dome", keep([q, d])))
    A = (0, 24, -80, 84); D = N.panels(Y, r, 24, 12, 48, A, 500) + N.debris(Y, r, A, 60, 130, 60); out.append(("debris_field", keep(D), "loose")); mud = [N.rim(-28, -4, -0.6, 9, 13, 1.1, 1), N.rim(27, -46, 2.75, 9, 13, 1.1, 2)]
    return N.report(out), [], mud


def sail():
    Y.mode(True); C, zd = Y.C, Y.zd; y = Y.R + float(Y.ro(SD)); P = [N.shell(Y, 0.001, L - 0.05, 1), N.sail(Y, *SAIL, SPL, masts=4).T(0, y - 0.28, zd(SD)), N.after(Y, 75.6, (4.2, 3.4, 3.9), 3.2, 2.1, 0.4, 5, 4.7, 0.5)]
    P += N.fittings(Y, (15.0, 34.0, 53.0), [(d, 0.5, s * 2.75 - 0.12, s * 2.75 + 0.12) for d in (10, 11, 12, 60, 61.2) for s in (-1, 1)], cleats=(11, 28, 40, 58)); P += [refine(both(box(0.03, 0.25, 40, C["black"])), 4).T(-1.5, Y.R + math.sqrt(Y.R ** 2 - 1.5 ** 2) - 0.12, zd(42))]
    P += [both(N.Mesh(*N.skinpatch(Y, 24 + 0.5 * i, 26.6 + 0.5 * i, s * t - 0.07, s * t + 0.07, 0.012), C["black"])) for s in (-1, 1) for i, t in enumerate((1.45, 1.75))]
    return N.weathered(P)
