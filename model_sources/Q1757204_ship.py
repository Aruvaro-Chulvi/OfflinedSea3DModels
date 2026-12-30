"""
USS Scorpion (SSN-589): the wreck and the boat of 1960. Used by Q1757204_scorpion.py. The shapes: nuke.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after what the US Navy has published: broken in two; the bow with its torpedo room, whole but pinched, the hatch of the forward escape trunk missing, in the trench it cut in the ooze; the after part in a second trench,
its engine room driven some 15 m forward into the machinery space; the sail torn off, on its port side, its after part gone; the shaft out of the hull; the operations compartment in pieces, mainly to the north of the big ones.
"""
import math

import numpy as np

import nuke as N
from hullkit import corrode
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep
from warkit import P2
from wreckkit import refine
from yardkit import keep, screw

Y = N.build(76.7, 9.65, 13.0, 41.0, aft=0.47, blunt=0.5, tip=0.55); L = Y.L; SD = 25.0; SAIL = (8.4, 1.9, 5.3); SPL = (1.5, 2.9, 3.1, 2.6, 1.7)


def wreck():
    Y.mode(False); r = np.random.default_rng(589); C, zd = Y.C, Y.zd; out = []
    # the bow: 0…17.5 m, open at its after end
    lay = N.put(Y, 9, 0.24, 0.44, 0, 12, 1, trim=-0.1); e = [(17.5, 1)]; hatch = (13.4, 0.0, 0.52, 0.52); cut = N.torn(Y, e, 3); hp = N.spots(Y, [hatch], rough=0.0); h = N.shell(Y, 0.001, 20.5, 5, lambda p: np.maximum(cut(p), hp(p)), 0.015); g = N.guts(Y, r, 4.2, 17.6, "torpedo", 1, 100, ends=e)
    top = Y.R + float(Y.ro(13.4)); x = keep([h, lathe([(0.62, -0.1), (0.62, 0.05), (0.5, 0.05), (0.5, -1.3)], C["grey"], seg=20).T(0, top, zd(13.4))]); q = N.pinch(Y, 17.5, 5.5, 0.8, 0.86); x.v, g.v = q(x.v), q(g.v); lay.rest(x.v, 2.4, 0.5); x.v, g.v = lay(x.v), lay(g.v); out += [("bow_section", x), ("bow_inside", g)]
    # the after part: the machinery space, and driven into it the cone of the engine room
    lay = N.put(Y, 55, -0.32, 2.62, -25, -62, 7, trim=0.06); a, b = 40.0, 53.0; e = [(a, -1), (b, 1)]; cut = N.torn(Y, e, 21, 2.6); m = N.shell(Y, a - 3, b + 3, 22, cut, 0.02); g1 = N.guts(Y, r, a - 0.5, b - 4.0, "machinery", -1, 200, ends=[(a, -1)])
    fl = lambda v: np.c_[v[:, 0] * (1 + 0.13 * np.exp(-((Y.dist(v) - b) / 2.4) ** 2)), Y.R + (v[:, 1] - Y.R) * (1 + 0.13 * np.exp(-((Y.dist(v) - b) / 2.4) ** 2)), v[:, 2]]; m.v = fl(N.pinch(Y, a, 4.5, 0.84, 0.78)(m.v)); g1.v = N.pinch(Y, a, 4.5, 0.84, 0.78)(g1.v)
    c0 = 53.5; e2 = [(c0, -1)]; k = N.shell(Y, c0 - 2.5, L - 0.05, 31, N.torn(Y, e2, 33, 1.4), 0.02); g2 = N.guts(Y, r, c0, 66, "engine", -1, 300, ends=e2, k=0.8); t = N.after(Y, 67.3, (4.1, 3.6, 3.9), 3.3, 2.1, 0.4, 5, 4.6, 0.5, lost=("screw",), bare=(2, 3))
    sh = 13.5; T = keep([k, t]); T.v = N.pinch(Y, c0, 6, 0.93, 0.93)(T.v); T.v[:, 2] += sh; g2.v = N.pinch(Y, c0, 6, 0.93, 0.93)(g2.v); g2.v[:, 2] += sh; h = keep([m, T]); g = keep([g1, g2]); lay.rest(m.v, 2.3, 0.5); h.v, g.v = lay(h.v), lay(g.v); out += [("stern_section", h), ("stern_inside", g)]
    # the sail on its port side, its after part gone
    s = N.sail(Y, *SAIL, SPL, cut=lambda p: (-p[:, 2] - 1.7) + 2.2 * (fbm(p, 0.6, 71, 3) - 0.5), seed=71, lost=(1,)); s.v[:, 1] -= SAIL[2] / 2; crumple(s, 0.14, 0.5, 72); s.v = s.v[:, [0, 1, 2]]; s.R(0, 0, -P2 * 0.94).R(0.05, 1.2, 0); s.T(14, -np.percentile(s.v[:, 1], 1) - 0.25, -24); out.append(("sail_section", s))
    # the shaft with its screw, a blade short
    p = screw(2.3, 5, C["brass"], hub=0.2); q = p.v[p.f].mean(1); an = (np.arctan2(-q[:, 0], q[:, 1]) / (2 * math.pi) * 5) % 5; ok = ~((np.abs(an - 2) < 0.5) & (np.hypot(q[:, 0], q[:, 1]) > 0.6)); p = Mesh(p.v, p.f[ok], p.c); w = keep([p, refine(tube([(0, 0, 0), (0, 0, 13.5)], 0.27, C["grey"], seg=12), 1.6), refine(lathe([(0.55, 0.9), (0.6, 0), (0.3, -1.2), (0, -1.5)], C["brass"], seg=16, axis="z"), 1)]).R(0.12, 0, 0).R(0, 0.7, 0); w.T(-42, 1.55, -84)
    out.append(("shaft", w)); A = (4, 20, -26, 84); d = N.panels(Y, r, 26, 20, 38, A, 500) + N.debris(Y, r, A, 46, 150, 46) + N.debris(Y, r, (-22, 9, -80, -40), 14, 10, 14, 1500); out.append(("debris_field", keep(d), "loose")); mud = [N.rim(0, 12, 0.44, 8.5, 13.5, 1.9, 1), N.rim(-25, -58, 2.62, 8.5, 17, 1.9, 2)]
    return N.report(out), [], mud


def sail():
    Y.mode(True); C, zd = Y.C, Y.zd; y = Y.R + float(Y.ro(SD)); P = [N.shell(Y, 0.001, L - 0.05, 1)] + [N.sail(Y, *SAIL, SPL, masts=5).T(0, y - 0.28, zd(SD)), N.after(Y, 67.3, (4.1, 3.6, 3.9), 3.3, 2.1, 0.4, 5, 4.6, 0.5)]
    P += N.fittings(Y, (13.4, 37.0, 49.0), [(d, 0.5, s * 2.75 - 0.12, s * 2.75 + 0.12) for d in (8, 9, 10, 44, 45.2, 46.4) for s in (-1, 1)], cleats=(9, 16, 34, 42, 54)); P += [refine(N.fin(9, 1.0, 0.75, C["sup"], full=1.5), 1.5).T(0, y - 0.25, zd(35))]
    return N.weathered(P + N.nose_lines(Y, 3))
