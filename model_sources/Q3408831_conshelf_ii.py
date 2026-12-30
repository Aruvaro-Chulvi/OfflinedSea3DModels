"""
Conshelf II (Sha'ab Rumi, Sudan, 1963): what is left of Cousteau's village under the sea: the dome of the saucer's hangar, hollow, with
air still caught in its top, the tool shed and the fish cages, by the wall of the reef. The model "as it was" has the Starfish House, that
was taken away, with its rooms, and the saucer SP-350. Measures and the lay of the village are approximate.

    python model_sources/Q3408831_conshelf_ii.py   -> models/item/Q3408831/model.glb, model_built.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
import hollowkit as H  # noqa: E402

IN, ST, YE, WH = (0.45, 0.42, 0.34), (0.3, 0.3, 0.29), (0.6, 0.45, 0.12), (0.72, 0.72, 0.68)
def hangar(old):
    r = np.random.default_rng(5); prof = [(3.35, 0), (3.5, 0.55), (3.35, 1.25), (2.75, 2.05), (1.7, 2.6), (0.55, 2.78)]; c = (0.4, 0.33, 0.2) if old else YE; ang = [i * 0.7854 for i in range(-4, 4)]; q = 0.27; sm = [1.45, 1.99]
    def ok(a, u):
        k = ~((np.abs((a + 0.3927) % 0.7854 - 0.3927) < q / 3.25) & (u > sm[0]) & (u < sm[1]))
        return k
    P = [H.shell(prof, ok, 0.06, c, IN, 0.16, 0.24, [a + s * q / 3.25 for a in ang for s in (-1, 1)], sm).T(0, 2.3, 0), H.lathe([(3.3, -0.12), (3.62, -0.12), (3.62, 0.1), (3.3, 0.1), (3.3, -0.12)], ST, seg=40).T(0, 2.3, 0), H.lathe([(0.5, 0), (0.62, 0), (0.62, 0.45), (0.5, 0.45), (0.5, 0)], ST, seg=20).T(0, 5.02, 0)]
    P += [tube([(rr * math.sin(a + 0.39) * 1.015, 2.3 + y, rr * math.cos(a + 0.39) * 1.015) for rr, y in prof], 0.045, tuple(np.array(c) * 0.75), seg=6) for a in ang] + [H.port(0.24, ST, not old).R(-0.42, 0, 0).T(0, 2.3 + 1.52, 3.24).R(0, a, 0) for a in ang]
    if not old: P.append(H.disc(0.62, 0.1, ST).T(0, 5.47, 0))
    for i in range(6): a, b = i * 1.0472, (i + 1) * 1.0472; p, n = (np.array([3.45 * math.sin(w), 0, 3.45 * math.cos(w)]) for w in (a, b)); P += [H.rod(p + (0, 0.2, 0), p + (0, 2.3, 0), 0.13, ST, 12), H.box_(0.95, 0.4, 0.95, H.C["conc"], 0, 0, 0).R(0, a, 0).T(p[0], -0.05, p[2])] + ([H.rod(p + (0, 0.5, 0), n + (0, 2.1, 0), 0.05, ST, 7)] if i not in (0, 3) else [])
    P += [H.lathe([(2.2, 0), (2.35, 0), (2.35, 0.08), (2.2, 0.08), (2.2, 0)], ST, seg=30).T(0, 3.6, 0), H.bar((-2.6, 4.45, 0), (2.6, 4.45, 0), 0.12, 0.22, ST), H.box_(0.4, 0.35, 0.45, ST, 0.2, 4.0, 0), H.cable([(0.2, 4.0, 0), (0.2, 3.1 if old else 3.55, 0.05)], 0.02)] + [H.rod((e * 1.0, 0.05, z), (e * 1.0, 1.35, z), 0.06, ST) for e in (-1, 1) for z in (-1, 1)] + [H.bar((e * 1.0, 1.4, -1.2), (e * 1.0, 1.4, 1.2), 0.12, 0.14, ST) for e in (-1, 1)]
    return tint(keep(P), 0.6 if old else 0.2, 1.2)
def shed(old):
    c = (0.36, 0.32, 0.24) if old else WH; P = [H.cabin(-1.3, 1.3, -1.0, 1.0, 0.5, 2.5, [("+z", 0.35, 0.8, 0.5, 2.25), ("+x", 0, 0.7, 1.4, 2.0), ("-x", 0, 0.7, 1.4, 2.0)], 0.05, c, IN, 0.1), H.box_(2.6, 0.06, 2.0, ST, 0, 0.46, 0)] + [H.box_(0.16, 0.5, 2.3, ST, e * 1.0, -0.05, 0) for e in (-1, 1)] + [H.box_(1.9, 0.04, 0.4, ST, -0.2, y, -0.75) for y in (1.0, 1.5, 2.0)] + [H.box_(0.3, 0.2, 0.26, (0.3, 0.2, 0.12), x, y, -0.75) for x, y in ((-0.8, 1.04), (0.2, 1.04), (-0.3, 1.54))] + [H.lathe([(0, 0), (0.1, 0.02), (0.1, 0.5), (0, 0.56)], (0.3, 0.34, 0.3), seg=12).T(0.45 + 0.24 * i, 1.54 if i else 1.04, -0.75) for i in range(2)]
    return tint(keep(P), 0.6 if old else 0.2, 1.4)
def pen(w, h, seed=0, old=True):
    c = (0.27, 0.2, 0.14) if old else ST; g = np.random.default_rng(seed); q = w / 2; P = [H.rod((x, 0, z), (x, h, z), 0.045, c, 7) for x in (-q, q) for z in (-q, q)] + [H.rod(a, b, 0.035, c, 6) for y in (0.06, h) for a, b in (((-q, y, -q), (q, y, -q)), ((q, y, -q), (q, y, q)), ((q, y, q), (-q, y, q)), ((-q, y, q), (-q, y, -q)))]; n = int(w / 0.19)
    for i in range(1, n):
        t = -q + w * i / n
        for a, b in (((t, 0.06, -q), (t, h, -q)), ((t, 0.06, q), (t, h, q)), ((-q, 0.06, t), (-q, h, t)), ((q, 0.06, t), (q, h, t)), ((t, h, -q), (t, h, q))):
            if not old or g.random() < 0.72: P.append(H.rod(a, b, 0.012, c, 4))
    return tint(keep(P), 0.4, 2)
def saucer():
    """The SP-350: 2.85 m across, two eyes in front, lamps, the arm folded, jets at the sides."""
    c = (0.68, 0.53, 0.12); m = sculpt(cut(lambda p: (np.linalg.norm(p / [1.42, 0.76, 1.42], axis=1) - 1) * 0.76, *[ball((e * 0.33, 0.02, 1.42), 0.17) for e in (-1, 1)]), (-1.5, -0.8, -1.5), (1.5, 0.8, 1.5), 0.06, c); P = [m, H.lathe([(1.38, -0.05), (1.47, -0.05), (1.47, 0.05), (1.38, 0.05), (1.38, -0.05)], ST, seg=36), H.lathe([(0.0, 0.18), (0.28, 0.16), (0.32, 0), (0.32, -0.1)], c, seg=18).T(0, 0.74, 0)] + [H.port(0.1, ST).T(e * 0.33, 0.02, 1.29) for e in (-1, 1)] + [H.lamp(0.11).T(e * 0.75, 0.3, 1.12) for e in (-1, 1)] + [H.rod((e * 1.4, 0, 0.15), (e * 1.42, 0, 0.55), 0.09, ST, 12, 0.06) for e in (-1, 1)] + [H.rod((0, -0.35, 1.2), (0, -0.45, 1.75), 0.035, ST), H.rod((0, -0.45, 1.75), (0.15, -0.3, 2.1), 0.03, ST)]; return keep(P)
def starfish():
    """The Starfish House: a round room and four arms on legs, all hollow, windows, beds, the round table, the trunk that goes down to the water."""
    R, P = 1.25, []; q = 0.3; a0 = 1.5; dw = [i * P2 + 0.7854 for i in range(-2, 2)]
    core = lambda a, u: ~((np.abs((a) % P2 - 0.7854) < 0.21) & (u > 0.35) & (u < 2.25)) & ~((np.abs((a + 0.7854) % P2 - 0.7854) < q / 2.5) & (u > 1.0) & (u < 1.6)); P += [H.shell([(2.5, 0), (2.5, 2.6), (1.7, 3.2), (0.7, 3.4), (0.03, 3.42)], core, 0.06, WH, IN, 0.16, 0.4, [d + s * 0.21 for d in dw for s in (-1, 1)] + [i * P2 + s * q / 2.5 for i in range(-2, 3) for s in (-1, 1) if abs(i * P2 + s * q / 2.5) < 3.14], [0.35, 2.25, 1.0, 1.6]).T(0, 1.9, 0), H.flipped(H.sheet(lambda a, p: np.c_[p * np.sin(a), 0 * a + 1.93, p * np.cos(a)], H.steps(-math.pi, math.pi, 0.2), H.steps(0.55, 2.5, 0.4), None, 0.06, WH, IN), 1), H.shell([(0.55, 0), (0.55, 1.4)], None, 0.04, WH, IN, 0.3, 0.5).T(0, 0.55, 0)]
    P += [H.port(q, ST).T(0, 1.9 + 1.3, 2.52).R(0, i * P2, 0) for i in range(4)] + [H.lathe([(0.58, 0), (1.25, 0), (1.25, 0.05), (0.58, 0.05), (0.58, 0)], (0.5, 0.36, 0.2), seg=26).T(0, 2.65, 0)] + [H.box_(0.4, 0.42, 0.4, (0.55, 0.16, 0.1), 1.6 * math.sin(a), 1.96, 1.6 * math.cos(a)) for a in (0.2, 1.3, 2.7, 4.0, 5.2)]
    for i in range(4):
        L = 4.6; ok = lambda a, z: ~((np.abs(np.abs(a) - a0) < q / R) & ((np.abs(z - 0.9) < q) | (np.abs(z + 0.9) < q))); m = [H.barrel(R, L, ok, 0.05, WH, IN, 0.2, 0.5, [s * (a0 + k * q / R) for s in (-1, 1) for k in (-1, 1)], [c + s * q for c in (-0.9, 0.9) for s in (-1, 1)]), H.shell([(1.25, 0), (1.05, 0.35), (0.6, 0.6), (0.03, 0.68)], None, 0.05, WH, IN, 0.2, 0.4).R(P2, 0, 0).T(0, 0, L / 2)] + [H.port(q * 0.95, ST).R(0, e * P2, 0).T(e * R * 1.0, 0.09, z) for e in (-1, 1) for z in (-0.9, 0.9)] + [H.lathe([(R, -0.06), (R + 0.08, -0.06), (R + 0.08, 0.06), (R, 0.06), (R, -0.06)], WH, seg=30).R(P2, 0, 0).T(0, 0, z) for z in (-1.8, 0, 1.8)] + [H.box_(1.9, 0.05, L, (0.4, 0.38, 0.32), 0, -0.85, 0)]
        for e in (-1, 1): m += [H.box_(0.65, 0.35, 1.95, (0.5, 0.36, 0.2), e * 0.56, -0.8, 1.1), H.box_(0.6, 0.12, 1.85, ((0.55, 0.2, 0.12), (0.2, 0.3, 0.42), (0.6, 0.5, 0.2), (0.3, 0.4, 0.28))[i], e * 0.56, -0.45, 1.1)]
        P.append(keep(m).T(0, 3.15, 4.4).R(0, 0.7854 + i * P2, 0)); P += [q_.R(0, 0.7854 + i * P2, 0) for z in (3.2, 5.9) for q_ in (H.rod((-0.7, 0.1, z), (-0.6, 2.2, z), 0.1, ST), H.rod((0.7, 0.1, z), (0.6, 2.2, z), 0.1, ST), H.box_(2.0, 0.25, 0.6, H.C["conc"], 0, -0.05, z))]
    return tint(keep(P), 0.15, 1.0)
S = Site(1963); r = S.r
S.add("main", hangar(True).T(0, -0.14, 0), "paint").add("tool_shed", shed(True).R(0.03, -0.5, 0.02).T(10.5, -0.2, 3.5), "paint").add("fish_cages", [pen(2.2, 1.9, 1).R(0, 0.2, 0).T(-8, 0, 6), pen(2.2, 1.9, 2).R(0.05, -0.4, 0.09).T(5, 0, 10.5), pen(1.6, 1.4, 3).R(0, 0.9, 0).T(-4.6, 0, 10)], "metal")
S.lay("cables", [tube([(3.4, 0.05, -1.4), (6, 0.03, -2.6), (8.2, 0.03, -0.5), (9.6, 0.1, 2.2)], 0.035, (0.12, 0.11, 0.1), seg=6), tube([(-3.4, 0.05, 1.5), (-5.5, 0.03, 2.2), (-6.4, 0.03, 4.6)], 0.03, (0.12, 0.11, 0.1), seg=6), H.rod((-9, 0.1, -1), (-5.2, 0.12, -3.0), 0.05, ST), H.sheet(lambda u, v: np.c_[u, 0.1 + 0.1 * np.sin(2 * u), v], H.steps(-1, 1, 0.3), H.steps(-0.7, 0.7, 0.3), None, 0.03, ST).T(2.8, 0.03, 6.4)], "metal")
for i in range(6): S.shape(f"reef_rocks_{i}", crag(r.uniform(0.8, 1.4), C["reef"], 20 + i, r.uniform(0.6, 0.95), 0.17), "rock")
S.add("reef", [crag(r.uniform(2.8, 3.9), C["reef"], 60 + i, 0.95, 0.4).T(-26 + 5.6 * i, -0.4 + 1.3 * (i % 2), -15 - 2.5 * math.sin(i * 1.1)) for i in range(10)], "rock")
for _ in range(120): x = r.uniform(-28, 28); d = abs(r.normal(0, 3.2)); S.put(f"reef_rocks_{r.integers(6)}", x, -11.5 - 2.5 * math.sin(x / 5) + d * (0.5 if _ % 2 else -0.8), max(-0.15, 1.8 * r.random() if _ % 2 == 0 else -0.15), None, r.normal(0, 0.3), r.normal(0, 0.3), r.uniform(0.25, 1.3))
for _ in range(30): a = r.uniform(0, 6.28); d = r.uniform(12, 24); S.put(f"reef_rocks_{r.integers(6)}", d * math.cos(a), abs(d * math.sin(a)), -0.12, None, 0, 0, r.uniform(0.15, 0.5))
out = ROOT / "models" / "item" / "Q3408831" / "model.glb"; S.write(out, -10, 0.12)
from dresskit import dress_built  # noqa: E402
LAMPS = [H.disc(0.24, 0.06, (1, 1, 0.94)).T(0, 5.17, 0)] + [H.box_(0.12, 0.04, 1.6, (1, 1, 0.94), 0, 4.32, 4.4).R(0, 0.7854 + i * P2, 0) for i in range(4)]
dress_built(out.with_name("model_built.glb"), [("lights", keep(LAMPS).R(0, 0.3, 0).T(-15, 0, -3), "lamp"), ("main", keep([hangar(False), saucer().T(0, 2.25, 0), shed(False).R(0, -0.5, 0).T(10.5, 0, 3.5), pen(2.2, 1.9, 1, False).R(0, 0.2, 0).T(-8, 0, 6), pen(2.2, 1.9, 2, False).R(0, -0.4, 0).T(5, 0, 10.5), pen(1.6, 1.4, 3, False).R(0, 0.9, 0).T(-4.6, 0, 10)])), ("starfish_house", starfish().R(0, 0.3, 0).T(-15, 0, -3), "dry")])
