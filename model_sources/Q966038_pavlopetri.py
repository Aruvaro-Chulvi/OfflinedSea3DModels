"""Pavlopetri (Q966038) — the drowned Bronze Age town off Laconia, Greece, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the University of Nottingham's Pavlopetri Underwater
Archaeology Project 2009-2013 with the Greek Ephorate of Underwater Antiquities): a town inhabited from about 2800 BC
and through the Mycenaean period, sunk by the slow subsidence of the coast. It lies off Pounta, opposite the islet of
Pavlopetri, in 3-4 m of water: the oldest submerged town known with an almost complete plan — streets, at least 15
buildings with their courtyards, chamber tombs and cist graves — the walls standing a course or two above the sand,
spread over some 8 hectares; the surveys of 2009 and after mapped it with sonar and photogrammetry. Here the heart of
the town is drawn, about 160 m across; the plan is after the published site plans in outline only: the line of each
wall and building is approximate.

    python model_sources/Q966038_pavlopetri.py   -> models/item/Q966038/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(2800); r = S.r; stone_ = (0.56, 0.52, 0.45); grey = C["grey"]; WALLS = []
def w(a, b, h, s, th=0.65): WALLS.append((a, b)); drystone(S, a, b, h, s, stone_, th, 0.42)
def room(x, z, a, b, yaw, h, s, door=1, split=0.0):
    c, k = math.cos(yaw), math.sin(yaw); T = lambda u, v: (x + u * c + v * k, z - u * k + v * c); P = [(0, 0), (a, 0), (a, b), (0, b)]
    for j in range(4):
        p, q = np.array(P[j], float), np.array(P[(j + 1) % 4], float)
        if j == door: m, d = (p + q) / 2, (q - p) / np.linalg.norm(q - p) * 0.55; w(T(*p), T(*(m - d)), h, s + j); w(T(*(m + d)), T(*q), h, s + j + 9)
        else: w(T(*p), T(*q), h, s + j)
    if split: w(T(a * split, 0.4), T(a * split, b * 0.62), h * 0.8, s + 7)
# two streets that cross, and the houses along them with their courts
for i, (x, z, a, b, y, h, d, sp) in enumerate(((-24, -21, 9, 7, 0.08, 0.6, 2, 0.5), (-13.5, -22, 8, 8, 0.05, 0.45, 2, 0.0), (-4, -22, 10, 7.5, 0.0, 0.7, 2, 0.6), (8, -22, 7, 7, -0.05, 0.4, 2, 0.0), (17, -22, 9, 8, -0.08, 0.6, 2, 0.45), (-25, -9.5, 8, 9, 0.1, 0.5, 0, 0.0), (-15, -10, 9, 7, 0.06, 0.75, 0, 0.5), (-4, -10, 7, 9, 0.02, 0.45, 0, 0.0), (6, -10, 11, 8, -0.03, 0.6, 0, 0.4), (19, -10, 7, 7, -0.06, 0.4, 0, 0.0), (-22, 5, 10, 8, 0.12, 0.6, 1, 0.55), (-9, 5, 8, 9, 0.05, 0.5, 3, 0.0), (3, 5, 9, 7, 0.0, 0.7, 3, 0.5), (15, 6, 9, 9, -0.1, 0.5, 3, 0.45))): room(x, z, a, b, y, h, 100 + i * 20, d, sp)
w((-27, 17), (-6, 19), 0.5, 901, 0.8); w((4, 19), (27, 17.5), 0.45, 902, 0.8)
# cist graves by the walls: slabs on edge, empty; and the mouth of a chamber cut in the rock
G = []
for i, (x, z, y) in enumerate(((-11, -12.6, 0.1), (1, 2.6, 1.5), (12, 3, 0.2), (-18, 15.5, 1.2), (9, 16, 0.5), (-1.6, -12.4, 1.4))):
    m = [stone(0.1, 0.45, 1.1, grey, i * 7 + 1, 0.02, 0.02).T(s * 0.32, -0.12, 0) for s in (-1, 1)] + [stone(0.66, 0.42, 0.1, grey, i * 7 + 2, 0.02, 0.02).T(0, -0.12, s * 0.58) for s in (-1, 1)] + [stone(0.95, 0.1, 1.35, grey, i * 7 + 3, 0.03, 0.03).R(0.1, 0.3, 0.32).T(0.75, 0.05, 0.1)]; G.append(merge(m).R(0, y, 0).T(x, 0, z))
S.add("graves", G)
f = lambda p: np.maximum(np.maximum(np.linalg.norm(p / [6.0, 1.5, 4.6], axis=1) * 1.5 - 1.5 + 0.55 * (fbm(p, 0.45, 3, 4) - 0.5), -(np.maximum(np.abs(p[:, 0]) - 0.55, np.abs(p[:, 1] - 0.2) - 0.75) + 0.0 * p[:, 2]) - 9 * (p[:, 2] < -1.5)), -(np.linalg.norm((p - [0, 0.2, -0.4]) / [1.7, 0.95, 1.5], axis=1) - 1))
S.add("main", [tint(sculpt(f, (-6.6, -0.8, -5.2), (6.6, 2.0, 5.2), 0.2, C["reef"]), 0.45, 0.8).R(0, -0.6, 0).T(-33, 0, 2)] + [boulder(r.uniform(0.7, 1.5), C["reef"], 300 + i, 0.45, 0.24).T(-32 + r.normal(0, 4), -0.2, r.normal(4, 9)) for i in range(9)] + [stone(0.75, 0.16, 1.1, grey, 400 + i, 0.03, 0.04).R(0, r.uniform(0, 3), 0).T(x, -0.03, z) for i, (x, z) in enumerate(((-19, -14.1), (-9.6, -14), (1.2, -14.2), (11.5, -14.8), (-20.6, -10.4), (-10.8, -10.6), (12, -10.6), (0.0, -10.7), (-11.2, 9.6), (2.4, 8.8), (14.2, 10)))], "stone")
# the great jars of the storerooms, millstones, cups
pith = lathe([(0, 0), (0.2, 0), (0.24, 0.06), (0.44, 0.45), (0.52, 0.8), (0.47, 1.12), (0.31, 1.32), (0.3, 1.38), (0.36, 1.42), (0.35, 1.48), (0.26, 1.46), (0.25, 1.3), (0.4, 1.05), (0.44, 0.8)], C["clay"], seg=22); pith.v[:, [0, 2]] *= (1 + 0.025 * (np.sin(pith.v[:, 1] * 38) > 0.6))[:, None]; q = pith.v[pith.f].mean(1); ha = pith.copy() if hasattr(pith, "copy") else Mesh(pith.v.copy(), pith.f.copy(), pith.c.copy()); ha.f = ha.f[q[:, 1] + 0.3 * fbm(q, 2, 3, 2) < 0.85]
S.shape("pithoi", tint(pith, 0.3, 3), "artefact"); S.shape("pithoi_broken", tint(ha, 0.3, 3), "artefact"); S.shape("querns", carve(sized(roman(), (lambda g: g)(lambda p: np.maximum(np.linalg.norm(p / [0.24, 0.12, 0.42], axis=1) * 0.12 - 0.12, -(np.linalg.norm((p - [0, 0.17, 0]) / [0.17, 0.12, 0.34], axis=1) * 0.12 - 0.12)))), 0.035, C["basalt"], lo=(-0.26, -0.14, -0.44), hi=(0.26, 0.16, 0.44)))
S.shape("cups", keep([lathe([(0, 0), (0.035, 0), (0.03, 0.015), (0.055, 0.05), (0.06, 0.09), (0.055, 0.09), (0.045, 0.04), (0, 0.025)], C["clay"], seg=14), tube([(0.055, 0.08, 0), (0.09, 0.07, 0), (0.085, 0.035, 0), (0.05, 0.03, 0)], 0.006, C["clay"], seg=4)]), "artefact")
for i, (x, z) in enumerate(((-21, -18.5), (-20, -17.6), (-1, -18.8), (0.1, -19.4), (19.5, -18), (10, -6), (11.2, -5.4), (-11, -6.6), (-18, 9), (7, 9), (8, 8.2), (19, 11))): S.put("pithoi_broken" if i % 3 == 1 else "pithoi", x, z, -0.25 if i % 3 != 2 else 0.35, None, 0 if i % 3 != 2 else P2 - 0.1, r.normal(0, 0.06))
for i in range(12): S.put("querns", r.uniform(-24, 24), r.uniform(-20, 13), 0.07, None, r.normal(0, 0.15), r.normal(0, 0.15))
for i in range(40): S.put("cups", r.uniform(-24, 24), r.uniform(-20, 13), 0.03, None, r.choice([0, 1.5]), r.normal(0, 0.3))
S.write(ROOT / "models" / "item" / "Q966038" / "model.glb", -4, 0.1)
