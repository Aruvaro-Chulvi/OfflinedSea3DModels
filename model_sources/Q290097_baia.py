"""Baiae (Q290097) — the drowned Roman resort in the bay of Pozzuoli: the Nymphaeum of Claudius, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (the Parco Archeologico Sommerso di Baia, Wikipedia, PADI, Scuba Diving,
Artnet): Baiae was the seaside resort of the Roman élite, with imperial palaces, villas and baths; the slow
subsidence of the Campi Flegrei volcanic area (bradyseism) has put much of it under water. Since 2002 it is an
underwater archaeological park, its remains lying between some 2 and 16 m. At Punta Epitaffio lies the Nymphaeum of
Claudius, a banqueting hall of the emperor's palace with a pool in the middle and statues in niches round its walls
and in the apse — the originals were raised in 1981 and are in the museum in the Castle of Baia; copies stand in their
places today — and along it a paved road with the foundations of rooms, baths and the black-and-white mosaic floors of
villas. Here the nymphaeum and the road beside it are drawn, about 80 m across; their layout is approximate.

    python model_sources/Q290097_baia.py   -> models/item/Q290097/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(41); r = S.r; marble, tufa, brick = C["marble"], (0.62, 0.56, 0.42), (0.55, 0.33, 0.23); black, white, ochre = np.array((0.13, 0.13, 0.14)), np.array((0.8, 0.78, 0.71)), np.array((0.62, 0.36, 0.24))
# the nymphaeum: a hall of about 18 by 9 m with niches, a pool in the middle, an apse at the end; walls of brick over a tufa core
L, B = 18.0, 9.0; W = []; H = lambda s, h=1.75: lambda t: h * (1.12 - 0.75 * float(fbm(np.array([[t * 5, s, 0.0]]), 1.0, s, 3)[0]))
for s in (-1, 1):
    zz = (-6.0, -2.0, 2.0, 6.0); o = [(z + L / 2 - 0.6, z + L / 2 + 0.6, 0.35, 9) for z in zz]
    W += [brick_shell((s * B / 2, -L / 2) if s > 0 else (s * B / 2, L / 2), (s * B / 2, L / 2) if s > 0 else (s * B / 2, -L / 2), 1.9, 0.5, 10 + s, openings=o, top=H(3 + s), col=brick), brick_shell((s * (B / 2 + 0.75), -L / 2), (s * (B / 2 + 0.75), L / 2), 1.9, 0.6, 14 + s, top=H(5 + s, 1.9), col=tufa)]
W += [brick_shell((-B / 2 - 0.9, -L / 2 - 0.3), (-1.4, -L / 2 - 0.3), 1.6, 0.7, 20, 0.5, col=brick), brick_shell((1.4, -L / 2 - 0.3), (B / 2 + 0.9, -L / 2 - 0.3), 1.6, 0.7, 21, 0.5, col=brick)]
ap = [(-math.cos(a) * 4.7, L / 2 + math.sin(a) * 4.7) for a in np.linspace(0, math.pi, 13)]; W += [brick_shell(ap[i], ap[i + 1], 2.1, 0.7, 30 + i, top=lambda t, i=i: 1.5 + 0.7 * math.sin(i * 1.1), col=brick) for i in range(12)]
pool = [stone(0.45, 0.5, 1.45, marble, 40 + i, 0.03, 0.01).R(0, y, 0).T(x, 0, z) for i, (x, z, y) in enumerate([(s * 2.0, z, 0) for s in (-1, 1) for z in np.arange(-3.75, 4, 1.5)] + [(x, z, P2) for z in (-4.7, 4.7) for x in (-1.45, 0, 1.45)])]
S.add("main", W, "brick"); S.add("pool", pool)
S.lay("floors", [tiles(x0, x1, z0, z1, lambda u, v: np.where(((np.abs(u) % 0.72 < 0.12) | (np.abs(v) % 0.72 < 0.12))[:, None], black, white), 50 + i, 0.16, 0.26) for i, (x0, x1, z0, z1) in enumerate(((-4.2, -2.3, -8.8, 8.8), (2.3, 4.2, -8.8, 8.8), (-2.2, 2.2, 5.0, 11.5), (-2.2, 2.2, -8.8, -5.0)))], "brick")
# the copies of the statues, in their niches and in the apse, as divers see them today
for k, (kind, sd) in enumerate((("robed", 3), ("youth", 4), ("robed", 6), ("guest", 5))): S.shape(f"statues_{k}", carve(roman(1.95, kind, sd, 0.008), 0.034, marble, 0.3, sd))
for i, z in enumerate((-6.0, -2.0, 2.0, 6.0)):
    for s in (-1, 1): S.put(f"statues_{(i + (s > 0)) % 3}", s * (B / 2 - 0.15), z, 0.32 if 0 else 0.0, -s * P2, 0, 0, 1.0)
S.put("statues_1", -1.2, 12.0, 0.0, 2.6, s=1.15); S.put("statues_3", 1.3, 11.9, 0.0, 3.6, s=1.12)
S.add("plinths", [stone(0.95, 0.4, 0.95, marble, 60 + i, 0.03).T(x, -0.3, z) for i, (x, z) in enumerate([(s * 4.35, z) for s in (-1, 1) for z in (-6, -2, 2, 6)] + [(-1.2, 12), (1.3, 11.9)])])
# the paved road: many-sided slabs of basalt between two kerbs
def cell(x, z, R, s):
    a = np.sort(np.random.default_rng(s).uniform(0, 6.28, 7)) * 0.35 + np.linspace(0, 6.28, 8)[:-1] * 0.65; p = np.c_[np.cos(a), np.sin(a)] * R * np.random.default_rng(s + 1).uniform(0.88, 1.08, (7, 1)); v = [(q[0] * k, y, q[1] * k) for k, y in ((1, -0.3), (1, 0.0), (0.88, 0.06)) for q in p] + [(0, 0.075, 0)]; f = [t for i in range(2) for j in range(7) for A, B_ in ((i * 7 + j, i * 7 + (j + 1) % 7),) for t in ((A, A + 7, B_), (B_, A + 7, B_ + 7))] + [(14 + j, 21, 14 + (j + 1) % 7) for j in range(7)]; return Mesh(v, f, tuple(np.array(C["basalt"]) * np.random.default_rng(s + 2).uniform(0.8, 1.25))).T(x, 0.13, z)
S.add("road", [cell(17 + x + r.normal(0, 0.05) + 0.42 * (i % 2), z + r.normal(0, 0.05), 0.5, i * 9 + j) for i, z in enumerate(np.arange(-27, 27, 0.8)) for j, x in enumerate((-1.95, -1.05, -0.15, 0.75, 1.6)) if r.random() > 0.06] + [stone(0.32, 0.4, 1.7, C["basalt"], 100 + i, 0.05).T(17 + s * 2.75, 0.02, z) for i, z in enumerate(np.arange(-26, 27, 1.8)) for s in (-1, 1) if r.random() > 0.12])
# rooms along it with their floors, a small bath with the pillars that held its floor up
R, F = [], []; star_ = lambda u, v: np.where((np.abs(np.abs(u) % 1.2 - 0.6) + np.abs(np.abs(v) % 1.2 - 0.6) < 0.36)[:, None], black, np.where((np.maximum(np.abs(u), np.abs(v)) % 1.2 < 0.12)[:, None], ochre, white)); ring_ = lambda u, v: np.where((np.hypot(u, v) % 0.9 < 0.3)[:, None], black, np.where(((np.arctan2(v, u) * 6 / math.pi) % 1 < 0.2)[:, None], ochre, white))
for i, (x0, z, w, pat) in enumerate(((20.6, -24, 8, star_), (20.6, -14.5, 7, ring_), (20.6, -5, 8.5, None), (20.6, 6, 7, star_), (5.6, -26, 7.6, ring_), (6.0, 14.5, 7.2, star_))):
    d = 8.0; c = [(x0, z), (x0 + w, z), (x0 + w, z + d), (x0, z + d)]
    for j in range(4): R.append(brick_shell(c[j], c[(j + 1) % 4], r.uniform(0.7, 1.7), 0.45, 200 + i * 4 + j, 0.62, openings=[(3.2, 4.3, 0, 3)] if j == (3 if x0 > 17 else 1) else [], col=(brick, tufa)[(i + j) % 2]))
    if pat: F.append(tiles(x0 + 0.3, x0 + w - 0.3, z + 0.3, z + d - 0.3, pat, 60 + i, 0.2, 0.2))
    else:
        for k in range(3): S.shape(f"pillars_{k}", brick_shell((-0.13, 0), (0.13, 0), (0.76, 0.6, 0.45)[k], 0.26, 300 + k, 0.1, col=brick), "brick")
        [S.put(f"pillars_{r.integers(3)}", x, q, 0, r.integers(4) * P2) for x in np.arange(x0 + 0.9, x0 + w - 0.8, 0.95) for q in np.arange(z + 0.9, z + d - 0.6, 0.95)]
S.add("rooms", R, "brick"); S.lay("mosaics", F, "brick")
D = [lie(shaft_(0.24, h, marble, 70 + i, 20), 0.24, y, x, z) for i, (x, z, h, y) in enumerate(((10, -4, 3.2, 0.4), (11.5, 3, 2.4, 1.9), (-9, 5, 2.8, 2.6), (24.5, 2.4, 2.2, 0.9)))] + [shaft_(0.24, 1.6, marble, 80, 20, both_ends=False).T(12.4, 0.2, -10), base_(0.24, marble).T(12.4, -0.05, -10), capital_(0.24, marble).R(1.1, 0.5, 0).T(9.6, 0.3, -6.5)]
S.add("columns", D + heap(40, 0, -13, 8, 3, 0.55, tufa, 90, 0.4) + heap(35, -8, 10, 4, 7, 0.55, tufa, 91, 0.4))
for k in range(3): S.shape(f"loose_bricks_{k}", box(0.17, 0.05, 0.27, tuple(np.array(brick) * (0.75 + 0.2 * k))), "brick")
for i in range(420): x, z, sx, sz = ((0, 2, 7, 13), (22, -2, 7, 26), (9, 12, 5, 10))[i % 3]; S.put(f"loose_bricks_{i % 3}", x + r.normal(0, sx * 0.5), z + r.normal(0, sz * 0.5), 0.02, None, r.normal(0, 0.3), r.normal(0, 0.3))
S.shape("jars", jar("roman"), "artefact")
for i in range(14): S.put("jars", 13 + r.normal(0, 1.8), 10 + r.normal(0, 3), -0.03, None, r.normal(0, 0.1), r.normal(0, 0.2))
S.write(ROOT / "models" / "item" / "Q290097" / "model.glb", -6, 0.04, lighten=0)
