"""Lighthouse of Alexandria (Q43244) — the underwater remains off Fort Qaitbay, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The place, after the published descriptions (Wikipedia, the Centre d'Études Alexandrines (CEAlex) of Jean-Yves
Empereur, the French Ministry of Culture, Archaeology magazine): the Pharos, one of the Seven Wonders, stood on the
tip of Pharos island from the 3rd century BC until earthquakes brought it down in the 14th century; Fort Qaitbay was
built on its site in 1477. In 1994 CEAlex began mapping the sea bed east of the fort, a few metres down: more than
3,300 objects over about 1.6 hectares — huge granite blocks, some of them weighing tens of tonnes, column shafts, capitals,
about 25-30 sphinxes, obelisk fragments, statues of Ptolemaic kings and queens as gods — the remains of the
lighthouse and of monuments thrown into the sea, many of them in a jumble against the breakwater. Some pieces have
been raised (a colossus of a Ptolemy, sphinxes; in 2025, 22 blocks of the lighthouse's doorway), and the rest has
been recorded block by block. Here the thickest
part of the field is drawn, about 90 by 70 m; the layout and the shapes are approximate.

    python model_sources/Q43244_lighthouse_of_alexandria.py   -> models/item/Q43244/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(1994); r = S.r; red, grey, lime, marble = C["red"], C["grey"], C["lime"], C["marble"]
go = lambda f, h, col, s, *a, **k: laid(carve(f, h, col, 0.3, s), *a, **k)
# the granite of the tower, blocks of up to some 11 m, on each other as they came down; among them the jambs of its door
T = []
for i in range(105):
    u, v = r.normal(0, 0.42, 2); k = math.exp(-2.2 * (u * u + v * v)); big = r.random() < 0.3; w, h, d = (r.uniform(1.5, 2.3), r.uniform(1.1, 1.8), r.uniform(5, 11)) if big else (r.uniform(1.0, 1.9), r.uniform(0.8, 1.5), r.uniform(1.6, 4.2))
    T.append(stone(w, h, d, red if r.random() < 0.72 else grey, i, 0.09, 0.1, 0.5).R(r.normal(0, 0.16), r.uniform(0, 6.28), r.normal(0, 0.16)).T(-10 + 17 * u, 2.7 * k * r.random() - 0.25, 25 * v))
def jamb(w, h, d, n):
    f = cut(slab((0, h / 2, 0), (w / 2, h / 2, d / 2), 0.05), slab((w * 0.4, h / 2, 0), (w * 0.22, h * 0.32, d), 0.02), *[slab((-w * 0.2, h, z), (0.12, 0.18, 0.2), 0.02) for z in np.linspace(-d * 0.35, d * 0.35, n)]); f = worn(f, 0.03, 1.4); f.size = ((-w / 2, 0, -d / 2), (w / 2, h, d / 2)); return f
T += [carve(jamb(2.2, 1.6, 9.5, 5), 0.13, red, 0.3, 3).R(0.1, 0.5, 0.08).T(-6, 1.9, 4), carve(jamb(2.0, 1.4, 7, 4), 0.12, red, 0.3, 4).R(-0.08, 2.2, 0.1).T(-14, 1.2, -9)]
S.add("main", T + heap(80, -4, 2, 22, 30, 1.0, lime, 99, 0.5))
S.add("rocks", [boulder(r.uniform(1.0, 2.3), C["reef"], 500 + i, 0.55, 0.42).T(-30 + r.normal(0, 4), -0.2, z) for i, z in enumerate(np.linspace(-34, 34, 12))], "rock")
L = []
for i in range(22): q = r.uniform(0.38, 0.62); L.append(lie(shaft_(q, r.uniform(2.4, 7), grey if i % 2 else red, 200 + i), q, r.uniform(0, 6.28), 14 + r.normal(0, 9), r.normal(0, 17), 0, r.normal(0, 0.05)))
def bundle(r_, h): f = lambda p: np.maximum(np.hypot(p[:, 0], p[:, 2]) - r_ * (0.9 + 0.13 * np.abs(np.cos(4 * np.arctan2(p[:, 2], p[:, 0])))) * (1 - 0.12 * p[:, 1] / h) + 0.03 * (np.abs(p[:, 1] - 0.8 * h) < 0.25), np.abs(p[:, 1] - h / 2) - h / 2); f = worn(f, 0.02, 2); f.size = ((-1.1 * r_, 0, -1.1 * r_), (1.1 * r_, h, 1.1 * r_)); return f
L += [lie(carve(bundle(0.6, 4.2), 0.085, red, 0.3, 7), 0.6, 0.7, 10, 9), lie(carve(bundle(0.6, 3.0), 0.085, red, 0.3, 8), 0.6, 2.0, 22, -13)]
for i in range(7): L.append(capital_(r.uniform(0.42, 0.55), marble).R(r.uniform(0.3, 1.9), r.uniform(0, 6), 0.2).T(14 + r.normal(0, 9), 0.5, r.normal(0, 16)))
S.add("columns", L)
def obelisk(w, h): f = lambda p: np.maximum(np.maximum(np.abs(p[:, 0]), np.abs(p[:, 2])) - w / 2 * np.where(p[:, 1] < h - w, 1 - 0.12 * p[:, 1] / h, 0.88 * (h - p[:, 1]) / w), -p[:, 1]) + 0.02 * ((noise3(np.c_[np.floor(p[:, 0] / 0.16), np.floor(p[:, 1] / 0.3), np.floor(p[:, 2] / 0.16)] * 3.1, 1.0, 3) > 0.52) & (np.minimum(np.abs(p[:, 0]), np.abs(p[:, 2])) < w * 0.3)); f.size = ((-w / 2, 0, -w / 2), (w / 2, h, w / 2)); return f
S.add("obelisks", [go(snap(obelisk(1.3, 5.2), (0, 0.4, 0), (0.1, -1, 0.1), 3, 0.15) if 0 else broken(obelisk(1.3, 5.2), 0.5, 3, 0.15, False), 0.06, red, 9, 0.9, 25, 6, 0.0, 0.2), go(broken(obelisk(1.2, 4.5), 2.6, 4, 0.12), 0.06, grey, 10, 2.4, 6, -19, 0.0, 0.2)])
kinds = [(sphinx(3.3), red), (sphinx(2.8), grey), (broken(sphinx(3.0), 1.25, 5, 0.08), red), (broken(sphinx(2.6), 1.1, 6, 0.08), C["black"])]
P = [(6, 15, 0.4, 0), (18, 20, 2.0, 1), (27, 15, 3.6, 2), (20, 3, 5.1, 0), (12, -4, 1.2, 3), (28, -4, 2.8, 1), (17, -14, 4.2, 2), (8, -26, 0.2, 0), (24, -22, 5.6, 3), (31, 24, 1.0, 2), (12, 28, 4.6, 1)]
for k, (f, col) in enumerate(kinds): S.shape(f"sphinxes_{k}", carve(f, 0.055, col, 0.3, 20 + k))
for i, (x, z, y, k) in enumerate(P): S.put(f"sphinxes_{k}", x, z, -0.2, y, r.normal(0, 0.05), r.normal(0, 0.09) if i % 4 else 0.5)
K, Q = king(7.0), queen(6.5); S.add("statues", [go(broken(K, 2.6, 1, 0.12, False), 0.075, red, 11, 0.9, 2.5, 21, 0.15, 0.3), go(broken(K, 2.4, 2, 0.12), 0.08, red, 12, 2.6, -1, 27, 0.0, 0.3), go(broken(Q, 4.4, 3, 0.1), 0.075, red, 13, -0.5, 1.5, -13.5, -0.1, 0.3), stone(2.6, 1.0, 2.6, red, 14, 0.06).T(5, -0.2, 25)])
S.write(ROOT / "models" / "item" / "Q43244" / "model.glb", -11, 0.12)
