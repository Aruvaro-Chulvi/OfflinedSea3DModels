"""
Redbird Reef (Delaware, 2001 on): a corner of the artificial reef that is made of over seven hundred cars of the New York subway,
stripped of doors, windows and wheels and pushed off a barge. They are hollow and can be entered. After twenty years some are whole,
many are holed and some have lost their roofs. Among them, tanks, troop carriers and a harbour tug. How each car lies is approximate.

    python model_sources/Q2136142_redbird_reef.py   -> models/item/Q2136142/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
import hollowkit as H  # noqa: E402

S = Site(2001); r = S.r
for i, (s, st) in enumerate(((1, 0), (2, 1), (3, 2), (4, 1))): S.shape(f"subway_cars_{i}", H.subway_car(s, st), "metal")
for i, (s, st) in enumerate(((5, 0), (6, 1), (7, 2))): S.shape(f"far_cars_{i}", H.subway_car(s, st, False), "metal")
S.shape("tanks", H.m60(yaw=0.4), "metal"); S.shape("troop_carriers", H.m113((0.29, 0.31, 0.2)), "metal")
at = [(-2, 3, 0.35, 0), (9.5, -4, 1.2, 2), (-13, -7, -0.5, 1), (4, 21, -1.25, 3), (-12, 19, 0.9, 0), (20, 13, 0.1, 1), (15, -20, 0.55, 0), (-4, -23, 1.45, 2), (-26, 3, 0.2, 3), (-24, -22, -0.9, 1), (30, -6, -0.35, 2), (28, 32, 0.8, 0), (-8, 38, 1.5, 1), (-30, 26, -0.25, 2), (33, -28, 1.0, 3), (4, -41, 0.05, 0)]
def lay(n, x, z, w, side, y=0.0):                                     # on its floor, sunk to the sills, or over on its side
    if side: S.put(n, x, z, 1.15 + y, w, r.normal(0, 0.03), side * (P2 - r.uniform(0, 0.12)))
    else: S.put(n, x, z, -0.12 + y, w, r.normal(0, 0.02), r.normal(0, 0.04))
for i, (x, z, w, k) in enumerate(at): lay(f"subway_cars_{k}", x, z, w, {4: 1, 9: -1, 13: 1}.get(i, 0))
S.put("subway_cars_1", -7.2, 6.4, 1.35, 1.75, 0.23, 0.05)                # one that landed across two others
occupied = [(x, z) for x, z, *_ in at] + [(22, -44), (-42, -4), (46, 8), (-20, 52), (24, 56)]
def free(d):
    for _ in range(4000):
        a, q = r.uniform(0, 6.283), r.uniform(38, 105); x, z = q * math.cos(a), q * math.sin(a)
        if min(math.hypot(x - u, z - v) for u, v in occupied) > d and math.hypot(x + 34, z - 0) > 14: occupied.append((x, z)); return x, z
    return None
for i in range(62):
    p = free(13.5)
    if p: lay(f"far_cars_{i % 3}", *p, r.uniform(-1.6, 1.6), 0 if r.random() < 0.8 else r.choice([-1, 1]))
for n, x, z, w in (("tanks", 22, -44, 0.6), ("troop_carriers", 46, 8, -1.1), ("tanks", -20, 52, 2.5), ("troop_carriers", 24, 56, 0.2)): S.put(n, x, z, -0.2, w, 0.03, 0.05)
S.add("main", H.tug().R(0, 0, 0.32).R(0, -0.35, 0).T(-44, -0.9, -4), "metal")
S.lay("plates", [H.sheet(lambda u, v, i=i: np.c_[u, 0.12 * np.sin(u * 2 + i) + 0.1 * np.sin(v * 3), v], H.steps(-0.8, 0.8, 0.4), H.steps(-0.6, 0.6, 0.4), lambda u, v, i=i: fbm(np.c_[u, 0 * u, v], 1.6, i, 2) > 0.36, 0.03, H.C["red"] if i % 2 else H.C["steel"]).R(r.normal(0, 0.12), r.uniform(0, 6), r.normal(0, 0.12)).T(r.normal(0, 17), 0.12, r.normal(0, 17)) for i in range(46)], "metal")
S.write(ROOT / "models" / "item" / "Q2136142" / "model.glb", -26, 0.3)
