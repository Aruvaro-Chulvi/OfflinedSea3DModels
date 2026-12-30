"""
Lost City (Atlantis Massif, mid-Atlantic): the heart of the field of white carbonate towers, with Poseidon, about 60 m tall, its spires
and its flanges, under which warm water gathers. Slender pinnacles stand round it on a terrace of pale crust and dark mantle rock. The place
and the shape of each tower are approximate.

    python model_sources/Q521459_lost_city.py   -> models/item/Q521459/model.glb
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
from reliefkit import *  # noqa: E402,F403

OUT = ROOT / "models" / "item" / "Q521459"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(521); r = S.r; TW = ((0, 0, 60, 8.6, 30), (-46, 22, 31, 4.3, 16), (38, 34, 25, 3.5, 13), (30, -40, 19, 3.0, 9), (-28, -44, 15, 2.6, 4), (64, -6, 12, 2.0, 4))
def terrace(x, z): p = np.c_[x, 0 * x, z]; R = np.hypot(x, z); return (1.2 + 5.5 * np.exp(-(R / 34) ** 2) + sum(0.11 * h * np.exp(-((x - q) ** 2 + (z - w) ** 2) / (2 * (0.32 * h) ** 2)) for q, w, h, _, _ in TW[1:]) + 4.0 * (fbm(p, 0.035, 5, 4) - 0.5) + 1.3 * (0.5 - np.abs(noise3(p, 0.12, 6) * 2 - 1))) * sstep(118, 80, R) - 0.4 * sstep(100, 122, R)
M = mound(terrace, 124, 1.5, (0.42, 0.41, 0.36)); S.add("terrace", stained(M, 7, [(0.68, 0.67, 0.6), (0.25, 0.27, 0.23), (0.78, 0.77, 0.7)], 0.035, ((0.4, 0.55), (0.6, 0.7), (0.66, 0.74))), "rock")
y0 = lambda x, z: float(terrace(np.array([float(x)]), np.array([float(z)]))[0]); V = []
for i, (x, z, h, R, n) in enumerate(TW):
    m, t = chimney(h, R, "carbonate", 40 + i, h / (92 if i == 0 else 57), n, 0.035); m.T(x, y0(x, z) - 0.03 * h, z); S.add("main" if i == 0 else f"tower_{i}", m, "carbonate"); V += [[round(float(q), 1) for q in p + (x, y0(x, z) - 0.03 * h, z)] for p in t[:4 if i == 0 else 2]]
for k in range(4): S.shape(f"pinnacles_{k}", chimney((8.0, 5.5, 3.6, 2.2)[k], (0.95, 0.75, 0.55, 0.42)[k], "carbonate", 60 + k, (0.17, 0.13, 0.095, 0.07)[k], 5, 0.06)[0], "carbonate")
for k in range(190):
    c = TW[int(r.choice(6, p=(0.34, 0.2, 0.16, 0.12, 0.1, 0.08)))]; a = r.uniform(0, 6.283); d = c[3] * 1.5 + abs(r.normal(0, 11)); x, z = c[0] + d * math.sin(a), c[1] + d * math.cos(a); i = int(r.choice(4, p=(0.14, 0.22, 0.3, 0.34)))
    if math.hypot(x, z) < 104: S.put(f"pinnacles_{i}", x, z, y0(x, z) - 0.15, rx=r.normal(0, 0.04), s=r.uniform(0.6, 1.3), on=False)
for k in range(3): S.shape(f"mantle_rocks_{k}", block((2.6, 1.5, 0.8)[k], (0.24, 0.27, 0.23), 80 + k, 0.8), "rock"); S.shape(f"fallen_carbonate_{k}", block((1.4, 0.8, 0.4)[k], (0.7, 0.68, 0.61), 90 + k, 0.6), "carbonate")
for k in range(330): a, R = r.uniform(0, 6.283), 108 * math.sqrt(r.random()); x, z = R * math.sin(a), R * math.cos(a); S.put((f"mantle_rocks_{r.integers(3)}" if R > 45 and r.random() < 0.7 else f"fallen_carbonate_{r.integers(3)}"), x, z, y0(x, z), rx=r.normal(0, 0.35), s=r.uniform(0.5, 1.5), on=False)
from scenekit import material  # noqa: E402
S.write(OUT / "model.glb", -870, sand=False, lighten=0.05, mats={"carbonate": material(rough=0.95)}); meta(vents={"at": V, "white": True, "scale": 30})
