"""
Kolumbo (off Santorini): part of the field of vents on the floor of the crater, at about 500 m. Chimneys of sulphides up to 4-6 m high,
among them one like the Poet's Candle, on low mounds of orange and grey sediment stained by iron and bacteria; carbon dioxide bubbles out
of them. The place and the shape of each chimney are approximate.

    python model_sources/Q1513696_kolumbo.py   -> models/item/Q1513696/model.glb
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

OUT = ROOT / "models" / "item" / "Q1513696"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(1650); r = S.r; HILLS = ((0, 0, 11, 2.6), (-30, 19, 9, 1.9), (27, -22, 8, 1.6), (17, 32, 7, 1.3), (-24, -30, 7, 1.1), (47, 9, 6, 0.9))
def hill(x, z): p = np.c_[x, 0 * x, z]; return sum(a * np.exp(-((x - q) ** 2 + (z - w) ** 2) / (2 * s * s)) * (0.8 + 0.5 * fbm(p, 0.3, 5, 3)) for q, w, s, a in HILLS) + 0.5 * (fbm(p, 0.12, 3, 4) - 0.42) * sstep(72, 52, np.hypot(x, z)) - 0.35 * sstep(56, 74, np.hypot(x, z))
M = mound(hill, 76, 0.75, (0.5, 0.47, 0.42)); S.add("vent_mounds", stained(M, 6, [(0.6, 0.33, 0.13), (0.68, 0.46, 0.2), (0.74, 0.72, 0.66)], 0.06, ((0.42, 0.58), (0.56, 0.68), (0.64, 0.72))), "rock")
y0 = lambda x, z: float(hill(np.array([float(x)]), np.array([float(z)]))[0]); V = []
def tall(x, z, h, rr, s, c): m, t = chimney(h, rr, "sulphide", s, c); m.T(x, y0(x, z) - 0.15, z); V.append([round(float(q), 2) for q in t[0] + (x, y0(x, z), z)]); return m
S.add("main", [tall(0, 0, 6.0, 0.95, 1, 0.075), tall(2.8, 2.2, 3.6, 0.7, 2, 0.07), tall(-2.6, 1.8, 4.3, 0.75, 3, 0.07)], "rock"); S.add("chimneys_east", [tall(-30, 19, 4.6, 0.8, 4, 0.075), tall(27, -22, 4.2, 0.75, 5, 0.075)], "rock")
for k in range(5): S.shape(f"chimneys_{k}", chimney((3.0, 2.3, 1.7, 1.2, 0.8)[k], (0.52, 0.45, 0.36, 0.3, 0.24)[k], "sulphide", 30 + k, (0.1, 0.085, 0.075, 0.065, 0.055)[k], 4)[0], "rock")
for k in range(300): q, w, s, a = HILLS[int(r.choice(6, p=(0.3, 0.22, 0.17, 0.13, 0.1, 0.08)))]; x, z = q + r.normal(0, s * 0.8), w + r.normal(0, s * 0.8); f = r.uniform(0.6, 1.25); i = int(r.choice(5, p=(0.12, 0.16, 0.22, 0.25, 0.25))); S.put(f"chimneys_{i}", x, z, y0(x, z) - 0.08, rx=r.normal(0, 0.06), s=f, on=False); (V.append([round(float(x), 2), round(y0(x, z) + (3.0, 2.3, 1.7, 1.2, 0.8)[i] * f, 2), round(float(z), 2)]) if k % 9 == 0 else None)
for k in range(3): S.shape(f"talus_{k}", block((0.6, 0.35, 0.2)[k], (0.33, 0.24, 0.17), 60 + k, 0.7, (0.12, 0.08, 0.05)[k]), "rock")
for k in range(420): q, w, s, a = HILLS[r.integers(6)]; x, z = q + r.normal(0, s), w + r.normal(0, s); S.put(f"talus_{r.integers(3)}", x, z, y0(x, z), rx=r.normal(0, 0.4), s=r.uniform(0.6, 1.4), on=False)
S.write(OUT / "model.glb", -500, sand=False, lighten=0.02); meta(vents={"at": V[:38], "white": True, "scale": 16})
