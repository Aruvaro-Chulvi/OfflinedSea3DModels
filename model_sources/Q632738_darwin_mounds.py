"""
Darwin Mounds (north-west of Scotland): seven of the hundreds of mounds of sand, up to 75 m across and 5 m high, each capped with thickets of
the cold-water coral Lophelia pertusa and trailing a low tail down-current. One mound shows broken coral, as trawling left some of them
before 2003. The place of each mound and thicket is approximate.

    python model_sources/Q632738_darwin_mounds.py   -> models/item/Q632738/model.glb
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

OUT = ROOT / "models" / "item" / "Q632738"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(1998); r = S.r; MD = ((0, 0, 5.0, 16, 1), (78, 38, 4.2, 15, 1), (-70, 52, 4.6, 16, 1), (-58, -62, 3.6, 13, 1), (52, -70, 4.4, 15, 0), (136, -28, 3.4, 13, 1), (-136, -8, 3.8, 14, 1)); U, W_ = (math.cos(0.7), math.sin(0.7)), (-math.sin(0.7), math.cos(0.7))
def sand(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float); y = 0.28 + 0.5 * (fbm(np.c_[x.ravel(), 0 * x.ravel(), z.ravel()], 0.05, 5, 3).reshape(x.shape) - 0.5)
    for q, w, h, s, _ in MD: u, v = (x - q) * U[0] + (z - w) * U[1], (x - q) * W_[0] + (z - w) * W_[1]; y = y + h * np.exp(-(u * u + v * v) / (2 * s * s)) + 0.55 * sstep(-10, 25, u) * sstep(95, 30, u) * np.exp(-(v / (0.7 * s)) ** 2)
    return y * sstep(188, 160, np.hypot(x, z)) - 0.3 * sstep(170, 190, np.hypot(x, z))
def thicket(k): return keep([lophelia(g.uniform(0.7, 1.05), 100 + 10 * k + i, ((0.84, 0.8, 0.72), (0.8, 0.62, 0.5), (0.72, 0.7, 0.64))[(k + (i == 3)) % 3]).R(0, i * 1.3, 0).T(0.5 * math.cos(i * 1.6) * (i > 0), 0, 0.5 * math.sin(i * 1.6) * (i > 0)) for i in range(4)])
g = np.random.default_rng(5)
for k in range(3): S.shape(f"lophelia_{k}", thicket(k), "rock"); S.shape(f"coral_rubble_{k}", keep([tube([(g.uniform(-0.5, 0.5), 0.02 + 0.05 * g.random(), g.uniform(-0.5, 0.5)) for _ in range(2)], 0.025, (0.66, 0.6, 0.5), seg=4) for _ in range(16)]), "rock")
S.shape("main", block(0.6, (0.5, 0.46, 0.38), 39, 0.6), "rock"); [S.put("main", r.normal(0, 7), r.normal(0, 7), 0.0, s=r.uniform(0.6, 1.4)) for _ in range(14)]
S.add("stones", [block(0.55, (0.5, 0.46, 0.38), 40 + i, 0.6).T(r.normal(0, 5), 0, r.normal(0, 5)) for i in range(9)], "rock")
for m in S.solid[("stones", "rock")]: m.v[:, 1] += float(sand(m.v[:, 0].mean(), m.v[:, 2].mean())) - 0.1
for q, w, h, s, live in MD:
    for k in range(48 if live else 9): x, z = q + r.normal(0, 0.48 * s), w + r.normal(0, 0.48 * s); S.put(f"lophelia_{r.integers(3)}", x, z, -0.12, rx=r.normal(0, 0.12), s=r.uniform(0.7, 1.9))
    for k in range(70 if live else 190): x, z = q + r.normal(0, s), w + r.normal(0, s); S.put(f"coral_rubble_{r.integers(3)}", x, z, 0.0, s=r.uniform(0.6, 1.5))
S.write(OUT / "model.glb", -1000, sand=True, ground=lambda x, z: sand(x, z), lighten=0.02); meta(depth=-1000)
