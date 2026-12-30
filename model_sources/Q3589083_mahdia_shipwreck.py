"""
Mahdia shipwreck (Q3589083) — the Roman-era cargo of marble columns off Mahdia, Tunisia, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a large merchant ship of the early 1st century BC, sailing from Athens (Piraeus) towards Italy with a cargo
of works of art: some sixty to seventy marble columns (about 200 tonnes) with their capitals and bases, marble
kraters and candelabra, bronze statues and fittings, furniture.

The site, after the published descriptions (Wikipedia, the Oxford Roman Economy Project, the French underwater
archaeology department): found by Greek sponge divers in 1907 some 5 km off Mahdia at about 36-39 m; Alfred Merlin
raised most of the sculptures between 1907 and 1913 (now in the Bardo Museum); Philippe Tailliez and Jacques-Yves
Cousteau dived on it in 1948 with the first aqualungs; further surveys followed, but the hull itself has not been
excavated. On the sand the marble columns still lie in rows over the low mound of the buried hull, with capitals,
column bases, lead anchor stocks and broken amphorae around. The number and layout of the columns drawn are
approximate.

    python model_sources/Q3589083_mahdia_shipwreck.py   -> models/item/Q3589083/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403

S = Site(81); r = S.r; marble, bronze, lead = (0.86, 0.85, 0.81), (0.27, 0.38, 0.31), (0.36, 0.37, 0.38)
def sand(x, z):
    """A low swell of sand over the hull, scoured along the columns."""
    x, z = np.asarray(x, float), np.asarray(z, float); d = np.sqrt((x / 9.5) ** 2 + (z / 23.0) ** 2); p = np.stack([x.ravel(), 0 * x.ravel(), z.ravel()], 1); return (0.75 * sstep(1.0, 0.25, d) + 0.35 * (fbm(p, 0.3, 5, 3).reshape(x.shape) - 0.5) * sstep(1.1, 0.8, d) - 0.12 - 0.2 * sstep(1.0, 1.2, d))


# the buried hull: its timbers show where the sand has gone; over it the columns lie in the rows in which they were stowed
hull = boat(40, 13.8, 7, left=0.62, deep=2.2).T(0, -1.95, 0); S.lay("hull", [hull], "wood")
f = lambda x, z: 0.55 * np.clip(1 - (x / 6.4) ** 2 - (z / 18.0) ** 2, 0, 1) ** 0.6
COL = []
for layer in range(2):
    for i in range(7 - layer):
        x = -4.3 + 0.72 * layer + 1.43 * i; z = -14 + 2.0 * layer + r.uniform(0, 1.6)
        while z < 11.5 - 3 * layer:
            l = r.uniform(3.4, 5.2); q = r.uniform(0.31, 0.37); c = z + l / 2; z += l + r.uniform(0.15, 0.6)
            if r.random() < (0.94 if not layer else 0.5): COL.append(shaft_(q, l, marble, int(1000 * r.random()), 0, 0.12, 0.93).R(P2 + r.normal(0, 0.015), 0, 0).R(0, r.normal(0, 0.035), 0).T(x + r.normal(0, 0.05), float(sand(x, c)) + q * 0.75 + 0.66 * layer, c - l / 2))
for i in range(12): q = r.uniform(0.31, 0.37); COL.append(lie(shaft_(q, r.uniform(2.2, 5), marble, 50 + i, 0, 0.2), q, r.uniform(0, 6.28), (-1) ** i * r.uniform(8, 13), r.uniform(-18, 16)))
S.add("main", COL)
def ionic(s):
    f = both(slab((0, 0.92 * s, 0), (1.12 * s, 0.13 * s, 1.12 * s), 0.03), limb((0, 0, 0), (0, 0.6 * s, 0), 0.98 * s, 1.02 * s), *[lambda p, e=e: np.maximum(np.hypot(p[:, 0] - e * 1.12 * s, p[:, 1] - 0.42 * s) - 0.44 * s + 0.05 * s * (np.sin(np.hypot(p[:, 0] - e * 1.12 * s, p[:, 1] - 0.42 * s) / s * 26 + e * np.arctan2(p[:, 1] - 0.42 * s, p[:, 0] - e * 1.12 * s)) > 0.3) * (np.abs(p[:, 2]) > 0.95 * s), np.abs(p[:, 2]) - 1.02 * s) for e in (-1, 1)], slab((0, 0.7 * s, 0), (1.1 * s, 0.17 * s, 1.0 * s), 0.04)); f = cut(f, lambda p: p[:, 1]); f.size = ((-1.65 * s, 0, -1.2 * s), (1.65 * s, 1.1 * s, 1.2 * s)); return carve(f, 0.1 * s, marble, 0.25)
S.shape("capitals_ionic", ionic(0.36)); S.shape("capitals", capital_(0.34, marble)); S.shape("bases", base_(0.34, marble))
for i in range(30): a = r.uniform(0, 6.28); S.put(("capitals_ionic", "capitals", "bases")[i % 3], 7.5 * math.cos(a) * r.uniform(0.85, 1.5), 17 * math.sin(a) * r.uniform(0.6, 1.1), 0.2 if i % 3 < 2 else 0.0, None, r.uniform(0.3, 1.6) if i % 3 < 2 else r.normal(0, 0.2), r.normal(0, 0.3))
# the works of art, as the sponge divers found them (today in the Bardo): marble kraters and candelabra, bronzes
kr = lathe([(0, 0), (0.36, 0), (0.36, 0.1), (0.2, 0.16), (0.14, 0.3), (0.2, 0.36), (0.42, 0.52), (0.5, 0.62), (0.47, 0.7), (0.44, 1.1), (0.5, 1.4), (0.68, 1.56), (0.7, 1.62), (0.62, 1.6), (0.42, 1.38), (0.38, 0.8), (0, 0.66)], marble, seg=36); a = np.arctan2(kr.v[:, 2], kr.v[:, 0]); y = kr.v[:, 1]; kr.v[:, [0, 2]] *= (1 + 0.045 * np.cos(a * 18) * ((y > 0.45) & (y < 0.66)))[:, None]; S.shape("kraters", tint(keep([kr] + [limb_.R(0, t, 0) for t in np.linspace(0, 6.283, 10)[:-1] for limb_ in (carve(sized(roman(0.55), roman(0.55, "robed", 3)), 0.045, marble).T(0, 0.72, 0.4),)])))
cd = lathe([(0, 0), (0.3, 0), (0.26, 0.25), (0.12, 0.34), (0.17, 0.5), (0.09, 0.62), (0.13, 0.9), (0.08, 1.05), (0.15, 1.3), (0.09, 1.45), (0.12, 1.75), (0.32, 1.95), (0.33, 2.02), (0, 1.98)], marble, seg=20); S.shape("candelabra", tint(cd))
for x, z, k, rx in ((8.8, -3, "kraters", 1.45), (-9.2, 4, "kraters", 0.15), (9.5, 7, "kraters", 1.5), (-10, -8, "candelabra", 1.5), (-8.6, -9, "candelabra", 1.52), (7.8, 12, "candelabra", 1.5)): S.put(k, x, z, 0.35 if rx > 1 and k == "kraters" else 0.1 if rx > 1 else -0.1, None, rx)
S.add("bronzes", [laid(carve(roman(1.5, "youth", 9), 0.032, bronze, 0.3, 1), 0.7, -8.4, 0.2, 0.2, 0.08), laid(carve(broken(roman(1.6, "robed", 6), 0.95, 2, 0.04, False), 0.032, bronze, 0.3, 2), 2.2, 8.2, 2.4, -0.2, 0.06), keep([box(0.24, 1.05, 0.2, bronze), carve(sized(roman(), face((0, 1.3, 0.02), 0.34, False, "beard")), 0.018, bronze, lo=(-0.24, 0.95, -0.24), hi=(0.24, 1.75, 0.3))]).R(-1.4, 0.8, 0.1).T(-9.0, 0.16, 8.5)])
# five great anchor stocks of lead, amphorae, tiles of the galley
S.add("anchors", [stone(0.22, 0.2, l, lead, 90 + i, 0.04, 0.02).R(0, y, 0).T(x, 0, z) for i, (x, z, l, y) in enumerate(((1.5, 22, 2.4, 1.3), (-2, 23.5, 2.2, 1.7), (3.8, 24.5, 2.0, 0.6), (-4.4, 20.8, 1.9, 2.4), (0.4, 26, 2.3, 0.2)))])
for k in ("greek", "roman"): S.shape("jars_" + k, jar(k), "artefact"); S.shape("sherds_" + k, jar(k, broken_=0.5, seed=4), "artefact")
for i in range(64): a = r.uniform(0, 6.28); S.put(("jars_" if i % 3 else "sherds_") + ("greek", "roman")[i % 2], 8.5 * math.cos(a) * r.uniform(0.9, 1.5), 18.5 * math.sin(a) * r.uniform(0.7, 1.15), -0.03, None, r.normal(0, 0.15), r.normal(0, 0.2))
S.write(ROOT / "models" / "item" / "Q3589083" / "model.glb", -38, ground=sand)
