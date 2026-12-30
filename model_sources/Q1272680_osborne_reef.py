"""
Osborne Reef (Florida, 1972): the heart of the field of old tyres that was meant to be a reef. Bundles that still hold, bundles that
have burst and thousands of loose tyres, each settled on the ones below, round the ring of concrete jacks. The place of each is approximate.

    python model_sources/Q1272680_osborne_reef.py   -> models/item/Q1272680/model.glb
"""

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from stonekit import *  # noqa: E402,F403
import hollowkit as H  # noqa: E402

S = Site(1972); r = S.r; T = 0.19
def tyre(R, seg, full):
    """A worn car tyre lying flat: rounded shoulders, the hollow inside and, close to, its grooves."""
    k = [(R - 0.13, -T / 2 + 0.03), (R - 0.05, -T / 2), (R, -T / 2 + 0.045), (R, T / 2 - 0.045), (R - 0.05, T / 2), (R - 0.13, T / 2 - 0.03), (R - 0.115, T / 2 - 0.045), (R - 0.03, 0.0), (R - 0.115, -T / 2 + 0.045), (R - 0.13, -T / 2 + 0.03)] if full else [(R - 0.13, -T / 2 + 0.02), (R - 0.02, -T / 2), (R, 0.0), (R - 0.02, T / 2), (R - 0.13, T / 2 - 0.02), (R - 0.03, 0.0), (R - 0.13, -T / 2 + 0.02)]
    P = [H.lathe(k, (0.12, 0.12, 0.115), seg=seg)]
    if full: P += [box(0.045, T * 0.26, 0.04, (0.13, 0.13, 0.125), bottom=False).T(0, e * T * 0.16 - T * 0.13, R - 0.014).R(0, a + 0.09 * e, 0) for a in np.arange(26) * 0.24166 for e in (-1, 1)]
    m = keep(P); m.v *= 1 + 0.05 * (fbm(m.v, 3, int(R * 100), 2)[:, None] - 0.5); return tint(m, 0.45, 5, int(R * 100))
for i, R in enumerate((0.31, 0.34, 0.37)): S.shape(f"tyres_{i}", tyre(R, 20, True), "tyre"); S.shape(f"far_tyres_{i}", tyre(R, 11, False), "tyre")
CELL, HALF = 0.12, 46.0; N = int(2 * HALF / CELL); G = np.zeros((N, N), np.float32); ANG = np.linspace(0, 6.283, 8, endpoint=False); RIM = 0.33
at = lambda x, z: float(G[min(max(int((x + HALF) / CELL), 0), N - 1), min(max(int((z + HALF) / CELL), 0), N - 1)])
def raise_(x, z, rad, y):
    i0, j0 = (max(0, int((q + HALF - rad) / CELL)) for q in (x, z)); i1, j1 = (min(N, int((q + HALF + rad) / CELL) + 1) for q in (x, z)); I, J = np.mgrid[i0:i1, j0:j1]; m = ((I + 0.5) * CELL - HALF - x) ** 2 + ((J + 0.5) * CELL - HALF - z) ** 2 <= rad * rad; G[i0:i1, j0:j1][m] = np.maximum(G[i0:i1, j0:j1][m], min(y, 1.05))
# the concrete jacks: three bars crossed, worn and chipped
M = []
for k in range(13):                                                   # they were set in a ring 15 m across
    x, z = (0.5, -0.8) if not k else ((7.2 + r.normal(0, 0.5)) * math.cos(k * 0.5236 + r.normal(0, 0.07)), (7.2 + r.normal(0, 0.5)) * math.sin(k * 0.5236)); m = sculpt(worn(both(slab((0, 0, 0), (1.35, 0.2, 0.2), 0.04), both(slab((0, 0, 0), (0.2, 1.35, 0.2), 0.04), slab((0, 0, 0), (0.2, 0.2, 1.35), 0.04))), 0.07, 1.4, k), (-1.4,) * 3, (1.4,) * 3, 0.075, (0.52, 0.5, 0.44)); m = tint(m, 0.4, 1.5, k).R(0.785, 0, 0).R(0, 0, 0.6155 if k % 3 else 0.1).R(0, r.uniform(0, 6), 0); m.T(x, -0.12 - m.v[:, 1].min(), z); M.append(m); [raise_(*m.v[i][[0, 2]], 0.2, min(0.45, m.v[i][1])) for i in range(0, len(m.v), 25)]
S.add("main", M, "concrete")
def put(x, z, y, up, yaw=0.0):
    up = np.array(up, float); up /= np.linalg.norm(up); near = math.hypot(x, z) < 13; a = math.atan2(up[0], up[2]); t = math.acos(np.clip(up[1], -1, 1)); S.put(("tyres_" if near else "far_tyres_") + str(r.integers(3)), x, z, y, a, t, 0.0)
# bundles still tied: eight to eleven tyres side by side, held by a strap of steel; and burst ones, leaning like dominoes
B = []
for b in range(46):
    x, z = (r.uniform(-34, 34) for _ in range(2)) if b > 4 else ((3.2, 2.4), (-2.6, 2.8), (-3.4, -2.6), (11, -4), (1.5, 11.5))[b]
    if min(math.hypot(x - m.v[:, 0].mean(), z - m.v[:, 2].mean()) for m in M) < 2.6: continue
    a = r.uniform(0, 3.14); u = np.array([math.cos(a), 0, math.sin(a)]); n = int(r.integers(8, 12)); y0 = max(at(x + u[0] * (k - n / 2) * T, z + u[2] * (k - n / 2) * T) for k in range(n)); burst = b % 3 == 2
    for k in range(n): d = (k - n / 2 + 0.5) * T * (1.5 if burst else 1.03); q = (0.95 if burst else 0.0); p = (x + u[0] * d, z + u[2] * d); put(*p, y0 + (0.25 if burst else 0.33), u * math.cos(q) + np.array([0, math.sin(q), 0])); raise_(*p, 0.3, y0 + (0.42 if burst else 0.64))
    if not burst: L = n * T / 2 + 0.03; B.append(tube([(x + s * u[0] * L, y0 + h, z + s * u[2] * L) for s, h in ((-1, 0.62), (1, 0.62), (1, 0.44), (-1, 0.44), (-1, 0.62))], 0.012, (0.25, 0.14, 0.08), seg=4))
S.lay("straps", B, "metal")
heaps = [(r.uniform(-32, 32), r.uniform(-32, 32), r.uniform(2, 5)) for _ in range(20)] + [(3, 2, 4.5), (-5, -2, 3.5), (1, -7, 3.0)]
for k in range(3300):
    if r.random() < 0.34: x, z = r.uniform(-42, 42), r.uniform(-42, 42)
    else: hx, hz, s = heaps[r.integers(len(heaps))]; x, z = hx + r.normal(0, s) * 0.7, hz + r.normal(0, s) * 0.55
    if math.hypot(x, z) > 42 * (0.85 + 0.12 * math.sin(3 * math.atan2(z, x))): continue
    e = np.array([at(x + RIM * math.cos(a), z + RIM * math.sin(a)) for a in ANG]); n = np.array([-(e * np.cos(ANG)).sum() / (4 * RIM), 1.0, -(e * np.sin(ANG)).sum() / (4 * RIM)]); n /= np.linalg.norm(n)
    if n[1] < 0.72: h = math.hypot(n[0], n[2]); n = np.array([n[0] / h * 0.69, 0.72, n[2] / h * 0.69])
    n = n + r.normal(0, 0.05, 3); y = max(0.72 * e.max() + 0.28 * e.mean(), at(x, z) - 0.08) + T * 0.42; put(x, z, y - (0.05 if e.max() < 0.02 else 0), n); raise_(x, z, RIM, y + T * 0.42)
from scenekit import material  # noqa: E402
S.write(ROOT / "models" / "item" / "Q1272680" / "model.glb", -20, 0.12, mats={"tyre": material(rough=0.8), "concrete": material(rough=0.95)})
