"""
Blue Hole of Dahab (Sinai): some 55 m across and over 100 m deep, joined to the sea by the saddle, at 6-7 m, and by the Arch, a tunnel
about 26 m long whose roof is at about 55 m. The Arch goes right through to the wall of the reef on the seaward side. The width of the
Arch, the outer wall and the relief of the reef are approximate.

    python model_sources/Q885734_dahab_blue_hole.py   -> models/item/Q885734/model.glb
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

OUT = ROOT / "models" / "item" / "Q885734"
def meta(**k): f = OUT / "meta.json"; m = json.loads(f.read_text("utf8")); m.update(k); f.write_bytes(json.dumps(m, ensure_ascii=False, indent=1).encode("utf8"))

S = Site(885); r = S.r; ROCK = (0.56, 0.5, 0.41)
def curve(): y = np.linspace(-112, -54.5, 900); h = half(y); return np.r_[np.c_[y, h], np.c_[y, -h]]
def onto(m, sel):
    """The ragged edge of the cut is drawn onto the very curve of the Arch."""
    e = np.sort(np.vstack([m.f[:, [0, 1]], m.f[:, [1, 2]], m.f[:, [2, 0]]]), axis=1); u, n = np.unique(e, axis=0, return_counts=True); b = np.unique(u[n == 1]); b = b[sel(m.v[b])]; C_ = curve(); d = np.hypot(m.v[b][:, 1][:, None] - C_[:, 0], m.v[b][:, 2][:, None] - C_[:, 1]); k = d.argmin(1); ok = d.min(1) < 2.6; m.v[b[ok], 1:] = C_[k[ok]]
def meet(m, col, wall, out):
    """The first ring of the tunnel starts on the surface of the wall."""
    w = wall.v[(wall.v[:, 0] > 10) & (wall.v[:, 0] < 72) & (wall.v[:, 1] < -40) & (np.abs(wall.v[:, 2]) < 25)]
    for i in col: d = np.hypot(w[:, 1] - m.v[i, 1], w[:, 2] - m.v[i, 2]); j = np.argsort(d)[:3]; m.v[i, 0] = np.average(w[j, 0], weights=1 / (d[j] + 0.05)) + out
arch = lambda p, m=0.0: (np.abs(p[:, 2]) < half(p[:, 1]) - m) & (p[:, 1] < -55 - m)
half = lambda y: 7.5 * np.sqrt(np.clip((-54.5 - y) / 9, 0, 1)) + 1.5 * sstep(-70, -100, y)
def saddle(a, R, y): k = np.exp(-(np.arctan2(np.cos(a), np.sin(a)) * 0 + (np.arctan2(-np.cos(a), np.sin(a)) / 0.3) ** 2)); return R, y - 4.5 * k * sstep(-9, -1, y)
PROF = [(46, 0.2), (39, 3.2), (32, 3.6), (28.5, 1.5), (27, -4), (27.5, -12), (26, -25), (27, -40), (26, -55), (27, -72), (24.5, -90), (20, -104), (15, -110)]
W = well(PROF, 9, 1.15, ROCK, lobes=0.08, ribs=2.2, beds=1.2, rough=1.1, bend=saddle, keep=lambda c: ~((c[:, 0] > 10) & arch(c))); onto(W, lambda c: (c[:, 0] > 10) & (c[:, 1] < -50)); S.add("main", W, "rock"); S.add("hole_floor", floor_(27, -109, 4, 1.6, (0.6, 0.55, 0.45), 1.0), "rock")
# the Arch, 26 m from the hole to the open sea, and the wall of the reef outside
u = np.linspace(0, 1, 75); y = np.r_[-111 + 56.4 * np.minimum(1, u * 2.3), ]; prof = [(-(half(np.array([q]))[0]), q) for q in np.linspace(-111, -54.6, 44)]; prof += [(-a, b) for a, b in prof[::-1][1:]]; pz = np.array([p[0] for p in prof]); py = np.array([p[1] for p in prof]); X = np.linspace(20, 58, 34); A, B = (q.ravel() for q in np.meshgrid(np.arange(34), np.arange(len(prof)), indexing="ij")); P = np.c_[X[A], py[B], pz[B]]; n = 3.0 * (fbm(P, 0.13, 12, 4) - 0.5) + 0.8 * (noise3(P, 0.5, 13) - 0.5); n = (n + 0.4) * sstep(0, 0.16, np.minimum(A, 33 - A) / 33); P[:, 2] += np.sign(P[:, 2]) * n; P[:, 1] += n * np.exp(-((P[:, 1] + 55) / 5) ** 2); m = fbm(P, 0.12, 14, 3); T = lattice(P, 34, len(prof), np.array(ROCK) * (0.66 + 0.5 * m)[:, None]); T.f = T.f[:, ::-1]
OX = 99.0; OUTER = [(60, -1.0), (54, 1.6), (49.5, 2.0), (46, -0.5), (45, -8), (46, -25), (44.5, -45), (46, -70), (44, -95), (43, -112)]
O = well(OUTER, 15, 1.7, ROCK, lobes=0.08, ribs=3.0, beds=1.4, rough=1.4).T(OX, 0, 0); c = O.v[O.f].mean(1); O.f = O.f[~((c[:, 0] < OX) & arch(c)) & (np.hypot(c[:, 0], c[:, 2]) > 40)]; onto(O, lambda c: (c[:, 0] < OX - 30) & (c[:, 1] < -50)); S.add("outer_wall", O, "rock")
k = np.round(T.v[:, 0], 6); np_ = len(prof); first, last = np.arange(np_), np.arange(33 * np_, 34 * np_); meet(T, first, W, -0.12); meet(T, last, O, 0.12)
for j in range(np_): a, b = T.v[first[j], 0], T.v[last[j], 0]; T.v[j::np_, 0] = a + (b - a) * np.linspace(0, 1, 34)
S.add("the_arch", T, "rock")
G = floor_(50, -110.5, 18, 2.0, (0.6, 0.55, 0.45), 1.6).T(OX, 0, 0); S.add("outer_floor", G, "rock")
G = mound(lambda x, z: -109.6 + 1.2 * (fbm(np.c_[x, 0 * x, z], 0.12, 19, 3) - 0.5), 24, 1.6, (0.6, 0.55, 0.45), edge=999); G.T(38, 0, 0); G.f = G.f[np.abs(G.v[G.f][:, :, 2]).max(1) < 13]; S.add("arch_floor", G, "rock")
def flat(x, z): return 0.8 + 1.6 * (fbm(np.c_[x, 0 * x, z], 0.09, 16, 4) - 0.5) - 2.6 * sstep(46, 62, np.hypot(np.maximum(0, np.abs(z) - 0), np.minimum(0, x))) * (x < 0) - 0.9 * np.exp(-(z / 9) ** 2)
L = mound(flat, 64, 1.5, ROCK, edge=9); c = L.v[L.f].mean(1); R = np.hypot(c[:, 0], c[:, 2]); Q = np.hypot(c[:, 0] - OX, c[:, 2]); L.f = L.f[(R > 39) & (R < 63) & (Q > 53)]; S.add("reef_flat", stained(L, 17, [(0.66, 0.6, 0.48), (0.42, 0.37, 0.28)], 0.07), "rock")
for k in range(4): S.shape(f"reef_rocks_{k}", crag((1.7, 1.2, 0.8, 0.5)[k], (0.5, 0.43, 0.33), 70 + k, 0.65), "rock")
for k in range(420):
    a = r.uniform(0, 6.283); R = r.choice((r.uniform(28.5, 38), r.uniform(38, 56))); x, z = R * math.sin(a), R * math.cos(a)
    if math.hypot(x - OX, z) < 47: continue
    S.put(f"reef_rocks_{r.integers(4)}", x, z, (3.0 if R < 38 else 0.9) - (3.6 if x > 0 and abs(z) < 9 and R < 40 else 0), s=r.uniform(0.6, 1.4), on=False)
for k in range(90): a, R = r.uniform(0, 6.283), 20 * math.sqrt(r.random()); S.put(f"reef_rocks_{r.integers(4)}", R * math.sin(a), R * math.cos(a), -108.8, s=r.uniform(0.5, 1.1), on=False)
S.write(OUT / "model.glb", -6, sand=False, lighten=0.03); meta(hole=[{"r": 30, "floor": -110}, {"r": 20, "floor": -110, "x": 38, "z": 0}, {"r": 46, "floor": -112, "x": 99, "z": 0}])
