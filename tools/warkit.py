"""
warkit — what the big warships have in common: turrets and their trunks, open barbettes, armour belts, directors, catapults, cranes, light guns,
boilers and turbines; and how a hull is cut in pieces by an explosion (needs numpy).

    Y = Warship(…same arguments as Yard…); Y.barbette(…) Y.plating(…) Y.belt(…) Y.bulk(…) Y.vitals(…) Y.mess(…)
    turret(C, base, roof, h, guns, …)  stalk(C, r, depth)  rangefinder(…)  dome(…)  catapult(…)  crane(…)  floatplane(…)
    parted(m, L, [(d, +1 / -1)])   what is left of a mesh when the ship has parted at d (+1: all that is aft of d is gone, -1: all that is forward)

Coordinates as in tools/yardkit.py. First used for the Bismarck (model_sources/Q150857_ship.py).
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
"""
from __future__ import annotations

import math

import numpy as np

from hullkit import corrode, bar
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep, crumple
from wreckkit import wall, refine, tear, torn_plate, bent_frame, compact
from geomkit import closest, mindist
from simplify import simplify
from yardkit import Yard, keep, lattice, screw

DARK = (0.035, 0.035, 0.04)
P2 = math.pi / 2


# ── Cutting ──────────────────────────────────────────────────────────────────
def parted(m, L, ends, rough=2.6, seed=77):
    for d, s in ends:
        def f(p, d=d, s=s):
            row = np.floor(p[:, 1] / 2.4).astype(int); jump = (np.sin(row * 12.99 + d) * 43758.5) % 1 - 0.5
            return s * (L / 2 - p[:, 2] - d) + rough * (1.1 * jump + 2.4 * (fbm(p * [1, 1, 0.3], 0.26, seed + int(d), 3) - 0.5))
        g = f(m.v)[m.f]; lo, hi = g.min(1), g.max(1); in_ = hi < 0; near = ~in_ & (lo < 0)
        near |= in_ & (hi > -1.5)
        P = [Mesh(m.v, m.f[in_ & ~near], m.c)]
        if near.any(): P.append(tear(refine(compact(Mesh(m.v, m.f[near], m.c)), 1.1, lambda p: np.abs(f(p)) < 0.7), f, thick=0.05, crumbs=0.2))
        m = compact(merge([q for q in P if len(q.f)]))
    return m


def inside_of(T, L, a, b):
    """Forget the baked pieces that are not between a and b."""
    for k in list(T.I): T.I[k] = [e for e in T.I[k] if a < L / 2 - e[2] < b]; T.I[k] or T.I.pop(k)
    return T


def steel_doors(T, C):
    """The baked doors are a liner's, of wood: here they become steel ones with their coaming, clips and glass."""
    P = []
    for x, y, z, q, s in T.I.pop("door", []):
        yaw = 2 * math.atan2(q[1], q[3]); m = merge([box(0.86, 1.86, 0.07, C["sup"]).T(-0.43, 0.06, 0.03), box(1.02, 0.09, 0.1, C["black"]).T(-0.43, 0, 0.0), box(1.02, 0.08, 0.1, C["black"]).T(-0.43, 1.92, 0.0)] + [box(0.08, 2.0, 0.1, C["black"]).T(-0.43 + e * 0.47, 0, 0) for e in (-1, 1)] + [box(0.2, 0.05, 0.05, C["black"]).T(-0.43 + e * 0.36, h, 0.08) for e in (-1, 1) for h in (0.45, 1.0, 1.55)] + [cyl(0.13, 0.13, 0.03, DARK, seg=9).R(P2, 0, 0).T(-0.43, 1.45, 0.065)])
        P.append(m.R(0, yaw, 0).T(x, y, z))
    return P


def shots(r, n, d, y, x, size=(0.35, 1.5)):
    """Where shells went in: an array (d, x, y, radius)."""
    return np.stack([r.uniform(*d, n), r.uniform(-1, 1, n) * x, r.uniform(*y, n), size[0] + (size[1] - size[0]) * r.uniform(0, 1, n) ** 2.2], 1)


# ── Guns ─────────────────────────────────────────────────────────────────────
def rifle(C, ln, bore, root, elev=0.0, seg=14, swell=1.0, col=None):
    """A barrel along +z from its port: jacket, chase, muzzle, and the bore."""
    c = col or C["grey"]; m = lathe([(0, -0.6), (root, -0.6), (root, ln * 0.2), (root * 0.86, ln * 0.21), (root * 0.8, ln * 0.45), (root * 0.72, ln * 0.46), (bore * 1.62, ln - bore * 3), (bore * 1.62 * swell, ln - bore * 1.2), (bore * 1.5 * swell, ln), (bore, ln)], c, seg=seg, axis="z")
    return merge([refine(m, 2.6), lathe([(bore, ln - 0.01), (bore * 0.98, ln - bore * 5), (0, ln - bore * 5)], DARK, seg=seg, axis="z")]).R(-elev, 0, 0)


def shell(base, roof, h0, col, top=None, cell=1.7):
    """A gunhouse or an armoured house: base = [(x, z)] and roof = [(x, y, z)] of its port half, from the front round to the back; mirrored."""
    full = [(x, h0, z) for x, z in base] + [(-x, h0, z) for x, z in base[::-1]]; up = [tuple(q) for q in roof] + [(-x, y, z) for x, y, z in roof[::-1]]; n = len(full); v = np.array(full + up, float); f = []
    for i in range(n): j = (i + 1) % n; f += [(i, n + i, j), (j, n + i, n + j)]
    m = Mesh(v, f, col); k = n // 2; t = []
    for i in range(k - 1): a, b, c, d = i, i + 1, n - 2 - i, n - 1 - i; t += [(a, d, b), (b, d, c)]
    R, B_ = Mesh(v[n:], t, top or col), Mesh(v[:n], [q[::-1] for q in t], col)
    if v[0][0] < v[1][0] or True:                                                 # outward whatever the order of the points
        c0 = v.mean(0)
        for q in (m, R, B_):
            a, b, c = (q.v[q.f[:, k_]] for k_ in range(3)); bad = (np.cross(b - a, c - a) * ((a + b + c) / 3 - c0)).sum(1) < 0; q.f[bad] = q.f[bad][:, ::-1]
    return refine(merge([m, R, B_]), cell)


def turret(C, base, roof, guns, ln, bore, root, gy, elev=0.0, rf=None, hoods=(), cup=None, bags=True, swell=1.0, roofc=None, splay=None):
    """A turret, its pivot at the origin and its foot on y = 0, guns to +z. guns: [x]; rf: (y, z, half length, radius) of the arms of the
    rangefinder; hoods: [(x, z)] sighting hoods on the roof; cup: (x, z); splay: the elevation of each gun."""
    g = C["grey"]; ry = max(q[1] for q in roof); P = [shell(base, roof, 0.0, C["sup"], roofc or C["sup"])]; zf = max(z for _, z in base); P.append(cyl(0.9 * max(x for x, _ in base), 0.9 * max(x for x, _ in base), 0.3, C["black"], seg=28).T(0, -0.28, 0))
    for i, x in enumerate(guns):
        e = (splay[i] if splay else elev)
        if e is None: P.append(refine(box(root * 2.6, root * 3, 0.12, DARK), 1).T(x, gy - root * 1.5, zf - 0.3)); continue
        P.append(rifle(C, ln, bore, root, e, swell=swell).T(x, gy, zf - 0.7))
        if bags: P.append(lathe([(root * 1.75, -0.3), (root * 1.85, 0.2), (root * 1.6, 0.75), (root * 1.02, 1.25)], C["bag"], seg=12, axis="z").R(-e, 0, 0).T(x, gy, zf - 0.75))
    if rf:
        y, z, hl, q = rf; P.append(refine(cyl(q, q, 2 * hl, C["sup"], seg=12), 2.2).R(0, 0, P2).T(hl, y, z))
        P += [lathe([(0, 0), (q * 1.3, 0), (q * 1.3, q * 1.6), (0, q * 1.7)], C["sup"], seg=12).R(0, 0, -P2 * s).T(s * (hl - q * 0.8), y, z) for s in (-1, 1)] + [box(q * 0.5, q * 0.9, 0.08, DARK).T(s * (hl + q * 0.2), y - q * 0.4, z + q * 1.29) for s in (-1, 1)]
    P += [refine(box(0.9, 0.55, 1.3, C["sup"]), 1).T(x, ry - 0.12, z) for x, z in hoods] + [box(0.6, 0.18, 0.06, DARK).T(x, ry + 0.16, z + 0.66) for x, z in hoods]
    if cup: P.append(lathe([(0.85, -0.1), (0.8, 0.5), (0.4, 0.75), (0, 0.8)], C["sup"], seg=12).T(cup[0], ry, cup[1]))
    b = base[-1]; P += [tube([(b[0] * 0.55 + e, 0.35 + k * 0.42, b[1] - 0.09), (b[0] * 0.55 + e + 0.45, 0.35 + k * 0.42, b[1] - 0.09)], 0.03, g, seg=4) for e in (0.0,) for k in range(int((ry - 0.6) / 0.42))]
    return keep(P)


def stalk(C, r, depth, seed, torn=1.0):
    """What came out of the ship with a turret: the ring with its rollers, the working chamber, the trunk with its hoists and shell ring (below y = 0)."""
    q = np.random.default_rng(seed); k, g = C["black"], C["grey"]; h1 = min(2.6, depth * 0.35); P = [lathe([(r * 0.86, -0.1), (r, -0.1), (r, -0.75), (r * 0.86, -0.75), (r * 0.86, -0.1)], g, seg=36)]
    P += [cyl(0.24, 0.24, 0.5, g, seg=8).R(0, 0, P2).R(0, a, 0).T(r * 0.98 * math.cos(a), -1.0, -r * 0.98 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 28)[:-1]]
    P.append(corrode(cyl(r * 0.84, r * 0.8, h1, C["low"], seg=30, caps=False).T(0, -0.7 - h1, 0), 0.25, seed, cell=1.4, fine=0.8)); y = -0.7 - h1; P.append(corrode(refine(cyl(r * 0.8, r * 0.8, 0.12, k, seg=26).T(0, y - 0.1, 0), 1.6), 0.12, seed + 1, cell=1.6))
    f = lambda p: -(p[:, 1] - y + (depth - h1) * (1.15 - 0.55 * torn * fbm(p, 0.35, seed + 2, 2) * 2)); P.append(corrode(cyl(r * 0.5, r * 0.44, depth - h1, C["low"], seg=22, caps=False).T(0, y - depth + h1, 0), 0.3, seed + 3, cell=1.4, fine=0.8, cut=f))
    P.append(corrode(refine(lathe([(r * 0.45, -0.05), (r * 0.72, -0.05), (r * 0.72, 0.05), (r * 0.45, 0.05)], g, seg=26), 1.5).T(0, y - (depth - h1) * 0.55, 0), 0.2, seed + 4, cell=1.5))
    for a in (0.6, 2.4, 3.8, 5.4): x, z = r * 0.3 * math.cos(a), r * 0.3 * math.sin(a); ln = (depth - h1) * q.uniform(0.8, 1.15); P.append(refine(tube([(x, y + 1.0, z), (x, y - ln * 0.6, z), (x + q.normal(0, 0.5) * torn, y - ln, z + q.normal(0, 0.5) * torn)], r * 0.075, g, seg=8), 1.8))
    for i in range(10): a = q.uniform(0, 6.28); ro = r * q.uniform(0.5, 0.75); ln = q.uniform(1.5, depth * 0.7); x, z = ro * math.cos(a), ro * math.sin(a); P.append(tube([(x, y + 0.4, z), (x + q.normal(0, 0.3), y - ln * 0.5, z + q.normal(0, 0.3)), (x + q.normal(0, 0.9), y - ln, z + q.normal(0, 0.9))], q.uniform(0.05, 0.14), k, seg=5))
    for i in range(5): a = q.uniform(0, 6.28); P.append(torn_plate(q.uniform(1.2, 2.6), q.uniform(1.0, 2.2), C["low"], seed + 20 + i, q.uniform(0.3, 1.0), 1).R(q.normal(0, 0.5), a, q.normal(0, 0.6)).T(r * 0.55 * math.cos(a), y - q.uniform(0.4, depth * 0.5), r * 0.55 * math.sin(a)))
    return keep(P)


def mount(C, kind, elev=0.3):
    """The lighter guns, trained to +z, foot on y = 0."""
    g, s, k = C["grey"], C["sup"], C["black"]; P = []
    gun_ = lambda x, y, z, ln, b, rt, e=elev, sg=8: rifle(C, ln, b, rt, e, seg=sg).T(x, y, z)
    if kind == "twin105":                                                           # German 10.5 cm C/33 and C/37
        P = [lathe([(1.5, 0), (1.5, 0.18), (1.05, 0.3), (0.95, 1.0), (1.2, 1.05), (1.2, 1.2)], g, seg=16), shell([(0.75, 1.5), (1.65, 0.9), (1.7, -1.2)], [(0.75, 3.1, 0.7), (1.55, 3.1, 0.2), (1.6, 2.6, -1.1)], 1.1, s, cell=1.2)] + [gun_(x, 2.15, 1.0, 5.4, 0.055, 0.17) for x in (-0.33, 0.33)] + [refine(box(1.3, 0.7, 1.6, g), 1.2).T(0, 1.4, -1.6)]
    elif kind == "twin4":                                                           # British 4-inch Mk XIX: an open-backed shield
        P = [lathe([(1.35, 0), (1.35, 0.15), (0.9, 0.3), (0.8, 0.95)], g, seg=16), refine(box(2.9, 1.9, 0.08, s), 1).T(0, 0.9, 1.1), box(2.5, 0.08, 1.5, s).T(0, 2.75, 0.35)] + [refine(box(0.08, 1.9, 1.5, s), 1).T(e * 1.42, 0.9, 0.36) for e in (-1, 1)] + [gun_(x, 1.8, 0.3, 4.5, 0.052, 0.16) for x in (-0.27, 0.27)] + [refine(box(0.9, 0.9, 1.5, g), 1).T(0, 1.0, -0.4)]
    elif kind == "twin127":                                                         # Japanese 12.7 cm Type 89 with its big shield
        P = [lathe([(1.7, 0), (1.7, 0.2), (1.2, 0.35), (1.1, 0.9)], g, seg=16), shell([(1.6, 1.5), (2.0, 0.6), (2.0, -2.2)], [(1.4, 3.1, 0.7), (1.8, 3.1, 0.1), (1.8, 3.0, -2.0)], 0.7, s, cell=1.3)] + [gun_(x, 2.0, 0.9, 4.6, 0.064, 0.2) for x in (-0.38, 0.38)]
    elif kind == "t25":                                                             # triple 25 mm Type 96
        P = [lathe([(0.75, 0), (0.75, 0.1), (0.4, 0.2), (0.35, 0.75)], g, seg=10), box(1.3, 0.3, 1.0, g).T(0, 0.7, 0), box(1.5, 0.7, 0.05, s).T(0, 0.75, 0.6)] + [gun_(x, 1.25, 0.1, 1.75, 0.016, 0.05, sg=5) for x in (-0.32, 0, 0.32)] + [box(0.1, 0.32, 0.16, k).T(x, 1.3, -0.1) for x in (-0.32, 0, 0.32)] + [box(0.35, 0.06, 0.35, k).T(e * 0.75, 0.6, -0.5) for e in (-1, 1)] + [tube([(e * 0.75, 0.62, -0.5), (e * 0.4, 0.4, 0)], 0.04, k, seg=4) for e in (-1, 1)]
    elif kind == "twin37":
        P = [lathe([(0.8, 0), (0.8, 0.1), (0.45, 0.25), (0.4, 0.8)], g, seg=10), refine(box(1.7, 1.0, 0.07, s), 1).T(0, 0.7, 0.55)] + [gun_(x, 1.25, 0.1, 2.9, 0.022, 0.07, sg=6) for x in (-0.18, 0.18)] + [box(0.7, 0.4, 0.9, g).T(0, 0.8, -0.2)]
    elif kind == "m20":
        P = [lathe([(0.45, 0), (0.45, 0.06), (0.14, 0.2), (0.12, 1.05)], g, seg=8), gun_(0, 1.3, 0, 1.7, 0.012, 0.045, sg=5), box(0.9, 0.7, 0.04, s).T(0, 1.0, 0.3), box(0.14, 0.2, 0.5, k).T(0, 1.2, -0.25)]
    elif kind == "m4x20":
        P = [lathe([(0.9, 0), (0.9, 0.12), (0.5, 0.3), (0.45, 0.7)], g, seg=10), box(1.1, 0.5, 1.1, g).T(0, 0.7, -0.1), refine(box(1.9, 1.1, 0.06, s), 1).T(0, 0.65, 0.5)] + [gun_(x, y, 0.2, 1.8, 0.012, 0.045, sg=5) for x in (-0.3, 0.3) for y in (1.05, 1.4)]
    elif kind == "pompom":                                                          # the eight-barrelled 2-pounder
        P = [lathe([(1.7, 0), (1.7, 0.18), (1.4, 0.3)], g, seg=16), refine(box(2.6, 1.3, 2.3, g), 1.2).T(0, 0.3, -0.3), refine(box(1.9, 1.4, 1.4, k), 1).T(0, 1.2, 0)] + [gun_(x, y, 0.5, 1.7, 0.022, 0.09, sg=6) for x in (-0.75, -0.25, 0.25, 0.75) for y in (1.6, 2.2)] + [refine(box(0.35, 1.2, 1.9, g), 1).T(e * 1.35, 1.0, -0.1) for e in (-1, 1)]
    return keep(P)


# ── Fire control, masts, aircraft ────────────────────────────────────────────
def rangefinder(C, r, h, arm, q=0.45, radar=None, broken=False):
    """An armoured cupola that turns, with the arms of its rangefinder (half length arm) and, in front, the frame of a radar (width, height)."""
    s = C["sup"]; P = [lathe([(r * 0.92, 0), (r, 0.1), (r, h * 0.8), (r * 0.9, h), (0, h * 1.06)], s, seg=20)]; ar = arm * (0.55 if broken else 1)
    P.append(refine(cyl(q, q, 2 * ar, s, seg=10), 2).R(0, 0, P2).T(ar, h * 0.55, 0))
    if not broken: P += [lathe([(0, 0), (q * 1.35, 0), (q * 1.35, q * 1.8), (0, q * 1.9)], s, seg=10).R(0, 0, -P2 * e).T(e * (arm - q), h * 0.55, 0) for e in (-1, 1)] + [box(q * 0.6, q, 0.06, DARK).T(e * arm, h * 0.55 - q * 0.5, q * 1.36) for e in (-1, 1)]
    if radar: w, t = radar; P += [box(w, 0.09, 0.09, C["black"]).T(0, h * 1.02 + t * k / 4, r * 0.7) for k in range(5)] + [box(0.08, t, 0.08, C["black"]).T(w * (k / 6 - 0.5), h * 1.02, r * 0.7) for k in range(7)]
    return keep(P)


def dome(C, r=1.5): return lathe([(r * 0.95, 0), (r * 0.95, r * 0.65), (r * 1.08, r * 0.68), (r * 1.02, r * 1.05), (r * 0.8, r * 1.45), (r * 0.4, r * 1.68), (0, r * 1.72)], C["sup"], seg=16)


def lamp(C, r=0.75): return keep([lathe([(0.45, 0), (0.45, 0.1), (0.2, 0.2), (0.18, 0.8)], C["grey"], seg=8), lathe([(0, -r * 0.8), (r * 0.7, -r * 0.7), (r, -r * 0.2), (r, r * 0.7), (r * 0.93, r * 0.7)], C["grey"], seg=14, axis="z").T(0, 0.85 + r, 0), lathe([(r * 0.93, 0), (0, 0.12)], C["glass"], seg=14, axis="z").T(0, 0.85 + r, r * 0.6)] + [box(0.08, r * 1.3, 0.2, C["grey"]).T(e * (r + 0.06), 0.8, 0) for e in (-1, 1)])


def catapult(C, ln, w=1.6, h=1.0, base=1.2):
    """A lattice catapult along z, turning on its base at the origin."""
    g = C["grey"]; P = [lathe([(w * 0.95, 0), (w * 0.95, 0.2), (w * 0.7, 0.3), (w * 0.7, base)], g, seg=18)]
    for s in (-1, 1): P += [m.T(s * w / 2, 0, 0) for m in lattice((0, base + h / 2, -ln / 2), (0, base + h / 2, ln / 2), h / 2, h / 2, (0, 1, 0), g, n=int(ln / 1.3), r=0.09)] + [refine(box(0.16, 0.14, ln, C["black"]), 2.5).T(s * w / 2, base + h + 0.02, 0)]
    P += [box(w, 0.12, 0.14, g).T(0, base + (0.05 if k % 2 else h - 0.05), z) for k, z in enumerate(np.linspace(-ln / 2, ln / 2, int(ln / 1.4)))] + [refine(box(w * 0.8, 0.35, 2.4, g), 1.5).T(0, base + h + 0.1, 0)]
    return keep(P)


def crane(C, h, reach, up=0.5, w=0.7):
    """A crane: its post, its cab and a lattice jib to +z at an angle `up`."""
    g = C["grey"]; e = np.array([0, h + reach * math.sin(up), reach * math.cos(up)]); a = np.array([0, h * 0.62, 0.5]); P = [lathe([(w * 1.3, 0), (w * 1.3, 0.2), (w, 0.35), (w * 0.9, h * 0.6), (w * 0.55, h)], g, seg=14), refine(box(w * 2.2, 1.7, w * 2.6, g), 1.3).T(0, h * 0.35, -0.2)]
    P += lattice(a, e, 0.5, 0.18, (1, 0, 0), g, n=max(6, int(reach / 1.4)), r=0.085) + [tube([(0, h - 0.05, 0), tuple(e)], 0.035, C["black"], seg=4), tube([tuple(e), (0, e[1] - 2.2, e[2])], 0.035, C["black"], seg=4), box(0.3, 0.5, 0.3, C["black"]).T(0, e[1] - 2.6, e[2])]
    return keep(P)


def floatplane(C, span, ln, twin=True, biplane=False):
    """A shipboard seaplane, its nose to +z, the keels of its floats on y = 0."""
    p, u = C["plane"], C["plane2"]; y = 2.5; r = 0.62; P = [refine(lathe([(0.04, -ln * 0.52), (0.25, -ln * 0.42), (r * 0.8, -ln * 0.12), (r, ln * 0.08), (r * 0.98, ln * 0.24), (r * 1.08, ln * 0.27), (r * 1.08, ln * 0.4), (r * 0.7, ln * 0.43), (0.2, ln * 0.44), (0.16, ln * 0.49), (0, ln * 0.5)], p, seg=14, axis="z"), 1.6).T(0, y, 0)]
    def wing(sp, c0, c1, yy, z, th=0.13, col=p):
        v = [(e * x, yy + (t if x < sp * 0.45 else t * 0.6) + 0.02 * abs(x), z + q * c) for e in (-1, 1) for x, c in ((0.0, c0), (sp * 0.3, c0), (sp * 0.46, c1), (sp * 0.5, c1 * 0.55)) for q, t in ((0.5, 0), (0.15, th), (-0.5, 0), (0.15, -th * 0.5))]; f = []
        for s in (0, 16):
            for i in range(3):
                for k in range(4): a, b = s + i * 4 + k, s + i * 4 + (k + 1) % 4; f += [(a, a + 4, b), (b, a + 4, b + 4)]
        m = Mesh(v, f, col); c = m.v[m.f].mean(1); a, b, d = (m.v[m.f[:, k]] for k in range(3)); bad = np.cross(b - a, d - a)[:, 1] * (c[:, 1] - yy - 0.02 * np.abs(c[:, 0]) - th * 0.2) < 0; m.f[bad] = m.f[bad][:, ::-1]; return refine(m, 1.8)
    P += [wing(span, 2.1, 1.7, y - 0.25, ln * 0.12), wing(span * 0.34, 1.2, 0.9, y + 0.25, -ln * 0.45, 0.07), refine(shell([(0.05, 0.6), (0.06, -0.7)], [(0.04, 1.5, 0.0), (0.05, 1.5, -0.75)], 0.0, p), 1).T(0, y + 0.1, -ln * 0.44)] + ([wing(span, 1.9, 1.5, y + 1.35, ln * 0.18)] + [tube([(e * span * 0.33, y - 0.15, ln * 0.14), (e * span * 0.33, y + 1.35, ln * 0.18)], 0.04, u, seg=5) for e in (-1, 1)] if biplane else [])
    P += [lathe([(0.0, -1.5), (0.3, -1.3), (0.42, 0), (0.36, 1.0), (0, 1.25)], C["glass"], seg=10, axis="z").T(0, y + r * 0.75, ln * 0.06)] + [box(0.14, 2.7, 0.06, C["black"]).T(0, -1.35, 0).R(0, 0, a).T(0, y, ln * 0.48) for a in (0.3, 0.3 + 2.094, 0.3 + 4.189)]
    fl = lambda s_: refine(lathe([(0.02, -ln * 0.36 * s_), (0.26, -ln * 0.25 * s_), (0.36, ln * 0.05 * s_), (0.3, ln * 0.32 * s_), (0.03, ln * 0.43 * s_)], u, seg=10, axis="z"), 1.6)
    if twin: P += [fl(1.0).T(e * 1.15, 0.36, ln * 0.06) for e in (-1, 1)] + [tube([(e * 1.15, 0.6, ln * 0.06 + z), (e * 0.45, y - 0.3, ln * 0.06 + z * 0.8)], 0.05, u, seg=5) for e in (-1, 1) for z in (-1.1, 1.1)]
    else: P += [fl(1.1).T(0, 0.36, ln * 0.06)] + [tube([(0, 0.6, ln * 0.06 + z), (0, y - 0.4, ln * 0.06 + z * 0.8)], 0.07, u, seg=5) for z in (-1.1, 1.1)] + [q for e in (-1, 1) for q in (fl(0.4).T(e * span * 0.36, 0.95, ln * 0.1), tube([(e * span * 0.36, 1.1, ln * 0.1), (e * span * 0.36, y - 0.1, ln * 0.12)], 0.05, u, seg=5))]
    return keep(P)


# ── Below ────────────────────────────────────────────────────────────────────
def boiler(C, w, h, ln, seed=0):
    """A water-tube boiler: the sloping casing, the steam drum on top, the burners in its front (+z), pipes. Foot on y = 0."""
    c, k = C["grey"], C["black"]; P = [shell([(w * 0.5, ln / 2), (w * 0.5, -ln / 2)], [(w * 0.24, h * 0.86, ln / 2), (w * 0.24, h * 0.86, -ln / 2)], 0.35, C["low"], cell=3.2)] + [refine(box(0.4, 0.35, ln, k), 2.6).T(e * w * 0.42, 0, 0) for e in (-1, 1)]
    P += [refine(lathe([(0, -ln * 0.56), (h * 0.11, -ln * 0.55), (h * 0.13, -ln * 0.5), (h * 0.13, ln * 0.5), (h * 0.11, ln * 0.55), (0, ln * 0.56)], c, seg=12, axis="z"), 3.4).T(0, h * 0.88, 0)] + [refine(lathe([(0, -ln * 0.53), (h * 0.08, -ln * 0.52), (h * 0.08, ln * 0.52), (0, ln * 0.53)], c, seg=8, axis="z"), 3.6).T(e * w * 0.46, h * 0.14, 0) for e in (-1, 1)]
    for x, y in ((-0.2, 0.25), (0.2, 0.25), (0, 0.25), (-0.12, 0.5), (0.12, 0.5)): P += [lathe([(0.0, 0.3), (0.2, 0.28), (0.3, 0.12), (0.36, 0.1), (0.36, -0.02)], c, seg=8, axis="z").T(x * w, y * h, ln / 2)]
    P += [tube([(-w * 0.42, h * 0.12, ln / 2 + 0.1), (0, h * 0.13, ln / 2 + 0.2), (w * 0.42, h * 0.12, ln / 2 + 0.1)], 0.05, k, seg=5), tube([(w * 0.06, h * 0.95, ln * 0.2), (w * 0.1, h * 1.12, 0), (w * 0.5, h * 1.1, -ln * 0.3)], 0.14, c, seg=7)] + [box(0.05, h * 0.5, ln * 0.03, k).R(0, 0, e * 0.33).T(e * w * 0.38, h * 0.3, z) for e in (-1, 1) for z in np.linspace(-ln * 0.4, ln * 0.4, 5)]
    return keep(P)


def turbines(C, w, h, ln):
    """A set of geared turbines: the big low-pressure casing, the high-pressure one beside it, the gear case aft (-z), pipes, the condenser under. Foot y = 0."""
    c, k = C["grey"], C["black"]; q = h * 0.3; P = [refine(box(0.45, 0.3, ln, k), 2.4).T(e * w * 0.4, 0, 0) for e in (-1, 1)] + [refine(lathe([(0, ln * 0.45), (q * 0.35, ln * 0.45), (q * 0.4, ln * 0.4), (q * 0.75, ln * 0.36), (q, ln * 0.2), (q * 1.05, ln * 0.12), (q, ln * 0.04), (q * 0.75, -ln * 0.08), (q * 0.4, -ln * 0.12), (q * 0.35, -ln * 0.18)], c, seg=18, axis="z"), 1.8).T(w * 0.2, h * 0.58, 0)]
    P += [refine(lathe([(0, ln * 0.4), (q * 0.3, ln * 0.4), (q * 0.55, ln * 0.33), (q * 0.6, ln * 0.18), (q * 0.45, 0), (q * 0.25, -ln * 0.05), (q * 0.25, -ln * 0.18)], c, seg=14, axis="z"), 1.8).T(-w * 0.25, h * 0.6, 0), refine(box(w * 0.55, h * 0.3, ln * 0.5, c), 2).T(w * 0.2, 0.2, ln * 0.12), refine(box(w * 0.3, h * 0.4, ln * 0.35, k), 2).T(-w * 0.25, 0.2, ln * 0.16)]
    P += [refine(lathe([(0, -0.5), (h * 0.42, -0.5), (h * 0.44, -0.4), (h * 0.44, 0.4), (h * 0.42, 0.5), (0, 0.5)], c, seg=20, axis="z"), 1.8).S(w * 0.52 / (h * 0.44), 1, ln * 0.13).T(0, h * 0.46, -ln * 0.28), refine(box(w * 1.0, h * 0.35, ln * 0.3, c), 2).T(0, 0.2, -ln * 0.28), refine(tube([(-w * 0.25, h * 0.78, ln * 0.2), (-w * 0.2, h * 1.02, ln * 0.2), (w * 0.15, h * 1.02, ln * 0.2), (w * 0.2, h * 0.85, ln * 0.2)], q * 0.24, c, seg=9), 1.6)]
    P += [box(0.1, 0.12, 0.12, k).T(w * 0.2 + q * 1.06 * e, h * 0.56, z) for e in (-1, 1) for z in np.linspace(-ln * 0.02, ln * 0.33, 6)]
    return keep(P)


def rounds(C, n, m, cal, ln, gap=1.25, r=None, miss=0.2):
    """Shells standing in a shell room, n × m of them."""
    P = []
    for i in range(n):
        for j in range(m):
            if r is not None and r.random() < miss: continue
            t = r.normal(0, 0.05, 2) if r is not None else (0, 0); P.append(lathe([(cal / 2 * 0.95, 0), (cal / 2, 0.08), (cal / 2, ln * 0.55), (cal * 0.36, ln * 0.8), (0, ln)], C["shell"], seg=7).R(t[0], 0, t[1]).T((i - (n - 1) / 2) * cal * gap, 0, (j - (m - 1) / 2) * cal * gap))
    return keep(P)


class Warship(Yard):
    hits = None                                                                    # shots(): where shells went through the upperworks

    plated = None

    def hull(self, a, b, rot, seed, cut=None, **k):
        P = super().hull(a, b, rot, seed, cut, **k); m = merge([q for q in P if len(q.f)]); self.plated = m.v[m.f]; return P

    def port_at(self, d, y, s):
        """On the plating as it was built, not on the ideal curve: between two frames they part by a hand's breadth or more."""
        x, *q = super().port_at(d, y, s); t = self.plated; x -= 0.0 if self.NEW else 0.05 * s
        if t is None: return (x, *q)
        p = np.array([y, self.zd(d)]); A, B_, C_ = t[:, 0, 1:], t[:, 1, 1:], t[:, 2, 1:]; e0, e1 = B_ - A, C_ - A; w = p - A; dn = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0]; dn = np.where(np.abs(dn) < 1e-9, 1e-9, dn)
        u = (w[:, 0] * e1[:, 1] - w[:, 1] * e1[:, 0]) / dn; v = (e0[:, 0] * w[:, 1] - e0[:, 1] * w[:, 0]) / dn; i = (u > -0.01) & (v > -0.01) & (u + v < 1.01) & (t[:, :, 0].mean(1) * s > 0)
        if not i.any(): return (x, *q)
        h = (t[:, 0, 0] + u * (t[:, 1, 0] - t[:, 0, 0]) + v * (t[:, 2, 0] - t[:, 0, 0]))[i]; h = h[np.argmax(h * s)]; return (x + float(np.clip(h - s * float(self.W(d, y)), -0.7, 0.7)), *q)

    def Z(self, m, rot, seed, cut=None, **k):
        if self.NEW: return m
        if self.hits is not None and len(self.hits):
            lo, hi = m.v.min(0) - 2, m.v.max(0) + 2; H = self.hits; h = H[(self.zd(H[:, 0]) > lo[2]) & (self.zd(H[:, 0]) < hi[2]) & (H[:, 1] > lo[0]) & (H[:, 1] < hi[0]) & (H[:, 2] > lo[1]) & (H[:, 2] < hi[1])]
            if len(h):
                c = np.stack([h[:, 1], h[:, 2], self.zd(h[:, 0])], 1); old = cut
                def cut(p, old=old): g = (h[:, 3] - np.linalg.norm(p[:, None] - c[None], axis=2)).max(1) + 0.5 * (fbm(p, 0.9, 41, 2) - 0.5); return g if old is None else np.maximum(g, old(p))
        return corrode(m, rot, seed, cut=cut, **k)

    # ── hull ─────────────────────────────────────────────────────────────────
    def plating(self, a, b, y, holes=(), rings=(), rot=0.05, seed=1, col=None, x=None, cell=2.4, fine=1.1, wounds=(), less=0.05):
        """A deck with square hatches and round openings [(d, x, r)]; wounds the same but ragged (only on the wreck)."""
        yy = y if callable(y) else (lambda d: y); m = self.floor(a, b, yy, x or (lambda d: max(0.05, self.W(d, float(yy(d))) - less)), holes, col or self.C["deck"], step=3.0 if self.NEW else 2.6); W = () if self.NEW else wounds
        R = [q for q in rings if a - 9 < q[0] < b + 9]; V = [q for q in W if a - 9 < q[0] < b + 9]
        def cut(p): o = [q[2] - np.hypot(p[:, 0] - q[1], p[:, 2] - self.zd(q[0])) for q in R]; u = [q[2] - np.hypot(p[:, 0] - q[1], p[:, 2] - self.zd(q[0])) + 2.2 * (fbm(p, 0.35, 53, 3) - 0.5) for q in V]; return np.maximum.reduce(o + u)
        if self.NEW: return m if not R else tear(refine(refine(m, 3), 0.9, lambda p: np.abs(cut(p)) < 0.7), cut, thick=0.0)
        return corrode(m, rot, seed, cell=cell, fine=fine, cut=cut if R or V else None)

    def belt(self, a, b, y0, y1, th=0.14, joint=5.8, col=None):
        """The armour belt standing a little proud of the plating, with its ledge and the joints between its plates."""
        P = []; c = col or self.C["hull"]
        for s in (-1, 1):
            m = self.paint(a, b, y0, y1, s, c, th, 1.6 if not self.NEW else 2.4); m.c = self.livery(self.dist(m.v), m.v[:, 1]) * 0.97; P.append(m)
            for y, w in ((y1, 1), (y0, -1)):
                e = self.paint(a, b, y, y + 0.03 * w, s, c, th, 2.4); e.v[:, 0] = np.where(np.abs(e.v[:, 1] - y) < 0.02, e.v[:, 0], e.v[:, 0] - s * (th + 0.05)); P.append(e)
            for d in np.arange(a + joint / 2, b, joint):
                P.append(tube([(s * (float(self.skin(d, y, s)) + th), y, self.zd(d)) for y in np.linspace(y0 + 0.1, y1 - 0.05, 3)], 0.035, self.C["black"], seg=4))
        return P

    def bilge_keels(self, a, b, y=1.6, w=0.7):
        P = []
        for s in (-1, 1): ds = np.linspace(a, b, int((b - a) / 3) + 2); v = [(s * (self.W(d, y) - 0.1 + q), y - q * 0.5, self.zd(d)) for d in ds for q in (0, w + 0.1)]; f = np.array([t for i in range(len(ds) - 1) for t in ((2 * i, 2 * i + 2, 2 * i + 1), (2 * i + 1, 2 * i + 2, 2 * i + 3))]); m = Mesh(v, f, self.C["low"]); P += [m, Mesh(m.v - [0, 0.09, 0], m.f[:, ::-1], self.C["low"])]
        return P

    def barbette(self, d, r, y0, y1, low, x=0.0, open_=True, doors=(), seed=5, th=0.45, seg=40):
        """The armoured drum from the deck y0 to y1; open on the wreck: the rim, the roller path, the shaft down to `low` with its doors [(angle, y, width, height)]."""
        C = self.C; z = self.zd(d); P = [refine(cyl(r, r, y1 - y0 + 0.3, C["sup"], seg=seg, caps=False), 1.8).T(x, y0 - 0.3, z)]
        if not open_: P.append(cyl(r, r, 0.04, C["sup"], seg=seg).T(x, y1, z)); return P
        ri = r - th; P.append(lathe([(r, 0), (ri, 0), (ri, -0.5), (ri - 0.5, -0.5), (ri - 0.5, -0.9), (ri, -0.9)], C["grey"], seg=seg).T(x, y1, z))
        n = 48; ys = np.unique(np.round(np.r_[np.linspace(low, y1 - 0.8, max(4, int((y1 - low) / 1.2))), [q for _, y, _, h in doors for q in (y, y + h)]], 2)); A = np.linspace(0, 2 * math.pi, n + 1); v = [(x + ri * math.sin(t), y, z + ri * math.cos(t)) for y in ys for t in A]; f = []
        for i in range(len(ys) - 1):
            for j in range(n):
                t, y = (A[j] + A[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2
                if any(abs((t - a + math.pi) % (2 * math.pi) - math.pi) * ri < w / 2 and q < y < q + h for a, q, w, h in doors): continue
                q = i * (n + 1) + j; f += [(q, q + 1, q + n + 1), (q + 1, q + n + 2, q + n + 1)]
        m = Mesh(v, f, C["low"]); P.append(corrode(m, 0.05, seed, cell=2.2, fine=1.0))
        for k in range(12): t = 2 * math.pi * k / 12 + 0.13; P.append(refine(box(0.16, y1 - 1.2 - low, 0.22, C["grey"]), 2.4).R(0, t, 0).T(x + (ri - 0.1) * math.sin(t), low, z + (ri - 0.1) * math.cos(t))) if not any(abs((t - a + math.pi) % (2 * math.pi) - math.pi) * ri < w / 2 + 0.3 for a, _, w, _ in doors) else None
        for y in ys[1:-1:2]: pass
        return P

    def bulk(self, d, y0, y1, doors, seed=9, col=None, rot=0.05, frame=True):
        """A bulkhead with its doorways [(x0, x1, y0, y1)]."""
        marks = lambda lo, hi, q, c: np.array([a + (b - a) * k / max(1, round((b - a) / c)) for a, b in zip(q[:-1], q[1:]) for k in range(max(1, round((b - a) / c)))] + [q[-1]])
        ys = marks(y0, y1, sorted({y0, y1} | {float(np.clip(q, y0, y1)) for e in doors for q in e[2:]}), 2.8); h = np.array([max(0.05, self.W(d, y) - 0.05) for y in ys]); hm = h.max(); xs = marks(-hm, hm, sorted({-hm, 0.0, hm} | {q for e in doors for q in e[:2] if abs(q) < hm}), 3.4); n = len(xs)
        v = [(float(np.clip(x, -h[i], h[i])), y, self.zd(d)) for i, y in enumerate(ys) for x in xs]; f = [t for i in range(len(ys) - 1) for j in range(n - 1) if not any(a < (xs[j] + xs[j + 1]) / 2 < b and u < (ys[i] + ys[i + 1]) / 2 < w for a, b, u, w in doors) for q in [i * n + j] for t in ((q, q + 1, q + n), (q + 1, q + n + 1, q + n))]
        P = [corrode(Mesh(v, f, col or self.C["low"]), rot, seed, cell=4.0, fine=1.3)]
        for a, b, u, w in (doors if frame else ()): P += [box(0.1, w - u, 0.28, self.C["grey"]).T(q, u, self.zd(d)) for q in (a, b)] + [box(b - a, 0.1, 0.28, self.C["grey"]).T((a + b) / 2, w, self.zd(d))]
        return P

    def partition(self, a, b, x, y0, h, doors, s, seed, col=None, rot=0.12):
        al = lambda d: (b - d) if s > 0 else (d - a); return corrode(wall(*self.side(s * x, a, b, s), y0, y0 + h, [(al(d), 1.05, 0.95, 2.0) for d in doors if a + 0.7 < d < b - 0.7], col or self.C["in"], 2.6), rot, seed, cell=3.2, fine=1.4)

    def tubes(self, a, b, y, xs, r=0.09, col=None, step=6.0):
        """Pipes and cable trays along under a deck."""
        P = []; yy = y if callable(y) else (lambda d: y)
        for i, x in enumerate(xs):
            ds = np.arange(a, b + step, step); P.append(tube([(math.copysign(min(abs(x), self.W(d, float(yy(d))) - 0.5), x), float(yy(d)) - 0.42 - 0.12 * (i % 3), self.zd(min(d, b))) for d in ds], r * (0.7 + 0.5 * (i % 3)), col or self.C["grey"], seg=6))
        return P

    def mess(self, r, a, b, y, x0, x1, sides=(-1, 1), step=3.2, p=0.75):
        """What stands on a mess deck: long tables with their benches, rows of steel lockers, some fallen."""
        P = []; w, g = self.C["wood"], self.C["in"]; yy = y if callable(y) else (lambda d: y)
        for s in sides:
            for d in np.arange(a + 1.4, b - 1.2, step):
                hi = min(x1, self.W(d, float(yy(d)) + 0.8) - 0.9)
                if hi - x0 < 2.2 or r.random() > p: continue
                y0 = float(yy(d)); m = (x0 + hi) / 2; ln = min(hi - x0 - 0.4, 3.6); t = r.normal(0, 0.05)
                if r.random() < 0.62: P += [q.R(0, t, 0).T(s * m, y0, self.zd(d)) for q in [merge([refine(box(ln, 0.07, 0.75, w), 2.2).T(0, 0.74, 0)] + [box(ln, 0.08, 0.28, w).T(0, 0.42, e * 0.72) for e in (-1, 1)] + [box(0.08, 0.79, 1.6, g).T(e * ln * 0.36, -0.02, 0) for e in (-1, 1)])]]
                else:
                    fall = r.random() < 0.3
                    for k in range(int(ln / 0.55)): q = merge([box(0.5, 1.8, 0.5, g)] + [box(0.03, 0.12, 0.02, DARK).T(0.15, 0.95, 0.26)] + [box(0.3, 0.03, 0.02, DARK).T(0, 1.5 + 0.09 * i, 0.26) for i in range(2)]); P.append((q.R(P2 * 0.96, 0, 0).T(0, 0.3, -0.9) if fall and k % 2 else q.R(0, 0, r.normal(0, 0.02))).T(s * (m - ln / 2 + 0.55 * k + 0.3), y0, self.zd(d)))
        return P

    def shaft(self, a, d, x, y, y1=None, r=0.28):
        """A propeller shaft inside, from a to d, on its bearings."""
        y1 = y if y1 is None else y1; n = max(3, int((d - a) / 4)); t = np.linspace(0, 1, n); return [tube([(x, y + (y1 - y) * k, self.zd(a + (d - a) * k)) for k in t], r, self.C["grey"], seg=9)] + [box(0.9, y + (y1 - y) * k - 1.45, 0.6, self.C["black"]).T(x, 1.45, self.zd(a + (d - a) * k)) for k in t[1:-1]]

    def web(self, r, d, s, y0, y1, n, seed, reach=(1.0, 4.5)):
        """The torn edge at a break: plates and frames bent out of it (s = +1 pointing aft)."""
        P = []; C = self.C
        for i in range(n):
            y = r.uniform(y0, y1); w = self.W(d, y); x = r.choice([-1, 1]) * w * r.uniform(0.93, 1.0) if r.random() < 0.55 else r.uniform(-0.9, 0.9) * w; dd = d - s * r.uniform(0.2, 1.6); k = r.random(); ln = r.uniform(*reach)
            m = refine(torn_plate(r.uniform(1.2, 3.4), ln, C[("low", "deck", "in")[i % 3]], seed + i, r.uniform(0.3, 1.0), 2), 1.5) if k < 0.55 else bent_frame(ln * 1.3, r.uniform(-1.2, 1.2), C["black"], seed + i).R(0, P2, 0) if k < 0.85 else tube([(0, 0, 1.2), (r.normal(0, 0.3), r.normal(0, 0.3), -ln * 0.5), (r.normal(0, 0.9), r.normal(0, 0.9), -ln)], r.uniform(0.05, 0.16), C["grey"], seg=6)
            P.append(m.R(r.normal(0, 0.45), r.normal(0, 0.4) + (0 if s > 0 else math.pi), r.uniform(0, 3.1) if abs(x) < 0.9 * w else P2 + r.normal(0, 0.4)).T(x, y, self.zd(dd + s * ln * 0.35)))
        return P

    # ── the inside of a warship, from a description ──────────────────────────
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        """sp: dict(decks=[(y, a, b)], rings=[(d, x, r)], holes=[(a, b, half width)] cut in every deck, bulks=[(d, y0, y1, [heights of the doors])], longs=[(a, b, x, y0, y1)],
        cabins=[(a, b, x, y)], mess=[(a, b, y, x0, x1)], boilers=[(d, x, w, h, length)], turbines=[(d, x, w, h, length)], rounds=[(d, x, y, n, m, calibre, length)], shafts=[(a, d, x, y)], bottom, top).
        lie: 0 upright, 3 on end (nothing loose), 1 upside down, 2 on her port side, -2 on her starboard side: where the silt and what came loose have gone."""
        P = []; C = self.C; k, g, lo, n = C["black"], C["grey"], C["low"], C["in"]; H = list(sp.get("holes", ())); R = list(sp.get("rings", ())); fn = lambda y: y if callable(y) else (lambda d: y); lim = lambda u, v: (max(u, a), min(v, b)); avoid = lambda d, x, q=1.0: any(np.hypot(d - e[0], x - e[1]) < e[2] + q for e in R) or any(h[0] - q < d < h[1] + q and abs(x) < h[2] + q for h in H)
        top = fn(sp["top"]); bot = lambda d: max(sp.get("bottom", 1.5), float(self.keel(d)) + 0.5)
        WN = []
        for i, (y, u, v) in enumerate(sp["decks"]):
            u, v = lim(u, v)
            if v - u < 4: continue
            y = fn(y); w = [(r.uniform(u + 3, v - 3), r.uniform(-0.6, 0.6) * self.W((u + v) / 2, float(y((u + v) / 2))), r.uniform(1.0, 2.6)) for _ in range(int((v - u) / 22))]; WN += w; P.append(self.plating(u, v, y, holes=H, rings=R, rot=0.07, seed=seed + i, col=C["iron"], wounds=w, cell=sp.get("cell", 4.2), fine=1.4)); P += self.beams(u + 0.8, v - 0.5, y, 2.8, 0.24, holes=[(e[0] - e[2], e[0] + e[2], e[2]) for e in R if abs(e[1]) < 1] + H, n=2)
            wid = lambda d, y=y: self.W(d, float(y(d)) + 0.5) - 0.15; hh = [(e[0] - e[2] - 0.5, e[0] + e[2] + 0.5, e[2] + 0.5) for e in R if abs(e[1]) < 1] + H
            if abs(lie) == 2: s = 1 if lie > 0 else -1; P.append(self.wedge(u + 0.5, v - 0.5, y, wid, seed + 20 + i, r.uniform(1.0, 1.7), s))
            elif lie == 1: P.append(self.drift(u, v, lambda d, y=y: float(y(d)) - 0.02, lambda d, y=y: self.W(d, float(y(d)) - 0.6) - 0.15, seed + 20 + i, -0.4, hh, step=2.6))
            else: P.append(self.drift(u, v, y, wid, seed + 20 + i, 0.35, hh, step=2.6))
        P += self.frames(max(a + 1, sp.get("first", 14)), b - 1, bot, lambda d: float(top(d)) - 0.05, 2.5, k, 0.26)
        for i, (d, y0, y1, dy) in enumerate(sp["bulks"]):
            if not a + 0.8 < d < b - 0.8: continue
            D = []; y0 = max(y0, bot(d))
            for y in dy:
                y = float(fn(y)(d)); q = self.W(d, y + 0.5) * 0.6; w = r.uniform(0.65, 1.2)
                if y < y0 - 0.2: continue
                D += [(-w, w, y + 0.12, y + 2.15)] + ([(q - 0.65, q + 0.65, y + 0.12, y + 2.1), (-q - 0.65, -q + 0.65, y + 0.12, y + 2.1)] if q > 4 else [])
            P += self.bulk(d, y0, float(fn(y1)(d)) - 0.04, D, seed + 40 + i, n)
        for i, (u, v, x, y0, y1) in enumerate(sp.get("longs", ())):
            u, v = lim(u, v)
            if v - u < 3: continue
            for s in ((-1, 1) if x else (1,)):
                al = lambda d: (v - d) if s > 0 else (d - u); P.append(corrode(wall(*self.side(s * x, u, v, s), y0, y1, [(al(d), 1.1, 1.0, 2.0) for d in np.arange(u + 3.5, v - 1, 11.0)], n, 3.0), 0.06, seed + 60 + i + s, cell=3.6, fine=1.4))
        for i, (u, v, x, y) in enumerate(sp.get("cabins", ())):
            u, v = lim(u, v)
            if v - u < 5: continue
            y0 = float(fn(y)((u + v) / 2))
            for s in (-1, 1): x_ = min(x, self.W(u, y0) - 1.5, self.W(v, y0) - 1.5); P.append(self.partition(u, v, x_, y0, 2.6, np.arange(u + 2.2, v, 4.4), s, seed + 70 + i + s)) if x_ > 1.5 else None
        for u, v, y, x0, x1 in sp.get("mess", ()):
            u, v = lim(u, v)
            if v - u > 5: q = [m for m in self.mess(r, u, v, fn(y), x0, x1, p=0.75 if lie == 0 else 0.45)]; P += [m for m in q if not avoid(self.L / 2 - m.v[:, 2].mean(), m.v[:, 0].mean(), 1.5) and not any(np.hypot(self.L / 2 - m.v[:, 2].mean() - e[0], m.v[:, 0].mean() - e[1]) < e[2] + 2.0 for e in WN)]
        for d, x, w, h, ln in sp.get("boilers", ()):
            if a + ln / 2 < d < b - ln / 2 + 1: P.append(boiler(C, w, h, ln).T(x, sp.get("bottom", 1.5), self.zd(d)))
        for d, x, w, h, ln in sp.get("turbines", ()):
            if a + ln / 2 < d < b - ln / 2 + 1: P.append(turbines(C, w, h, ln).T(x, sp.get("bottom", 1.5), self.zd(d)))
        for d, x, y, i, j, cal, ln in sp.get("rounds", ()):
            if a + 2 < d < b - 2 and lie == 0: P.append(rounds(C, i, j, cal, ln, r=r).T(x, fn(y)(d), self.zd(d)))
            elif a + 2 < d < b - 2: P += [rounds(C, 1, 1, cal, ln).R(P2, 0, 0).R(0, r.uniform(0, 6), 0).T(x + r.uniform(-3, 3), float(fn(y)(d)) + 0.35 + (2.0 if lie == 1 else 0), self.zd(d + r.uniform(-3, 3))) for _ in range(i * j // 3)]
        for u, d, x, y in sp.get("shafts", ()):
            u, d = lim(u, d)
            if d - u > 5: P += self.shaft(u, d, x, y)
        ys = [fn(y) for y, *_ in sp["decks"]]; dk = [(y, *lim(u, v)) for y, u, v in sp["decks"]]
        for (y, u, v) in dk:
            if v - u < 6: continue
            y = fn(y); xs = [q * s for q in (3.2, 5.6, 9.0) for s in (-1, 1)]; P += self.tubes(u, v, y, xs) + self.cables(r, int((v - u) * 0.35), u, v, lambda d: 0.7 * self.W(d, float(y(d))), lambda d: float(y(d)) - 0.25)
            for i in range(int((v - u) / 2.2) if lie != 3 else 0):
                d = r.uniform(u, v); x = r.uniform(-0.75, 0.75) * self.W(d, float(y(d)) + 0.4); q = float(y(d)) + (r.uniform(0.1, 0.3) if lie == 0 else -r.uniform(0.15, 0.4) if lie == 1 else 0.5)
                if abs(lie) == 2: x = (1 if lie > 0 else -1) * (self.W(d, float(y(d)) + 1) - r.uniform(0.5, 1.4))
                if not avoid(d, x): P.append(refine(box(r.uniform(0.6, 2.6), 0.09, r.uniform(0.2, 0.9), (C["wood"], g, n)[r.integers(3)]), 1.3).R(r.normal(0, 0.15), r.uniform(0, 6), r.normal(0, 0.15)).T(x, q, self.zd(d)))
        return P


    def section(self, T, r, hull, sp, a, b, lie, cut, ends, holed=None, gone=None, **k):
        """A piece of the ship from a to b: hull and inside, torn at its ends. holed: a hole in the bottom (d, x, half length, half width); gone(p): what is missing of the inside."""
        h = parted(keep(hull(T, r, max(a - 4, 0.02), min(b + 4, self.L - 0.02), cut=cut, **k)), self.L, ends); P = self.guts(T, r, sp, max(a - 4, 6), min(b + 4, self.L - 7), lie); dist = self.dist
        if holed: d0, x0, u, v = holed; P = [m if not len(m.v) or m.v[:, 1].min() > 1.75 or m.v[:, 1].max() > 3.2 else tear(refine(m, 1.2, lambda p: np.hypot((dist(p) - d0) / u, (p[:, 0] - x0) / v) < 1.4), lambda p: (1 - ((dist(p) - d0) / u) ** 2 - ((p[:, 0] - x0) / v) ** 2 + 1.2 * (fbm(p, 0.24, 43, 3) - 0.5)) * 3) for m in P if len(m.f)]
        i = keep(P)
        if gone: i = compact(Mesh(i.v, i.f[~gone(i.v[i.f].mean(1))], i.c))
        i = parted(i, self.L, ends, 3.2, 78); E = []
        if sp.get("slim"): h, i = simplify(h, sp["slim"], 0.4), simplify(i, sp["slim"] * 0.8, 0.4)     # before anything is set on them, so that it still touches
        for d, s in ends: E += self.web(r, d, s, max(2.0, float(self.keel(d)) + 1), float(self.deck_at(d)), sp.get("web", 46), 500 + int(d), (1.4, 6.0))
        g = np.vstack([h.v[h.f], i.v[i.f]]); glo, ghi = g.min(1) - 0.3, g.max(1) + 0.3

        def held(m):                                                                    # torn bits that nothing holds go
            k = ((glo < m.v.max(0)) & (ghi > m.v.min(0))).all(1); return bool(k.any()) and min(mindist(m.v, g[k]), mindist(g[k].reshape(-1, 3), m.v[m.f])) < 0.3
        n = len(E); E = [m for m in E if held(m)]; print("torn bits", n, "->", len(E))
        inside_of(T, self.L, a + 1.5, b - 1.5); q = h.v[h.f]; lo, hi = q.min(1) - 0.3, q.max(1) + 0.3; n = len(T.I.get("porthole", []))

        def on(e):                                                                     # a port keeps its place only where there is plating under it
            p = np.array(e[:3]); k = ((lo < p) & (hi > p)).all(1)
            if not k.any(): return None
            t = q[k]; g, c = closest(p[None], t[:, 0], t[:, 1], t[:, 2]); j = int(g[0].argmin()); x, y, z = c[0, j]; return (x, y, z, *e[3:]) if g[0, j] < 0.09 else None
        if n: T.I["porthole"] = [e for e in map(on, T.I["porthole"]) if e]; print("ports", n, "->", len(T.I["porthole"]))
        return h, merge([i, keep(E)])

    def mound(self, r, rad, seed, extra=(), heavy="twin127", light="t25", boil=(5.6, 6.6, 6.6), n=40):
        """A heap of what the ship was: plates, armour, beams, boilers, guns."""
        P = list(extra); C = self.C
        for i in range(n):
            a, q = r.uniform(0, 6.28), rad * math.sqrt(r.uniform(0, 1)); x, z = q * math.cos(a), q * math.sin(a); h = 4.6 * (1 - (q / rad) ** 2) * r.uniform(0.3, 1.0); k = r.random()
            if k < 0.44: m = refine(torn_plate(r.uniform(4, 10), r.uniform(3, 6.5), C[("sup", "hull", "iron", "low")[i % 4]], seed + i, r.uniform(0.3, 1.0), 3, cell=1.6), 2.6)
            elif k < 0.58: m = refine(box(r.uniform(3, 6), 0.42, r.uniform(2.5, 4.2), C["iron"]), 2.6)
            elif k < 0.82: m = bent_frame(r.uniform(5, 11), r.uniform(-1.4, 1.4), C["black"], seed + i, 0.35)
            elif k < 0.87: m = boiler(C, *boil); crumple(m, 0.5, 0.3, seed + i); m.T(0, -2.5, 0)
            elif k < 0.95: m = mount(C, light, 0.5).T(0, 0.2, 0)
            else: m = mount(C, heavy, 0.3)
            P.append(m.R(r.normal(0, 0.45), r.uniform(0, 6.28), r.normal(0, 0.45)).T(x, h, z))
        return keep(P)

    def litter(self, site, r, spot, n, seed, cn=110, heavy="twin127", light="t25", can=(0.29, 1.2)):
        """The field of small wreckage: plates, frames, light guns, powder cans."""
        P = []; C = self.C; q0, h0 = can
        for i in range(n):
            e, q = spot(); k = r.random()
            if k < 0.62: m = refine(torn_plate(r.uniform(1.6, 6.5), r.uniform(1.4, 4.5), C[("hull", "sup", "iron", "low", "deck")[i % 5]], seed + i, r.uniform(0.2, 0.9), 2, cell=1.2), 2.2).R(r.normal(0, 0.18), 0, r.normal(0, 0.18)).T(0, 0.35, 0)
            elif k < 0.92: m = bent_frame(r.uniform(3, 10), r.uniform(-1.3, 1.3), C["black"], seed + i, 0.28).R(r.normal(0, 0.2), 0, 0).T(0, 0.25, 0)
            elif k < 0.98: m = mount(C, light, 0.4).R(r.normal(0, 1.0), 0, r.normal(0, 1.2)).T(0, 0.6, 0)
            else: m = mount(C, heavy, 0.3).R(r.normal(0, 1.2), 0, r.normal(0, 1.2)).T(0, 1.2, 0)
            P.append(site.put(m, e, q, r.uniform(0, 360)))
        for _ in range(cn): e, q = spot(); P.append(site.put(lathe([(0, 0), (q0, 0.0), (q0, h0), (q0 * 0.86, h0 * 1.05), (q0 * 0.86, h0 * 0.88)], C["shell"], seg=8).R(P2, 0, 0).R(r.normal(0, 0.12), 0, 0), e, q, r.uniform(0, 360), 0.2))
        return P


def thin(out, err, names=("main_turrets", "debris_field", "litter")):
    """What lies about with fewer triangles, before it is set on the seabed."""
    return [(n, simplify(m, err, 0.4), *q) if n in names else (n, m, *q) for n, m, *q in out]


class Site:
    """The seabed about a scattered wreck: +Z of the file points to the heading H, places in metres east and north of the origin."""

    def __init__(self, H): self.H = H; a = math.radians(H); self.z = np.array([math.sin(a), math.cos(a)]); self.x = np.array([math.sin(a - P2), math.cos(a - P2)])

    def at(self, e, n): p = np.array([e, n], float); return float(p @ self.x), float(p @ self.z)

    def put(self, m, e, n, h, y=0.0): x, z = self.at(e, n); return m.R(0, -math.radians(h - self.H), 0).T(x, y, z)

    def lay(self, L, roll, d, h, e, n, seed, trim=0.0, warp=0.12, cls=None):
        """How a section lies: its middle (d) at e, n, its bow towards h."""
        from yardkit import Fall
        x, z = self.at(e, n); q = (cls or Fall)(L, roll, -math.radians(h - self.H), d, seed, trim=trim, warp=warp); q.to = (x, z - (L / 2 - d)); return q
