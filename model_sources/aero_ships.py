"""
Two aircraft of the collection, hollow, with what stands inside them: the Aichi E13A1 «Jake» of Palau (L3) and the Boeing 747 of Dive Bahrain (L4). Used by
L3_jake.py and L4_boeing_747.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After published dimensions and photographs, not drawings; what is approximate is said in each driver and in the card.
d = metres from the nose, x + = port, y over the axis of the fuselage; z = L/2 − d.
"""
import math

import numpy as np

from L1_ship import loft, out, foil, flip, keep, seat, gun50
from hollowkit import sheet, rod, bar
from hullkit import corrode
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep
from wreckkit import refine, tear

TAU, P2 = 2 * math.pi, math.pi / 2


class Aero:
    """An aircraft from the stations of its fuselage (d, half width, half height, centre)."""
    def __init__(self, L, st, hump=None): self.L, self.st, self.hump = L, np.array(st, float), hump or (lambda d: 0 * d)
    def z(self, d): return self.L / 2 - d
    def sec(self, d): return [np.interp(d, self.st[:, 0], self.st[:, k]) for k in (1, 2, 3)]

    def skin(self, d, a, s=1.0, off=0.0):
        """Point of the fuselage at d and angle a (0 = port side, 90° = the top)."""
        d, a = np.asarray(d, float), np.asarray(a, float); w, h, c = self.sec(d); k = self.hump(d); up = np.maximum(0, np.sin(a))
        x = (s * w + off) * np.cos(a) * (1 - 0.32 * np.minimum(1, k / np.maximum(h, 0.1)) * up ** 2); y = c + (s * h + off) * np.sin(a) + s * k * up ** 1.6
        return np.stack(np.broadcast_arrays(x, y, self.z(d)), -1)

    def tube(self, ds, angs, holes, col, inner, t):
        """The skin, a plate with exact openings. holes: (d0, d1, a0, a1) in angle."""
        E = 1e-4; ds = np.unique(np.r_[ds, [q for h in holes for q in h[:2]]]); angs = np.unique(np.round(np.r_[angs, [q for h in holes for q in h[2:]]], 4))
        ds = ds[np.r_[True, np.diff(ds) > 0.02]]; angs = angs[np.r_[True, np.diff(angs) > 0.004]]
        def ok(D, A):
            k = np.ones(len(D), bool)
            for d0, d1, a0, a1 in holes: k &= ~((D > d0 - E) & (D < d1 + E) & (A > a0 - E) & (A < a1 + E))
            return k
        return sheet(lambda d, a: self.skin(d, -a), ds, -angs[::-1], lambda D, A: ok(D, -A), t, col, inner, 40)

    def ribs(self, ds, r, col, s=0.975, n=33, arc=(0, TAU)): return [tube(self.skin(np.full(n, d), np.linspace(*arc, n), s), r, col, seg=4) for d in ds]
    def stringers(self, angs, d0, d1, r, col, s=0.98, n=30): return [tube(self.skin(np.linspace(d0, d1, n), np.full(n, a), s), r, col, seg=3) for a in angs]

    def floor(self, d0, d1, y, col, step=1.0, s=0.94, t=0.06, gap=()):
        """A deck that follows the fuselage's width at height y (over the axis)."""
        ds = np.arange(d0, d1 + 0.01, step); a = np.linspace(-P2, P2, 181); P = []
        for i, (p, q) in enumerate(zip(ds[:-1], ds[1:])):
            if i in gap: continue
            w = min(float(np.interp(y, *(lambda S: (S[:, 1], S[:, 0]))(self.skin(np.full(181, e), a, s)))) for e in (p, q))
            if w > 0.15: P.append(box(2 * w, t, q - p - 0.012, col).T(0, y - t, self.z((p + q) / 2)))
        return P

    def bulkhead(self, d, y0, door, col, t=0.05, s=0.965):
        """A wall across the fuselage over y0, with a doorway (x0, x1, height)."""
        n = 60; R = self.skin(np.full(n, d), np.linspace(0, TAU, n), s); o = np.c_[R[:, 0], np.maximum(R[:, 1], y0)]; x0, x1, h = door; m = (x0 + x1) / 2
        top = o[:, 1].max(); cols = np.unique(np.r_[np.linspace(o[:, 0].min(), o[:, 0].max(), 15), x0, x1]); P = []
        up = R[R[:, 1] >= y0]; up = up[np.argsort(up[:, 0])]
        for a, b in zip(cols[:-1], cols[1:]):
            ya, yb = (float(np.interp(q, up[:, 0], up[:, 1])) for q in (a, b)); lo = y0 + h if a >= x0 - 1e-6 and b <= x1 + 1e-6 else y0; ya, yb = max(ya, lo + 0.02), max(yb, lo + 0.02); z = self.z(d)
            v = [(q, y, z + e) for e in (t / 2, -t / 2) for q, y in ((a, lo), (b, lo), (b, yb), (a, ya))]; P.append(Mesh(v, [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (3, 2, 6), (3, 6, 7), (0, 3, 7), (0, 7, 4), (1, 5, 6), (1, 6, 2)], col))
        return P

    def surface(self, st, col, new, seed, vertical=False, cell=1.0, fine=0.4, gone=0.77, freq=0.5, tone=None):
        """A wing or tail surface: stations (span, leading edge d, height, chord, thickness)."""
        R = [[(y if vertical else x, x if vertical else h + y, self.z(d + u)) for u, y in foil(c, t)] for x, d, h, c, t in st]; m = loft(R, col, ends=(0, -1)); o = np.argsort([abs(q[0]) for q in st]); X = [abs(st[i][0]) for i in o]; Y = [st[i][2] + 0.02 * st[i][3] for i in o]
        m = out(m, lambda g: np.c_[0 * g[:, 0] if vertical else g[:, 0], g[:, 1] if vertical else np.interp(np.abs(g[:, 0]), X, Y), g[:, 2]])
        m = refine(m, cell) if new else corrode(m, 0.01, seed, cell=cell, fine=fine, cut=lambda p: 3.0 * (fbm(p, freq, seed + 1, 3) - gone), thick=0.03)
        if tone:
            k = sstep(-0.1, 0.1, m.v[:, 1] - np.interp(np.abs(m.v[:, 0]), X, Y))[:, None]; m.c = np.array(tone)[None] * (1 - k) + np.array(col)[None] * k
        return m


def scraps(n, seed, cols, area, size, t=0.02):
    """Torn sheets lying around."""
    r = np.random.default_rng(seed); P = []
    for i in range(n):
        m = refine(box(r.uniform(0.3, 1) * size, t, r.uniform(0.25, 0.8) * size, cols[i % len(cols)]), size / 4); crumple(m, 0.07 * size, 1.0 / size, seed + i); x, z = area(r); P.append(m.R(r.normal(0, 0.12), r.uniform(0, 6.28), r.normal(0, 0.12)).T(x, 0.04 * size, z))
    return keep(P)


# ── Aichi E13A1 «Jake» ────────────────────────────────────────────────────────────────────────────
JN = dict(up=(0.2, 0.28, 0.2), low=(0.58, 0.6, 0.56), dark=(0.09, 0.09, 0.1), glass=(0.17, 0.22, 0.25), frame=(0.36, 0.44, 0.34), metal=(0.5, 0.5, 0.48), seat=(0.32, 0.33, 0.26), red=(0.66, 0.1, 0.09), white=(0.85, 0.85, 0.82), prop=(0.32, 0.2, 0.13), wood=(0.45, 0.34, 0.2), yellow=(0.82, 0.62, 0.12))
JO = dict(up=(0.42, 0.45, 0.39), low=(0.5, 0.51, 0.47), dark=(0.27, 0.26, 0.23), glass=(0.3, 0.34, 0.33), frame=(0.44, 0.47, 0.39), metal=(0.48, 0.48, 0.43), seat=(0.4, 0.38, 0.32), red=(0.45, 0.27, 0.24), white=(0.6, 0.6, 0.55), prop=(0.38, 0.33, 0.28), wood=(0.38, 0.32, 0.23), yellow=(0.55, 0.49, 0.33))
JAKE = Aero(11.3, [(1.62, 0.6, 0.66, 0), (2.4, 0.6, 0.72, 0.02), (4.0, 0.56, 0.7, 0.04), (6.0, 0.47, 0.6, 0.08), (8.0, 0.32, 0.45, 0.15), (9.8, 0.17, 0.3, 0.22), (10.9, 0.05, 0.14, 0.26)])
CUT, FY = 7.35, -2.12                                                                           # where the tail came off; the axis of the floats
jz = JAKE.z


def jake_wing(C, new, s):
    LE = lambda x: 2.75 + 0.045 * x; CH = lambda x: 3.05 - 0.17 * x; WY = lambda x: -0.42 + 0.075 * max(0, x - 1.4)
    st = [(s * x, LE(x), WY(x), CH(x), 0.15 - 0.008 * x) for x in (0.4, 1.0, 1.8, 2.7, 3.6, 4.5, 5.4, 6.1)] + [(s * 6.7, LE(6.7) + 0.16, WY(6.7), 1.45, 0.08), (s * 7.05, LE(7.05) + 0.42, WY(7.05), 0.95, 0.07), (s * 7.24, LE(7.2) + 0.75, WY(7.2), 0.35, 0.05)]
    P = [JAKE.surface(st, C["up"], new, 40 + s, cell=0.6, fine=0.22, gone=0.79, freq=0.8, tone=C["low"])]; at = lambda x, u, e=0.0: (s * x, WY(x) + (0.045 if u > 0.5 else 0.09) * CH(x) + e, jz(LE(x) + u * CH(x)))
    P += [tube([at(a, 0.74), at(b, 0.74)], 0.012, C["dark"], seg=4) for a, b in ((0.8, 3.4), (3.6, 6.3))] + [tube([at(3.5, 0.74), at(3.5, 0.97, -0.02)], 0.012, C["dark"], seg=4)]
    P += [cyl(0.62, 0.62, 0.012, C["red"], seg=26).R(0.03, 0, s * 0.075).T(s * 5.0, WY(5.0) + 0.105 * CH(5.0), jz(LE(5.0) + 0.36 * CH(5.0)))]; return P


def jake_body(C, new):
    A = np.linspace(0, TAU, 33); top = [(2.95, 6.95, 1.02, math.pi - 1.02)]; J = JAKE; P = []
    b = J.tube(np.arange(1.62, 10.91, 0.22), A, top + ([] if new else [(4.4, 4.84, 0.1, 0.5), (8.2, 8.65, 0.3, 0.8), (6.05, 6.3, 3.5, 3.9)]), C["up"], C["frame"], 0.014); k = sstep(-0.08, 0.08, b.v[:, 1] + 0.12)[:, None]; dn = np.allclose
    paint = np.abs(b.c - np.array(C["up"])).sum(1) < 0.02; b.c = np.where(paint[:, None], np.array(C["low"])[None] * (1 - k) + np.array(C["up"])[None] * k, b.c); P.append(b)
    hoop = lambda d, h=0.52: tube([(0.45 * math.cos(q) * (J.sec(d)[0] / 0.58), J.sec(d)[2] + J.sec(d)[1] * 0.82 + h * math.sin(q) ** 0.8, jz(d)) for q in np.linspace(0.0, math.pi, 11)], 0.02, C["frame"] if not new else C["up"], seg=4)
    H = lambda d: 0.5 * float(sstep(2.75, 3.4, d) * sstep(7.7, 6.3, d)) + 0.02; ds = [2.95, 3.4, 3.95, 4.5, 5.05, 5.6, 6.2, 6.95]; P += [hoop(d, H(d)) for d in ds]
    P += [tube([(e * 0.45 * math.cos(q) * (J.sec(d)[0] / 0.58), J.sec(d)[2] + J.sec(d)[1] * 0.82 + H(d) * math.sin(q) ** 0.8, jz(d)) for d in np.linspace(2.95, 6.95, 12)], 0.016, C["frame"] if not new else C["up"], seg=4) for e in (-1, 1) for q in (0.05, 0.85)]
    if new:                                                                                     # the long glazed canopy of the three
        R = [[(0.44 * math.cos(q) * (J.sec(d)[0] / 0.58), J.sec(d)[2] + J.sec(d)[1] * 0.82 + (H(d) - 0.01) * math.sin(q) ** 0.8, jz(d)) for q in np.linspace(0, math.pi, 13)] for d in np.linspace(2.95, 6.95, 18)]; P.append(out(loft(R, C["glass"], closed=False), lambda g: np.c_[0 * g[:, 0], 0 * g[:, 1] + 0.5, g[:, 2]]))
    else: P += J.ribs(np.arange(1.75, 10.6, 0.45), 0.016, C["frame"], arc=(-math.pi - 0.95, 0.95)) + J.stringers(np.r_[np.linspace(-3.9, 0.75, 9)], 1.7, 10.6, 0.01, C["frame"])
    return P


def jake_in(C):
    J = JAKE; P = J.floor(2.7, 6.9, -0.42, C["wood"], 0.6, t=0.03); W = [("p", 3.55), ("o", 4.85), ("g", 6.1)]
    for k, d in W: P.append(seat(C, 0.72).R(0, math.pi if k == "g" else 0, 0).T(0, -0.42, jz(d + 0.1)))
    P += [box(0.92, 0.34, 0.06, C["dark"]).T(0, 0.26, jz(2.98))] + [cyl(0.05, 0.05, 0.025, C["metal"], seg=10).R(P2, 0, 0).T(x, y, jz(3.05)) for x in (-0.32, -0.16, 0, 0.16, 0.32) for y in (0.38, 0.52)] + [rod((0, -0.42, jz(3.2)), (0.02, 0.12, jz(3.32)), 0.016, C["metal"], 6)] + [box(0.08, 0.03, 0.18, C["metal"]).T(e * 0.16, -0.32, jz(2.95)) for e in (-1, 1)]
    P += [box(0.34, 0.26, 0.24, C["dark"]).T(0.22, 0.1, jz(5.35)), box(0.26, 0.2, 0.22, C["dark"]).T(-0.24, 0.1, jz(5.35)), box(0.86, 0.03, 0.34, C["wood"]).T(0, 0.08, jz(5.35)), box(0.7, 0.03, 0.4, C["wood"]).T(0, 0.12, jz(4.22))] + [cyl(0.03, 0.03, 0.02, C["metal"], seg=8).R(P2, 0, 0).T(x, 0.24, jz(5.22) - 0.26) for x in (0.12, 0.22, 0.32, -0.24)]              # the radios
    P += [cyl(0.14, 0.14, 0.06, C["metal"], seg=14).R(0, 0, P2).T(0.42, -0.1 + 0.02 * i, jz(5.75 + 0.1 * i)) for i in range(4)] + [box(0.2, 0.18, 0.34, C["wood"]).T(-0.24, -0.42, jz(5.7))]                                                         # drums of ammunition
    return P + [rod((0, 0.42, jz(6.62)), (0, 0.66, jz(6.62)), 0.025, C["metal"]), gun50(C, 0.75).S(0.6, 0.6, 0.8).R(0.35, math.pi - 0.3, 0).T(0, 0.7, jz(6.62))]


def jake_tail(C, new):
    J = JAKE; P = []
    for s in (-1, 1): P.append(J.surface([(s * x, 8.85 + 0.1 * x, 0.22, 1.75 - 0.32 * x, 0.1) for x in (0.05, 0.6, 1.2, 1.8, 2.2)] + [(s * 2.5, 9.25, 0.22, 0.7, 0.07), (s * 2.62, 9.45, 0.22, 0.3, 0.05)], C["up"], new, 60 + s, cell=0.5, fine=0.2, gone=0.8, freq=0.9, tone=C["low"]))
    P.append(J.surface([(0.35, 8.35, 0, 2.75, 0.05), (0.7, 8.85, 0, 2.35, 0.08), (1.1, 9.2, 0, 1.98, 0.09), (1.5, 9.45, 0, 1.65, 0.09), (1.8, 9.65, 0, 1.3, 0.08), (2.0, 9.9, 0, 0.8, 0.06)], C["up"], new, 64, True, cell=0.5, fine=0.2, gone=0.81, freq=0.9))
    return P + [tube([(0.0, 0.3, jz(10.2)), (0.0, 1.85, jz(10.28))], 0.02, C["dark"], seg=4), J.surface([(-0.5, 8.7, 0, 1.6, 0.06), (0.1, 8.4, 0, 2.4, 0.05)], C["low"], new, 66, True, cell=0.5, fine=0.25, gone=0.83)]


def jake_float(C, new, struts=True):
    """A float, its axis at the origin (the step under it), with its struts up to the wing and the fuselage."""
    n = 26; R = []; Lf = 8.3
    for u in np.linspace(0, 1, 28):
        k = min(1, (u / 0.24) ** 0.55) * (1 if u < 0.5 else 1 - 0.86 * ((u - 0.5) / 0.5) ** 1.5); w = 0.37 * max(k, 0.06); h = 0.37 * max(k, 0.06); lift = 0.12 * max(0, 0.24 - u) / 0.24 + (0.05 + 0.2 * ((u - 0.55) / 0.45) if u > 0.55 else 0)
        R.append([(w * math.copysign(abs(math.cos(q)) ** 0.8, math.cos(q)), lift + (h * math.sin(q) if math.sin(q) > 0 else -h * (1 - abs(math.cos(q)) ** 1.6) * 1.05), Lf / 2 - u * Lf) for q in np.linspace(0, TAU, n + 1)[:-1]])
    m = out(loft(R, C["low"], ends=(0, -1)), lambda g: np.c_[0 * g[:, 0], 0 * g[:, 1] + 0.08, g[:, 2]]); m = refine(m, 0.5) if new else corrode(m, 0.01, 71, cell=0.5, fine=0.2, cut=lambda p: 3 * (fbm(p, 0.8, 73, 3) - 0.78), thick=0.02)
    P = [m, Mesh(*(lambda q: (q.v, q.f, q.c))(box(0.03, 0.34, 0.42, C["low"]).T(0, 0.02, -Lf / 2 + 0.05)))] + [cyl(0.05, 0.05, 0.03, C["dark"], seg=8).T(0, 0.36, z) for z in (2.2, 0.8, -0.8)]
    return P


def jake_struts(C, s):
    x = s * 1.62; f = lambda d, y=FY + 0.3: (x, y, jz(d)); w = lambda d, q=1.5: (s * q, -0.5, jz(d)); P = []
    for a, b in ((f(3.1), w(3.3)), (f(5.0), w(4.9)), (f(3.1), (s * 0.45, -0.45, jz(3.0))), (f(5.0), (s * 0.42, -0.45, jz(4.8)))): P.append(rod(a, b, 0.055, C["low"], 8).S(1, 1, 1))
    return P + [rod(f(3.1), w(4.9), 0.012, C["dark"], 4), rod(f(5.0), w(3.3), 0.012, C["dark"], 4)]


def jake_engine(C, new):
    """The Kinsei in its cowling, the propeller's hub at the origin, the shaft along +z."""
    P = [lathe([(0.47, -0.3), (0.55, -0.2), (0.64, -0.34), (0.68, -0.7), (0.67, -1.2), (0.62, -1.42)], C["dark"], seg=28, axis="z"), flip(lathe([(0.45, -0.3), (0.53, -0.36), (0.62, -0.7), (0.62, -1.2), (0.58, -1.42)], C["frame"], seg=28, axis="z")), lathe([(0, -0.26), (0.2, -0.28), (0.27, -0.5), (0.28, -1.3), (0, -1.36)], C["metal"], seg=16, axis="z"), lathe([(0, 0.34), (0.1, 0.26), (0.17, 0.08), (0.19, -0.14), (0, -0.16)], C["prop"], seg=16, axis="z")]
    P += [cyl(0.1, 0.1, 0.32, C["metal"], seg=8).T(0, 0.25, z).R(0, 0, (i + o) * TAU / 7) for z, o in ((-0.55, 0), (-0.95, 0.5)) for i in range(7)] + [tube([(0.06, 0.26, -0.36), (0.06, 0.56, -0.5)], 0.013, C["dark"], seg=4).R(0, 0, i * TAU / 7) for i in range(7)]
    B = []
    for i in range(3):
        R = []
        for u in np.linspace(0, 1, 9): r = 0.12 + 1.43 * u; w = 0.07 + 0.075 * math.sin(math.pi * min(1, u * 1.1)) - 0.06 * max(0, u - 0.88) / 0.12; a = 1.0 - 0.7 * u; R.append([(x * math.cos(a) - y * math.sin(a), r, x * math.sin(a) + y * math.cos(a)) for x, y in ((-w, 0), (0, 0.022), (w, 0), (0, -0.022))])
        m = out(loft(R, C["prop"], ends=(0, -1)), lambda g: np.c_[0 * g[:, 0], g[:, 1], 0 * g[:, 2]]); m.c = np.where((m.v[:, 1] > 1.38)[:, None], C["yellow"], C["prop"]); B.append(m.R(0, 0, 0.62 + i * TAU / 3))
    return P + B + [tube([(e * 0.3, -0.62, -0.95), (e * 0.34, -0.76, -1.15), (e * 0.34, -0.74, -1.55)], 0.06, C["dark"], seg=8) for e in (-1, 1)]


def jake_bomb(C): return [lathe([(0, 0.55), (0.07, 0.48), (0.115, 0.25), (0.115, -0.1), (0.05, -0.45), (0.03, -0.55)], C["dark"], seg=12, axis="z")] + [box(0.22, 0.012, 0.2, C["dark"]).T(0, 0, -0.45).R(0, 0, a) for a in (P2 / 2, 3 * P2 / 2)]


def jake_roundel(C, r, s, d): p = JAKE.skin(d, 0.1 if s > 0 else math.pi - 0.1); return [cyl(k, k, 0.01, C[c], seg=24).R(P2, 0, 0).R(0, s * (P2 + 0.075), 0).T(p[0] + s * o, p[1], p[2]) for k, c, o in ((r, "white", 0.004), (r * 0.86, "red", 0.012))]


def jake_sail():
    C = JN; m = keep(jake_body(C, True) + jake_wing(C, True, 1) + jake_wing(C, True, -1) + jake_tail(C, True) + [q.T(0, 0, jz(0.28)) for q in jake_engine(C, True)] + [q.T(s * 1.62, FY, jz(4.15)) for s in (-1, 1) for q in jake_float(C, True)] + jake_struts(C, 1) + jake_struts(C, -1) + jake_roundel(C, 0.3, 1, 7.7) + jake_roundel(C, 0.3, -1, 7.7) + [q.T(0, -0.86, jz(3.8)) for q in jake_bomb(C)] + [q for k, d in ((0, 3.5), (1, 6.05)) for q in [tube([(0, 1.12, jz(6.0)), (0, 1.5, jz(6.0))], 0.012, C["dark"], seg=4)][: k]])
    m.T(0, -m.v[:, 1].min(), 0); print("jake", len(m.f), m.v.min(0).round(2), m.v.max(0).round(2)); return m


def jake_wreck():
    """Upright on a coral head: the engine fallen ahead, the starboard wing bent down, the tail and the other float broken off to the north."""
    C = JO; H = 2.5; torn = lambda p: (jz(0) - p[:, 2] - CUT) * 1.0 + 0.9 * (fbm(p, 1.6, 5, 3) - 0.5); front = lambda m: tear(m, torn, thick=0, crumbs=0.05); back = lambda m: tear(m, lambda p: -torn(p) + 0.12, thick=0, crumbs=0.05)
    body = keep(jake_body(C, False)); F = front(Mesh(body.v.copy(), body.f.copy(), body.c.copy())); B = keep([back(body)] + jake_tail(C, False) + jake_roundel(C, 0.3, 1, 7.7) + jake_roundel(C, 0.3, -1, 7.7))
    st = keep(jake_wing(C, False, -1)); a = math.radians(-26); o = np.array([-1.35, -0.42]); k = sstep(-1.0, -1.9, st.v[:, 0]); q = st.v[:, :2] - o; ca, sa = np.cos(-a * k), np.sin(-a * k); st.v[:, 0] = o[0] + q[:, 0] * ca - q[:, 1] * sa; st.v[:, 1] = o[1] + q[:, 0] * sa + q[:, 1] * ca; crumple(st, 0.05, 1.1, 11, k)
    M = [F, st] + jake_wing(C, False, 1) + jake_struts(C, 1) + [q.T(1.62, FY, jz(4.15)) for q in jake_float(C, False)] + [lathe([(0, 0.02), (0.55, 0.02), (0.58, 0), (0.55, -0.02), (0, -0.02)], C["frame"], seg=24, axis="z").T(0, 0, jz(1.68))] + [tube([(e * 0.35, y, jz(1.65)), (e * 0.3, y * 0.7, jz(1.2))], 0.025, C["metal"], seg=5) for e in (-1, 1) for y in (-0.4, 0.4)]
    M = keep(M).T(0, H, 0); I = keep(jake_in(C)).T(0, H, 0)
    E = keep(jake_engine(C, False)); E.R(math.radians(58), 0.35, 0.2).T(0.25, 1.2, jz(-0.35)); E.v[:, 1] -= 0.05
    B.T(0, -0.2, -jz(9.0)).R(math.radians(-6), 0.75, math.radians(24)).T(-1.6, 0, jz(16.6)); B.T(0, -B.v[:, 1].min() - 0.12, 0)
    fl = keep(jake_float(C, False)); fl.R(0.03, 1.15, 0.35).T(2.6, 0, jz(15.4)); fl.T(0, -fl.v[:, 1].min() - 0.08, 0)
    bomb = keep(jake_bomb(C)).R(0.06, 0.9, 0).T(-1.9, 0.12, jz(6.6)); rest = keep([seat(C, 0.7).R(1.4, 0.4, 0).T(-1.3, 0.35, jz(8.6)), box(0.34, 0.24, 0.26, C["dark"]).R(0.1, 0.5, 0.05).T(1.0, 0, jz(9.1))] + [cyl(0.14, 0.14, 0.06, C["metal"], seg=14).R(0.1 * i, 0, 0.1).T(0.4 - 0.35 * i, 0.03, jz(8.9 + 0.3 * i)) for i in range(3)])
    n = 40; ang = np.linspace(0, TAU, n + 1)[:-1]; V, K = [(-0.35, 1.76, jz(4.0))], [(0.42, 0.4, 0.33)]                 # the coral head under it
    prof = [(0.35, 1.72), (0.6, 1.55), (0.78, 1.1), (0.92, 0.55), (1.0, 0.1), (1.12, -0.5)]
    for r, y in prof:
        for q in ang: j = 1 + 0.42 * (fbm(np.array([[2 * math.cos(q), y, 2 * math.sin(q)]]), 0.7, 91, 3)[0] - 0.5); V.append((-0.35 + 1.25 * r * j * math.cos(q), y, jz(4.0) + 2.3 * r * j * math.sin(q))); K.append((0.4 + 0.1 * r, 0.38 + 0.06 * r, 0.3))
    f = [(0, 1 + (i + 1) % n, 1 + i) for i in range(n)] + [t for k in range(len(prof) - 1) for i in range(n) for a, b in [(1 + k * n + i, 1 + k * n + (i + 1) % n)] for t in ((a, b, a + n), (b, b + n, a + n))]; rock = Mesh(V, f); rock.c = np.array(K); rock = refine(rock, 0.22); w = np.clip(rock.v[:, 1:2] < 1.6, 0.25, 1).ravel(); crumple(rock, 0.16, 1.4, 93, w)
    D = scraps(14, 1944, (C["up"], C["low"]), lambda r: (r.uniform(-4.5, 4.5), jz(r.uniform(7.5, 18))), 0.7, 0.012)
    for m, nm in ((M, "main"), (B, "tail"), (E, "engine")): print(nm, len(m.f), m.v.min(0).round(2), m.v.max(0).round(2))
    return [("main", M), ("interior", I), ("engine", E), ("tail_section", B), ("float_starboard", fl)], [("debris_field", keep([D, bomb, rest]), "loose")], [("coral_head", rock, "rock")]


# ── Boeing 747-236B ───────────────────────────────────────────────────────────────────────────────
BN = dict(up=(0.9, 0.9, 0.9), low=(0.62, 0.64, 0.66), dark=(0.1, 0.1, 0.11), glass=(0.1, 0.13, 0.16), frame=(0.45, 0.5, 0.42), metal=(0.6, 0.6, 0.6), seat=(0.25, 0.28, 0.36), floor=(0.42, 0.42, 0.4), inner=(0.7, 0.7, 0.66), tyre=(0.06, 0.06, 0.06))
BO = dict(up=(0.62, 0.63, 0.6), low=(0.48, 0.49, 0.47), dark=(0.24, 0.24, 0.22), glass=(0.3, 0.33, 0.33), frame=(0.42, 0.45, 0.36), metal=(0.45, 0.45, 0.42), seat=(0.36, 0.36, 0.34), floor=(0.42, 0.41, 0.36), inner=(0.46, 0.48, 0.38), tyre=(0.2, 0.2, 0.19))
B747 = Aero(70.6, [(0.0, 0.06, 0.06, -1.05), (0.35, 0.72, 0.75, -1.0), (1.0, 1.28, 1.35, -0.9), (2.0, 1.8, 1.95, -0.72), (3.5, 2.35, 2.5, -0.5), (5.5, 2.82, 2.95, -0.26), (8.0, 3.12, 3.22, -0.06), (10.5, 3.25, 3.35, 0), (45.0, 3.25, 3.35, 0), (49, 3.16, 3.15, 0.16), (53, 2.85, 2.72, 0.5), (57, 2.35, 2.25, 0.9), (61, 1.72, 1.72, 1.32), (65, 1.02, 1.1, 1.75), (68.6, 0.4, 0.42, 2.1)],
            lambda d: 1.72 * sstep(1.6, 6.4, np.asarray(d, float)) * sstep(27.5, 18.0, np.asarray(d, float)))
bz = B747.z; DECK, UPPER = -0.72, 1.85; DOORS = (8.6, 17.6, 28.4, 39.2, 50.4); BRK = (22.6, 45.6)
WLE = lambda x: 19.2 + 0.885 * (x - 3.0); WH = lambda x: -2.35 + 0.123 * (x - 3.0); WC = lambda x: float(np.interp(x, [0, 3.0, 11.9, 29.8], [17.4, 15.0, 9.3, 3.9])); PODS = (11.7, 21.2)


def jumbo_body(C, new):
    A = np.linspace(-P2, 3 * P2, 49); ds = np.unique(np.round(np.r_[[0, 0.15, 0.35, 0.65, 1, 1.5, 2, 2.6, 3.2, 4, 4.8], np.arange(5.6, 68.7, 1.4), 68.6], 3)); H = []; y = lambda v: math.asin(v / 3.35)
    row = lambda d, a: [(d, d + 0.27, a, a + 0.115), (d, d + 0.27, math.pi - a - 0.115, math.pi - a)]; clear = lambda d: all(abs(d + 0.13 - q - 0.55) > 1.0 for q in DOORS)
    wins = [d for d in np.arange(6.9, 55.6, 0.508 if new else 1.016) if clear(d)]; ups = np.arange(8.2, 20.0, 1.016); W = [h for d in wins for h in row(d, y(0.42))] + [h for d in ups for h in row(d, y(2.62))]                           # (on the wreck, every other window: the rest are dark panes)
    if not new:
        H = W + [h for d in DOORS for a, b in [(y(DECK + 0.03), y(DECK + 1.95))] for h in ((d, d + 1.1, a, b), (d, d + 1.1, math.pi - b, math.pi - a))] + [(3.1, 4.05, 1.02, 1.32), (3.1, 4.05, 1.36, 1.78), (3.1, 4.05, math.pi - 1.32, math.pi - 1.02), (12.2, 13.4, 1.38, 1.76), (33.0, 34.6, 1.25, 1.6)]
    m = B747.tube(ds, A, H, C["up"], C["inner"], 0.05); paint = np.abs(m.c - np.array(C["up"])).sum(1) < 0.02; k = sstep(-0.12, 0.12, m.v[:, 1] + 1.5 - 0.9 * sstep(48, 66, 35.3 - m.v[:, 2]))[:, None]; m.c = np.where(paint[:, None], np.array(C["low"])[None] * (1 - k) + np.array(C["up"])[None] * k, m.c); P = [m]
    pane = lambda d, a, w, h, col: Mesh([tuple(q) for q in B747.skin(np.array([d, d + w, d + w, d]), np.array([a, a, a + h, a + h]), 1.0, 0.012)], [(0, 1, 2), (0, 2, 3)] if a > P2 else [(0, 2, 1), (0, 3, 2)], col)
    if new:
        P += [pane(h[0], h[2], 0.27, 0.115, C["glass"]) for h in W] + [pane(3.1, a, 0.95, b - a, C["glass"]) for a, b in ((1.02, 1.3), (1.34, 1.55), (1.59, 1.8), (1.84, 2.12))]
        for d in DOORS:
            for f in (lambda a: a, lambda a: math.pi - a): a, b = f(y(DECK + 0.03)), f(y(DECK + 1.95)); P.append(tube(B747.skin(np.array([d, d + 1.1, d + 1.1, d, d]), np.array([a, a, b, b, a]), 1.0, 0.01), 0.02, C["low"], seg=4))
    else: P += [pane(d + 0.508, a, 0.27, 0.115, C["dark"]) for d in wins if clear(d + 0.508) for a in (y(0.42), math.pi - y(0.42) - 0.115)]
    return P


def jumbo_in(C):
    """Stripped of its seats before it was sunk: decks, frames, the walls of the galleys, the stairs, the flight deck."""
    J = B747; P = J.floor(4.4, 56.4, DECK, C["floor"], 1.3, gap=(11, 24, 25, 33)) + J.floor(5.2, 21.0, UPPER, C["floor"], 1.3, gap=(9, 10)) + J.ribs(np.arange(3.0, 66, 1.4), 0.045, C["frame"]) + J.stringers(np.linspace(0.25, TAU + 0.25, 17)[:-1], 5, 64, 0.022, C["frame"], n=40)
    P += [bar((-2.9, DECK - 0.24, bz(d)), (2.9, DECK - 0.24, bz(d)), 0.2, 0.06, C["frame"]) for d in np.arange(10.5, 46, 2.8)] + [rod((s * 2.0, DECK - 0.2, bz(d)), (s * 2.0, DECK - 2.2, bz(d)), 0.04, C["frame"], 5) for s in (-1, 1) for d in np.arange(10.5, 46, 2.8)]
    P += J.bulkhead(9.95, DECK, (-0.5, 0.5, 2.0), C["inner"]) + J.bulkhead(28.0, DECK, (-2.6, -1.5, 2.0), C["inner"]) + J.bulkhead(40.6, DECK, (1.5, 2.6, 2.0), C["inner"]) + J.bulkhead(56.4, DECK, (-0.45, 0.45, 1.9), C["inner"]) + J.bulkhead(5.55, UPPER, (-0.4, 0.4, 1.75), C["inner"])
    for d, x in ((18.9, 0.0), (29.7, 0.9), (41.5, -0.8), (51.8, 0.0)): P += [refine(box(1.7, 2.05, 0.9, C["inner"]), 0.9).T(x, DECK, bz(d))] + [box(0.42, 0.7, 0.03, C["metal"]).T(x - 0.55 + 0.55 * i, DECK + 0.12 + 0.95 * j, bz(d) + 0.47) for i in range(3) for j in (0, 1)]                                                        # galleys and lavatories
    n = 13; P += [box(0.95, 0.05, 0.3, C["metal"]).T(-1.7, DECK + (UPPER - DECK) * (i + 1) / n, bz(19.6) + 0.24 * i) for i in range(n - 1)] + [bar((-1.7 + e * 0.48, DECK, bz(19.75)), (-1.7 + e * 0.48, UPPER, bz(19.6) + 0.24 * (n - 1)), 0.2, 0.04, C["frame"]) for e in (-1, 1)]                                                   # the stairs to the upper deck
    for s in (-1, 1): P += [seat(C, 1.0).T(s * 0.62, UPPER, bz(4.75)), rod((s * 0.6, UPPER, bz(4.0)), (s * 0.6, UPPER + 0.75, bz(4.15)), 0.035, C["dark"], 7), tube([(s * 0.6 + 0.19 * math.cos(q), UPPER + 0.82 + 0.13 * math.sin(q), bz(4.15)) for q in np.linspace(-3.7, 0.55, 11)], 0.02, C["dark"], seg=5)]
    P += J.floor(3.2, 5.3, UPPER, C["floor"], 0.7) + [refine(box(2.3, 0.52, 0.2, C["dark"]), 0.8).R(-0.18, 0, 0).T(0, UPPER + 0.62, bz(3.72)), box(0.42, 0.62, 1.1, C["dark"]).T(0, UPPER, bz(4.35)), box(1.3, 0.16, 0.5, C["dark"]).T(0, UPPER + 1.62, bz(4.35)), refine(box(0.3, 1.5, 0.9, C["dark"]), 0.8).T(-1.25, UPPER, bz(5.0)), seat(C, 0.9).R(0, -P2, 0).T(-0.6, UPPER, bz(5.25))] + [rod((x, UPPER + 0.6, bz(4.2)), (x, UPPER + 0.78, bz(4.28)), 0.014, C["metal"], 5) for x in (-0.12, -0.04, 0.04, 0.12)]
    P += [cyl(0.055, 0.055, 0.02, C["metal"], seg=10).R(P2 - 0.18, 0, 0).T(x, UPPER + y, bz(3.86)) for x in np.linspace(-0.9, 0.9, 10) for y in (0.78, 0.95)]
    r = np.random.default_rng(747); return P + [refine(box(r.uniform(0.6, 1.4), 0.04, r.uniform(0.5, 1.2), C["inner"]), 0.6).R(r.normal(0, 0.05), r.uniform(0, 3), r.normal(0, 0.1)).T(r.uniform(-1.8, 1.8), DECK + 0.1, bz(r.uniform(11, 52))) for _ in range(16)]


def jumbo_wing(C, new, s):
    X = [2.4, 4, 6, 8, 10, 11.9, 14.5, 17.5, 20.5, 23.5, 26.5, 28.6, 29.4, 29.8]; st = [(s * x, WLE(x) + (0.5 if x == 29.4 else 1.3 if x > 29.5 else 0), WH(x), WC(x) * (1 if x < 29 else 0.8 if x < 29.6 else 0.45), float(np.interp(x, [2.4, 11.9, 29.8], [0.13, 0.095, 0.08]))) for x in X]
    P = [B747.surface(st, C["low"], new, 80 + s, cell=2.0, fine=0.7, gone=0.79, freq=0.28)]; at = lambda x, u: (s * x, WH(x) + 0.055 * WC(x) * (1.55 - u) + 0.03, bz(WLE(x) + u * WC(x)))
    P += [tube([at(a, u), at(b, u)], 0.035, C["dark"], seg=4) for a, b, u in ((3.6, 10.6, 0.74), (13.2, 20.6, 0.72), (21.6, 28.6, 0.76), (4.5, 28.5, 0.1))] + [tube([at(x, 0.72), at(x, 0.97)], 0.03, C["dark"], seg=4) for x in (3.6, 10.6, 13.2, 20.6, 21.6)]
    P += [out(loft([[(s * x + 0.22 * k * math.cos(q), WH(x) - 0.28 + 0.34 * k * math.sin(q), bz(WLE(x) + e * WC(x) + 0.0)) for q in np.linspace(0, TAU, 9)[:-1]] for e, k in ((0.5, 0.1), (0.62, 1), (0.9, 1), (1.1, 0.15))], C["low"], ends=(0, -1)), lambda g, x=x: np.c_[0 * g[:, 0] + s * x, 0 * g[:, 1] + WH(x) - 0.28, g[:, 2]]) for x in (5.6, 9.2, 14.6, 18.6)]                              # flap track fairings
    for x in PODS:                                                                              # pylons; the engines only on the aircraft as built
        y = WH(x) - 1.95; d = WLE(x) - 3.6; e = 0.0 if new else 1.9; prof = [(d + 0.6 + e, y + 1.3 + 0.18 * e), (d + 4.6, WH(x) + 0.35), (d + 7.4, WH(x) - 0.1), (d + 7.2, WH(x) - 0.75), (d + 3.6, y + 0.6), (d + 1.0 + e, y + 0.9)]
        n = len(prof); v = [(s * x + q * 0.17, b, bz(a)) for q in (-1, 1) for a, b in prof]; m = Mesh(v, [(0, i, i + 1) for i in range(1, n - 1)] + [(n, n + i + 1, n + i) for i in range(1, n - 1)] + [t for i in range(n) for j in [(i + 1) % n] for t in ((i, i + n, j), (j, i + n, j + n))], C["low"]); P.append(out(m, lambda g, x=x, y=y, d=d: np.c_[0 * g[:, 0] + s * x, 0 * g[:, 1] + y + 1.2, 0 * g[:, 2] + bz(d + 4)]))
        if new: P += [q.T(s * x, y, bz(d)) for q in (lathe([(1.12, -0.5), (1.16, -0.05), (1.26, 0.0), (1.36, -0.3), (1.4, -1.6), (1.3, -3.1), (1.02, -4.5), (0.95, -4.6)], C["up"], seg=32, axis="z"), flip(lathe([(1.12, -0.5), (1.1, -1.0)], C["metal"], seg=32, axis="z")), lathe([(0.95, -4.4), (0.62, -5.2), (0.5, -5.25), (0, -4.9)], C["dark"], seg=24, axis="z"), lathe([(0, -0.45), (0.2, -0.65), (0.33, -0.98), (1.12, -1.0)], C["dark"], seg=24, axis="z"))] + [box(0.17, 0.78, 0.03, C["metal"]).T(0, 0.31, 0).R(0, 0.6, 0).R(0, 0, i * TAU / 24).T(s * x, y, bz(d + 0.92)) for i in range(24)]
    return P


def jumbo_tail(C, new):
    P = [B747.surface([(s * x, 57.0 + 0.8 * x, 1.25 + 0.12 * x, 9.9 - 0.69 * x, 0.09) for x in (0.8, 2.5, 4.5, 6.5, 8.5, 10.4)] + [(s * 11.05, 66.6, 2.57, 1.4, 0.06)], C["low"], new, 90 + s, cell=1.6, fine=0.6, gone=0.79, freq=0.3) for s in (-1, 1)]
    P.append(B747.surface([(2.0, 50.6, 0, 16.4, 0.05), (3.4, 54.3, 0, 12.9, 0.08), (5.5, 56.4, 0, 10.9, 0.095), (8.0, 58.9, 0, 8.9, 0.095), (10.5, 61.4, 0, 6.9, 0.09), (12.6, 63.5, 0, 5.2, 0.085), (13.5, 64.7, 0, 3.9, 0.07), (13.75, 65.6, 0, 2.7, 0.04)], C["up"], new, 95, True, cell=1.6, fine=0.6, gone=0.8, freq=0.3))
    return P + [tube([(0, 3.6, bz(63.5)), (0, 13.2, bz(68.1))], 0.06, C["dark"], seg=4), out(loft([[(0.3 * k * math.cos(q), 2.1 + 0.3 * k * math.sin(q), bz(d)) for q in np.linspace(0, TAU, 13)[:-1]] for d, k in ((68.2, 1.3), (69.0, 0.9), (69.5, 0.5))], C["metal"], ends=(-1,)), lambda g: np.c_[0 * g[:, 0], 0 * g[:, 1] + 2.1, g[:, 2]])]


def jumbo_gear(C):
    w = lambda x, y, z: lathe([(0, -0.16), (0.3, -0.16), (0.36, -0.22), (0.57, -0.22), (0.62, -0.12), (0.62, 0.12), (0.57, 0.22), (0.36, 0.22), (0.3, 0.16), (0, 0.16)], C["tyre"], seg=22).R(0, 0, P2).T(x, y, z); G = -5.65 + 0.62; P = [w(e * 0.45, G, bz(7.6)) for e in (-1, 1)] + [rod((0, G, bz(7.6)), (0, -2.9, bz(7.4)), 0.12, C["metal"]), rod((-0.45, G, bz(7.6)), (0.45, G, bz(7.6)), 0.07, C["metal"])]
    for s in (-1, 1):
        for x, d, t in ((1.9, 34.8, -2.9), (5.5, 31.7, -2.0)): P += [w(s * x + e * 0.56, G, bz(d + f * 0.74)) for e in (-1, 1) for f in (-1, 1)] + [rod((s * x, G + 0.05, bz(d)), (s * x, t, bz(d - 0.3)), 0.16, C["metal"]), rod((s * x, G, bz(d - 0.74)), (s * x, G, bz(d + 0.74)), 0.1, C["metal"]), rod((s * x, G + 0.8, bz(d)), (s * (x - 0.6), t, bz(d - 1.8)), 0.08, C["metal"])] + [rod((s * x - 0.56, G, bz(d + f * 0.74)), (s * x + 0.56, G, bz(d + f * 0.74)), 0.07, C["metal"]) for f in (-1, 1)]
    return P


def fairing(C): return out(loft([[(3.35 * k * math.cos(q), -2.45 + 1.45 * k * math.sin(q), bz(d)) for q in np.linspace(math.pi, TAU, 17)] for d, k in ((17.0, 0.3), (19.5, 0.85), (23, 1), (35, 1), (38.5, 0.8), (41.5, 0.25))], C["low"], closed=False), lambda g: np.c_[0 * g[:, 0], 0 * g[:, 1] - 2.0, g[:, 2]])


def jumbo_sail():
    C = BN; m = keep(jumbo_body(C, True) + jumbo_wing(C, True, 1) + jumbo_wing(C, True, -1) + jumbo_tail(C, True) + jumbo_gear(C) + [fairing(C)]); m.T(0, -m.v[:, 1].min(), 0); print("747", len(m.f), m.v.min(0).round(2), m.v.max(0).round(2)); return m


def jumbo_wreck():
    """On its belly on the sand, the fuselage parted in three, the starboard wing off its root. How it is broken is a guess (see the driver)."""
    C = BO; jag = lambda p, k: 1.5 * (fbm(p, 0.42, 300 + k, 3) - 0.5) + 0.5 * (fbm(p, 1.6, 310 + k, 2) - 0.5); D_ = lambda p: 35.3 - p[:, 2]; a, b = BRK; hole = lambda p: 7.0 * (fbm(p, 0.17, 41, 3) - 0.725)
    fld = [lambda p: np.maximum(D_(p) - a + 2.4 * jag(p, 0), hole(p)), lambda p: np.maximum.reduce([a - D_(p) - 2.4 * jag(p, 0) + 0.3, D_(p) - b + 2.4 * jag(p, 1), hole(p)]), lambda p: np.maximum(b - D_(p) - 2.4 * jag(p, 1) + 0.3, hole(p))]
    cp = lambda m: Mesh(m.v.copy(), m.f.copy(), m.c.copy()); body = refine(keep(jumbo_body(C, False)), 1.1); ins = refine(keep(jumbo_in(C)), 1.6); port, stbd, tail = keep(jumbo_wing(C, False, 1)), keep(jumbo_wing(C, False, -1)), keep(jumbo_tail(C, False)); S, I = [], []
    for k in range(3):
        cut = fld[k]; q = tear(cp(body), cut, thick=0, crumbs=0.3); i = tear(cp(ins), lambda p: np.maximum.reduce([a - D_(p) + 0.6 if k == 1 else p[:, 1] * 0 - 9, D_(p) - (a - 0.6 if k == 0 else b - 0.6 if k == 1 else 999), (b + 0.6 - D_(p)) if k == 2 else p[:, 1] * 0 - 9]), thick=0, crumbs=0.1)
        S.append(keep([q] + ([port, tear(fairing(C), lambda p: 3 * (fbm(p, 0.3, 77, 3) - 0.62), thick=0.03, crumbs=0.4)] if k == 1 else [tail] if k == 2 else []))); I.append(i)
    y0 = 3.35 - 0.45; P = [(math.radians(1.5), math.radians(4), math.radians(-6), 10, (0.9, y0, 2.6)), (0, 0, math.radians(1.2), 34, (0, y0 + 0.35, 0)), (math.radians(6.5), math.radians(-7), math.radians(9), 47, (-1.2, y0 - 0.05, -2.8))]
    for k, (rx, ry, rz, d, t) in enumerate(P):
        for m in (S[k], I[k]): m.T(0, 3.35, -bz(d)).R(-rx, ry, rz).T(t[0], t[1] - 3.35, t[2] + bz(d))
    crumple(S[0], 0.35, 0.35, 21, sstep(4.0, 0.0, 35.3 - S[0].v[:, 2] + 2.6)); st = stbd.T(3.0, 2.35, 0).R(0, 0, 0.115).R(0, math.radians(5), 0).T(-7.2, 0, -1.0); st.T(0, -np.quantile(st.v[:, 1], 0.02) - 0.1, 0)
    D = scraps(46, 2019, (C["up"], C["low"], C["inner"]), lambda r: ((1 if r.random() < 0.5 else -1) * r.uniform(3.8, 13), bz(r.uniform(-3, 74))), 2.6, 0.03)
    for k, m in enumerate(S + I + [st]): print(k, len(m.f), m.v.min(0).round(1), m.v.max(0).round(1))
    return [("main", S[1]), ("nose_section", S[0]), ("tail_section", S[2]), ("wing_starboard", st), ("interior", keep(I))], [("debris_field", D, "loose")]
