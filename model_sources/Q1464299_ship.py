"""
Kaleva (OH-ALL): the remains of the airliner and the aeroplane of 1940. Used by Q1464299_kaleva.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

A Junkers Ju 52/3m after its published sizes (18.9 by 29.25 m) and public-domain photographs of the Kaleva herself: corrugated duralumin, the double wing, three radial engines, the registration along the fuselage. The remains after the
published accounts of 2024: in pieces on a rocky bottom, an undercarriage leg with its wheel, an engine and parts of the wings recognised. How each piece lies and what is inside are approximate. Nothing of the nine people aboard is shown.
d = metres behind the nose, x (+ = port), y over the wheels, z = L/2 - d.
"""
import math
from types import SimpleNamespace

import numpy as np

from hullkit import corrode
from meshkit import Mesh, box, cyl, lathe, tube, crumple, fbm, sstep
from subkit import ring, foil
from warkit import P2
from wreckkit import refine, torn_plate, bent_frame
from yardkit import Yard, keep, both
import abyss
import nuke

L, SPAN = 18.9, 29.25; SKIN, INNER, BLACK, IRON, GLASS, BLUE, RUBBER = (0.74, 0.74, 0.72), (0.52, 0.55, 0.47), (0.09, 0.09, 0.1), (0.3, 0.3, 0.31), (0.1, 0.13, 0.16), (0.12, 0.2, 0.42), (0.07, 0.07, 0.075)
zd = lambda d: L / 2 - np.asarray(d, float); N = 72; WOUT = [False]
hw = lambda d: np.interp(d, [1.0, 1.8, 3.0, 11.0, 14.0, 17.0, 18.75], [0.70, 0.86, 0.95, 0.95, 0.76, 0.4, 0.1]); top = lambda d: np.interp(d, [1.0, 2.2, 2.7, 3.5, 5.0, 11.0, 15.0, 18.75], [3.15, 3.35, 3.5, 4.2, 4.22, 4.05, 3.75, 3.45]); bot = lambda d: np.interp(d, [1.0, 2.5, 9.0, 13.0, 17.0, 18.75], [1.85, 1.72, 1.7, 2.02, 2.72, 3.1])
_a = np.linspace(0, 2 * math.pi, 2001); _p = np.c_[np.sign(np.sin(_a)) * np.abs(np.sin(_a)) ** 0.56, -np.sign(np.cos(_a)) * np.abs(np.cos(_a)) ** 0.62]; _s = np.r_[0, np.cumsum(np.hypot(*np.diff(_p, axis=0).T))]; _s = _s / _s[-1] * 2 * math.pi


def sec(d, th, g=0.0):
    d, th = np.broadcast_arrays(np.asarray(d, float), np.asarray(th, float)); u, v = np.interp(th, _s, _p[:, 0]), np.interp(th, _s, _p[:, 1]); q = 0.022 * np.cos(th * N / 2) * (g == 0) + g; h = (top(d) - bot(d)) / 2; return (hw(d) + q) * u, (top(d) + bot(d)) / 2 + (h + q) * v


def fuselage(a, b, new=True, seed=1, cut=None, col=SKIN): return ring(zd, sec, a, b, col, seed, new, n=N, step=0.9, rot=0.03, cut=cut, plate=2.6, rows=6, thick=0.02, cell=0.8, fine=0.35, dent=0.015)


WIN = [(d, 3.28, 0.52, 0.46) for d in np.linspace(4.9, 9.9, 7)]; DOOR = (10.9, 2.75, 0.85, 1.5)


def openings(p):
    d, y = L / 2 - p[:, 2], p[:, 1]; g = np.full(len(p), -9.0)
    for q, h, w, t in WIN + [DOOR if True else 0]: k = np.minimum(w / 2 - np.abs(d - q), t / 2 - np.abs(y - h)) * 6; g = np.maximum(g, np.where(np.abs(p[:, 0]) > 0.6, k, -9) if (q, h) != DOOR[:2] else np.where(p[:, 0] > 0.6, k, -9))
    return np.maximum(g, np.where((d > 2.55) & (d < 3.6) & (y > 3.45), 1.0, -9))


# ── Wings ────────────────────────────────────────────────────────────────────
X0, X1 = 0.85, SPAN / 2; le = lambda x: 4.1 + 2.75 * np.clip((np.abs(x) - X0) / (X1 - X0), 0, 1); ch = lambda x: 4.35 - 2.35 * np.clip((np.abs(x) - X0) / (X1 - X0), 0, 1); yw = lambda x: 1.95 + 0.105 * np.maximum(np.abs(x) - 1.0, 0); tk = lambda x: 0.19 - 0.07 * np.abs(x) / X1
prof = lambda t, k: 5 * k * (0.2969 * np.sqrt(t) - 0.126 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4)
upper = lambda x, d: yw(x) + ch(x) * (0.03 * np.sin(math.pi * np.clip((d - le(x)) / ch(x), 0, 1)) + prof(np.clip((d - le(x)) / ch(x), 0, 1), tk(x)))


def surf(s, x0, x1, LE, CH, YY, TK, n=13, pitch=0.21, col=SKIN, rib=0.017, camber=0.03):
    """A corrugated surface: the ridges run along the airflow."""
    m = max(4, int((x1 - x0) / pitch) * 2); X = np.linspace(x0, x1, m + 1); t = np.linspace(0, 1, n) ** 1.7; v = []
    for i, x in enumerate(X):
        c, k = CH(x), TK(x); y = prof(t, k); q = rib * (-1) ** i * np.sin(math.pi * np.clip(t * 1.15, 0, 1)) ** 0.5; up = camber * np.sin(math.pi * t) + y; lo = camber * np.sin(math.pi * t) - y
        v += [(s * x, YY(x) + c * u + e, zd(LE(x) + c * w)) for u, w, e in zip(up, t, q)] + [(s * x, YY(x) + c * u - e, zd(LE(x) + c * w)) for u, w, e in zip(lo[::-1][1:-1], t[::-1][1:-1], q[::-1][1:-1])]
    k = 2 * n - 2; f = [q for i in range(m) for j in range(k) for a, b in [(i * k + j, i * k + (j + 1) % k)] for q in ((a, b, a + k), (b, b + k, a + k))] + [(0, j + 1, j) for j in range(1, k - 1)] + [(m * k, m * k + j, m * k + j + 1) for j in range(1, k - 1)]; m_ = Mesh(v, f, col); p = m_.v[m_.f]; return m_ if np.einsum("ij,ij->i", p[:, 0] - p[0, 0], np.cross(p[:, 1] - p[0, 0], p[:, 2] - p[0, 0])).sum() > 0 else nuke.flip(m_)


def wing(s, x0=X0, x1=X1): return surf(s, x0, x1, le, ch, yw, tk)
def flap(s, x0=1.05, x1=X1 - 0.15, droop=0.0): return surf(s, x0, x1, lambda x: le(x) + ch(x) + 0.03, lambda x: 0.95 - 0.35 * x / X1, lambda x: yw(x) - 0.1 - droop, lambda x: 0.14, n=8)


def bones(s, x0, x1):
    """What is inside a Junkers wing: tubular spars, one over the other, tied by diagonal tubes."""
    P = []
    for u in (0.1, 0.28, 0.48, 0.68):
        q = lambda x, e: (s * x, float(yw(x) + ch(x) * (0.03 * math.sin(math.pi * u) + e * (prof(u, tk(x)) - 0.018))), float(zd(le(x) + ch(x) * u))); X = np.arange(x0, x1, 0.75)
        P += [refine(tube([q(x, e) for x in np.linspace(x0, x1, 7)], 0.045, INNER, seg=6), 1.5) for e in (-1, 1)] + [tube([q(a, 1 if i % 2 else -1), q(min(a + 0.75, x1), -1 if i % 2 else 1)], 0.026, INNER, seg=4) for i, a in enumerate(X)]
    return P


def tail(new=True):
    P = [surf(s, 0.12, 4.2, lambda x: 16.35 + 0.28 * x, lambda x: 2.05 - 0.2 * x, lambda x: 3.3, lambda x: 0.11, n=8) for s in (-1, 1)]; f = surf(1, 0.0, 2.35, lambda x: 16.2 + 0.62 * x, lambda x: 2.6 - 0.42 * x, lambda x: 0.0, lambda x: 0.08, n=8, camber=0.0); f.R(0, 0, P2).T(0, 3.35, 0); f = f if new else f; P.append(f)
    if new:                                                                              # the white rudder with the blue cross
        for e in (-1, 1): P += [box(0.012, 1.5, 0.2, BLUE).T(e * 0.115, 3.9, zd(17.75)), box(0.012, 0.2, 0.95, BLUE).T(e * 0.115, 4.6, zd(17.8))]
    return P


# ── Engines, undercarriage ───────────────────────────────────────────────────
def engine(cowl=True, nac=2.6, bend=0.0, bare=False, blades=2):
    """A nine-cylinder radial with its ring cowling and nacelle, the propeller in front; the axis along z, the crankcase at z = 0."""
    P = [lathe([(0, 0.62), (0.13, 0.6), (0.17, 0.42), (0.3, 0.3), (0.36, 0.05), (0.36, -0.35), (0.3, -0.5), (0, -0.5)], IRON, seg=16, axis="z")]
    for k in range(9):
        a = 2 * math.pi * k / 9; c = lathe([(0.09, 0.3), (0.1, 0.36)] + [(q, 0.36 + 0.032 * i) for i in range(7) for q in (0.125, 0.105)] + [(0.13, 0.6), (0.12, 0.7), (0.05, 0.74), (0, 0.74)], IRON, seg=9); P += [c.R(0, 0, a), tube([(0.05, 0.3, 0.2), (0.06, 0.68, 0.12)], 0.018, BLACK, seg=4).R(0, 0, a), tube([(-0.05, 0.3, 0.2), (-0.06, 0.68, 0.12)], 0.018, BLACK, seg=4).R(0, 0, a)]
    if cowl: P.append(both(refine(lathe([(0.74, 0.32), (0.79, 0.28), (0.8, 0.05), (0.78, -0.3), (0.72, -0.42)], BLACK, seg=30, axis="z"), 0.5)))
    if nac: P.append(refine(lathe([(0.5, -0.45), (0.62, -0.5), (0.6, -0.5 - nac * 0.3), (0.42, -0.5 - nac * 0.7), (0.1, -0.5 - nac), (0, -0.5 - nac)], BLACK, seg=22, axis="z"), 0.7))
    P += [lathe([(0, 0.98), (0.08, 0.94), (0.13, 0.8), (0.14, 0.62), (0, 0.6)], IRON, seg=12, axis="z")] + [tube([(0.55 * math.sin(a), 0.55 * math.cos(a), -0.4), (0.33 * math.sin(a), 0.33 * math.cos(a), -0.45)], 0.03, IRON, seg=5) for a in np.linspace(0, 6.28, 9)[:-1]]
    for b in range(blades):
        u = np.linspace(0, 1, 9); w = 0.05 + 0.1 * np.sin(math.pi * (0.1 + 0.85 * u)) ** 0.8; tw = 1.0 - 0.75 * u; v = []
        for q, c, t in zip(u, w, tw): z = 0.76 - bend * q ** 2 * (1 if b else 0.4); v += [(-c * math.cos(t), 0.12 + 1.33 * q, z - c * math.sin(t)), (0, 0.12 + 1.33 * q, z + 0.035 * (1 - q * 0.7)), (c * math.cos(t), 0.12 + 1.33 * q, z + c * math.sin(t)), (0, 0.12 + 1.33 * q, z - 0.03 * (1 - q * 0.7))]
        f = [t for i in range(8) for j in range(4) for a, e in [(i * 4 + j, i * 4 + (j + 1) % 4)] for t in ((a, a + 4, e), (e, a + 4, e + 4))]; m = Mesh(v, f, IRON); p = m.v[m.f]; m = m if np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() > 0 else nuke.flip(m); P.append(m.R(0, 0, 2 * math.pi * b / blades + 0.4))
    return keep(P)


def leg(spat=True):
    """One undercarriage leg: the wheel with its tyre at the origin, the struts going up and in."""
    P = [lathe([(0.2, -0.13), (0.43, -0.15), (0.54, -0.09), (0.56, 0), (0.54, 0.09), (0.43, 0.15), (0.2, 0.13)], RUBBER, seg=26, axis="x"), lathe([(0, -0.16), (0.1, -0.16), (0.3, -0.06), (0.42, -0.1), (0.42, 0.1), (0.3, 0.06), (0.1, 0.16), (0, 0.16)], IRON, seg=20, axis="x")]
    P += [refine(tube([(-0.2, 0, 0), (-0.3, 1.55, -0.1)], 0.07, IRON, seg=9), 0.8), tube([(-0.2, 0, 0), (-1.5, 1.35, 0.35)], 0.05, IRON, seg=7), tube([(-0.2, 0, 0), (-1.5, 1.35, -0.75)], 0.05, IRON, seg=7), cyl(0.1, 0.1, 0.8, SKIN, seg=10).T(-0.27, 0.75, -0.06)]
    return keep(P + ([refine(lathe([(0.02, -0.85), (0.17, -0.55), (0.2, 0.0), (0.18, 0.4), (0.02, 0.72)], SKIN, seg=14, axis="z").S(1.0, 1.9, 1.0), 0.6).T(0, 0.28, 0)] if spat else []))


def fin_of_name(text, d0, y, h, s, surface): return Yard.name(SimpleNamespace(GL=dict(Yard.GL) | {"-": ".1,.5,.9,.5"}, skin=surface, zd=lambda d: zd(d)), text, d0, y, h, s, BLACK, off=0.03, w=0.17)


def side_at(d, y, s):
    t = np.linspace(0.5, 2.6, 200); x, yy = sec(d, t, 1e-9); return float(np.interp(y, yy, x)) + 0.02


def marks():
    P = [q for s in (-1, 1) for q in fin_of_name("OH-ALL", 11.75 if s > 0 else 11.4, 2.85, 0.72, s, side_at) + fin_of_name("KALEVA", 4.75, 2.75, 0.2, s, side_at)]
    for s in (-1, 1):                                                                    # across the wings, seen from above and from below
        for w_, up in ((("OH-" if s < 0 else "ALL"), 1), (("ALL" if s < 0 else "OH-"), -1)):
            for m in fin_of_name(w_, 0.0, 0.0, 1.9, 1, lambda d, y, s_: 0.0):
                a = L / 2 - m.v[:, 2]; b = m.v[:, 1]; x = s * 7.6 + (a - 2.6) * (1 if s < 0 or True else 1); d = le(x) + 0.35 + (1.9 - b if up > 0 else b); y = upper(x, d); lo = 2 * (yw(x) + ch(x) * 0.03 * np.sin(math.pi * np.clip((d - le(x)) / ch(x), 0, 1))) - y; P.append(both(Mesh(np.c_[x, (y + 0.035) if up > 0 else (lo - 0.035), zd(d)], m.f, BLACK)))
    return P


def sail():
    P = [fuselage(1.0, 18.75), lathe([(0.5, 0), (0.72, -0.05), (0.72, -0.3), (0.6, -0.35)], BLACK, seg=22, axis="z").T(0, 2.55, zd(0.95)), engine(nac=0).T(0, 2.5, zd(0.98))]
    for s in (-1, 1): P += [wing(s), flap(s), engine().R(0, s * 0.07, 0).T(s * 4.55, float(yw(4.55)) + 0.12, zd(3.35)), (lambda m: m if s > 0 else nuke.flip(m.S(-1, 1, 1)))(leg()).T(s * 2.2, 0.56, zd(4.7))]
    for d, y, w, h in WIN: P += [box(0.03, h, w, GLASS).T(s * (side_at(d, y, 1) + 0.015), y - h / 2, zd(d)) for s in (-1, 1)] + [box(0.045, 0.05, w + 0.1, SKIN).T(s * (side_at(d, y, 1) + 0.02), y + e * (h / 2 + 0.02) - 0.025, zd(d)) for s in (-1, 1) for e in (-1, 1)]
    P += [box(0.03, 1.5, 0.05, BLACK).T(side_at(10.9, 2.75, 1) + 0.01, 2.0, zd(10.9 + e * 0.42)) for e in (-1, 1)] + [box(0.03, 0.05, 0.88, BLACK).T(side_at(10.9, 2.75, 1) + 0.01, 2.0 + e, zd(10.9)) for e in (0, 1.45)]
    for i, x in enumerate((-0.62, -0.22, 0.22, 0.62)): P.append(box(0.34, 0.5, 0.03, GLASS).R(-0.72, 0, 0).T(x, 3.55, zd(2.62)))                                # the windscreen and the cockpit's side panes
    P += [box(0.03, 0.42, 0.75, GLASS).T(s * (side_at(3.6, 3.72, 1) + 0.01), 3.5, zd(3.6)) for s in (-1, 1)] + tail() + marks()
    P += [tube([(0, 4.1, zd(5.2)), (0, 4.75, zd(5.25))], 0.03, IRON, seg=5), tube([(0, 4.72, zd(5.25)), (0, 5.6, zd(17.6))], 0.012, BLACK, seg=3), lathe([(0.05, -0.05), (0.17, -0.05), (0.19, 0), (0.17, 0.05), (0.05, 0.05)], RUBBER, seg=14, axis="x").T(0, 2.2, zd(17.2)), tube([(0, 2.2, zd(17.2)), (0, 2.85, zd(16.9))], 0.05, IRON, seg=6)]
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.08 * fbm(m.v, 0.5, 3)[:, None]), 0, 1); print("flying", len(m.f)); return m


# ── What is left ─────────────────────────────────────────────────────────────
def lie(m, x, z, yaw, roll=0.0, pitch=0.0, sink=0.25, q=1.5):
    P = m if isinstance(m, list) else [m]; c = np.vstack([p.v for p in P]).mean(0); [p.T(*-c).R(pitch, 0, roll).R(0, yaw, 0) for p in P]; y = np.percentile(P[0].v[:, 1], q); [p.T(x, -y - sink, z) for p in P]; return keep(P)


def frames(a, b, step=0.62):
    P = []; t = np.linspace(0, 2 * math.pi, 25)
    for d in np.arange(a, b, step): x, y = sec(np.full(25, d), t, -0.06); P.append(tube(np.c_[x, y, np.full(25, float(zd(d)))], 0.032, INNER, seg=4))
    return P + [refine(tube([(sec(d, k, -0.05)[0], sec(d, k, -0.05)[1], zd(d)) for d in np.linspace(a, b, 8)], 0.028, INNER, seg=4), 1.2) for k in np.linspace(0, 2 * math.pi, 11)[:-1]]


def wreck():
    r = np.random.default_rng(1940); tear_ = lambda sd, f, k=0.4: (lambda p: f(p) + 1.7 * (fbm(p, 0.8, sd, 3) - 0.5) - k); cz = lambda m, a, f, sd: crumple(m, a, f, sd); main, D = [], []
    skin = lambda m, sd, cut: corrode(refine(m, 1.4), 0.03, sd, cell=1.1, fine=0.4, cut=cut, thick=0.02)
    # the after fuselage with the tail, on its side, open in front: one can look in
    cut = lambda p: np.maximum(np.maximum(openings(p), (10.0 - (L / 2 - p[:, 2])) * 0.9 + 3.2 * (fbm(p, 0.9, 5, 3) - 0.5)), (fbm(p, 0.55, 9, 3) - 0.66) * 7); f = keep([fuselage(8.6, 18.7, False, 2, cut)] + [skin(q, 20 + i, tear_(30 + i, lambda p: 0.55 * (np.abs(p[:, 0]) - 3.6), 0.2)) for i, q in enumerate(tail(False)[:2])] + [skin(tail(False)[2], 25, tear_(35, lambda p: 0.7 * (p[:, 1] - 5.2), 0.2))] + frames(10.6, 18.2) + [corrode(refine(box(1.5, 0.04, 6.0, INNER), 0.8), 0.2, 6, cell=0.9, fine=0.4).T(0, 2.2, zd(13.8))])
    f.v[:, 0] *= 1 - 0.28 * np.exp(-((L / 2 - f.v[:, 2] - 13.5) / 1.6) ** 2); cz(f, 0.16, 0.6, 41); main.append(lie(f, -8.5, 6.0, 2.2, roll=1.15, pitch=0.05, sink=0.35))
    # the middle: the floor, the stubs of the wings, the forward fuselage burst open like a shell
    low = lambda p: (p[:, 1] - 2.75) * 1.1 + 2.0 * (fbm(p, 0.8, 7, 3) - 0.5); c = keep([fuselage(3.4, 10.0, False, 3, lambda p: np.maximum(np.maximum(low(p), openings(p)), np.abs(L / 2 - p[:, 2] - 6.7) - 2.9 + 1.6 * (fbm(p, 0.9, 8, 3) - 0.5)))] + [skin(wing(s, X0, 3.6), 50 + s, tear_(52 + s, lambda p: 0.8 * (np.abs(p[:, 0]) - 2.9), 0.1)) for s in (-1, 1)] + [q for s in (-1, 1) for q in bones(s, 0.3, 3.4)] + [corrode(refine(box(1.6, 0.04, 5.6, INNER), 0.8), 0.18, 9, cell=0.9, fine=0.4).T(0, 2.15, zd(6.8))] + [q for q in frames(4.0, 9.4) if False]); cz(c, 0.18, 0.5, 42); main.append(lie(c, 1.0, -1.0, 0.35, roll=0.12, pitch=-0.05, sink=0.2))
    # the port wing outboard, upside down, its skin gone in places from the spars; the starboard one broken again
    for s, x0, x1, at, rl, sd in ((1, 3.9, X1, (9.0, 6.5, 0.75), math.pi - 0.1, 60), (-1, 3.6, 9.4, (-7.5, -7.0, -0.35), 0.16, 70), (-1, 9.7, X1, (6.5, -11.0, 1.7), math.pi + 0.2, 80)):
        q = tear_(sd, lambda p, x0=x0, x1=x1, s=s: np.maximum(np.maximum(x0 + 0.5 - s * p[:, 0], s * p[:, 0] - x1 - 0.2), (fbm(p, 0.32, sd + 5, 3) - 0.63) * 6), 0.15); m = keep([skin(wing(s, x0, x1), sd, q), skin(flap(s, x0 + 0.3, x1 - 0.6, 0.12), sd + 1, tear_(sd + 2, lambda p: (fbm(p, 0.3, sd + 6, 3) - 0.5) * 5, 0.2))] + bones(s, x0 + 0.1, x1 - 0.8)); cz(m, 0.24, 0.35, sd + 3); main.append(lie(m, at[0], at[1], at[2], roll=rl, sink=0.2))
    e = [engine(cowl=k != 1, nac=(1.4 if k else 0), bend=0.55) for k in range(3)]; [cz(q, 0.05, 0.9, 90 + i) for i, q in enumerate(e)]; main += [lie(e[0], -2.2, 9.5, 2.4, roll=0.6, pitch=0.5, sink=0.35), lie(e[1], 3.8, 3.8, 0.8, roll=1.2, pitch=-1.2, sink=0.3), lie(e[2], -12.0, -3.0, 4.0, roll=0.2, pitch=0.9, sink=0.55)]
    main += [lie(leg(False), 3.0, -7.0, 0.9, roll=1.35, sink=0.12), lie(leg(False), -13.5, 1.5, 2.4, roll=-1.5, pitch=0.3, sink=0.2)]
    for i in range(34):
        a, q = r.uniform(0, 6.28), r.uniform(3, 17); m = fuselage(*[(k, k + r.uniform(1.0, 2.4)) for k in [r.uniform(2, 14)]][0], False, 100 + i, (lambda t0, w: lambda p: np.abs((np.arctan2(p[:, 0], 3 - p[:, 1]) - t0 + math.pi) % (2 * math.pi) - math.pi) * 1.2 - w + 1.0 * (fbm(p, 1.2, 100 + i, 3) - 0.5))(r.uniform(-3, 3), r.uniform(0.5, 1.1))) if i % 3 else bent_frame(r.uniform(1, 3), r.uniform(-1, 1), INNER, 130 + i, 0.09)
        if not len(m.f): continue
        cz(m, 0.16, 0.8, 200 + i); w = np.linalg.svd(m.v - m.v.mean(0), full_matrices=False)[2]; m.v = (m.v - m.v.mean(0)) @ np.stack([w[0], w[2], w[1] * np.sign(np.linalg.det(np.stack([w[0], w[2], w[1]])))]).T; D.append(lie(m, q * math.cos(a), q * math.sin(a), r.uniform(0, 6.28), roll=r.normal(0, 0.2), sink=0.06))
    R = []
    for i in range(34):
        a, q = r.uniform(0, 6.28), r.uniform(16, 34); k = r.uniform(0.3, 1.0) ** 1.8 * 1.7; b = abyss.blob(k, (0.4, 0.39, 0.37), 900 + i, sub=2, amp=0.45).S(r.uniform(1.0, 1.6), r.uniform(0.7, 1.2), 1.0); b.c = np.array([(0.42, 0.4, 0.38), (0.36, 0.35, 0.34), (0.48, 0.45, 0.4)][i % 3]) * (0.8 + 0.4 * fbm(b.v, 1.5, i, 2))[:, None]; R.append(b.R(0, r.uniform(0, 6.28), 0).T(q * math.cos(a), k * 0.3, q * math.sin(a)))
    out = [("main", keep(main)), ("debris_field", keep(D), "loose")]
    for n, q, *_ in out: q.c = np.clip(q.c * (0.72 + 0.3 * fbm(q.v, 0.7, 3, 2))[:, None], 0, 1); print(n, len(q.f), q.v.min(0).round(1), q.v.max(0).round(1))
    return out, [("rocks", keep(R), "rock")], []
