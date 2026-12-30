"""
Round-hulled nuclear submarines: whole (mode(True)) or broken up. Used by Q2164015_ship.py (USS Thresher), Q1757204_ship.py (USS Scorpion) and Q499298_ship.py (K-278 Komsomolets).
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The hulls after published dimensions, general descriptions and photographs; what is inside is only the general arrangement of the published class descriptions, a reconstruction. War graves: nothing of the crews is shown.
Ship coordinates as in tools/hullkit.py: d from the bow, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import corrode, bar
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep, crumple, merge, grid
from subkit import Sub, ring, disc, foil, valves
from warkit import P2, parted, turbines
from wreckkit import refine, torn_plate, bent_frame
from yardkit import keep, both, screw, Lay
from yorktown_class import C_NEW as CN, C_OLD as CO

NEW, OLD = dict(CN), dict(CO)
NEW.update(hull=(0.31, 0.32, 0.335), low=(0.27, 0.275, 0.285), sup=(0.33, 0.34, 0.355), deck=(0.4, 0.4, 0.41), grey=(0.3, 0.31, 0.32)); OLD.update(hull=(0.27, 0.27, 0.27), low=(0.27, 0.26, 0.25), sup=(0.28, 0.28, 0.275), deck=(0.3, 0.29, 0.26), grey=(0.36, 0.36, 0.34))


def flip(m): return Mesh(m.v, m.f[:, ::-1], m.c)


def build(L, D, nose, tail, aft=0.42, blunt=0.5, wall=0.12, new=NEW, old=OLD, tip=0.45):
    """nose, tail: lengths of the rounded bow and of the taper; aft: how full the taper is."""
    R = D / 2; Y = Sub(L, D, D + 5, D, dict(new), dict(old), plate=5.0)
    def ro(d):
        d = np.asarray(d, float); n = np.clip(1 - d / nose, 0, 1); t = np.clip((L - d) / tail, 0, 1); return np.maximum(R * np.where(d < nose, (1 - n ** 2) ** blunt, 1.0) * np.where(d > L - tail, 1 - (1 - tip / R) * (1 - t) ** (1 / aft), 1.0), 0.02)
    Y.ro, Y.R, Y.nose = ro, R, nose; Y.setup(lambda d: np.maximum(ro(d) - wall, 0.02), lambda d: R + 0 * np.asarray(d, float)); return Y


def outer(Y, g=0.0): return lambda d, th: ((Y.ro(d) + g) * np.sin(th), Y.R - (Y.ro(d) + g) * np.cos(th))


def polar(Y, p): """d, angle from the top (+ to port), radius."""; return Y.dist(p), np.arctan2(p[:, 0], p[:, 1] - Y.R), np.hypot(p[:, 0], p[:, 1] - Y.R)


def spots(Y, holes, seed=61, rough=0.7):
    """Openings in the round hull: [(d, angle from the top, half length, half width)], positive inside."""
    def f(p):
        d, a, r = polar(Y, p); g = np.full(len(p), -3.0)
        for h, t, u, v in holes: q = (a - t + math.pi) % (2 * math.pi) - math.pi; g = np.maximum(g, (1 - np.hypot((d - h) / u, q * Y.R / v) + rough * (fbm(p, 0.9, seed, 3) - 0.5)) * min(u, v))
        return g
    return f


def torn(Y, ends, seed, rough=2.2):
    """The torn edge of a section: ends [(d, s)], s = +1 what is forward of d stays, −1 what is aft of it."""
    def f(p):
        g = np.full(len(p), -9.0)
        for d, s in ends: a = np.floor((np.arctan2(p[:, 0], p[:, 1] - Y.R) + math.pi) * 1.75); j = (np.sin(a * 12.99 + d) * 43758.5) % 1 - 0.5; g = np.maximum(g, s * (Y.dist(p) - d) + rough * (0.9 * j + 1.8 * (fbm(p, 0.4, seed + int(d), 3) - 0.5)))
        return g
    return f


def shell(Y, a, b, seed, cut=None, rot=0.03, n=44, step=1.3, dent=0.035, **k):
    C = Y.C; col = (lambda d, y: np.where((y < Y.R)[:, None], np.array(C["low"]), np.array(C["hull"]))); return ring(Y.zd, outer(Y), a, b, col, seed, Y.NEW, n=n, step=step, rot=rot, cut=cut, plate=4.4, rows=9, cell=k.pop("cell", 2.0), fine=k.pop("fine", 0.75), dent=dent, at=[*(Y.nose * np.array([0.003, 0.012, 0.03, 0.055, 0.09, 0.13, 0.18, 0.24, 0.31])), *k.pop("at", ())], **k)


# ── The sail ─────────────────────────────────────────────────────────────────
def naca(u): return 5 * (0.2969 * np.sqrt(u) - 0.126 * u - 0.3516 * u ** 2 + 0.2843 * u ** 3 - 0.1036 * u ** 4) * 2


def fin(c, t, h, col, lean=0.0, n=17, top=0.92, crown=0.12, full=1.0):
    """A streamlined tower: chord c along z (leading edge +z, middle at 0), thickness t, from y = 0 to h. full > 1: longer flat sides."""
    u = (1 - np.cos(np.linspace(0, math.pi, n))) / 2; w = np.minimum(naca(u) * full, 1.0) * np.where(u > 0.5, np.clip((1 - u) / 0.5, 0, 1) ** (0.0 if full == 1 else 0.25), 1); x = np.r_[w, -w[::-1][1:-1]] * t / 2; z = np.r_[c / 2 - u * c, (c / 2 - u * c)[::-1][1:-1]]
    L_ = [(q * (h - crown), 1 - (1 - top) * q) for q in np.linspace(0, 1, 5)] + [(h - crown * 0.35, top * 0.965), (h, top * 0.86), (h + 0.02, top * 0.45), (h + 0.03, 0.0)]; v = np.vstack([np.stack([x * s, np.full(len(x), y), z * (1 - (1 - s) * 0.5) - lean * y], 1) if i < 7 else np.stack([x * s, np.full(len(x), y), z * (s / top * 0.98 if s else 0.0) - lean * y], 1) for i, (y, s) in enumerate(L_)]); k = len(x)
    f = [q for j in range(len(L_) - 1) for i in range(k) for a, b in [(j * k + i, j * k + (i + 1) % k)] for q in ((a, b, a + k), (b, b + k, a + k))]; m = Mesh(v, f, col); p = m.v[m.f]; nn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); q = p.mean(1); return m if (nn[:, 0] * q[:, 0]).sum() > 0 else flip(m)


def plane(span, c0, c1, th, col, s, bare=None, flap=0.0): m = refine(foil(span, c0, c1, th, col, (c0 - c1) * 0.6, flap, n=4, bare=bare), 1.3); return m if s > 0 else flip(m.S(-1, 1, 1))


def sail(Y, c, t, h, planes=None, masts=4, cut=None, seed=5, full=1.0, lean=0.0, lost=(), number=None, lights=True):
    """The sail by itself, its foot at y = 0 and its middle at z = 0. planes: (z, y, span, c0, c1). Inside a wreck: the trunk, the mast tubes, the frames."""
    C = Y.C; P = []; body = fin(c, t, h, C["sup"], lean, full=full); body = body if Y.NEW else corrode(refine(body, 1.4), 0.05, seed, cell=1.5, fine=0.6, cut=cut, thick=0.05); P.append(body)
    if planes:
        z, y, sp, c0, c1 = planes
        for s in (1, -1):
            if s not in lost: P.append(plane(sp, c0, c1, 0.34, C["sup"], s).T(s * t * 0.42, y, z + c0 / 2))
    zs = np.linspace(c * 0.22, -c * 0.16, masts); up = [0.9, 1.6, 0.5, 1.2, 0.35, 0.8]
    for i, z in enumerate(zs): P += [refine(cyl(0.16 + 0.05 * (i % 2), 0.13, h + (up[i % 6] if Y.NEW else 0.1), C["grey"], seg=10), 1.5).T(0.12 * (-1) ** i, 0, z)]
    if Y.NEW:
        P += [lathe([(0.3, 0), (0.3, 0.05), (0, 0.06)], C["black"], seg=14).T(0, h + 0.0, c * 0.34)]
    else:
        P += [refine(cyl(0.42, 0.42, h * 0.9, C["grey"], seg=14, caps=False), 1).T(0, 0, c * 0.33)] + [bar((-t * 0.36, y, z), (t * 0.36, y, z), 0.1, 0.08, C["black"], 3) for y in np.arange(0.7, h - 0.3, 1.1) for z in np.arange(-c * 0.18, c * 0.36, 1.1)] + [refine(box(t * 0.62, 0.05, c * 0.4, C["deck"]), 0.8).T(0, h * 0.72, c * 0.12)]
    return keep(P)


def after(Y, d, spans, c0, c1, th, blades, dia, sweep=0.0, bronze=None, lost=(), bare=(), hub=1.0, seed=3):
    """The tail: four fins at d (their leading edge), the cone of the shaft, the screw. spans: up, down, side. lost: 'screw' or numbers of blades."""
    C = Y.C; P = []; zd = Y.zd; rr = float(Y.ro(d + c0 * 0.5)) - 0.25
    for i, (a, sp) in enumerate(((P2, spans[0]), (-P2, spans[1]), (0.0, spans[2]), (math.pi, spans[2]))):
        f = refine(foil(sp, c0, c1, th, C["hull"], sweep, n=4, bare=C["black"] if i in bare else None), 1.2).R(0, 0, a); P.append(f.T(rr * math.cos(a), Y.R + rr * math.sin(a), zd(d)))
    r = float(Y.ro(Y.L - 0.3)); P.append(refine(lathe([(r, 0.6), (r * 1.02, 0), (r * 0.9, -1.3 * hub), (r * 0.45, -2.1 * hub), (0, -2.3 * hub)], bronze or C["brass"], seg=18, axis="z"), 1.2).T(0, Y.R, zd(Y.L)))
    if "screw" not in lost:
        s = screw(dia / 2, blades, bronze or C["brass"], hub=0.2); gone = [q for q in lost if isinstance(q, int)]
        if gone:
            p = s.v[s.f].mean(1); an = (np.arctan2(-p[:, 0], p[:, 1]) / (2 * math.pi) * blades) % blades; rad = np.hypot(p[:, 0], p[:, 1]); m = np.ones(len(p), bool)
            for q in gone: e = np.abs((an - q + blades / 2) % blades - blades / 2); m &= ~((e < 0.5) & (rad > dia * 0.13))
            s = Mesh(s.v, s.f[m], s.c)
        P.append(s.T(0, Y.R, zd(Y.L) - 0.55 * hub))
    return keep(P)


def fittings(Y, hatches, mbt=(), deckw=0.7, a=8, b=60, cleats=()):
    """Deck line, hatches, the free-flooding slots low down: of the whole boat."""
    C = Y.C; y = lambda d: Y.R + float(Y.ro(d)); P = [cyl(0.46, 0.46, 0.05, C["deck"], seg=20).T(0, y(d) - 0.025, Y.zd(d)) for d in hatches] + [cyl(0.5, 0.5, 0.03, C["black"], seg=20).T(0, y(d) - 0.022, Y.zd(d)) for d in hatches]
    P += [refine(both(Mesh(*skinpatch(Y, d, d + ln, a0, a1, 0.018), C["black"])), 2.0) for d, ln, a0, a1 in mbt]
    return P + [box(0.12, 0.1, 0.4, C["grey"]).T(s * deckw, Y.R + math.sqrt(max(float(Y.ro(d)) ** 2 - deckw ** 2, 0)) - 0.02, Y.zd(d)) for d in cleats for s in (-1, 1)]


def skinpatch(Y, a, b, t0, t1, off, n=5):
    """A patch lying on the skin from angle t0 to t1 (from the top, + to port)."""
    D, T = np.meshgrid(np.linspace(a, b, 3), np.linspace(t0, t1, n), indexing="ij"); r = Y.ro(D) + off; v = np.stack([(r * np.sin(T)).ravel(), (Y.R + r * np.cos(T)).ravel(), Y.zd(D).ravel()], 1); f = [q for i in range(2) for j in range(n - 1) for k in [i * n + j] for q in ((k, k + 1, k + n), (k + 1, k + n + 1, k + n))]; return v, f


# ── Inside a broken section ──────────────────────────────────────────────────
def guts(Y, r, a, b, kind, lie, seed, decks=(2.3, 4.7, 7.0), ends=(), tubes=6, k=1.0):
    """What a torn section shows: ring frames, decks, bulkheads, and the gear of its compartment. kind: torpedo, operations, machinery, engine."""
    C, zd = Y.C, Y.zd; P = Y.ribs(a + 0.4, b, 0.9, g=-0.03, deep=0.24, w=0.09); W = lambda y: (lambda d: max(0.06, Y.W(d, y) - 0.22)); g, bl, n_ = C["grey"], C["black"], C["in"]; H = max(float(Y.r((a + b) / 2)), 1.0); s0 = -1 if lie < 0 else 1
    ys = [y for y in decks if y < 2 * Y.R - 1.6]
    for i, y in enumerate(ys):
        if kind == "engine" and i > 1: continue
        hole = [((a + b) / 2 - 1.2, (a + b) / 2 + 0.6, 0.7)] + ([(a + 2, b - 2, 1.5)] if kind == "engine" and i == 1 else []); P.append(corrode(Y.floor(a, b, y, W(y), hole, C["iron"], step=1.4), 0.12, seed + i, cell=1.7, fine=0.75)); P += [bar((-W(y)(d), y - 0.14, zd(d)), (W(y)(d), y - 0.14, zd(d)), 0.2, 0.09, bl, 4) for d in np.arange(a + 0.5, b, 1.8) if W(y)(d) > 0.5]
    ln = b - a; cut = [a + ln * q for q in ((0.62,) if ln < 14 else (0.36, 0.7))]
    if kind != "engine": P += [q for i, d in enumerate(cut) for q in Y.wallat(d, [(0.9 * (-1) ** i, y + 1.0, 0.4, 0.85) for y in ys if y + 1.9 < 2 * Y.R - 0.6], seed + 20 + i, n_, rot=0.1)]
    for y in ys:
        if W(y + 1.9)(a + ln / 2) < 0.6: continue
        top = min(y + 2.15, 2 * Y.R - 0.6); w = lambda d: min(W(y + 0.1)(d), W(top)(d)); P += Y.tubes(a + 0.3, b - 0.3, top - 0.1, [q * w(a + ln / 2) * s for q in (0.45, 0.75) for s in (-1, 1)], 0.07, step=3.0) + Y.cables(r, int(ln * 1.1), a + 0.3, b - 0.3, lambda d: 0.8 * w(min(max(d, a), b)), top, (0.4, 1.7)); P.append(Y.wedge(a + 0.4, b - 0.4, y, lambda d: W(y + 0.4)(d), seed + int(y * 3), 0.5, s0))
        for d in np.arange(a + 0.9, b - 0.8, 1.35):
            for s in (-1, 1):
                x = w(d) - 0.45; u = r.random()
                if x < 0.7 or u < 0.2: continue
                if kind == "engine": P.append(refine(box(0.5, r.uniform(0.7, 1.6), 0.9, g if u < 0.6 else n_), 1.2).T(s * x, y, zd(d)))
                elif u < 0.45: P.append(valves(r, C, 7, 1.2, 1.7).R(0, -s * P2, 0).T(s * x, y + 0.1, zd(d)))
                elif u < 0.72: P.append(keep([refine(box(0.62, 1.55, 1.15, n_), 1), box(0.3, 0.05, 1.1, g).T(-0.4, 0.8, 0), box(0.02, 0.4, 0.9, bl).T(-0.32, 1.0, 0)] + [cyl(0.05, 0.05, 0.03, C["brass"], seg=8).R(0, 0, P2).T(-0.32, 0.92, q) for q in (-0.3, 0.0, 0.3)]).R(0, 0 if s > 0 else math.pi, 0).T(s * x, y, zd(d)))
                else: P += [refine(cyl(0.3, 0.3, 1.4, g, seg=12), 1).T(s * x, y, zd(d)), tube([(s * x, y + 1.3, zd(d)), (s * x, top, zd(d))], 0.06, bl, seg=5)]
    if kind == "torpedo":
        for i in range(tubes): x, y = (0.62, -0.62)[i % 2] * (1.25 if (i // 2) == 1 else 1), Y.R + (0.95, 0.0, -0.95)[i // 2]; P += [refine(lathe([(0.32, a + 0 - a), (0.32, 3.4)], g, seg=16, axis="z"), 1.3).T(x, y, zd(a + 3.6)), lathe([(0.3, 0.6), (0.34, 0.0), (0.42, 0), (0.42, -0.13), (0.35, -0.22), (0.12, -0.32), (0, -0.32)], C["brass"], seg=16, axis="z").T(x, y, zd(a + 3.6)), lathe([(0.17, -0.02), (0.2, 0), (0.17, 0.02)], bl, seg=12, axis="z").T(x, y, zd(a + 3.6) - 0.45)]
        P += Y.wallat(a + 3.2, [], seed + 40, n_, rot=0.0) + [refine(box(0.1, 0.16, ln - 4.5, g), 1.6).T(e * 0.5, Y.R - 1.9 + q, zd((a + b) / 2 + 2)) for e in (-1, 1) for q in (0, 1.6)] + [refine(lathe([(0, 2.9), (0.17, 2.85), (0.25, 2.5), (0.266, 2.1), (0.266, -2.0), (0.12, -2.75), (0, -2.8)], C["iron"], seg=14, axis="z"), 1.6).T(e * 1.05, Y.R - 1.45 + q, zd(a + 8.0)) for e, q in ((1, 0), (-1, 0), (1, 1.6))]
    if kind == "engine": P += [turbines(C, 2.4 * k, 2.9 * k, min(8.0, ln * 0.6)).T(e * 1.45 * k, ys[0] + 0.05, zd(a + ln * 0.42)) for e in (-1, 1)] + [refine(tube([(0, Y.R, zd(a + ln * 0.6)), (0, Y.R, zd(b))], 0.3, g, seg=12), 1.6)]
    if kind == "operations": P += [refine(cyl(0.24, 0.24, 2 * Y.R - ys[-1] - 0.4, g, seg=12), 1.2).T(e, ys[-1], zd(a + ln * 0.5 + q)) for e, q in ((0.35, 0.0), (-0.35, 0.9))]
    m = keep(P); return parted(m, Y.L, ends, rough=1.3, seed=seed) if ends else m


# ── Lying on the bottom ──────────────────────────────────────────────────────
def pinch(Y, d, reach, sx, sy, tw=0.0, cy=None):
    """Flattens a hull towards d within `reach`: factors for x and y there."""
    def f(v):
        k = np.exp(-((Y.L / 2 - v[:, 2] - d) / reach) ** 2)[:, None]; c = Y.R if cy is None else cy; o = v.copy(); n = 1 + 0.5 * (fbm(o, 0.35, 5, 2)[:, None] - 0.5); o[:, :1] *= 1 - (1 - sx) * k * n; o[:, 1:2] = c + (o[:, 1:2] - c) * (1 - (1 - sy) * k * n); return o
    return f


def put(Y, d, roll, yaw, x, z, seed, trim=0.0, warp=0.14): q = Lay(Y.L, roll, yaw, d, seed, trim, warp); q.to = (x, z - Y.zd(d)); return q


def rim(cx, cz, yaw, rx, rz, h, seed):
    """The ooze thrown up round a trench."""
    m = grid(-rx * 1.6, rx * 1.6, -rz * 1.45, rz * 1.45, 34, 44, lambda X, Z: h * np.exp(-((np.sqrt((X / rx) ** 2 + (Z / rz) ** 2) - 1.0) / 0.2) ** 2) * (0.45 + 1.1 * fbm(np.stack([X, X * 0, Z], -1).reshape(-1, 3), 0.12, seed, 3).reshape(X.shape)), (0.5, 0.48, 0.44)); return m.R(0, yaw, 0).T(cx, 0, cz)


def panels(Y, r, n, a, b, area, seed, curve=True):
    """Pieces of the hull itself, curved, with their ring frames, scattered: area (x mean, x spread, z0, z1)."""
    P = []; C = Y.C
    for i in range(n):
        d = r.uniform(a, b); ln, t = r.uniform(1.8, 5.5), r.uniform(0.35, 0.95); t0 = r.uniform(0, 6.2); cut = lambda p, d=d, t=t, ln=ln, s=seed + i: np.maximum(np.abs(Y.dist(p) - d) - ln / 2, (np.abs(np.arctan2(p[:, 0], p[:, 1] - Y.R)) - t) * Y.R) + 1.6 * (fbm(p, 0.5, s, 3) - 0.5)
        dd = np.linspace(d - ln / 2 - 0.5, d + ln / 2 + 0.5, 6); th = np.linspace(-t - 0.12, t + 0.12, 9); D, T = np.meshgrid(dd, th, indexing="ij"); m = Mesh(np.stack([(Y.R * np.sin(T)).ravel(), (Y.R + Y.R * np.cos(T)).ravel(), Y.zd(D).ravel()], 1), [q for u in range(5) for w in range(8) for k in [u * 9 + w] for q in ((k, k + 1, k + 9), (k + 1, k + 10, k + 9))], C["hull"]); m = corrode(m, 0.03, seed + i, cell=1.6, fine=0.8, cut=cut, thick=0.06)
        if not len(m.f): continue
        ri = [tube([((Y.R - 0.16) * math.sin(q), Y.R + (Y.R - 0.16) * math.cos(q), Y.zd(e)) for q in np.linspace(-t * 0.8, t * 0.8, 6)], 0.07, C["black"], seg=4) for e in np.arange(d - ln / 2 + 0.6, d + ln / 2 - 0.4, 0.9)]; m = keep([m] + ri); m.v -= m.v.mean(0); crumple(m, 0.3, 0.3, seed + i); m.R(r.normal(0, 0.35) + (math.pi if r.random() < 0.4 else 0), r.uniform(0, 6.28), r.normal(0, 0.35)); m.T(r.normal(area[0], area[1]), -np.percentile(m.v[:, 1], 3) - 0.18, r.uniform(area[2], area[3])); P.append(m)
    return P


def debris(Y, r, area, plates=30, cells=120, pipes=40, seed=900):
    """Torn plate, frames, battery cells, piping, valves, flasks."""
    C = Y.C; x = lambda: r.normal(area[0], area[1]); z = lambda: r.uniform(area[2], area[3]); P = [refine(torn_plate(r.uniform(0.7, 2.8), r.uniform(0.6, 2.0), C[("hull", "deck", "grey")[i % 3]], seed + i, r.uniform(0.2, 0.9), 1), 1.3).R(r.normal(0, 0.3), r.uniform(0, 6.28), r.normal(0, 0.3)).T(x(), 0.12, z()) for i in range(plates)]
    P += [box(0.36, 0.55, 0.42, (0.17, 0.17, 0.18)).R(r.uniform(-1.5, 1.5), r.uniform(0, 6.28), r.uniform(-1.5, 1.5)).T(x(), 0.05, z()) for _ in range(cells)]
    for i in range(pipes): ln = r.uniform(1.5, 5.5); P.append(refine(tube([(0, 0.08, 0), (ln * 0.35, 0.08 + r.uniform(0, 0.5), ln * 0.15), (ln * 0.7, 0.1, ln * 0.1), (ln, 0.06, ln * r.uniform(-0.3, 0.3))], r.uniform(0.04, 0.15), C[("grey", "black", "copper")[i % 3]] if "copper" in C else C[("grey", "black", "brass")[i % 3]], seg=6), 1.6).R(0, r.uniform(0, 6.28), 0).T(x(), 0, z()))
    P += [bent_frame(r.uniform(2, 5), r.uniform(-1.2, 1.2), C["black"], seed + 300 + i).R(r.normal(0, 0.2), r.uniform(0, 6.28), 0).T(x(), 0.1, z()) for i in range(plates // 3)] + [refine(lathe([(0, 1.1), (0.2, 1.0), (0.3, 0.75), (0.3, -0.75), (0.2, -1.0), (0, -1.1)], C["grey"], seg=12, axis="z"), 1).R(r.normal(0, 0.15), r.uniform(0, 6.28), 0).T(x(), 0.18, z()) for _ in range(7)] + [keep([valves(r, C, 8, 1.3, 1.5)]).R(-P2 + r.normal(0, 0.2), r.uniform(0, 6.28), 0).T(x(), 0.12, z()) for _ in range(4)]
    return P


def report(out):
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out


def weathered(P):
    """The whole boat: joined, its paint a little uneven."""
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.1 * fbm(m.v, 0.08, 3)[:, None]), 0, 1); print("sailing", len(m.f)); return m


def nose_lines(Y, n, rows=(0.75, 1.55, 2.3), d0=2.35, w=0.6, h=0.14):
    """The doors of bow tubes, as marks on the skin."""
    return [both(Mesh(*skinpatch(Y, d0 + 0.15 * i, d0 + 0.15 * i + w, s * t - h, s * t + h, 0.012), Y.C["black"])) for s in (-1, 1) for i, t in enumerate(rows[:n])]
