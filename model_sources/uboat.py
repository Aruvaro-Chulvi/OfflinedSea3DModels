"""
Type VII U-boats: whole (mode(True)) or as wrecks. Used by Q32804_ship.py (U-352, Type VIIC) and Q571310_ship.py (U-85, Type VIIB).
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The boat after her published dimensions (67.1 or 66.5 m by 6.2, a pressure hull of 4.7 m) and photographs of the class; the arrangement inside after the general layout of the type. Drawn anew, not traced: the fittings
inside and the exact run of the outer plating are a reconstruction. War graves: nothing of the crews is shown.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, bar, corrode, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep, crumple
from subkit import Sub, ring, disc, foil, valves
from warkit import rifle, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, both, diesel, gun, screw
from yorktown_class import C_NEW as CN, C_OLD as CO

C_NEW, C_OLD = dict(CN), dict(CO); C_NEW.update(hull=(0.52, 0.55, 0.56), low=(0.24, 0.26, 0.28), sup=(0.5, 0.53, 0.54), deck=(0.25, 0.23, 0.2), grey=(0.36, 0.38, 0.39)); C_OLD.update(hull=(0.44, 0.42, 0.38), low=(0.42, 0.35, 0.29))
CY, WL = 2.75, 4.75


def build(L, name=""):
    """The lines of one boat."""
    k = L / 67.1; Y = Sub(L, 6.2, 5.8, WL, C_NEW, C_OLD, plate=5.0, rows=np.r_[0, np.linspace(0.6, 6.9, 13)]); Y.name_ = name
    Y.setup(lambda d: np.interp(np.asarray(d, float) / k, [8.4, 8.6, 9.2, 13, 19, 26, 43, 50, 56, 58.6, 59.2, 59.4], [0.05, 0.9, 1.4, 1.85, 2.2, 2.35, 2.35, 2.1, 1.6, 1.35, 0.9, 0.05]), lambda d: CY + 0.1 * np.clip((np.asarray(d, float) / k - 44) / 14, 0, 1)); Y.k = k
    dk = lambda d: 5.72 + 0.95 * np.clip(1 - np.asarray(d, float) / (24 * k), 0, 1) ** 1.6 - 1.15 * np.clip((np.asarray(d, float) / k - 42) / 25, 0, 1) ** 1.7; stem = lambda y: np.interp(np.asarray(y, float), [0, 0.7, 1.7, 3.0, 4.6, 6.7], [9.0, 5.4, 2.9, 1.5, 0.7, 0.0])
    keel = lambda d: 2.7 * np.clip((np.asarray(d, float) / k - 55) / 11.5, 0, 1) ** 1.3

    def outer(d, y=None):
        """Half width of the outer skin: the casing, the pressure hull where it is the skin, the saddle tanks, the free-flooding ends, the box keel."""
        d = np.asarray(d, float); y = np.asarray(4.0 if y is None else y, float); q = d / k; t = np.clip(q / 9, 0, 1); hd = dk(d); kl = keel(d); wc = 1.62 * np.sin(np.clip(q / 15, 0, 1) * P2) ** 0.8 * (1 - 0.86 * np.clip((q - 42) / 25, 0, 1) ** 1.4)
        ent = np.sin(np.clip((d - stem(y)) / 12, 0, 1) * P2) ** 0.75; run = np.sqrt(np.clip((67.1 - q) / 9.5, 0, 1)); mid = (hd + kl) / 2; h = np.maximum((hd - kl) / 2, 0.3); e = np.clip(1 - np.abs((y - mid) / h) ** 2.6, 0, 1) ** 0.6
        ends = np.where(q < 34, 1.5 * ent * (0.35 + 0.65 * e) * np.clip((y - 0) / 0.9, 0.25, 1) * np.clip((22 - q) / 9, 0, 1), 1.35 * run * e * np.clip((q - 50) / 9, 0, 1)); box_ = np.where((y < 0.75) & (q > 6), 0.42 * np.clip((q - 6) / 4, 0, 1) * np.clip((60 - q) / 3, 0, 1), 0)
        ca = np.where((y > CY + 0.6) & (y <= hd + 0.02), wc * np.clip(0.8 + 0.2 * (hd - y) / 1.5 + 0.12, 0, 1.12), 0) * np.where(q < 34, np.clip(ent * 1.1, 0, 1), 1); r = Y.r(d) + 0.08; ci = np.where(Y.r(d) > 0.3, np.sqrt(np.maximum(r * r - (y - Y.cy(d)) ** 2, 0)), 0)
        s = np.clip(1 - np.abs((q - 34.5) / 15.5) ** 3.5, 0, 1) ** 0.7; sad = 3.1 * s * np.clip(1 - np.abs((y - 2.7) / 2.15) ** 2.4, 0, 1) ** 0.55; return np.maximum.reduce([ends, box_, ca, ci, np.where(s > 0.02, sad, 0), np.full(np.broadcast(d, y).shape, 0.03)])
    O = Sub(L, 6.2, 5.8, WL, C_NEW, C_OLD, plate=4.6, rows=np.r_[0, np.linspace(0.6, 6.7, 15)], stem=stem); O.half = outer; O.keel = keel; O.top = lambda d: float(dk(d)); O.deck_at = dk; O.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.35)[:, None], O.C["low"], O.C["hull"]); Y.O, Y.dk, Y.stem, Y.keelO = O, dk, stem, keel; Y.BH = [q * k for q in (19.2, 27.2, 33.2, 40.0, 46.8)]
    return Y


def set_mode(Y, new): Y.mode(new); Y.O.mode(new); return Y


# ── Pieces ───────────────────────────────────────────────────────────────────
def deck_gun(Y): return gun(Y.C, 4.0, 0.075, 0.05, h=0.9)


def hatch(Y, d, r=0.42, up=0.35, lid=None):
    """A hatch on top of the pressure hull: its coaming, and on the whole boat the lid shut."""
    C = Y.C; y = float(Y.cy(d) + Y.r(d)); P = [lathe([(r + 0.07, -0.25), (r + 0.07, up), (r, up), (r, -0.25)], C["grey"], seg=18).T(0, y, Y.zd(d))]
    if Y.NEW: P.append(cyl(r + 0.1, r + 0.04, 0.12, C["grey"], seg=18).T(0, y + up, Y.zd(d)))
    return P


def bulwark(pts, y0, y1, flare, col, bend=0.62, inner=True):
    """The curved wall of the bridge: an outline [(x, d-offset z)], open or closed, from y0 to y1, splayed outwards at its rim."""
    p = np.array(pts, float); c = p.mean(0); hs = [(0, 0), (bend * 0.5, 0.0), (bend, 0.02), (bend + 0.03, 0.12), (bend + 0.07, 0.0), (0.93, flare * 0.5), (1.0, flare)]; v = []; n = len(p); t = np.gradient(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-9; o = np.stack([t[:, 1], -t[:, 0]], 1); o *= np.sign((o * (p - c)).sum())
    for h, f in hs: v += [(x + a * f, y0 + (y1 - y0) * h, z + b * f) for (x, z), (a, b) in zip(p, o)]
    f = [q for j in range(len(hs) - 1) for i in range(n - 1) for k in [j * n + i] for q in ((k, k + 1, k + n), (k + 1, k + n + 1, k + n))]; m = Mesh(v, f, col); q = m.v[m.f]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); m = m if (nn[:, 0] * (q.mean(1)[:, 0] - c[0]) + nn[:, 2] * (q.mean(1)[:, 2] - c[1])).sum() > 0 else Mesh(m.v, m.f[:, ::-1], m.c)
    return both(m) if inner else m


def tower(Y, bare=0.0, seed=9, flak=True):
    """The conning tower: the pressure-tight cylinder with its hatch and periscopes, and round it the bridge with its winter garden. bare: how much of the bridge's plating has gone."""
    C = Y.C; new = Y.NEW; k = Y.k; d0 = 30.6 * k; z = Y.zd(d0); y = 4.7; yb = 5.7; P = []; s, g = C["sup"], C["grey"]; ty = 7.35
    c = refine(cyl(1.0, 1.0, ty - y, s, seg=26, caps=False), 0.9).S(0.85, 1, 1.32).T(0, y, z); P.append(c if new else corrode(c, 0.05, seed, cell=1.4, fine=0.6)); lid = cyl(1.0, 0.9, 0.12, s, seg=26).S(0.85, 1, 1.32).T(0, ty, z); hz = z + 0.5
    P.append(lid if new else corrode(refine(lid, 0.6), 0.0, 5, cell=0.6, fine=0.3, cut=lambda p: 0.36 - np.hypot(p[:, 0], p[:, 2] - hz), thick=0.02)); P += [lathe([(0.45, 0), (0.45, 0.3), (0.38, 0.3), (0.38, 0)], g, seg=16).T(0, ty + 0.05, hz)] + ([cyl(0.47, 0.42, 0.1, g, seg=16).T(0, ty + 0.35, hz)] if new else [])
    # periscopes and what stands on the bridge
    P += [lathe([(0.3, -0.6), (0.26, 0.9), (0.17, 1.7), (0.16, 2.0)], g, seg=12).T(0, ty, z - 0.35), lathe([(0.24, -0.4), (0.2, 1.0), (0.14, 1.5)], g, seg=12).T(0, ty, z + 1.0), cyl(0.09, 0.05, 2.6 if new else 0.3, C["black"], seg=8).T(0, ty + 1.9, z - 0.35), cyl(0.28, 0.2, 0.9, g, seg=12).T(0, ty, z + 1.72), cyl(0.12, 0.12, 0.5, g, seg=8).T(0.45, ty, z + 0.6)]
    if new: P += [cyl(0.06, 0.05, 1.5, C["black"], seg=8).T(0, ty + 1.45, z + 1.0), lathe([(0.32, -0.02), (0.36, 0), (0.32, 0.02)], g, seg=16, axis="x").T(-0.75, ty + 1.15, z + 0.4), box(0.6, 0.16, 0.2, C["black"]).T(0, ty + 0.55, z + 0.55), refine(box(0.7, 0.35, 0.6, s), 1).T(0, ty, z - 1.3)]
    a = np.linspace(-0.72 * math.pi, 0.72 * math.pi, 27); out = [(1.22 * math.sin(t) * (1 if abs(t) < P2 else 0.985), 2.35 * math.cos(t) if math.cos(t) > 0 else 2.6 * math.cos(t)) for t in a]; w = bulwark([(x, z + q + 0.1) for x, q in out], yb - 0.35, 8.35, 0.12, s)
    if not new: rag = lambda p: (fbm(p, 0.7, seed + 3, 3) - 0.5) * 5 - 0.9 + 3.2 * bare - 1.3 * bare * sstep(6.9, 5.5, p[:, 1]); w = corrode(refine(w, 0.8), 0.08, seed + 1, cell=1.0, fine=0.5, cut=rag, thick=0.03)
    P.append(w); fl = Y.O.floor(d0 - 1.9, d0 + 5.8, ty + 0.02 - 0.12, lambda d: 1.05 if d < d0 + 1.9 else 1.05 + 0.35 * min(1, (d - d0 - 1.9) / 0.7) - 0.6 * max(0, d - d0 - 4.6) / 1.2, [(d0 - 1.2, d0 + 1.2, 0.8)], C["deck"], step=0.8)
    if not new: fl = corrode(fl, 0.1, seed + 2, cell=1.0, fine=0.5, cut=lambda p: (fbm(p, 0.6, seed + 5, 3) - 0.5) * 5 - 1 + 3.4 * bare, thick=0.03)
    P += [fl] if bare < 0.8 else []; P += [refine(cyl(0.2, 0.3, ty - yb + 0.1, g, seg=10), 1).T(0, yb - 0.1, z - 4.4)] + [tube([(e * 0.9, yb - 0.1, z - 3.6), (e * 1.2, ty - 0.1, z - 4.4)], 0.05, g, seg=5) for e in (-1, 1)]
    if bare < 0.8: P += Y.O.rail([(x, ty - 0.08, z + q) for x, q in ((1.1, -2.3), (1.4, -3.2), (1.35, -4.6), (0.75, -5.6), (-0.75, -5.6), (-1.35, -4.6), (-1.4, -3.2), (-1.1, -2.3))], 5 + seed, 0.0 if new else 0.5, post=1.1)
    if flak: P += [lathe([(0.4, 0), (0.4, 0.08), (0.14, 0.2), (0.1, 1.05)], g, seg=10).T(0, ty - 0.08, z - 4.4), rifle(C, 2.0, 0.02, 0.07, 0.35, seg=8).R(0, math.pi, 0).T(0, ty + 1.05, z - 4.4), box(0.3, 0.25, 0.4, C["black"]).T(0, ty + 0.9, z - 4.3)]
    return P


def tubes4(Y, seed=3, torp=True):
    """The four bow tubes with their doors, and what stands in them."""
    P = []; C = Y.C; k = Y.k
    for i, (x, y) in enumerate(((0.52, 3.15), (-0.52, 3.15), (0.52, 2.05), (-0.52, 2.05))):
        q = refine(lathe([(0.31, 0), (0.31, 6.6)], C["grey"], seg=16, axis="z"), 1.4).T(x, y, Y.zd(9.2 * k)); P += [q, lathe([(0.38, -0.08), (0.38, 0.08), (0.28, 0.08), (0.28, -0.6)], C["grey"], seg=16, axis="z").T(x, y, Y.zd(9.2 * k) + 6.6), lathe([(0, 0.05), (0.2, 0.0), (0.262, -0.35), (0.262, -1.6), (0, -1.6)], C["brass"] if i % 2 else C["black"], seg=14, axis="z").T(x, y, Y.zd(9.2 * k) + 6.1)] + [lathe([(0.31, -0.06), (0.4, -0.06), (0.4, 0.06), (0.31, 0.06)], C["black"], seg=14, axis="z").T(x, y, Y.zd(9.2 * k) + u) for u in (1.2, 2.9, 4.6)]
    return P


def skin(Y, cut=None, rot=0.05, seed=21):
    """The outer hull with its deck."""
    O, C = Y.O, Y.C; P = O.hull(0.02, Y.L - 0.02, rot, seed, cut=cut, cell=2.0, fine=0.8); wd = lambda d: O.W(d, float(Y.dk(d)) - 0.02); gone = (lambda p: cut(p, 1)) if cut else None
    m = O.floor(0.15, Y.L - 0.1, lambda d: float(Y.dk(d)), wd, (), C["deck"], step=1.2); P.append(m if Y.NEW else corrode(m, rot, seed + 5, cell=1.6, fine=0.7, cut=gone, thick=0.03))
    if Y.NEW:
        P += [bar((x, float(Y.dk(a)) + 0.012, Y.zd(a)), (x, float(Y.dk(b)) + 0.012, Y.zd(b)), 0.02, 0.035, C["black"], 2) for x in np.arange(-1.2, 1.21, 0.3) for a, b in zip(np.arange(12, 50, 3.0), np.arange(15, 53, 3.0)) if wd(a) > abs(x) + 0.1 and wd(b) > abs(x) + 0.1 and not (27.8 < b and a < 34.2)]
        P += [O.paint(d, d + 0.5, lambda q, y=y: float(Y.dk(q)) - y - 0.16, lambda q, y=y: float(Y.dk(q)) - y, s, C["black"], 0.012, 0.5) for s in (-1, 1) for y, a, b, st in ((0.3, 5, 60, 0.95), (0.62, 13, 24, 0.95), (0.62, 44, 56, 0.95)) for d in np.arange(a, b, st)]
        P += [O.paint(d, d + 0.35, 1.0, 1.35, s, C["black"], 0.012, 0.4) for s in (-1, 1) for d in np.arange(22, 48, 3.1)]
    return P


def stern(Y, gone=()):
    """Shafts, screws, twin rudders, the after planes. gone: any of 'pscrew', 'sscrew', 'prudder'."""
    C, k, zd = Y.C, Y.k, Y.zd; P = []; g = C["low"]; d = 61.0 * k
    for s, n in ((1, "p"), (-1, "s")):
        x = s * 1.22; P += [refine(tube([(s * 0.95, 1.95, zd(d - 8)), (x, 1.75, zd(d - 3)), (x, 1.72, zd(d + 0.5))], 0.13, g, seg=9), 1.6), refine(tube([(x, 1.75, zd(d - 0.6)), (s * 0.4, 2.6, zd(d - 0.9))], 0.12, g, seg=6), 1), refine(tube([(x, 1.75, zd(d - 0.6)), (s * 0.25, 1.1, zd(d - 0.9))], 0.12, g, seg=6), 1), lathe([(0.2, -0.5), (0.24, 0.3), (0.13, 0.6)], g, seg=10, axis="z").T(x, 1.73, zd(d))]
        if n + "screw" not in gone: P.append(screw(0.62, 3, C["brass"]).T(x, 1.72, zd(d + 0.75)))
        if n + "rudder" not in gone: P += [refine(foil(2.0, 1.35, 1.1, 0.16, g), 0.8).R(0, 0, P2).T(x, 0.75, zd(d + 1.55)), cyl(0.09, 0.09, 1.0, g, seg=7).T(x, 2.6, zd(d + 1.9))]
        P += [refine(foil(1.75, 1.55, 1.0, 0.17, g, 0.35), 0.8).S(s, 1, 1).T(s * 0.2, 1.62, zd(d + 3.3)) if s > 0 else flip(refine(foil(1.75, 1.55, 1.0, 0.17, g, 0.35), 0.8).S(-1, 1, 1)).T(-0.2, 1.62, zd(d + 3.3))]
    return P + [refine(box(0.22, 1.7, 0.5, g), 1).T(0, 0.75, zd(d + 3.0)), refine(tube([(0, 1.05, zd(d - 4)), (0, 1.0, zd(d + 3.2))], 0.12, g, seg=6), 1.4), lathe([(0.31, -0.5), (0.31, 0.6), (0.27, 0.6), (0.27, 0.0)], C["grey"], seg=14, axis="z").R(0, math.pi, 0).T(0, 3.05, zd(Y.L - 0.5))]


def flip(m): return Mesh(m.v, m.f[:, ::-1], m.c)


def planes(Y, gone=()):
    """The forward diving planes, with their guards."""
    P = []; zd = Y.zd; d = 5.6 * Y.k
    for s, n in ((1, "p"), (-1, "s")):
        x = Y.O.W(d, 2.3); f = refine(foil(1.5, 1.3, 0.95, 0.16, Y.C["low"], 0.25), 0.8)
        if n not in gone: P.append((f if s > 0 else flip(f.S(-1, 1, 1))).T(s * (x - 0.1), 2.25, zd(d)))
        P.append(refine(tube([(s * x, 2.3, zd(d - 1.9)), (s * (x + 1.6), 2.3, zd(d - 0.5)), (s * (x + 1.75), 2.3, zd(d + 0.5))], 0.07, Y.C["low"], seg=6), 1.2))
    return P


# ── Inside ───────────────────────────────────────────────────────────────────
def inside(Y, T, r, lie, torp=2):
    """Bow torpedo room, quarters, control room, galley, engines, motors. lie: -2 on her starboard side, -1 half over."""
    C, zd, k = Y.C, Y.zd, Y.k; g, n_, bl, wd = C["grey"], C["in"], C["black"], C["wood"]; P = []; F = lambda d: float(Y.cy(d)) - min(1.05, float(Y.r(d)) * 0.62); B = Y.BH; a, b = 9.0 * k, 58.9 * k; w = lambda d, y=0.0: Y.W(d, F(d) + y) - 0.08
    P += Y.ribs(10.5, b - 0.5, 1.15, deep=0.13, w=0.08)
    P.append(corrode(Y.floor(a + 0.6, b - 0.6, F, lambda d: w(d), [(28.6 * k, 29.6 * k, 0.4), (42 * k, 46 * k, 0.0)], C["iron"], step=1.2), 0.08, 81, cell=1.6, fine=0.7))
    for i, d in enumerate(B): P += Y.wallat(d, [(0.0 if i not in (0,) else 0.1, F(d) + 0.98, 0.36, 0.82)], 90 + i, n_)
    s0 = -1 if lie < 0 else 1; P.append(Y.wedge(a + 1, b - 1, F, lambda d: w(d, 0.45), 40, 0.62 if lie == -2 else 0.55, s0))
    P += Y.tubes(a + 2, b - 2, lambda d: float(Y.cy(d) + Y.r(d)) + 0.1, [q * s for q in (0.35, 0.8, 1.25) for s in (-1, 1)], 0.055, step=3.0) + Y.cables(r, 26, a + 3, b - 3, lambda d: 0.7 * Y.r(d), lambda d: float(Y.cy(d) + 0.72 * Y.r(d)), (0.3, 0.9))
    # the bow torpedo room: the breeches of the tubes, racks, bunks folded out, a loading rail
    for x, y in ((0.52, 3.15), (-0.52, 3.15), (0.52, 2.05), (-0.52, 2.05)): P += [lathe([(0.3, 0.9), (0.33, 0.0), (0.4, 0), (0.4, -0.12), (0.34, -0.2), (0.12, -0.3), (0, -0.3)], C["brass"], seg=16, axis="z").T(x, y, zd(9.9 * k)), lathe([(0.16, -0.02), (0.19, 0), (0.16, 0.02)], bl, seg=12, axis="z").T(x, y, zd(9.9 * k) - 0.42)]
    P += [refine(box(0.09, 0.14, 7.0, g), 1.6).T(e * 0.35, F(14) + 2.75, zd(14.6 * k)) for e in (-1, 1)]
    for i in range(torp): s = (1, -1)[i % 2]; P.append(refine(lathe([(0, 3.35), (0.16, 3.3), (0.25, 2.9), (0.266, 2.5), (0.266, -2.3), (0.12, -3.2), (0, -3.25)], C["iron"], seg=14, axis="z"), 1.6).T(s * 0.95, F(14.6) + 0.42, zd(15.0 * k)))
    bunk = lambda: keep([box(0.62, 0.05, 1.85, g), box(0.62, 0.1, 0.05, bl).T(0, 0, 0.92), box(0.62, 0.1, 0.05, bl).T(0, 0, -0.92)] + [box(0.03, 0.22, 1.85, g).T(e * 0.31, 0, 0) for e in (-1,)] + [tube([(0.3, 0.02, q), (0.3, 0.75, q)], 0.012, bl, seg=4) for q in (-0.8, 0.8)])
    for u, v in ((11.6, 18.6), (19.6, 26.6), (33.6, 37.0), ):
        for d in np.arange(u * k + 1.1, v * k - 0.8, 2.05):
            for s in (-1, 1):
                for h in (1.05, 1.8):
                    x = min(w(d - 1, h), w(d + 1, h)) - 0.36
                    if x > 0.75 and r.random() < 0.8: P.append(bunk().R(0, 0 if s < 0 else math.pi, r.normal(0, 0.03) + (0 if r.random() < 0.8 else -s * 0.5)).T(s * x, F(d) + h, zd(d)))
    P += [refine(box(0.05, 1.9, 1.7, wd), 1).T(e * 0.62, F(22), zd(d * k)) for e in (-1, 1) for d in (20.6, 23.4, 26.0)] + [box(0.7, 0.05, 1.3, wd).T(1.1, F(24) + 0.75, zd(24.8 * k))]
    # the control room: periscope wells, valves, wheels, the table
    m = (B[1] + B[2]) / 2; f = F(m)
    P += [cyl(0.2, 0.2, 4.7 - f + 0.3, g, seg=14).T(0, f, zd(30.95 * k)), cyl(0.15, 0.15, 4.7 - f + 0.2, g, seg=12).T(0, f, zd(29.55 * k)), refine(box(0.8, 0.85, 1.2, g), 1).T(-1.05, f, zd(30.4 * k)), tube([(0.3, f, zd(30.2 * k)), (0.3, 5.0, zd(30.2 * k))], 0.03, bl, seg=5), tube([(0.65, f, zd(30.2 * k)), (0.65, 5.0, zd(30.2 * k))], 0.03, bl, seg=5)] + [box(0.35, 0.03, 0.04, bl).T(0.475, f + 0.3 * i, zd(30.2 * k)) for i in range(1, 11)]
    for s in (-1, 1): P += [valves(r, C, 16, 2.4, 1.7).R(0, -s * P2, 0).T(s * (w(m, 0.8) - 0.28), f + 0.35, zd(m + q)) for q in (-1.5, 1.35)]
    P += [valves(r, C, 7, 1.0, 1.6).R(0, math.pi, 0).T(e * 1.1, f + 0.3, zd(B[1] + 0.25)) for e in (-1, 1)] + [lathe([(0.24, -0.02), (0.28, 0), (0.24, 0.02)], bl, seg=14, axis="x").T(e * 0.9, f + 0.95, zd(28.4 * k)) for e in (-1, 1)]
    # galley, engines, motors, after tube
    P += [refine(box(0.6, 0.9, 1.0, g), 1).T(1.35, F(38.4), zd(38.6 * k)), box(0.55, 0.85, 0.8, n_).T(-1.35, F(38.4), zd(38.4 * k))]
    ln = 6.0 * k; P += [diesel(6, 2.05, ln, C, 0.85).S(s, 1, 1).T(s * 1.12, F(43) - 0.25, zd(B[3] + 0.4)) if s > 0 else flip(diesel(6, 2.05, ln, C, 0.85).S(-1, 1, 1)).T(-1.12, F(43) - 0.25, zd(B[3] + 0.4)) for s in (-1, 1)]
    P += [refine(cyl(0.58, 0.58, 2.1, g, seg=18), 1).R(-P2, 0, 0).T(s * 0.95, F(49) + 0.4, zd(47.6 * k)) for s in (-1, 1)] + [refine(box(0.35, 1.5, 2.2, n_), 1).T(s * (w(49, 1.4) - 0.3), F(49) + 0.9, zd(48.8 * k)) for s in (-1, 1)] + [lathe([(0.3, 0.6), (0.33, 0.0), (0.4, 0), (0.4, 0.12), (0.3, 0.25), (0, 0.3)], C["brass"], seg=16, axis="z").T(0, 3.05, zd(57.4 * k)), refine(lathe([(0.29, 0), (0.29, 2.0)], g, seg=14, axis="z"), 1).T(0, 3.05, zd(59.3 * k))]
    P += [refine(tube([(s * 0.95, F(49) + 0.4, zd(49.6 * k)), (s * 1.0, 2.0, zd(56 * k))], 0.1, g, seg=8), 1.6) for s in (-1, 1)]
    P += [refine(box(r.uniform(0.4, 1.3), 0.05, r.uniform(0.2, 0.7), (wd, g, n_)[i % 3]), 1).R(r.normal(0, 0.2), r.uniform(0, 6), s0 * 0.75 + r.normal(0, 0.2)).T(s0 * (w(d, 0.4) - r.uniform(0.35, 0.9)), F(d) + r.uniform(0.35, 0.8), zd(d)) for i, d in enumerate(r.uniform(a + 2, b - 3, 34))]
    return P


# ── The whole boat ───────────────────────────────────────────────────────────
def sail(Y, K):
    set_mode(Y, True); C, zd, k = Y.C, Y.zd, Y.k; P = skin(Y); P = Y.waterline(P[:2], WL - 0.35) + P[2:] if False else P; P += [Y.O.transom(9)] + tower(Y) + stern(Y) + planes(Y); y = lambda d: float(Y.dk(d))
    P += [deck_gun(Y).T(0, y(24.2 * k), zd(24.2 * k))] + [box(0.5, 0.45, 0.5, C["grey"]).T(0.0, y(d), zd(d)) for d in (26.6 * k, 36.8 * k)] + [cyl(0.2, 0.26, 0.4, C["grey"], seg=12).T(0, y(9 * k), zd(9 * k))]
    P += [tube([(0, y(0.8) + 0.05, zd(0.8)), (0, 9.2, zd(28.6 * k))], 0.012, C["black"], seg=3), tube([(0.9, 8.2, zd(33.4 * k)), (0.3, y(64 * k), zd(64 * k))], 0.012, C["black"], seg=3), tube([(-0.9, 8.2, zd(33.4 * k)), (-0.3, y(64 * k), zd(64 * k))], 0.012, C["black"], seg=3)]
    P += [q for s in (-1, 1) for d in (5.5, 12.0, 20.0, 41.0, 50.0, 58.0) for q in [box(0.12, 0.2, 0.5, C["grey"]).T(s * (Y.O.W(d, y(d) - 0.05) - 0.2), y(d), zd(d))]] + [Y.O.paint(3.0, 4.6, 3.4, 3.9, s, C["black"], 0.03, 0.5) for s in (-1, 1)]
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); print("sailing", len(m.f)); return m, []


# ── The wreck ────────────────────────────────────────────────────────────────
HATCH = (15.6, 21.6, 38.6, 41.2, 54.0)


def wreck_hull(Y, holes=(), casing=0.35, ends=0.3, saddles=0.25, seed=5, gone=(), pgone=(), gunpos=None, bare=0.7):
    """What is left: casing/ends/saddles 0…1 = how much of that plating is still there; holes in the pressure hull [(d, angle from the top to port, half length, half width)]."""
    C, zd, k = Y.C, Y.zd, Y.k; O = Y.O
    def eat(p, s):
        d = Y.dist(p); q = d / k; n = fbm(p, 0.35, seed, 3) - 0.5; f = fbm(p, 1.1, seed + 1, 2) - 0.5; up = sstep(CY + 0.9, CY + 2.0, p[:, 1]); en = np.maximum(sstep(12, 8, q), sstep(56, 60, q)); sa = (np.abs(p[:, 0]) > Y.r(d) + 0.16) & (q > 18) & (q < 51) & (p[:, 1] < 4.7)
        keep_ = np.where(en > 0.5, ends, np.where(sa, saddles + 0.35 * sstep(3.3, 1.2, p[:, 1]), np.where(up > 0.5, casing, -0.6 + 1.7 * sstep(1.1, 0.6, p[:, 1])))); keep_ = np.where((en > 0.5) & (p[:, 1] < 1.3 + 0.0 * q), np.maximum(keep_, 0.6), keep_); return (0.5 - keep_) * 3.4 + 6.5 * n + 1.6 * f
    P = skin(Y, eat, 0.06, 21)
    def breach(p):
        d = Y.dist(p); an = np.arctan2(p[:, 0], p[:, 1] - Y.cy(d)); g = [np.full(len(p), -3.0)] + [0.5 - np.hypot(p[:, 0], d - h * k) if False else np.where(p[:, 1] > Y.cy(d), 0.44 - np.hypot(p[:, 0], d - h * k), -3) for h in HATCH] + [np.where(p[:, 1] > Y.cy(d) + 1, 0.4 - np.hypot(p[:, 0], (d - 30.1 * k)), -3)]
        return np.max(g + [(1 - np.hypot((d - a * k) / u, (an - t) * Y.r(d) / v) + 1.0 * (fbm(p, 0.9, 61, 3) - 0.5)) * 1.2 for a, t, u, v in holes], 0)
    P.append(ring(zd, Y.round_(0.02), 8.42 * k, 59.38 * k, C["low"], 31, False, n=36, step=1.15, rot=0.02, cut=breach, plate=5.2, rows=9, cell=1.7, fine=0.6, at=[8.6 * k, 9.2 * k, 58.6 * k, 59.2 * k]))
    for h in HATCH: P += hatch(Y, h * k, up=0.3 + (0.25 if h in (15.6, 54.0) else 0))
    # what held the casing: the ribs, the stringer along the deck's edge, the stem and the keel
    r = np.random.default_rng(seed)
    for d in np.r_[np.arange(2.2, 8.4, 0.85), np.arange(9.4, 27, 1.15), np.arange(35.5, 59, 1.15), np.arange(59.8, 66, 0.9)] * k:
        for s in (-1, 1):
            if r.random() < 0.22: continue
            lo = max(float(Y.keelO(d)) + 0.1, 0.5) if d < 8.4 * k or d > 59.4 * k else float(Y.cy(d)) + 0.83 * float(Y.r(d)); hi = float(Y.dk(d)) - 0.03; hi = hi if r.random() < 0.6 else lo + (hi - lo) * r.uniform(0.35, 0.85); ys = np.linspace(lo, hi, 6); P.append(tube([(s * max(O.W(d, q) - 0.06, 0.03), q, zd(d)) for q in ys], 0.035, C["black"], seg=4))
            if hi > float(Y.dk(d)) - 0.1 and s > 0: P.append(bar((-O.W(d, hi) + 0.05, hi, zd(d)), (O.W(d, hi) - 0.05, hi, zd(d)), 0.05, 0.07, C["black"], 2))
    ys = np.linspace(0.55, float(Y.dk(0.1)), 9); P.append(refine(tube([(0, y, zd(float(Y.stem(y)) + 0.05)) for y in ys], 0.09, C["low"], seg=7), 0.9)); P.append(refine(box(0.75, 0.6, 50 * k, C["low"]), 1.6).T(0, 0.02, zd(34 * k)))
    P += tubes4(Y) + stern(Y, gone) + planes(Y, pgone) + tower(Y, bare, flak=False)
    # on the pressure hull under the deck: pipes, air flasks, the brackets of the spare torpedoes, exhaust boxes, capstan and windlass
    y = lambda d: float(Y.cy(d) + Y.r(d)); P += [refine(tube([(x, y(d) - 0.12 - 0.5 * abs(x) ** 2 * 0.25 + 0.12, zd(d)) for d in np.arange(a * k, b * k, 2.0)], q, C["grey"], seg=6), 1.6) for x, a, b, q in ((0.75, 11, 28, 0.06), (-0.8, 12, 28, 0.05), (0.7, 35, 57, 0.09), (-0.6, 35, 55, 0.05))]
    P += [refine(lathe([(0, 1.7), (0.17, 1.6), (0.23, 1.4), (0.23, -1.4), (0.17, -1.6), (0, -1.7)], C["grey"], seg=12, axis="z"), 1.2).T(x, y(d * k) + 0.12, zd(d * k)) for x, d in ((-0.45, 19.0), (0.4, 44.5), (-0.5, 46.0))] + [lathe([(0.36, -0.06), (0.42, -0.06), (0.42, 0.06), (0.36, 0.06)], C["black"], seg=14, axis="z").T(e, y(d * k) + 0.32, zd(d * k)) for e, d in ((0.0, 12.0), (0.0, 13.6), (0.0, 48.0), (0.0, 50.0), (0.0, 51.8))]
    P += [refine(box(0.6, 0.5, 1.5, C["grey"]), 1).T(e * 0.62, y(47.4 * k) - 0.12, zd(47.4 * k)) for e in (-1, 1)] + [lathe([(0.34, 0), (0.34, 0.1), (0.2, 0.2), (0.18, 0.55), (0.28, 0.62), (0.28, 0.74), (0, 0.76)], C["grey"], seg=14).T(0, 4.95, zd(5.2)), refine(box(0.8, 0.35, 0.9, C["grey"]), 1).T(0, 4.6, zd(5.2))] + [refine(tube([(e * 0.35, y(39.8 * k) - 0.2, zd(39.8 * k)), (e * 0.4, 5.5, zd(39 * k)), (e * 0.5, 6.4, zd(35.5 * k))], 0.2, C["grey"], seg=9), 1.2) for e in (-1, 1)]
    P += [lathe([(0.75, -0.6), (0.7, 0.0), (0.5, 0.16), (0.5, 0.24)], C["grey"], seg=16).T(0, float(Y.dk(24.2 * k)) - 0.02, zd(24.2 * k))] + ([deck_gun(Y).R(*gunpos).T(0, float(Y.dk(24.2 * k)) + 0.2, zd(24.2 * k))] if gunpos else [])
    return P
