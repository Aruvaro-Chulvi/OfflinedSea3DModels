"""
The Carnatic, whole and under sail (mode(True)) or as the wreck: two halves on their port side, the ribs open, and what is left between them.
Used by Q1043906_carnatic.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

After the painting of the ship at sea (black hull, clipper bow, funnel well aft, two raked masts with square sails) and the descriptions and
drawing of the wreck by the CDWS. Ship coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import wall
from yardkit import Yard, Lay, keep, both, engine, screw

L, B, MD, WL = 91.0, 11.6, 8.3, 5.6
LD = 5.7                                                             # the lower deck
A0, A1 = 31.0, 60.0                                                  # where the bow half ends and the stern half begins
FN, FM, MM = 56.0, 32.5, 69.0                                        # funnel, foremast, mainmast
HATCH = [(14.0, 18.5, 1.6), (37.0, 41.5, 1.8), (63.0, 66.0, 1.5), (73.0, 77.0, 1.3)]
C_NEW = dict(hull=(0.055, 0.055, 0.06), low=(0.33, 0.17, 0.11), deck=(0.52, 0.42, 0.29), sup=(0.72, 0.58, 0.38), buff=(0.52, 0.36, 0.2), black=(0.05, 0.05, 0.055), grey=(0.36, 0.36, 0.35), wood=(0.45, 0.3, 0.17), fun=(0.06, 0.06, 0.065), gold=(0.78, 0.62, 0.25), white=(0.86, 0.84, 0.78), brass=(0.6, 0.48, 0.22), sail=(0.86, 0.8, 0.66))
C_OLD = dict(hull=(0.47, 0.42, 0.34), low=(0.42, 0.33, 0.25), deck=(0.36, 0.29, 0.21), sup=(0.44, 0.38, 0.3), buff=(0.4, 0.33, 0.25), black=(0.42, 0.34, 0.26), grey=(0.46, 0.4, 0.32), wood=(0.33, 0.25, 0.17), fun=(0.3, 0.27, 0.24), gold=(0.42, 0.36, 0.24), white=(0.5, 0.46, 0.38), brass=(0.36, 0.33, 0.24), sail=(0.6, 0.55, 0.45))
Y = Yard(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 2, 4, 6, 8, 10, 11.5], [8.2, 6.4, 5.2, 4.1, 2.6, 0.7, 0.0]), rise=(0.86, 0.985, 6.6), sheer=(1.7, 0.9), ent=(38, 26), entp=(1.2, 0.8), enty=(2.0, 10.5),
         run=(0.58, 2.1, 0.42, 0.42), runy=(4.2, 9.0), bilge=(6.2, 2.0), full=(1.5, 2.6), end=1.1, rows=[0, 1.3, 2.6, 3.9, 5.2, 6.5, 7.8, 9.0, 10.2, 11.6], plate=5.0)
Y.top = lambda d: float(Y.deck_at(d)) + 1.05
C, S, W, zd, dist, F, Z = Y.C, Y, Y.W, Y.zd, Y.dist, Y.F, Y.Z
md = lambda d: float(Y.deck_at(d))
ld = lambda d: LD + 0.75 * (md(d) - MD)


def grid(a, b, y, holes, deep, seed, r, strap=False):
    """What is left of a deck: iron beams, the stringers along the sides and the hatches, the diagonal straps; a few planks."""
    P = Y.beams(a, b, y, 1.12, deep, 0.13, holes, col=C["black"], n=3)
    for s in (-1, 1):
        for off, w in ((0.42, 0.75),):                                                                    # the stringer plate at the side
            ds = np.linspace(a, b, max(3, int((b - a) / 1.6))); x = np.array([W(d, y(d)) - 0.03 for d in ds]); u = np.array([y(d) for d in ds]); n = len(ds)
            v = np.vstack([np.c_[s * x, u, zd(ds)], np.c_[s * np.maximum(x - w, 0.03), u, zd(ds)]]); i = np.arange(n - 1); f = np.vstack([np.stack([i, i + 1, n + i], 1), np.stack([i + 1, n + i + 1, n + i], 1)])
            P.append(corrode(Mesh(v, f if s > 0 else f[:, ::-1], C["black"]), 0.16, seed + s, cell=1.3, fine=0.7, thick=0.04))
        P.append(bar((s * 1.75, y(a) - 0.01, zd(a)), (s * 1.75, y(b) - 0.01, zd(b)), 0.2, 0.3, C["black"], int((b - a) / 2)) if W(a, y(a)) > 1.9 and W(b, y(b)) > 1.9 else None)
        if strap:                                                                                          # crossed tie plates
            for k in np.arange(a + 1, b - 9, 9.5): P.append(bar((s * (W(k, y(k)) - 0.4), y(k) + 0.03, zd(k)), (-s * (W(k + 9, y(k + 9)) - 0.4), y(k + 9) + 0.03, zd(k + 9)), 0.03, 0.32, C["black"], 6))
    for _ in range(int((b - a) * 0.5)):
        d = r.uniform(a + 1, b - 4); x = r.uniform(-0.85, 0.85) * W(d, y(d)); ln = r.uniform(1.6, 3.6)
        if any(q[0] - ln < d < q[1] and abs(x) < q[2] + 0.2 for q in holes) or abs(x) > W(d + ln, y(d + ln)) - 0.3: continue
        P.append(F(box(0.2, 0.07, ln, C["wood"])).T(x, y(d + ln / 2) - 0.02, zd(d + ln / 2)))
    return P


def ribs(a, b, step=0.62, y1=None):
    return S.frames(a, b, lambda d: float(Y.keel(d)) + 0.25, y1 or (lambda d: md(d) + 0.9), step, C["black"], 0.2)


def davits(T, ds):
    return [F(tube([(s * (W(d, md(d)) - 0.1), md(d) - 0.1, zd(d)), (s * (W(d, md(d)) + 0.02), md(d) + 1.7, zd(d)), (s * (W(d, md(d)) + 0.45), md(d) + 2.55, zd(d)), (s * (W(d, md(d)) + 1.15), md(d) + 2.75, zd(d))], 0.075, C["grey"], seg=6), 1.2) for s in (-1, 1) for d in ds]


def planking(a, b, rot, seed, cut):
    """The skin of the wreck: whole towards the keel, more and more open towards the deck, where the planks went first."""
    return Y.hull(a, b, rot, seed, cut=cut, cell=2.2, fine=0.95, where=lambda p: 0.35 + 1.05 * sstep(3.0, 8.0, p[:, 1]) * (0.55 + 0.9 * fbm(p, 0.09, seed + 5, 2)))


def bow(T, r):
    P = []; jag = lambda p: dist(p) - A0 + 5.5 * (fbm(p, 0.3, 5, 3) - 0.5)
    P += planking(0.02, A0 + 4, 0.52, 21, lambda p, s: jag(p)); P += ribs(4.2, A0 - 1.6)
    P += grid(3.0, A0 - 0.6, md, HATCH[:1], 0.26, 31, r, True)
    P += fore_fittings(T); P += davits(T, (22.0, 27.5)); P += Y.coaming(*HATCH[0][:2], HATCH[0][2], md(16), 0.7)
    return P


def fore_fittings(T):
    """The iron ring of the bowsprit, the bracket of the figurehead, windlass, catheads."""
    y = md(0.5); P = [F(lathe([(0.52, -0.35), (0.62, -0.35), (0.62, 0.35), (0.52, 0.35), (0.52, -0.35)], C["black"], seg=16, axis="z")).R(-0.28, 0, 0).T(0, y + 0.75, zd(0.55))]
    P += [tube([(0, 5.8, zd(4.2)), (0, 7.4, zd(1.9)), (0, 9.0, zd(-0.2)), (0, 9.9, zd(-0.9))], 0.13, C["black"], seg=7), tube([(0, 8.6, zd(2.2)), (0, 9.3, zd(-0.4))], 0.09, C["black"], seg=6)]
    P += [F(box(0.24, 0.26, 1.7, C["wood"] if Y.NEW else C["black"])).R(0, s * 1.15, 0).T(s * (W(5.5, md(5)) + 0.35), md(5.5) + 0.75, zd(5.5)) for s in (-1, 1)]
    T.put("windlass", 8.4, 0.0, md(8.4), 0.0, s=0.72)
    for s in (-1, 1): T.put("bitts", 11.0, s * (W(11, md(11)) - 0.7), md(11), 0.0, s=0.7)
    return P


def stern_end():
    """The counter with its row of seven square windows."""
    y0, y1 = 6.62, md(L) + 1.0; n = 7; wy = 8.05; d = L - 0.98; out = lambda x, y: L - 0.02 - 0.9 * (abs(x) / max(W(d, y), 0.1)) ** 2
    xs = sorted({round(q, 3) for k in range(n) for q in [(k - 3) * 0.82 - 0.29, (k - 3) * 0.82 + 0.29]} | {-9.0, 9.0}); ys = [y0, 7.2, wy - 0.33, wy + 0.33, 9.1, 9.7, y1]; v, f = [], []
    for y in ys:
        h = W(d, y)
        for x in xs: x = float(np.clip(x, -h, h)); v.append((x, y, zd(out(x, y))))
    m = len(xs)
    for i in range(len(ys) - 1):
        for j in range(m - 1):
            if i == 2 and j % 2 == 1 and 0 < j < m - 1: continue
            q = i * m + j; f += [(q, q + m, q + 1), (q + 1, q + m, q + m + 1)]
    P = [F(Mesh(v, f, C["hull"]), 0.9)]
    for k in range(n):
        x = (k - 3) * 0.82; z = zd(out(x, wy)) - 0.02
        P += [box(0.72, 0.07, 0.09, C["gold"]).T(x, wy + e - 0.035, z) for e in (-0.36, 0.36)] + [box(0.07, 0.72, 0.09, C["gold"]).T(x + e, wy - 0.36, z) for e in (-0.33, 0.33)]
        if Y.NEW: P += [box(0.6, 0.66, 0.03, (0.1, 0.1, 0.09)).T(x, wy - 0.33, z + 0.02), box(0.03, 0.66, 0.05, C["white"]).T(x, wy - 0.33, z), box(0.6, 0.03, 0.05, C["white"]).T(x, wy, z)]
    return P


def stern(T, r):
    P = []; jag = lambda p: A1 - dist(p) + 5.5 * (fbm(p, 0.3, 6, 3) - 0.5)
    P += planking(A1 - 4, L - 1.0, 0.5, 41, lambda p, s: jag(p)); P += ribs(A1 + 1.4, 88.6)
    P += grid(A1 + 0.8, L - 1.6, md, HATCH[2:], 0.26, 51, r, True); P += stern_end()
    P += davits(T, (62.0, 67.5, 79.0, 83.5)); P += Y.coaming(*HATCH[3][:2], HATCH[3][2], md(75), 0.8)
    T.put("skylight", 81.0, 0.0, md(81), 0.0, s=0.62); T.put("capstan", 86.8, 0.0, md(86.8), 0.0, s=0.7)
    for s in (-1, 1): T.put("bitts", 85.4, s * (W(85.4, md(85)) - 0.65), md(85.4), 0.0, s=0.7)
    P += [F(box(0.42, 6.4, 0.55, C["black"])).T(0, 0.2, zd(80.4)), F(box(0.42, 6.8, 0.5, C["black"])).T(0, 0.2, zd(84.6)), F(box(0.45, 0.45, 5.0, C["black"])).T(0, 0.0, zd(82.6))]                # the two posts and the sole between them
    return P


def inside(T, r):
    """What can be explored: the lower deck's beams, pillars, the shaft in the run, silt and planks along the port side."""
    P = []; k0 = C["black"]
    for a, b, h in ((4.6, A0 - 1.6, HATCH[:1]), (A1 + 1.6, 88.0, HATCH[2:])):
        P += grid(a, b, ld, h, 0.22, 71 + int(a), r); hw = lambda d: W(d, 1.2) - 0.05
        P.append(corrode(S.floor(a + 2, min(b, 82.5), lambda d: 0.95, lambda d: max(0.05, W(d, 1.0) - 0.05), [], C["low"]), 0.3, 80 + int(a), cell=1.8, fine=0.9))
        for d in np.arange(a + 2.2, b - 1, 2.24):                                                       # pillars under both decks
            if any(q[0] < d < q[1] for q in h): continue
            if d < 82: P.append(F(cyl(0.06, 0.06, ld(d) - 1.0, k0, seg=6), 1.6).T(0.3, 0.95, zd(d)))
            if r.random() < 0.75: P.append(F(cyl(0.05, 0.05, md(d) - ld(d) - 0.05, k0, seg=6), 1.6).T(0.3, ld(d), zd(d)))
        w = lambda d: W(d, ld(d) + 0.4) - 0.12
        P.append(Y.wedge(a + 0.6, b - 0.4, ld, w, 90 + int(a), 1.0)); P.append(Y.wedge(a + 3, min(b, 81), 1.0, lambda d: W(d, 2.6) - 0.15, 93 + int(a), 1.4))
        for _ in range(26):                                                                              # planks and plates that ended on the low side
            d = r.uniform(a + 1.5, b - 1.5); y = ld(d) + r.uniform(0.3, 1.9) if r.random() < 0.55 else r.uniform(2.2, 4.9); m = box(r.uniform(0.15, 0.6), 0.05, r.uniform(1.0, 3.0), (C["wood"], C["wood"], k0)[r.integers(3)]).R(r.normal(0, 0.06), r.uniform(-0.7, 0.7), 0)
            P.append(m.R(0, 0, math.pi / 2).T(W(d, y) - r.uniform(0.3, 0.75), y, zd(d)))
    for d in (17.0, 73.5, 80.2): P.append(corrode(S.cross(d, 0.9 + float(Y.keel(d)), ld(d), [(-1.4, 1.2, 1.6, 4.6)], k0), 0.42, 96 + int(d), fine=0.8, cell=1.4))          # what stands of the bulkheads
    P += [cyl(0.17, 0.17, 19.6, C["grey"], seg=9).R(math.pi / 2, 0, 0).T(0, 2.55, zd(70.8))] + [F(box(0.7, 1.5, 0.5, k0)).T(0, 0.95, zd(d)) for d in (64.0, 69.0, 74.0)]
    for _ in range(9):                                                                                   # wine in the after hold
        d = r.uniform(66, 79); T.put("wine", d, W(d, 3.2) - 1.0, 2.6 + r.uniform(-0.6, 0.8), r.uniform(0, 6), rz=math.pi / 2 + r.normal(0, 0.2))
    return P


def middle(T, r):
    """Between the halves: her port side flat on the sand with its ribs, and the engine and the boilers fallen on it (their places are guesses)."""
    P = []; side = Y.hull(A0 - 3, A1 + 3, 0.62, 61, cut=lambda p, s: np.maximum(A0 - 2 - dist(p), dist(p) - A1 - 2) + 4 * (fbm(p, 0.3, 8, 3) - 0.5) if s > 0 else 0 * p[:, 0] + 1, cell=2.0, fine=0.9)[1]
    P.append(side); P += [m for k, m in enumerate(ribs(A0, A1, 0.62, lambda d: 7.6 + 1.4 * math.sin(d * 1.7))) if k % 2 == 1 and r.random() < 0.85]
    P.append(F(box(0.4, 0.5, A1 - A0 + 2, C["black"]), 2.0).T(0, -0.1, zd((A0 + A1) / 2)))
    return P


def heap(T, r):
    """In the coordinates of the sand (x, height): engine, box boilers, funnel, masts, screw, rudder."""
    P = []; k, g = C["black"], C["grey"]
    e = engine([1.15, 1.15], 5.6, C, 5.4, 2.4); P.append(e.R(0, 0, -1.25).R(0, 0.18, 0).T(-1.6, 1.7, zd(49.5)))
    for d, x, a, t in ((42.6, 0.5, 0.2, 0.12), (46.0, 4.2, -0.35, -0.5)):                                # two of her boilers: iron boxes with their furnace mouths
        b = [corrode(wall(p, q, 0, 2.9, h, g, 0.9), 0.12, 200 + i + int(d), cell=1.0, fine=0.6) for i, (p, q, h) in enumerate((((-1.5, 1.4), (1.5, 1.4), [(0.65, 0.8, 0.75, 0.8), (1.5, 0.8, 0.5, 0.8), (2.35, 0.8, 0.75, 0.8)]), ((1.5, 1.4), (1.5, -1.4), []), ((1.5, -1.4), (-1.5, -1.4), [(1.5, 1.8, 1.0, 0.9)]), ((-1.5, -1.4), (-1.5, 1.4), [])))]
        b.append(F(box(3.0, 0.08, 2.8, g), 0.9).T(0, 2.86, 0)); b.append(F(lathe([(0.55, 0), (0.5, 0.7), (0.42, 0.75)], g, seg=12), 0.8).T(0.3, 2.9, 0)); P.append(keep(b).R(t, 0, t * 0.8).R(0, a, 0).T(x, 0.25, zd(d)))
    P.append(keep(Y.funnel(L / 2, 0, 0.8, 0.95, 7.6, 0, rot=0.24)).R(0, 0, -1.52).R(0, 0.5, 0).T(5.6, 0.75, zd(53.5)))
    for a, w, ln, x0 in ((35.0, -0.42, 22.0, 5.5), (62.0, -0.3, 20.5, 6.5)):                                                # the masts, away from the deck, with one yard each
        q, p = math.cos(w), math.sin(w); at = lambda t, h=0.0: (x0 + t * q, 0.42 + h, zd(a) + t * p); n = 11
        P.append(Y._pole([at(ln * i / n, 0.05 * math.sin(i)) for i in range(n + 1)], np.linspace(0.36, 0.2, n + 1), C["buff"], 10)); P += [F(lathe([(0.42, -0.12), (0.42, 0.12)], k, seg=12, axis="z")).R(0, math.pi / 2 - w, 0).T(*at(t)) for t in (5, 12, 18)]
        c = np.array(at(ln * 0.62)); u = np.array([-p, 0, q]) + np.array([q, 0, p]) * 0.35; P.append(Y.boom(c + u * 6.5 + [0, 0.05, 0], c - u * 5.0 - [0, 0.1, 0], 0.15)); P.append(F(box(1.5, 0.16, 2.6, k)).R(0, -w, 0).T(*at(ln * 0.72, -0.25)))
    s = screw(2.35, 3, C["brass"]); P.append(s.R(-math.pi / 2 + 0.22, 0, 0.1).T(-1.6, 0.42, zd(83.0)))
    P.append(F(box(1.9, 0.26, 5.4, k), 0.9).R(0.0, 0.7, 0.06).T(1.2, 0.28, zd(88.5))); P += [F(cyl(0.16, 0.16, 6.6, k, seg=8), 1.4).R(math.pi / 2, 0, 0).T(-1.0, 0, 0).R(0, 0.7, 0.06).T(1.2, 0.4, zd(88.5))]
    P += Y.scraps(r, 26, A0 - 6, A1 + 8, (4.5, 4.2), 260, 0.55, (1.0, 3.2), ("hull", "black", "grey"), 1.3) + Y.scraps(r, 10, 64, 92, (7.5, 2.0), 330, 0.4, (0.8, 2.2), ("black", "hull"), 0.8) + Y.scraps(r, 8, 2, 28, (8.0, 2.0), 360, 0.4, (0.8, 2.2), ("black", "hull"), 0.8)
    return P


OUT = ("windlass", "bitts", "skylight", "capstan", "boat", "cowl", "winch", "door", "window", "davit", "hatch", "binnacle")


def wreck():
    Y.mode(False); r = np.random.default_rng(1869); a = math.radians(83)
    lb, ls, lm, sand = Lay(L, a, 0.05, 16, 300), Lay(L, a + 0.05, -0.06, 75, 320), Lay(L, math.radians(88), 0.0, 45, 340, warp=0.25), Lay(L, 0, 0, 45, 360, warp=0)
    Tb, Ts, Tm, Ti = (Things(L, q, q.turn, OUT) for q in (lb, ls, sand, ls))
    b, s, i, m, h = keep(bow(Tb, r)), keep(stern(Ts, r)), inside(Ti, r), keep(middle(Tm, r)), keep(heap(Tm, r))
    ib, iS = keep([q for q in i if q is not None and q.v[:, 2].mean() > 0]), keep([q for q in i if q is not None and q.v[:, 2].mean() <= 0])
    for q, lay, dep in ((b, lb, 0.8), (s, ls, 0.8), (m, lm, 0.5)): lay.rest(q.v[(q.v[:, 1] < MD)], dep)
    lb.to, ls.to, lm.to = (-5.2, 1.5), (-4.4, -1.0), (-5.0, 0.0)
    b.v, s.v, m.v, ib.v, iS.v = lb(b.v), ls(s.v), lm(m.v), lb(ib.v), ls(iS.v); i = merge([ib, iS])
    for n, q in (("bow", b), ("stern", s), ("inside", i), ("middle", m), ("heap", h)): print(n, len(q.f), "lo", q.v.min(0).round(1), "hi", q.v.max(0).round(1))
    return b, s, i, m, h, (Tb, Ts, Tm)


def bottles(r):
    """Wine and soda-water bottles in the sand by the stern."""
    import abyss
    P = []
    for k in range(90): d = r.uniform(62, 88); P.append(abyss.bottle(k % 3 == 0).R(math.pi / 2 + r.normal(0, 0.2), r.uniform(0, 6.28), 0).T(4.8 + abs(r.normal(0, 2.4)), 0.07, zd(d)))
    return merge(P)


# ── As she sailed ────────────────────────────────────────────────────────────
def sails(d, rake, tiers, r):
    """A mast with its square sails, filled by a wind from aft: yards, sails, shrouds."""
    y0 = md(d); H = 33.0; P = []; R = []; V = []; ax = lambda y: zd(d) - rake * (y - y0) / H
    P.append(Y._pole([(0, y, ax(y)) for y in np.linspace(y0 - 0.2, y0 + 17, 8)], np.linspace(0.38, 0.3, 8), C["buff"], 12)); P.append(Y._pole([(0, y, ax(y) + 0.5) for y in np.linspace(y0 + 14.5, y0 + H, 8)], np.linspace(0.24, 0.09, 8), C["buff"], 9))
    P += [box(3.0, 0.14, 1.6, C["buff"]).T(0, y0 + 14.8, ax(y0 + 14.8) + 0.2), box(1.6, 0.1, 0.9, C["buff"]).T(0, y0 + 25, ax(y0 + 25) + 0.4)]
    for (ya, wa), (yb, wb) in tiers:
        z = lambda y: ax(y) + 0.75
        P.append(Y._pole([(-wb * 1.08, y0 + yb, z(y0 + yb)), (0, y0 + yb, z(y0 + yb))], [0.07, 0.17], C["buff"], 7)); P.append(Y._pole([(wb * 1.08, y0 + yb, z(y0 + yb)), (0, y0 + yb, z(y0 + yb))], [0.07, 0.17], C["buff"], 7))
        U, T = np.meshgrid(np.linspace(-1, 1, 11), np.linspace(0, 1, 8)); w = wa + (wb - wa) * T; y = y0 + ya + (yb - 0.15 - ya) * T + 0.9 * (1 - T) ** 3 * (1 - U ** 2); bel = 1.9 * (1 - U ** 2) * np.sin(np.clip(T * 0.92 + 0.08, 0, 1) * math.pi) ** 0.8
        v = np.stack([U * w, y, zd(d) - rake * (y - y0) / H + 0.95 + bel], -1).reshape(-1, 3); q = (np.arange(7)[:, None] * 11 + np.arange(10)).ravel(); f = np.vstack([np.stack([q, q + 1, q + 12], 1), np.stack([q, q + 12, q + 11], 1)]); m = Mesh(v, f, C["sail"]); m.c = m.c * (0.9 + 0.1 * np.cos(np.floor((U.ravel() * 0.5 + 0.5) * 10) * 2))[:, None]; V.append(both(m))
        R += [tube([(s * wb, y0 + yb, z(y0 + yb)), (0, y0 + yb + 3.2, ax(y0 + yb + 3.2) + 0.3)], 0.025, C["black"], seg=3) for s in (-1, 1)]
    for s in (-1, 1):
        x = W(d, md(d)); top = np.array([s * 0.35, y0 + 14.6, ax(y0 + 14.6)])
        for e in (-0.6, 0.8, 2.2, 3.6): R.append(tube([(s * (x - 0.05), md(d) + 0.9, zd(d + e)), top], 0.03, C["black"], seg=3))
        for q in np.arange(0.08, 0.92, 0.075): R.append(tube([np.array([s * (x - 0.05), md(d) + 0.9, zd(d - 0.6)]) * (1 - q) + top * q, np.array([s * (x - 0.05), md(d) + 0.9, zd(d + 3.6)]) * (1 - q) + top * q], 0.014, C["black"], seg=3))
        R += [tube([(s * 1.4, y0 + 14.9, ax(y0 + 15) - 0.2 * k), (0, y0 + 25, ax(y0 + 25) + 0.4)], 0.02, C["black"], seg=3) for k in (0, 3)] + [tube([(s * (x - 0.05), md(d + 6) + 0.9, zd(d + 6)), (0, y0 + 26, ax(y0 + 26))], 0.022, C["black"], seg=3)]
    return P, V, R


def sail(K):
    Y.mode(True); r = np.random.default_rng(1862); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = Y.hull(0.02, L - 1.0, 0, 21, cell=3.0) + stern_end() + fore_fittings(T); V, R = [], []
    P.append(Y.level(0.8, L - 1.0, md))
    for s in (-1, 1):
        for a, b, c, w in ((0.6, L - 1.0, C["wood"], 0.16),): P.append(tube([(s * (W(d, md(d) + 1.0) - 0.02), md(d) + 1.07, zd(d)) for d in np.linspace(a, b, 40)], 0.11, c, seg=5))
        P.append(tube([(s * (W(d, md(d) - 0.25) + 0.04), md(d) - 0.25, zd(d)) for d in np.linspace(2.5, L - 1.0, 40)], 0.05, C["gold"], seg=4))
    P += Y.ports(20, 86, lambda d: md(d) - 1.25, 2.6, 0.15)
    for a, b, x, h in ((43.0, 49.5, 2.2, 2.2), (52.6, 60.5, 2.3, 2.3), (78.0, 84.0, 2.1, 1.5)):
        P += Y.house(T, a, b, x, md((a + b) / 2) - 0.1, md((a + b) / 2) + h, (0.5, 0.6, h * 0.62, 1.5), ((a + b) / 2,) if h > 2 else ()); P.append(box(2 * x + 0.4, 0.1, b - a + 0.4, C["deck"]).T(0, md((a + b) / 2) + h, zd((a + b) / 2)))
    P += Y.funnel(FN, md(FN) + 1.8, 0.85, 1.0, 9.4, 1.3)
    for h in HATCH[:2] + HATCH[3:]: P += Y.coaming(*h[:2], h[2], md(h[0]) - 0.05, 0.7)
    T.put("skylight", 80.8, 0, md(81) + 1.5, 0.0, s=0.55); T.put("capstan", 87.0, 0.0, md(87), 0.0, s=0.7); T.put("binnacle", 76.0 - 0.0 + 8.9, 0.0, md(85), 0.0)
    P += [lathe([(0.62, -0.05), (0.72, 0), (0.62, 0.05)], C["wood"], seg=18, axis="z").T(0, md(86) + 0.95, zd(85.9)), box(0.2, 1.0, 0.2, C["wood"]).T(0, md(86), zd(85.7))]
    for s in (-1, 1):
        for d in (24.8, 47.0, 64.8, 81.2): T.put("boat", d, s * (W(d, md(d)) + 0.75), md(d) + 2.0, 0.0, s=(0.8, 0.8, 0.72)); P += [tube([(s * (W(q, md(q)) + 1.0), md(q) + 2.75, zd(q)), (s * (W(q, md(q)) + 0.8), md(q) + 2.1, zd(q - 0.25 * np.sign(q - d)))], 0.02, C["black"], seg=3) for q in (d - 2.2, d + 2.2)]
        for d in (45.0, 51.2, 61.4): T.put("cowl", d, s * 2.0, md(d), 0.0, s=0.95)
    P += davits(T, [d + e for d in (24.8, 47.0, 64.8, 81.2) for e in (-2.2, 2.2)])
    tiers = [((2.6, 8.0), (13.2, 7.6)), ((14.0, 7.2), (23.4, 5.4)), ((24.0, 5.1), (30.6, 3.5))]
    for d, rake in ((FM, 2.8), (MM, 3.4)): p, v, q = sails(d, rake, tiers, r); P += p; V += v; R += q
    # bowsprit, jibs, figurehead
    tip = np.array([0, md(0) + 4.4, zd(-13.0)]); foot = np.array([0, md(3) + 0.4, zd(5.0)]); P.append(Y._pole([foot + (tip - foot) * t for t in np.linspace(0, 1, 8)], np.linspace(0.34, 0.1, 8), C["buff"], 10))
    top = np.array([0, md(FM) + 25.0, zd(FM) - 2.0]); mid = np.array([0, md(FM) + 14.8, zd(FM) - 1.0])
    for a, t in ((1.0, top), (0.62, mid + [0, 5, 0]), (0.3, mid)):
        f = foot + (tip - foot) * a; R.append(tube([f, t], 0.028, C["black"], seg=3))
        if a > 0.5: lo = f + (t - f) * 0.06; hi = f + (t - f) * 0.74; cl = np.array([-1.6, md(18) + 2.4, zd(FM - (17.5 if a > 0.9 else 11.0))]); U = [(i / 6, j / 6) for i in range(7) for j in range(7)]; v = [(lo * (1 - i) + hi * i) * (1 - j * (1 - i)) + cl * j * (1 - i) - np.array([1.1 * math.sin(math.pi * i) * math.sin(math.pi * j), 0, 0]) for i, j in U]; V.append(both(Mesh(v, [t_ for i in range(6) for j in range(6) for q in [i * 7 + j] for t_ in ((q, q + 1, q + 7), (q + 1, q + 8, q + 7))], C["sail"])))
    R += [tube([tip, (0, 5.4, zd(3.8))], 0.03, C["black"], seg=3), tube([(0, md(FM) + 32.5, zd(FM) - 2.8 + 0.5), (0, md(MM) + 25, zd(MM) - 2.0)], 0.022, C["black"], seg=3), tube([(0, md(FM) + 14.8, zd(FM) - 1.2), (0, md(MM) + 1.2, zd(MM) + 0.6)], 0.028, C["black"], seg=3), tube([(0, md(MM) + 14.8, zd(MM) - 1.5), (0, md(FN), zd(FN - 10))], 0.028, C["black"], seg=3)]
    P += [F(m) for m in [lathe([(0.0, 0), (0.24, 0.1), (0.3, 0.6), (0.2, 1.1), (0.26, 1.35), (0.16, 1.7), (0, 1.82)], C["gold"], seg=10).R(0.75, 0, 0).T(0, 8.7, zd(0.0))]]
    P += [screw(2.35, 3, C["brass"]).T(0, 2.75, zd(82.4)), box(0.42, 6.6, 0.55, C["low"]).T(0, 0.2, zd(80.4)), box(0.42, 6.6, 0.5, C["low"]).T(0, 0.2, zd(84.6)), box(0.45, 0.45, 5.0, C["low"]).T(0, 0, zd(82.6)), box(0.28, 6.2, 1.7, C["low"]).T(0, 0.5, zd(85.7)), cyl(0.2, 0.3, 2.6, C["low"], seg=9).R(math.pi / 2, 0, 0).T(0, 2.75, zd(81.2))]
    fl = Mesh([(0, md(L) + 2.6, zd(L + 0.4)), (0, md(L) + 4.0, zd(L + 0.8)), (0, md(L) + 3.8, zd(L + 3.2)), (0, md(L) + 2.4, zd(L + 2.8))], [(0, 1, 2), (0, 2, 3)], (0.6, 0.1, 0.08)); V.append(both(fl)); P.append(tube([(0, md(L) + 0.5, zd(L - 1.2)), (0, md(L) + 4.2, zd(L + 0.8))], 0.05, C["buff"], seg=5))
    m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]
    print("sailing", len(m.f), len(merge(V).f), len(merge(R).f)); return m, merge(V), merge(R), fit
