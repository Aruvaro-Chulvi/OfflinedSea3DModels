"""
The Vrouw Maria: whole (mode(True)) as she sailed from Amsterdam in 1771, or as the wreck at 41 m off Jurmo. Used by Q54887_vrouw_maria.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

No plans of her survive: a two-masted Dutch merchantman (a snow, later refitted) of about 26 x 7 m, with the round, bluff hull of her time. The wreck after the published drawing,
the survey photographs and descriptions: upright, leaning a little to starboard, the two lower masts standing to 22-24 m, their upper parts fallen to starboard, the stern open above the
tuck, the rudder gone, the bowsprit broken, the hatches open and the hold still full. Fittings, cabin and the stowage are approximate.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, tear
from yardkit import Lay, keep
from woodkit import Wooden, Copies, timber, spar, bent, crow, rope, shrouds, sail, furled, barrel, crate, anchor, windlass, pump, pan, quat, relief, P2

L, B, WL, MD = 26.0, 7.1, 3.0, 3.75
QD = 19.4                                                           # the break of the quarterdeck, with the cabin under it
FL = 0.75
FM, MM = 7.2, 14.4
H1, H2 = (4.6, 5.7, 0.55), (9.2, 11.6, 0.95)                        # the small hatch forward, the main hatch
C_NEW = dict(hull=(0.42, 0.27, 0.13), low=(0.78, 0.74, 0.62), upper=(0.2, 0.32, 0.27), wale=(0.09, 0.08, 0.075), deck=(0.62, 0.51, 0.35), rib=(0.42, 0.3, 0.18), rail=(0.5, 0.34, 0.18), trim=(0.78, 0.6, 0.24), spar=(0.6, 0.45, 0.26), rope=(0.3, 0.25, 0.17),
             cloth=(0.86, 0.81, 0.68), iron=(0.13, 0.12, 0.12), grey=(0.3, 0.28, 0.25), black=(0.08, 0.075, 0.07), glass=(0.12, 0.15, 0.17), red=(0.55, 0.16, 0.1), white=(0.84, 0.81, 0.72), brick=(0.5, 0.25, 0.16), copper=(0.6, 0.34, 0.2))
C_NEW["in"] = (0.55, 0.42, 0.26)
C_OLD = dict(hull=(0.4, 0.33, 0.22), low=(0.43, 0.37, 0.26), upper=(0.41, 0.36, 0.25), wale=(0.31, 0.26, 0.18), deck=(0.46, 0.4, 0.28), rib=(0.41, 0.33, 0.21), rail=(0.44, 0.36, 0.24), trim=(0.47, 0.4, 0.26), spar=(0.36, 0.31, 0.23), rope=(0.31, 0.27, 0.19),
             cloth=(0.5, 0.46, 0.36), iron=(0.27, 0.21, 0.16), grey=(0.32, 0.29, 0.23), black=(0.25, 0.21, 0.16), glass=(0.14, 0.15, 0.14), red=(0.42, 0.3, 0.2), white=(0.48, 0.44, 0.34), brick=(0.44, 0.27, 0.19), copper=(0.36, 0.33, 0.22))
C_OLD["in"] = (0.43, 0.35, 0.23)

Y = Wooden(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 2.1 * np.clip(1 - np.asarray(y, float) / 5.4, 0, 1) ** 1.7, post=lambda y: 0.9 * np.clip(1 - np.asarray(y, float) / 6.4, 0, 1), sheer=(1.0, 1.25),
           bow=(6.6, 3.9, 0.85, 0.5), bowy=(0.8, 3.2), stern=(8.6, 6.4, 0.04, 0.68, 1.1, 0.7), sterny=(1.9, 4.0), bilge=2.1, full=(2.0, 4.2), tumble=(3.2, 6.6, 0.16), rise=(0.9, 1.0, 0.15), strake=0.34, wales=((2.75, 3.0), (3.35, 3.58)), wale=0.09)
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist
UPD = lambda d: float(Y.deck_at(d)); qd = lambda d: UPD(d) + 1.2
Y.top = lambda d: qd(d) + 0.75 if d >= QD else UPD(d) + (1.15 if d < 4.4 else 0.95)


def livery(d, y):
    r = Y.r_of(d, y); q = np.asarray(d) >= 0; k = np.where((r < WL - 0.35)[:, None], C["low"], np.where((r > MD + 0.35)[:, None], C["upper"], C["hull"]))
    return np.where((((r > 2.75) & (r < 3.0)) | ((r > 3.35) & (r < 3.58)))[:, None] & q[:, None], C["wale"], k)


Y.livery = livery


def cut(p, s):
    """The bulwark broken here and there, the stern quarters opened."""
    d = dist(p); r = Y.r_of(d, p[:, 1]); j = Y.ragged(p, 9, 0.7); n = fbm(p, 0.6, 31, 3) - 0.5
    H = ((12.6, 4.9, 1.6, 0.62, -1), (17.2, 5.0, 1.1, 0.5, 1), (24.8, 5.9, 1.8, 1.1, -1), (25.4, 5.6, 1.1, 0.9, 1), (3.0, 5.2, 0.9, 0.45, 1), (7.6, 5.0, 0.8, 0.4, -1))
    return np.max([(1 - np.hypot((d - a) / u + 0.4 * j / u, (r - b) / v) + 0.8 * n) * 2 for a, b, u, v, e in H if e == s], 0)


def gone(seed, spots):
    def f(p): d = dist(p) + Y.plank_end(p, seed, 0.28, 0.5); return np.max([(1 - np.hypot((d - a) / u, (p[:, 0] - b) / v) + 0.8 * (fbm(p, 0.7, seed, 3) - 0.5)) * 2 for a, b, u, v in spots], 0)
    return f


def lid(w, h, c): return refine(box(w, 0.1, h, c), 0.9)


def hull(T, r):
    new = Y.NEW; P = Y.sides(0, L, None if new else cut, step=0.9, cell=2.0, fine=0.45, thick=0.16); wd, rl, ir = C["rib"], C["rail"], C["iron"]; tk = 3.05
    P += [Y.close(0.05, float(Y.top(L)) - 0.02, n=22)] if new else [Y.close(0.05, 3.7, n=14)]
    P += [timber([(0, float(y), zd(float(Y.stem(y)) - 0.14)) for y in np.linspace(0.0, float(Y.top(0)) + 0.35, 12)], 0.3, 0.44, wd, up=(0, 0, 1)), timber([(0, -0.14, zd(d)) for d in (2.0, 13, L - 0.8)], 0.36, 0.42, C["low"] if new else wd), timber([(0, float(y), zd(L - float(Y.post(y)) + 0.12)) for y in (-0.3, 2.0, 4.0)], 0.32, 0.36, wd, up=(0, 0, 1))]
    P += [timber([(0, 3.3, zd(-0.2)), (0, 4.3, zd(-1.15)), (0, 5.15, zd(-1.75))], 0.2, [0.7, 0.55, 0.3], rl if new else wd, up=(0, 0, 1))] + [timber([(e * W(1.6, 4.9), 4.95, zd(1.4)), (e * 0.55, 4.7, zd(-0.7)), (e * 0.08, 5.1, zd(-1.7))], 0.09, 0.14, C["trim"]) for e in (-1, 1) if new or e > 0]                 # the knee of the head
    P += [Y.planks(0.35, L - 0.25, UPD, [H1, H2, (20.6, 21.5, 0.4)], None if new else gone(21, ((16.6, -1.8, 0.9, 0.8), (24.6, 0.4, 1.0, 1.4))), step=1.2), Y.planks(QD, L - 0.12, qd, [(21.2, 22.3, 0.55)], None if new else gone(22, ((24.9, 0.4, 2.2, 2.3), (20.5, -2.0, 0.9, 0.7))), step=1.0)]
    P += Y.beams_(1.0, L - 0.8, UPD, 1.15, holes=[H1, H2], w=0.2, h=0.2, less=0.3) + Y.beams_(QD + 0.5, L - 0.4, qd, 1.05, holes=[(21.2, 22.3, 0.55)], w=0.15, h=0.15, knees=False)
    P += Y.ribs([d for d in np.arange(1.6, L - 0.5, 0.95) if not (abs(d - QD) < 0.2)], lambda d: MD - 0.1, lambda d: MD + (1.85 if d >= QD else 0.9 if d > 4.4 else 1.1), w=0.13, h=0.16, n=3)
    for a, b in ((0.0, QD), (QD, L)):
        for e in (-1, 1):
            for m in Y.cap(a, b, 0.26, 0.1, rl, s=(e,), n=int((b - a) / 0.8), top=lambda d, a=a, b=b: float(Y.top(np.clip(d, a, b - 0.01)))): P.append(m if new else tear(refine(m, 0.7), lambda p, e=e: cut(p - [0, 0.25, 0], e), thick=0.08))
    P += Y.line(1.0, L, MD + 0.35, 0.07, 0.1, C["trim"] if new else rl, 0.03) if new else [tear(refine(m, 0.8), lambda p: cut(p, e_(p)), thick=0) for m in Y.line(1.0, L - 1.5, MD + 0.35, 0.07, 0.1, rl, 0.03)]
    # the cabin's front, two doors in it
    P.append(Y.bulkhead(QD, UPD(QD) - 0.02, qd(QD) - 0.02, [] if new else [(-1.5, -0.8, UPD(QD) + 0.05, qd(QD) - 0.1)], C["upper"] if new else C["in"]))
    if new: P += [box(0.68, 1.05, 0.05, C["rail"]).T(e * 1.15, UPD(QD) + 0.02, zd(QD) + 0.03) for e in (-1, 1)] + stern()
    else: P += [timber([(e * u, 3.0, zd(L - 0.4)), (e * (u + 0.12), 6.6 - 0.5 * i, zd(L - 0.12))], 0.17, 0.17, wd, up=(0, 0, 1)) for i, (e, u) in enumerate(((-1, 1.9), (1, 1.95), (-1, 0.9), (1, 0.75)))] + [timber([(-2.2, 3.72, zd(L - 0.3)), (2.2, 3.72, zd(L - 0.3))], 0.26, 0.26, wd)]
    # hatches, bitts, windlass, pumps, galley
    for h, a in ((H1, 0.24), (H2, 0.32)): m = (h[0] + h[1]) / 2; P += [box(0.1, a, h[1] - h[0] + 0.1, wd).T(e * h[2], UPD(m) - 0.05, zd(m)) for e in (-1, 1)] + [box(2 * h[2] + 0.1, a, 0.1, wd).T(0, UPD(m) - 0.05, zd(q)) for q in h[:2]] + ([lid(2 * h[2], h[1] - h[0], C["deck"]).T(0, UPD(m) + a - 0.13, zd(m))] if new else [])
    if not new: P += [lid(0.9, 1.5, C["deck"]).R(0.02, 0.5, 0.03).T(-2.1, UPD(9.4) + 0.02, zd(9.2)), lid(0.9, 1.5, C["deck"]).R(0.03, -0.3, 0.2).T(2.2, UPD(12) + 0.13, zd(12.6))]
    P += [windlass(2.8, wd, ir, 0.23).T(0, UPD(2.9) - 0.01, zd(3.1)), pump(wd).T(0.45, UPD(15.3) - 0.02, zd(15.3)), pump(wd).R(0, math.pi, 0).T(-0.45, UPD(15.3) - 0.02, zd(15.3))]
    P += [timber([(e * 0.32, UPD(13.6) - 0.05, zd(13.7)), (e * 0.32, UPD(13.6) + 1.0, zd(13.7))], 0.2, 0.2, wd, up=(0, 0, 1)) for e in (-1, 1)] + [timber([(-0.8, UPD(13.6) + 0.8, zd(13.82)), (0.8, UPD(13.6) + 0.8, zd(13.82))], 0.15, 0.15, wd)]
    P += [box(1.3, 0.95, 1.1, C["brick"] if not new else C["red"]).T(0, UPD(16.9) - 0.02, zd(17.0)), box(1.4, 0.07, 1.2, wd).T(0, UPD(16.9) + 0.92, zd(17.0)), cyl(0.12, 0.12, 0.4, ir, seg=8).T(0.2, UPD(16.9) + 0.97, zd(17.0))]
    for e in (-1, 1):
        P += [timber([(e * (W(2.0, 4.6) - 0.6), UPD(2) + 0.95, zd(2.0)), (e * (W(2.0, 4.6) + 0.75), UPD(2) + 1.2, zd(1.5))], 0.2, 0.22, wd)]
        if new or e < 0: P.append(anchor(2.3, ir, wd).R(0, P2, 0).R(0, 0, e * 0.1).T(e * (W(3.6, 3.4) + 0.35), 2.5, zd(3.6)))
        for d in (FM, MM): P.append(timber([(e * (float(Y._w(d + a, UPD(d) + 0.3)) + 0.16), UPD(d) + 0.35, zd(d + a)) for a in (-0.7, 0.7, 2.1)], 0.36, 0.08, wd))
        P += [box(0.12, 0.34, 0.5, wd).T(e * (W(d, UPD(d) + 0.5) - 0.3), UPD(d) + 0.3, zd(d)) for d in (6.0, 12.6, 18.4)]
    P += [timber([(-0.7, qd(24.6) + 0.42, zd(24.6)), (0.7, qd(24.6) + 0.42, zd(24.6))], 0.3, 0.06, wd)] if new else []
    return P


def e_(p): return 1 if p[:, 0].mean() > 0 else -1


def stern():
    """The flat stern: two windows, a carved frieze, the taffrail; rudder and tiller."""
    P = []; tr, y0 = C["trim"], 4.95; z = lambda y: zd(L - float(Y.post(y))) - 0.02; bk = lambda m: Mesh(m.v * [-1, 1, -1], m.f, m.c)
    for x in (-1.05, 1.05): P += [box(0.82, 0.78, 0.07, tr).T(x, y0 - 0.06, z(y0)), box(0.62, 0.6, 0.09, C["glass"]).T(x, y0 + 0.03, z(y0) - 0.015)] + [box(0.03, 0.6, 0.04, C["white"]).T(x + q, y0 + 0.03, z(y0) - 0.07) for q in (-0.1, 0.1)] + [box(0.62, 0.03, 0.04, C["white"]).T(x, y0 + q, z(y0) - 0.07) for q in (0.23, 0.43)]
    P += [box(4.3, 0.12, 0.16, tr).T(0, y, z(y) - 0.03) for y in (4.72, 5.86)] + [timber([(x, 6.72 + 0.42 * (1 - (x / 2.2) ** 2), z(6.7) + 0.02) for x in np.linspace(-2.2, 2.2, 9)], 0.2, 0.16, tr, up=(0, 0, 1))]

    def scroll(g, k):
        g.ellipse([1.25 * k, 0.02 * k, 1.95 * k, 0.72 * k], fill=255)
        for s in (-1, 1):
            for i in range(9): a = 1.6 * k + s * (0.42 + 0.115 * i) * k; b = (0.4 + 0.13 * math.sin(i * 1.3)) * k; q = (0.13 - 0.008 * i) * k; g.ellipse([a - q, b - q, a + q, b + q], fill=255)
    P.append(bk(relief(scroll, 3.2, 0.74, 0.12, tr, 40)).T(0, 6.28, z(6.28) - 0.01))
    zz = lambda y: zd(L - float(Y.post(y)) + 0.3); P += [timber([(0, y, zz(y) - q) for y, q in ((-0.1, 0.5), (1.6, 0.42), (3.2, 0.24), (6.0, 0.14))], 0.15, [1.15, 1.0, 0.6, 0.42], C["low"], up=(0, 0, 1)), timber([(0, 5.95, zz(6.0) - 0.2), (0, 6.1, zd(23.6)), (0, 6.15, zd(22.6))], 0.13, 0.13, C["rib"])]
    return P


# ── Rig ──────────────────────────────────────────────────────────────────────
LOW = {FM: 13.4, MM: 15.0}                                          # height of the tops over the deck: on the wreck they stand 22-24 m below the surface


def masts():
    P = [];
    for d, h in LOW.items(): y = UPD(d); P += [spar((0, FL + 0.2 if False else y - 0.1, zd(d)), (0, y + h, zd(d + 0.2)), 0.31, 0.21, C["spar"], 12, 7)]
    return P


def rig(T):
    S, R, V = masts(), [], []; sp, rc, cl = C["spar"], C["rope"], C["cloth"]; at = {}
    for i, (d, tm, tg) in enumerate(((FM, 21.5, 26.0), (MM, 24.0, 29.0))):
        y = UPD(d); h = LOW[d] - 1.4; p = lambda q, y=y, d=d: np.array([0, y + q, zd(d + 0.012 * q)]); at[i] = p; f = np.array([0, 0, 0.3]); S += [crow(0.95, C["rib"]).T(*p(h)), spar(p(h - 0.4) + f, p(tm) + f, 0.18, 0.11, sp, 9), spar(p(tm - 1.6) + f * 1.6, p(tg) + f * 1.6, 0.1, 0.05, sp, 7), box(0.3, 0.2, 0.6, sp).T(*(p(LOW[d] - 0.1) + f * 0.5)), box(0.8, 0.07, 0.4, sp).T(*(p(tm - 1.6) + f))]
        for e in (-1, 1): ft = [(e * (float(Y._w(d + a, UPD(d) + 0.3)) + 0.3), UPD(d) + 0.5, zd(d + a)) for a in (-0.4, 0.2, 0.8, 1.4, 2.0)]; R += shrouds(ft, p(h - 0.4) + (e * 0.2, 0, 0), rc, deadeyes=C["black"]) + shrouds([p(h + 0.25) + (e * 0.8, 0, z) for z in (0.3, 0.0, -0.3)], p(tm - 1.7) + f + (e * 0.1, 0, 0), rc, r=0.02); R.append(rope([ft[-1], p(tg - 0.6)], rc, 0.018))
    fm, mm = at[0], at[1]; Q = ((fm, 9.4, 5.6, 16.6, 4.4, 22.6, 3.1), (mm, 11.0, 6.0, 18.8, 4.7, 25.4, 3.3)); br = 0.3
    for i, (p, h1, w1, h2, w2, h3, w3) in enumerate(Q):
        c = [p(h) + (0, 0, z) for h, z in ((h1, 0.5), (h2, 0.62), (h3, 0.6))]; ux = np.array([math.cos(br), 0, -math.sin(br)]); wd = (w1, w2, w3); S += [spar(q - ux * w, q + ux * w, 0.15 - 0.03 * k, 0.06, sp, 8, 9, mid=True) for k, (q, w) in enumerate(zip(c, wd))]
        def sq(t, w, b, w2_, rise): V.append(sail([t + ux * w * 0.93 - (0, 0.15, -0.1), t - ux * w * 0.93 - (0, 0.15, -0.1), b - ux * w2_ * 0.92 + (0, rise, 0.25), b + ux * w2_ * 0.92 + (0, rise, 0.25)], cl, 0.75, 10, side=-1, seed=5 + i))
        sq(c[0], w1, np.array([0, UPD(8) + 2.6, c[0][2] + 0.4]), w1 * 0.92, 0.0); sq(c[1], w2, c[0], w1, 0.3); sq(c[2], w3, c[1], w2, 0.3)
        for q, w, h in zip(c, wd, (13.2, 20.6, 25.0)):
            for e in (-1, 1): R += [rope([q + ux * e * w * 0.94, p(h) + (0, 0, 0.3)], rc, 0.016), rope([q + ux * e * w * 0.96, (at[1](h - 4) if i == 0 else np.array([e * 1.8, qd(24) + 0.8, zd(24.4)]))], rc, 0.016, 0.3)]
    # the snow's trysail on its own small mast close behind the main
    j = mm(11.6) - (0, 0, 0.75); pk = j + (0, 3.6, -5.6); tk = mm(2.0) - (0, 0, 0.75); cw = np.array([0.5, qd(24) + 1.5, zd(24.6)]); S += [spar(mm(-0.05) - (0, 0, 0.62), mm(13.4) - (0, 0, 0.62), 0.12, 0.09, sp, 8), spar(j, pk + (0, 0.25, -0.4), 0.1, 0.06, sp, 7)]; V.append(sail([j - (0, 0.1, 0), pk - (0, 0.1, 0), cw, tk], cl, 0.45, 10)); R += [rope([pk, mm(19)], rc, 0.018), rope([cw, (0.4, qd(25), zd(25.4))], rc, 0.02)]
    a = np.array([0, UPD(3) + 1.0, zd(2.9)]); b = a + (0, 3.6, 8.6); S += [spar(a, b, 0.24, 0.16, sp, 10), spar(a + (b - a) * 0.55 + (0, 0.26, 0), a + (b - a) * 1.5 + (0, 0.3, 0), 0.12, 0.05, sp, 8)]; tip = lambda t: a + (b - a) * t + (0, 0.25, 0)
    for t, h in ((0.55, 12.4), (0.95, 13.0), (1.2, 20.0), (1.46, 21.2)): R.append(rope([tip(t), fm(h) + (0, 0, 0.3)], rc, 0.028))
    for t, h, k in ((0.94, 12.6, 0.0), (1.44, 19.8, 1.4)): u, v = tip(t), fm(h) + (0, 0, 0.35); V.append(sail([u + (v - u) * 0.88, np.array([0.8, UPD(3) + 2.2 + k * 0.8, zd(3.8 - k)]), u + (v - u) * 0.05], cl, 0.4, 9))
    R += [rope([tip(0.9) - (0, 0.4, 0), (0, 2.6, zd(0.7))], rc, 0.04), rope([mm(12.6), fm(1.0) - (0, 0, 0.3)], rc, 0.03), rope([mm(21.8), fm(13.4) - (0, 0, 0.3)], rc, 0.022)]
    flag = sail([np.array([0, qd(25.6) + 4.0, zd(25.9)]), np.array([0.3, qd(25.6) + 3.6, zd(28.4)]), np.array([0.2, qd(25.6) + 2.0, zd(28.3)]), np.array([0, qd(25.6) + 2.3, zd(25.9)])], (0.8, 0.8, 0.76), 0.25, 13, seed=8); u = np.linspace(0, 1, 13); S.append(spar((0, qd(25.6) + 0.4, zd(25.75)), (0, qd(25.6) + 4.3, zd(25.95)), 0.05, 0.035, sp, 6))
    h_ = (flag.v[:, 1] - (qd(25.6) + 2.3 - 0.13 * (flag.v[:, 2] - zd(25.9)) * -1)) / 1.7; flag.c = np.where((h_ > 0.667)[:, None], (0.62, 0.13, 0.1), np.where((h_ > 0.333)[:, None], (0.84, 0.82, 0.76), (0.12, 0.22, 0.45))); V.append(flag)        # the flag of the Republic
    return S, R, V


# ── Inside ───────────────────────────────────────────────────────────────────
def inside(T, Q, r):
    """The hold, nearly full to the beams: barrels of sugar and dyes, zinc ingots, bales, crates; the cabin aft, the forepeak."""
    P = []; n, wd, ir = C["in"], C["rib"], C["iron"]; ceil = lambda d: UPD(d) - 0.03
    P += Y.sides(2.4, L - 1.6, lambda p, s: cut(p, s) + 0.35, inset=0.3, r0=0.5, top=ceil, col=n, step=1.3, thick=0.08, cell=2.4, fine=0.6) + Y.ribs(np.arange(2.8, L - 1.8, 0.6), 0.6, lambda d: MD - 0.12, w=0.2, h=0.2, inset=0.03, n=6)
    P += [Y.planks(3.0, 22.5, FL, less=0.28, step=1.4), Y.planks(18.4, L - 0.8, lambda d: UPD(d) - 1.15, less=0.3, step=1.2), Y.planks(2.0, 4.2, 2.3, less=0.3, step=1.0)]
    P += [Y.bulkhead(4.2, FL, ceil(4.2), [(-0.4, 0.4, 2.4, 3.9)], n), Y.bulkhead(18.4, FL, ceil(18.4), [(0.7, 1.4, UPD(18.4) - 1.1, ceil(18.4) - 0.1)], n)]
    P += [timber([(0, FL, zd(d)), (0, UPD(d) - 0.2, zd(d))], 0.2, 0.2, wd, up=(0, 0, 1)) for d in (8.6, 12.2, 16.6)] + [cyl(0.3, 0.3, UPD(d) - FL, C["spar"], seg=12).T(0, FL, zd(d)) for d in (FM, MM)] + Y.ladder((0.5, FL + 1.2, zd(11.2)), (0.5, UPD(11) + 0.1, zd(11.45)), 0.5, wd)
    # the stowage, leaving a way fore and aft to swim through
    for d in np.arange(5.0, 18.0, 0.98):
        for h, k in ((FL + 0.32, 0), (FL + 0.88, 1), (FL + 1.44, 2)):
            for x in np.arange(-3.2, 3.21, 0.7):
                xx = x + 0.35 * (k % 2)
                if abs(xx) > W(d, h - 0.1) - 0.72 or (abs(xx) < 1.05 and k >= (0 if H2[0] - 0.6 < d < H2[1] + 0.4 else 1)) or r.random() < (0.05, 0.1, 0.38)[k] or (k == 2 and UPD(d) - h < 0.75): continue
                kind = "cask" if d < 12 else r.choice(["cask", "crate", "bale"], p=[0.35, 0.4, 0.25])
                if kind == "cask": Q.put("cask", d - 0.47 + r.normal(0, 0.03), xx, h, P2 + r.normal(0, 0.05), 0, r.normal(0, 0.03))
                else: Q.put(kind, d, xx, h - 0.33, r.normal(0, 0.05), s=(0.75, 0.95, 1.15) if kind == "crate" else 1.0)
    for _ in range(16): Q.put("ingot", 10.4 + r.normal(0, 0.8), r.normal(0, 0.45), FL + 0.03 + 0.09 * r.integers(0, 3), r.uniform(0, 6))
    for _ in range(12): Q.flat(f"plank{r.integers(3)}", r.uniform(6, 17), r.normal(0, 0.3), FL, P2 + r.normal(0, 0.3), r.normal(0, 0.05), s=r.uniform(0.6, 0.85))
    # the cabin and the forepeak
    yc = lambda d: UPD(d) - 1.15
    for e in (-1, 1):
        P += [timber([(e * (W(d, 4.2) - 0.72), yc(d) + 0.55, zd(d - 0.9)), (e * (W(d, 4.2) - 0.72), yc(d) + 0.55, zd(d + 0.9))], 0.7, 0.07, wd) for d in (20.4, 22.6)] + [timber([(e * (W(3, 3.2) - 0.55), 2.85, zd(2.4)), (e * (W(3.6, 3.2) - 0.55), 2.85, zd(4.1))], 0.55, 0.06, wd)] + [refine(box(0.05, 1.6, 1.8, n), 1).T(e * (W(20.6, 4) - 1.12), yc(20.6), zd(21.5))]
    P += [pan(0.85, 1.3, 0.7, wd).T(0.1, yc(22) + 0.0, zd(22.0)), box(0.9, 0.42, 0.5, wd).R(0, 0.3, 0).T(-0.9, yc(23.6), zd(23.7))]
    P += [Y.drift(a, b, y0, lambda d, y0=y0: W(d, (y0(d) if callable(y0) else y0) + 0.1) - 0.32, 190 + i, q, step=0.8) for i, (a, b, y0, q) in enumerate(((4.4, 18.2, FL, 0.16), (18.6, L - 1, yc, 0.1)))]
    return P


def kinds(Q):
    for i in range(3): Q.add(f"plank{i}", bent(2.2 + 0.5 * i, 0.26, 0.1, 0.08 * (i - 1), C["rib"], 50 + i, 5))
    b = refine(box(0.68, 0.62, 0.95, (0.4, 0.35, 0.24)), 0.34); q = b.v - [0, 0.31, 0]; b.v = b.v * (1 - 0.12 * np.clip(np.linalg.norm(q / [0.34, 0.31, 0.47], axis=1) - 0.9, 0, 1))[:, None]
    return Q.add("cask", barrel(0.94, 0.33).R(0, 0, -P2)).add("crate", crate()).add("bale", b).add("ingot", box(0.16, 0.08, 0.42, (0.46, 0.47, 0.45)), "artefact").add("beam", bent(3.0, 0.2, 0.2, 0.1, C["rib"], 60, 5)).add("block", keep([lathe([(0, -0.07), (0.13, -0.07), (0.16, 0), (0.13, 0.07), (0, 0.07)], C["rib"], seg=9, axis="z")]))


# ── The wreck ────────────────────────────────────────────────────────────────
LAY = Lay(L, math.radians(-7.5), 0.0, L / 2, 300, trim=0.02, warp=0.07)


def fallen(r):
    """Topmasts, yards and bowsprit, to starboard and ahead, as the published drawing shows them; ropes."""
    P = []; sp, rc = C["spar"], C["rope"]; b = lambda x, h, d: np.array([x, h, zd(d)]); dk = lambda x, h, d: LAY(np.array([[x, UPD(d) + h, zd(d)]]))[0]
    P += [spar(dk(0.0, 1.0, 2.9), b(-1.2, 0.35, -7.4), 0.24, 0.17, sp, 10, 6, broken=5), spar(b(-1.6, 0.16, -8.0), b(-3.0, 0.12, -14.6), 0.13, 0.06, sp, 8, 5)]
    P += [spar(dk(-1.4, 0.55, 11.6), b(-9.4, 0.22, 13.6), 0.17, 0.11, sp, 9, 7), spar(dk(-3.0, 1.15, 5.8), b(-9.8, 0.2, 10.6), 0.16, 0.08, sp, 9, 7), spar(b(-5.6, 0.18, 6.8), b(-12.0, 0.14, 13.2), 0.14, 0.06, sp, 8, 7, mid=True), spar(b(-6.6, 0.16, 15.2), b(-13.0, 0.13, 10.2), 0.13, 0.05, sp, 8, 7, mid=True), spar(b(-5.0, 0.2, 17.6), b(-7.4, 0.17, 27.4), 0.15, 0.06, sp, 8, 7, mid=True), spar(dk(-2.4, 1.1, 18.2), b(-6.8, 0.16, 23.4), 0.12, 0.07, sp, 8, 6), spar(b(5.2, 0.15, 9.0), b(8.2, 0.13, 16.4), 0.12, 0.06, sp, 8, 6)]
    for i in range(14):
        e = -1 if i % 3 else 1; d = r.uniform(4, 22); q = dk(e * (W(d, 5) - 0.1), 1.05 if d < QD else 2.05, d); ln = r.uniform(1.2, 4.0); g = np.array([[q[0] - e * 0.5, q[1] - 0.7, q[2]], q + [0, 0.05, 0]] + [[q[0] + e * (0.2 + 0.02 * k * k), max(0.06, q[1] - k), q[2] + 0.14 * k * (1 if i % 2 else -1)] for k in np.arange(0.6, ln, 0.7)]); P.append(tube(g, 0.032, rc, seg=4))
    P += [tube([dk(0.4 + q * math.cos(t), 0.04 + 0.01 * t, 6.4 + q * math.sin(t)) for t in np.linspace(0, 14, 26) for q in [0.42 + 0.012 * t]], 0.035, rc, seg=4)]
    return P


def LAY_(M): m = keep(M); m.v = LAY(m.v); m.c = np.clip(m.c * (0.75 + 0.4 * fbm(m.v * [3, 0.3, 3], 1.0, 8, 3))[:, None], 0, 1); return m


def wreck():
    Y.mode(False); r = np.random.default_rng(1771); T = Things(L, LAY, LAY.turn); Q = kinds(Copies(L, LAY, LAY.turn)); G = kinds(Copies(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0)))
    M = [m.T(0, 0, 0) for m in masts()] + [crow(0.8, C["rib"], 0.14).T(0, UPD(d) + h - 1.4, zd(d + 0.18)) for d, h in LOW.items()] + [box(0.42, 0.3, 0.9, C["rib"]).T(0, UPD(d) + h - 0.2, zd(d + 0.1)) for d, h in LOW.items()] + [spar((0, UPD(MM) - 0.05, zd(MM + 0.62)), (0.1, UPD(MM) + 3.2, zd(MM + 0.66)), 0.12, 0.11, C["spar"], 8, broken=4)]
    h = keep(hull(T, r)); i = keep(inside(T, Q, r)); q = dist(h.v); LAY.rest(h.v[(h.v[:, 1] < 1.0) & (q > 4) & (q < 22)], 0.9, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(float(LAY.lift), 2)); g = fallen(r)
    for _ in range(46): e = -1 if r.random() < 0.68 else 1; d = r.uniform(-2, 28); G.flat(r.choice(["plank0", "plank1", "plank2", "beam", "block"], p=[0.25, 0.25, 0.22, 0.13, 0.15]), d, e * (W(min(max(d, 1), 25), 3) + 0.8 + abs(r.normal(0, 2.2))), -0.02, r.uniform(0, 6.28), r.normal(0, 0.04), s=r.uniform(0.7, 1.1))
    for d, x, a in ((25.8, 0.6, 0.3), (27.2, -1.4, 1.1), (26.6, 2.6, -0.5), (27.9, 0.4, 2.0), (28.4, -2.6, 0.7), (25.0, -4.4, 0.2)): G.put("plank2", d + 0.6, x, 0.05, a, 0.0, 0.02, s=(0.95, 1.4, 1.5))
    for _ in range(26):
        d = r.uniform(1.6, 24); u = r.uniform(-1, 1) * max(0.2, W(d, UPD(d)) - 0.8); up = UPD(d) if d < QD else qd(d)
        if any(a - 0.4 < d < b + 0.4 and abs(u) < c + 0.4 for a, b, c in (H1, H2, (16.2, 17.8, 0.8), (13.2, 15.6, 0.6))) or gone(21 if d < QD else 22, ((16.6, -1.8, 0.9, 0.8), (24.6, 0.4, 1.0, 1.4)) if d < QD else ((24.9, 0.4, 2.2, 2.3), (20.5, -2.0, 0.9, 0.7)))(np.array([[u, up, zd(d)]]))[0] > -0.5 or abs(d - QD) < 1.2: continue
        Q.flat(r.choice(["plank0", "plank1"]), d, u, up, r.normal(P2, 0.6), r.normal(0, 0.03), s=r.uniform(0.6, 0.85))
    G.put("cask", 8.4, -5.6, 0.33, 0.5); G.put("cask", 20.2, 5.3, 0.33, 1.4)
    plain = [("masts", LAY_(M), "artefact")]; out = [("hull_section", h), ("hull_inside", i), ("debris_field", keep(g), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, plain, (), Q.list("inside_") + G.list("loose_")


# ── In 1771 ──────────────────────────────────────────────────────────────────
def sail_(K):
    Y.mode(True); r = np.random.default_rng(1770); T = Things(L, lambda v: v, _q(0.0, 0)); P = hull(T, r); S, R, V = rig(T); x, d = 0.0, 12.9
    T.put("boat", 10.6, 0.0, UPD(10.6) + 0.3, 0.0, s=0.6)
    fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], fit
