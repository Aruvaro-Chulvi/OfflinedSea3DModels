"""
The Endurance: whole (mode(True)) as she sailed in 1914-15, or as the wreck at 3,008 m in the Weddell Sea. Used by Q911858_endurance.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

Profile, rig, funnel, poop and boats after Frank Hurley's photographs, not drawings; the wreck after the published images of the 2022 survey: upright and proud
of the mud, the masts down over her port side, the funnel lying on deck, the wheel, the after deckhouse and the taffrail standing, the bow and the waist broken by the ice.
The rooms and all that is inside are approximate. Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from hullkit import Things, _q
from meshkit import Mesh, merge, box, cyl, lathe, tube, fbm, sstep
from wreckkit import refine, wall
from yardkit import Lay, engine, screw, keep
from woodkit import Wooden, Copies, timber, spar, bent, crow, rope, shrouds, sail, furled, barrel, crate, anchor, windlass, pan, quat, axis_q, P2

L, B, WL, MD = 44.0, 7.6, 4.5, 6.3
FCE, PO = 7.6, 31.2                                                 # end of the forecastle, break of the poop
T1, FL = 4.0, 1.1                                                   # the 'tween deck, the floor of the hold and of the engine room
FM, MM, ZM = 8.8, 19.6, 32.0                                        # the three masts
HATCH, SKY = (15.2, 17.6, 1.15), (27.0, 30.0, 0.95)
ER = (22.2, 31.6)
C_NEW = dict(hull=(0.055, 0.055, 0.06), low=(0.2, 0.13, 0.08), deck=(0.6, 0.5, 0.36), rib=(0.45, 0.33, 0.2), rail=(0.5, 0.33, 0.18), teak=(0.52, 0.32, 0.16), white=(0.82, 0.8, 0.72), gold=(0.8, 0.62, 0.2), spar=(0.58, 0.44, 0.26), sup=(0.8, 0.77, 0.68),
             fun=(0.07, 0.07, 0.075), buff=(0.5, 0.5, 0.48), black=(0.06, 0.06, 0.065), grey=(0.4, 0.4, 0.4), brass=(0.66, 0.5, 0.2), rope=(0.3, 0.25, 0.18), cloth=(0.86, 0.83, 0.73), iron=(0.3, 0.28, 0.26))
C_NEW["in"] = (0.62, 0.5, 0.34)
C_OLD = dict(hull=(0.17, 0.16, 0.145), low=(0.3, 0.24, 0.17), deck=(0.45, 0.41, 0.31), rib=(0.4, 0.31, 0.2), rail=(0.55, 0.47, 0.34), teak=(0.52, 0.35, 0.19), white=(0.56, 0.53, 0.45), gold=(0.66, 0.54, 0.24), spar=(0.54, 0.44, 0.3), sup=(0.5, 0.47, 0.37),
             fun=(0.36, 0.25, 0.17), buff=(0.45, 0.36, 0.26), black=(0.24, 0.2, 0.16), grey=(0.42, 0.33, 0.25), brass=(0.55, 0.47, 0.27), rope=(0.33, 0.27, 0.19), cloth=(0.5, 0.47, 0.4), iron=(0.4, 0.28, 0.19))
C_OLD["in"] = (0.46, 0.37, 0.25)

Y = Wooden(L, B, MD, WL, C_NEW, C_OLD, stem=lambda y: 3.4 * np.clip(1 - np.asarray(y, float) / 8.6, 0, 1) ** 1.5, post=lambda y: 4.0 * np.clip((5.5 - np.asarray(y, float)) / 1.9, 0, 1) ** 0.75, sheer=(1.05, 0.7),
           bow=(12.0, 8.0, 1.0, 0.62), bowy=(1.0, 6.5), stern=(15.0, 11.0, 0.03, 0.86, 1.15, 0.9), sterny=(2.4, 6.0), bilge=3.8, full=(1.5, 2.9), rise=(0.93, 1.0, 0.1), strake=0.4, end=3.4)
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist
UPD = lambda d: float(Y.deck_at(d)); t1 = lambda d: T1 + 0.75 * (UPD(d) - MD); fd = lambda d: UPD(d) + 0.95; pd = lambda d: UPD(d) + 1.15
Y.top = lambda d: fd(d) + 0.5 if d <= FCE else pd(d) + 0.42 if d >= PO else UPD(d) + 1.1
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.5)[:, None], C["low"], C["hull"])
LINE1, LINE2 = 5.25, 7.35                                           # the two pale mouldings of the stern, carried along the side


# what the ice and the fall have broken: (d, r, half length, half height, side)
HOLES = ((4.6, 6.2, 2.6, 1.5, -1), (6.8, 4.2, 1.6, 0.9, -1), (3.0, 7.6, 2.0, 0.9, 1), (24.6, 6.9, 5.6, 1.5, 1), (30.4, 6.4, 2.6, 1.7, 1), (17.4, 7.6, 2.2, 0.6, -1), (29.6, 7.4, 2.4, 0.7, -1))


def cut(p, s):
    d = dist(p); r = Y.r_of(d, p[:, 1]); j = Y.ragged(p, 5, 1.1); n = fbm(p, 0.5, 41, 3) - 0.5
    return np.max([(1 - np.hypot((d - a) / u + 0.45 * j / u * np.sign(d - a), (r - b) / v) + 0.9 * n) * 2 for a, b, u, v, e in HOLES if e == s] + [np.full(len(p), -9.0)], 0)


def gone(seed, spots):
    """What is missing of a deck: spots = (d, x, half length, half width); each plank ends where it pleases."""
    def f(p): d = dist(p) + Y.plank_end(p, seed); return np.max([(1 - np.hypot((d - a) / u, (p[:, 0] - b) / v) + 1.0 * (fbm(p, 0.55, seed, 3) - 0.5)) * 2 for a, b, u, v in spots] + [np.full(len(p), -9.0)], 0)
    return f


BROKEN = {"main": gone(11, ((12.2, 2.4, 2.4, 1.3), (22.6, 2.4, 3.2, 1.7), (20.8, -2.6, 1.8, 0.9), (29.0, 2.6, 2.4, 1.6))), "fore": gone(12, ((4.6, -0.6, 2.3, 1.7),)), "poop": gone(13, ((33.4, 2.7, 2.6, 1.1),)), "tween": gone(14, ((9.6, 1.4, 1.5, 1.2), (19.4, -1.4, 1.7, 1.2)))}


def hull(T, r):
    new = Y.NEW; P = Y.sides(0, L, None if new else cut, step=1.1); lo = float(Y.fair(L, 2.0)); P += [Y.close(0.05, float(Y.top(L)) - 0.02)]; k, wd, rb = C["black"], C["teak"], C["rib"]
    P += [timber([(0, float(y), zd(float(Y.stem(y)) - 0.12)) for y in np.linspace(0.1, float(Y.top(0)) + 0.2, 12)], 0.42, 0.5, C["hull"], up=(0, 0, 1)), timber([(0, -0.12, zd(d)) for d in np.linspace(3.4, 40.2, 12)], 0.46, 0.5, C["low"]),
          timber([(0, -0.2, zd(39.75)), (0, 2.4, zd(39.8)), (0, 4.4, zd(40.7))], 0.42, 0.55, C["low"], up=(0, 0, 1))]                       # stem, keel, sternpost
    cd = None if new else BROKEN
    P += [Y.planks(0.5, FCE, fd, (), cd and cd["fore"]), Y.planks(PO, L - 0.15, pd, ((33.6, 38.6, 1.2),), cd and cd["poop"]), Y.planks(0.5, L - 0.6, UPD, [HATCH, SKY, (33.6, 38.6, 1.0), (3.0, 4.6, 0.6)], cd and cd["main"])]
    # bulwarks: inner planking, stanchions, rail
    P += [m for e in (-1, 1) for m in Y.ribs([d for d in np.arange(FCE + 0.7, PO, 1.35) if new or cut(np.array([[e * 3.6, UPD(d) + 0.6, zd(d)]]), e)[0] < 0.1], lambda d: MD - 0.1, lambda d: MD + 1.05, s=(e,), w=0.14, h=0.16, n=3)]
    spans = [(0.02, FCE), (FCE, PO), (PO, L)]
    for a, b in spans:
        for e in (-1, 1):
            q = Y.cap(a, b, 0.34, 0.12, wd, s=(e,), n=max(6, int((b - a) / 1.2)), top=(lambda d, a=a, b=b: float(Y.top(np.clip(d, a + 0.02, b - 0.02)))))
            if not new:
                from wreckkit import tear; q = [tear(refine(m, 0.9), lambda p, e=e: np.maximum(cut(p - [0, 0.3, 0], e), -9), thick=0.1) for m in q]
            P += q
    if new or True:
        for rr, a, b in ((LINE1, 0.4, L), (LINE2, PO - 1.0, L)):
            for e in (-1, 1):
                m = timber(Y.follow(a, b, rr, e, 0.05, 40), 0.12, 0.15, C["white"] if new else C["rail"]); P.append(m if new else __import__("wreckkit").tear(refine(m, 1.0), lambda p, e=e: cut(p, e), thick=0.08))
    # the breaks of forecastle and poop
    for d, y1, dr in ((FCE, fd(FCE), (-2.0, 2.0)), (PO, pd(PO), (-2.1, 2.1))): P.append(Y.bulkhead(d, UPD(d) - 0.03, y1, [] if new else [(x - 0.4, x + 0.4, UPD(d) + 0.05, y1 - 0.08) for x in dr], C["sup"]))
    P += Y.beams_(1.4, FCE, fd, 1.2, w=0.18, h=0.18, knees=False) + Y.beams_(PO + 0.4, L - 1, pd, 1.3, holes=((33.6, 38.6, 1.2),), w=0.18, h=0.18, knees=False)
    # taffrail: iron stanchions and a broad rail round the stern
    for e in (-1, 1):
        ds = np.r_[np.arange(PO + 0.4, L - 3.2, 1.5), L - 2.4, L - 1.3, L - 0.55, L - 0.12]; pts = [(e * max(0, W(d, pd(d)) - 0.12), float(Y.top(d)) + 0.1, zd(d - 0.05)) for d in ds] + [(0, float(Y.top(L)) + 0.1, zd(L - 0.06))]; keepp = [q for q in pts if new or not (e > 0 and L / 2 - q[2] < 37.0)]
        P += [tube([(x, y - 0.1, z), (x, y + 0.72, z)], 0.035, C["iron"], seg=5) for x, y, z in keepp] + ([timber([(x, y + 0.75, z) for x, y, z in keepp], 0.2, 0.09, wd), tube([(x, y + 0.36, z) for x, y, z in keepp], 0.02, C["iron"], seg=4)] if len(keepp) > 1 else [])
    P += stern(); return P + upper(T, r)


def stern():
    """ENDURANCE in brass letters arched on the counter, the star underneath: from the days when she was to be the Polaris."""
    P = []; g = C["gold"]; h = 0.42; y0 = 6.72; txt = "ENDURANCE"; lw = [0.62 * h] * 9; gap = 0.2 * h; tot = sum(lw) + gap * 8; u = -tot / 2; z_ = lambda x, y: _behind(x, y) + 0.05
    for i, ch in enumerate(txt):
        for q in Y.GL[ch].split():
            a = np.array([float(k) for k in q.split(",")]); pts = [np.array([u + (a[0] + (a[2] - a[0]) * t) * lw[i], (a[1] + (a[3] - a[1]) * t) * h]) for t in (0, 0.5, 1)]; pp = []
            for x, y in pts: yy = y0 + y + 0.2 * (1 - (2 * x / tot) ** 2); pp.append((-x, yy, zd(z_(x, yy))))                     # read from astern: her right is starboard
            P.append(timber(pp, 0.075, 0.09, g, up=(0, 0, 1)))
        u += lw[i] + gap
    v, R = [(0, 6.42, zd(z_(0, 6.42)) - 0.09)], 0.33
    for k in range(10): a = P2 + k * math.pi / 5; q = R if k % 2 == 0 else R * 0.4; x, y = q * math.cos(a), 6.42 + q * math.sin(a); v.append((x, y, zd(z_(x, y)) + 0.03))
    P.append(Mesh(v, [(0, 1 + (k + 1) % 10, 1 + k) for k in range(10)], g)); return P


def _behind(x, y):
    """The d of the rounded stern at x across, y high."""
    ds = np.linspace(L - 4.0, L, 90); w = np.array([W(float(d), y) for d in ds]); i = np.nonzero(w >= abs(x))[0]; return float(ds[i[-1]]) if len(i) else L


def upper(T, r):
    """What stands on deck."""
    P = []; new = Y.NEW; k, s, wd, g = C["black"], C["sup"], C["teak"], C["grey"]; y = UPD
    P += [m for m in Y.coaming(HATCH[0], HATCH[1], HATCH[2], y(16.4) - 0.04, 0.5, col=wd)]
    w = (0.4, 0.4, 1.35, 1.3)
    if new:                                                          # galley house, chart house with the bridge over it, engine casing, skylight
        P += Y.house(T, 10.4, 14.4, 1.7, y(12) - 0.06, y(12) + 2.05, w, doors=((12.9, 1),), rot=0, seed=60, col=s, round_=True) + [box(3.8, 0.1, 4.4, C["deck"]).T(0, y(12) + 2.04, zd(12.4)), cyl(0.12, 0.12, 1.3, k, seg=8).T(0.8, y(12) + 2.1, zd(11.4))]
        P += Y.house(T, 21.0, 23.8, 1.6, y(22) - 0.06, y(22) + 2.1, w, doors=((22.9, -1),), rot=0, seed=63, col=wd, round_=True) + [box(7.3, 0.1, 2.5, C["deck"]).T(0, y(22) + 2.1, zd(22.4))]
        b = y(22) + 2.18; P += Y.rail([(-3.55, b, zd(23.6)), (-3.55, b, zd(21.25)), (3.55, b, zd(21.25)), (3.55, b, zd(23.6))], 3, col=wd) + [box(7.1, 0.85, 0.04, C["cloth"]).T(0, b + 0.08, zd(21.22))] + [tube([(e * 3.4, y(22), zd(q)), (e * 3.4, b, zd(q))], 0.05, s, seg=5) for e in (-1, 1) for q in (21.3, 23.5)]; T.put("binnacle", 22.0, 0.0, b, 0.0, s=0.8)
        P += [box(2.4, 1.0, 2.6, s).T(0, y(25) - 0.04, zd(25.3))]
        P += Y.funnel(25.0, y(25) + 0.9, 0.62, 0.62, 8.0, 0.35, seg=20)
        T.put("skylight", 28.5, 0.0, y(28.5) + 0.35, 0.0, s=0.75); P += [box(2.0, 0.4, 3.0, wd).T(0, y(28.5) - 0.03, zd(28.5))]
        for e in (-1, 1): T.put("cowl", 26.8, e * 1.9, y(27), 0.0, s=0.6)
    else:                                                            # the wreck: walls of the galley leaning, the casing of the funnel, a coaming
        P += [refine(box(3.4, 1.2, 0.09, s), 1).T(0, y(12) - 0.06, zd(10.4)), refine(box(0.09, 1.5, 2.6, s), 1).R(0, 0, 0.3).T(-1.7, y(12) - 0.06, zd(12.0)), refine(box(2.4, 0.1, 3.4, C["deck"]), 1).R(0.12, 0.2, -0.42).T(0.3, y(12) + 0.55, zd(12.6)), refine(box(2.4, 0.9, 0.08, s), 1).T(0, y(25) - 0.06, zd(24.0)), refine(box(0.08, 0.9, 2.6, s), 1).T(-1.2, y(25) - 0.06, zd(25.3)), refine(box(0.08, 0.8, 2.6, s), 1).T(1.2, y(25) - 0.06, zd(25.3))]
        P += [box(0.1, 0.4, 3.0, wd).T(e * 1.0, y(28.5) - 0.04, zd(28.5)) for e in (-1, 1)] + [box(2.0, 0.4, 0.1, wd).T(0, y(28.5) - 0.04, zd(q)) for q in SKY[:2]]
    # the after deckhouse over the wardroom: panelled, a door and a round window looking at the wheel
    yp = pd(36) - 0.06; h = 1.75; P += Y.house(T, 33.4, 38.8, 1.55, yp, yp + h, (0.42, 0.42, 1.15, 1.25), doors=(), bdoors=(0.75,), rot=0.0, seed=66, col=wd, round_=True, dh=1.6)
    rf = Y.floor(33.2, 39.1, yp + h, lambda d: 1.75, (), C["deck"], step=1.2)
    if new: P += [rf, box(3.5, 0.12, 5.9, C["deck"]).T(0, yp + h - 0.13, zd(36.15))]
    else: P += [Y.planks(33.2, 39.1, yp + h, (), gone(17, ((34.0, 1.0, 2.6, 1.6),)), wide=lambda d: 1.75, step=1.2)] + [timber([(-1.7, yp + h - 0.07, zd(d)), (1.7, yp + h - 0.07, zd(d))], 0.1, 0.12, C["rib"]) for d in (35.8, 37.0, 38.2, 38.9)]
    # wheel and steering gear
    c = np.array([0, pd(40.4) + 1.12, zd(40.35)]); R = 0.66; ang = np.linspace(0, 2 * math.pi, 25); P += [timber([c + (q * math.cos(a), q * math.sin(a), 0) for a in ang], 0.07, 0.07, C["rail"], up=(0, 0, 1), caps=False) for q in (R, R * 0.42)] + [tube([c + (0.1 * math.cos(a), 0.1 * math.sin(a), 0), c + ((R + 0.24) * math.cos(a), (R + 0.24) * math.sin(a), 0)], 0.032, C["rail"], seg=5) for a in ang[:-1:3] + 0.2]
    P += [cyl(0.13, 0.13, 0.3, C["brass"], seg=10).R(P2, 0, 0).T(c[0], c[1], c[2] - 0.15), box(0.4, 1.0, 0.36, wd).T(0, pd(40.4) - 0.04, zd(40.85)), tube([c, c - (0, 0.05, 1.7)], 0.07, C["brass"], seg=7), cyl(0.27, 0.27, 1.25, wd, seg=12).R(-P2, 0, 0).T(0, pd(41) + 0.85, zd(41.1)), box(0.5, 0.75, 0.9, wd).T(0, pd(41.6) - 0.04, zd(41.7))]
    # forecastle: windlass on the main deck, capstan, catheads, anchors
    P += [windlass(2.6, C["rib"], C["iron"], 0.24).T(0, y(6.2), zd(6.0))]
    for e in (-1, 1):
        a = np.array([e * (W(4.4, fd(4.4)) - 0.8), fd(4.4) + 0.5, zd(4.4)]); b = a + (e * 1.7, 0.25, 0.7); P.append(timber([a, b], 0.26, 0.28, C["rib"]))
        if new or e > 0: P.append(anchor(2.3, C["iron"], C["rib"], False).R(0, P2, 0).R(0, 0, e * 0.16).T(e * (W(5.6, 5.6) + 0.42), 4.7, zd(5.6)))
        for d in (2.6, 34.0, 41.2): P += [cyl(0.1, 0.12, 0.6, C["iron"], seg=8).T(e * (W(d, (fd if d < 9 else pd)(d)) - 0.75), (fd if d < 9 else pd)(d) - 0.03, zd(d + q)) for q in (-0.25, 0.25)]
    T.put("capstan", 3.2, 0.0, fd(3.2), 0.0, s=0.55)
    # rudder and screw
    rud = keep([timber([(0, 0.1, zd(40.9)), (0, 2.6, zd(41.0)), (0, 4.6, zd(41.5))], 0.26, [1.5, 1.35, 0.5], C["low"], up=(0, 0, 1))])
    if new: P += [rud, screw(1.35, 2, C["brass"]).T(0, 2.0, zd(40.12)) if False else screw(1.2, 4, C["brass"]).T(0, 1.9, zd(40.15))]
    return P


# ── Rig ──────────────────────────────────────────────────────────────────────
MASTS = ((FM, 34.0, 15.0, 25.6, 0.33, 0.0), (MM, 33.5, 14.5, 25.0, 0.32, 0.5), (ZM, 32.0, 13.5, 24.0, 0.3, 0.7))   # d, height over the deck, lower mast head, topmast head, radius, rake


def rig(T):
    """Masts, yards and gaffs, the standing rigging, and all plain sail."""
    S, R, V = [], [], []; sp, rc, cl = C["spar"], C["rope"], C["cloth"]; at = {}
    for i, (d, H, h1, h2, q, rk) in enumerate(MASTS):
        y = (UPD if d < PO else pd)(d); p = lambda h, d=d, y=y, rk=rk, H=H: np.array([0, y + h, zd(d + rk * h / H)]); at[i] = p; f = np.array([0, 0, 0.32])
        S += [spar(p(-0.1), p(h1 + 1.0), q, q * 0.72, sp, 12), spar(p(h1 - 1.2) + f, p(h2 + 0.8) + f, q * 0.66, q * 0.42, sp, 10), spar(p(h2 - 0.8) + f * 0.4, p(H) + f * 0.4, q * 0.38, q * 0.16, sp, 8), box(1.5, 0.14, 1.1, sp).T(*(p(h1 - 0.9) + f * 0.5)), box(0.34, 0.24, 0.75, C["iron"]).T(*(p(h1 + 0.6) + f * 0.4)), box(1.0, 0.08, 0.6, sp).T(*(p(h2 - 0.5) + f * 0.6))]
        for e in (-1, 1):
            yy = float(Y.top(d + 0.8)) + 0.15; ft = [(e * (W(d + a, UPD(d)) + 0.12), yy, zd(d + a)) for a in (-0.3, 0.45, 1.2, 1.95)]; R += shrouds(ft, p(h1 - 0.7) + (e * 0.28, 0, 0), rc, deadeyes=C["rib"]) + shrouds([p(h1 - 0.85) + (e * 0.7, 0, z) for z in (0.45, 0.0, -0.4)], p(h2 - 0.4) + f + (e * 0.12, 0, 0), rc, r=0.022); S.append(timber([(e * (W(d + a, UPD(d)) + 0.1), yy - 0.5, zd(d + a)) for a in (-0.6, 2.2)], 0.3, 0.08, C["hull"]))
            R += [rope([(e * (W(d + 2.6, UPD(d)) + 0.05), yy, zd(d + 2.6)), p(h2) + f], rc, 0.022), rope([(e * (W(d + 3.0, UPD(d)) + 0.05), yy, zd(d + 3.0)), p(H - 1)], rc, 0.02)]
    p = at[1]; S.append(lathe([(0.0, 0), (0.42, 0), (0.48, 0.6), (0.42, 1.15), (0.38, 1.15), (0.38, 0.1)], C["sup"], seg=12).T(*(p(27.4) + (0, 0, 0.45))))                                            # the crow's nest, a barrel
    # yards of the foremast and their sails
    fm = at[0]; ys = [(9.6, 8.1, 0.6), (15.6, 7.0, 0.7), (22.4, 5.2, 0.6)]; ends = []
    for h, w, z in ys: c = fm(h) + (0, 0, z); S.append(spar(c - (w, 0, 0), c + (w, 0, 0), 0.19, 0.08, sp, 8, 9, mid=True)); ends.append((c, w))
    def sq(c, w, c2, w2, bel, cut_=0.35): V.append(sail([c + (w * 0.93, -0.18, 0.1), c + (-w * 0.93, -0.18, 0.1), c2 + (-w2 * 0.9, cut_, 0.25), c2 + (w2 * 0.9, cut_, 0.25)], cl, bel, 11, side=-1))
    c, w = ends[0]; sq(c, w, np.array([0, UPD(8) + 3.3, c[2] + 0.4]), w * 0.86, 0.9, 0.0); sq(ends[1][0], ends[1][1], c, w, 0.9); sq(ends[2][0], ends[2][1], ends[1][0], ends[1][1], 0.8)
    for (c, w), h in zip(ends, (14.0, 24.4, 27.4)):
        for e in (-1, 1): R += [rope([c + (e * w * 0.95, 0.05, 0), fm(h) + (0, 0, 0.3)], rc, 0.02), rope([c + (e * w * 0.97, 0, 0), at[1](min(h - 3, 20)) + (0, 0, 0.2)], rc, 0.018, 0.4)]
    # gaff sails of the main and the mizzen
    for i, (hj, gl, bl, hb, up_) in ((1, (12.6, 6.6, 7.2, 3.0, 5.4)), (2, (12.0, 8.0, 9.6, 2.5, 6.0))):
        q = at[i]; j, pk = q(hj) - (0, 0, 0.3), q(hj) + (0, up_, -0.3 - gl * 0.8); tk, cw = q(hb) - (0, 0, 0.3), q(hb) + (0, 0.35, -bl); S.append(spar(j + (0, 0, 0.1), pk + (0, 0.3, -0.35), 0.13, 0.08, sp, 8))
        if i == 2: S.append(spar(tk + (0, -0.15, 0.1), cw + (0, 0, -0.5), 0.16, 0.1, sp, 8))
        V.append(sail([j - (0, 0.15, 0.1), pk - (0, 0.15, 0), cw, tk], cl, 0.55, 11)); R += [rope([pk + (0, 0.2, -0.2), q(20.0)], rc, 0.02), rope([cw + (0, 0, -0.2), (0.6, pd(42) + 0.3, zd(42.0)) if i == 2 else (1.6, UPD(29) + 0.2, zd(27.0))], rc, 0.022)]
    # bowsprit, jib-boom, stays and headsails
    a = np.array([0, fd(3.4) + 0.1, zd(3.6)]); b = a + (0, 2.6, 10.8); S += [spar(a, a + (b - a) * 0.72, 0.27, 0.2, sp, 11), spar(a + (b - a) * 0.5 + (0, 0.26, 0), b + (0, 0.35, 0.6), 0.14, 0.08, sp, 8)]; tip = lambda t: a + (b - a) * t + (0, 0.2, 0)
    for t, h in ((0.55, h1_(0)), (0.7, 14.4), (0.86, 22.6), (0.98, 25.0)): R.append(rope([tip(t), fm(h) + (0, 0, 0.3)], rc, 0.034))
    for t, h, q in ((0.56, 13.6, 2.2), (0.72, 17.2, 1.0), (0.94, 21.4, -0.2)): u, v = tip(t), fm(h) + (0, 0, 0.35); V.append(sail([u + (v - u) * 0.86, np.array([0.7, float(Y.top(4)) + 1.0 + (2.2 - q) * 0.9, zd(5.4 - (2.2 - q) * 2.2)]), u + (v - u) * 0.05 + (0, 0.1, 0)], cl, 0.5, 9))
    R += [rope([tip(0.7), (0, 3.4, zd(float(Y.stem(3.4))))], C["iron"], 0.035), rope([tip(0.98), tip(0.7) - (0, 2.0, 0)], rc, 0.025), rope([tip(0.7) - (0, 2.0, 0), tip(0.7)], rc, 0.03)] + [rope([tip(0.7), (e * W(3.4, 7), 7.2, zd(3.6))], rc, 0.028) for e in (-1, 1)]
    for i in (1, 2): q, o = at[i], at[i - 1]; R += [rope([q(MASTS[i][2] - 0.6), o(1.4 if i == 1 else 6.5) - (0, 0, 0.3)], rc, 0.032), rope([q(MASTS[i][3]), o(MASTS[i - 1][2]) - (0, 0, 0.3)], rc, 0.026), rope([q(MASTS[i][1] - 0.6), o(MASTS[i - 1][3])], rc, 0.02)]
    return S, R, V


def h1_(i): return MASTS[i][2] - 1.0


# ── Inside ───────────────────────────────────────────────────────────────────
def inside(T, Q, r):
    P = []; C_ = C; n, wd, k = C["in"], C["rib"], C["iron"]; UN = lambda d: UPD(d) - 0.02
    # frames and the inner planking, the 'tween deck with its beams, the floors
    ceil = lambda d: UPD(d) - 0.04
    P += Y.sides(4.2, 40.0, lambda p, s: np.maximum(cut(p, s) + 0.5, -9), inset=0.42, r0=0.8, top=ceil, col=n, step=1.6, thick=0.1); P += Y.ribs(np.arange(4.6, 39.5, 0.75), 0.9, lambda d: MD - 0.15, w=0.3, h=0.26, inset=0.03, n=7)
    P += Y.beams_(2.4, 40.5, UPD, 1.35, holes=[HATCH, SKY, (33.6, 38.6, 1.0), (20.4, 25.0, 0.0)][:3], w=0.26, h=0.26, less=0.4)
    P += [Y.planks(2.6, ER[0], t1, [HATCH], BROKEN["tween"], less=0.42), Y.planks(ER[1], 41.0, lambda d: t1(d) + 0.1, (), None, less=0.42), Y.planks(5.0, ER[0], FL, (), None, less=0.42), Y.planks(ER[0], ER[1], FL, (), None, col=C["iron"], less=0.42)]
    P += Y.beams_(4.0, ER[0], t1, 1.5, holes=[HATCH], w=0.24, h=0.24, less=0.42, knees=False)
    for d, y0 in ((7.9, FL), (ER[0], FL), (ER[1], FL)): P.append(Y.bulkhead(d, y0, ceil(d), [(-1.9, -1.1, t1(d) + 0.05, t1(d) + 1.75)] if d != ER[1] else [(1.0, 1.8, T1 + 0.4, T1 + 2.0)], n))
    for d, x in ((12.0, 0.0), (14.0, 0.0), (18.9, 0.0)): P += [timber([(x, FL, zd(d)), (x, t1(d) - 0.2, zd(d))], 0.2, 0.2, wd), timber([(x, t1(d), zd(d)), (x, UPD(d) - 0.24, zd(d))], 0.18, 0.18, wd)]
    P += [cyl(0.33, 0.33, UPD(d) - FL + 0.02, C["spar"], seg=12).T(0, FL, zd(d)) for d in (FM, MM)] + [cyl(0.3, 0.3, 2.9, C["spar"], seg=12).T(0, T1 + 0.4, zd(ZM))]
    # the forecastle: bunks in two tiers along the sides
    for e in (-1, 1):
        for d in (4.4, 6.4):
            for h in (0.35, 1.2): x = W(d - 0.8, t1(d) + h) - 0.9; P += [timber([(e * x, t1(d) + h, zd(d - 0.85)), (e * x, t1(d) + h, zd(d + 0.85))], 0.7, 0.06, wd), timber([(e * (x - 0.36), t1(d) + h + 0.1, zd(d - 0.85)), (e * (x - 0.36), t1(d) + h + 0.1, zd(d + 0.85))], 0.05, 0.22, wd)]
        # "the Ritz", the hold where they wintered: cubicles of planks, a long table, benches, the stove
        for d in (9.6, 11.6, 13.6): x = W(d, t1(d) + 0.5) - 0.45; P += [refine(box(1.5, 1.6, 0.05, n), 1.2).T(e * (x - 0.75), t1(d) - 0.02, zd(d)), timber([(e * (x - 0.45), t1(d) + 0.45, zd(d + 0.12)), (e * (x - 0.45), t1(d) + 0.45, zd(d + 1.85))], 0.75, 0.06, wd)]
    y = t1(12); P += [pan(0.9, 3.4, 0.74, wd).T(0.0, y - 0.01, zd(11.4 + 0.0)), pan(0.26, 3.2, 0.44, wd).T(0.8, y - 0.01, zd(11.4)), pan(0.26, 3.2, 0.44, wd).R(0, 0.3, 0).T(-0.95, y - 0.01, zd(11.3)), cyl(0.27, 0.3, 0.85, k, seg=12).T(-0.9, t1(18), zd(18.4)), tube([(-0.9, t1(18) + 0.8, zd(18.4)), (-0.9, UPD(18.4) - 0.05, zd(18.4))], 0.09, k, seg=7)]
    for _ in range(9): Q.put("plate", r.uniform(10, 12.8), r.uniform(-0.35, 0.35), y + 0.735, r.uniform(0, 6))
    # the hold: cases, coal, barrels
    for d in np.arange(9.0, 21.5, 0.85):
        for e in (-1, 1):
            for j in range(2):
                if r.random() < 0.72: x = W(d, FL + 0.2 + 0.6 * j) - 0.95; Q.put("crate" if r.random() < 0.7 else "cask", d + r.normal(0, 0.06), e * x, FL + 0.56 * j, r.normal(0, 0.12), s=0.95)
    for _ in range(46): Q.flat(f"plank{r.integers(3)}", r.uniform(9.6, 20.5), r.normal(0, 0.6), FL + 0.02, r.uniform(0, 6.28), r.normal(0, 0.06), s=r.uniform(0.65, 1.0))
    # boiler and engine
    T.put("boiler", 24.6, 0.0, FL + 0.05, math.pi, s=(0.62, 0.62, 0.5)); m = engine((0.28, 0.42, 0.62), 2.9, C, 3.6, 1.7); P += [m.T(0, FL, zd(27.2)), cyl(0.11, 0.11, 9.2, k, seg=8).R(-P2, 0, 0).T(0, FL + 0.8, zd(30.8))] + [timber([(-0.8, FL + 0.55, zd(d)), (0.8, FL + 0.55, zd(d))], 0.3, 0.3, wd) for d in (32.6, 35.0, 37.4)]
    P += Y.pipes(23.0, 31.2, ((5.3, 2.5, 0.08), (5.45, -2.5, 0.08), (3.3, 3.0, 0.06)), (28.4,), k) + [Y.grating(0.8, 4.4, k).T(e * 2.1, FL + 2.0, zd(28.6)) for e in (-1, 1)] + [timber([(e * 1.7, FL + 1.96, zd(d)), (e * 2.9, FL + 1.96, zd(d))], 0.08, 0.08, k) for e in (-1, 1) for d in (26.8, 28.6, 30.4)] + Y.ladder((1.4, FL, zd(26.4)), (1.4, UPD(26) - 0.3, zd(27.2)), 0.5, k)
    for e in (-1, 1): P += [refine(box(0.07, 2.3, 3.2, k), 1.2).T(e * 1.75, FL, zd(24.4))]
    # the cabins aft and the wardroom
    ya = T1 + 0.4
    for e in (-1, 1):
        for d in (33.8, 35.9, 38.0):
            P.append(refine(box(1.5, 1.95, 0.05, n), 1.2).T(e * (min(W(d, 5.6), 3.3) - 1.1), ya - 0.02, zd(d + 1.0))); T.put("bed", d + 0.1, e * (W(d + 1, ya + 0.6) - 0.95), ya + 0.02, 0.0, s=0.82)
        P.append(refine(box(0.05, 1.95, 5.4, n), 1.3).T(e * 1.45, ya - 0.02, zd(35.6)))
    P += [pan(0.95, 2.4, 0.74, C["teak"]).T(0, pd(36) - 1.2, zd(36.2)) if False else pan(0.95, 2.4, 0.74, C["teak"]).T(0, ya - 0.01, zd(36.0))]; P += Y.ladder((-0.7, ya, zd(38.2)), (-0.7, pd(38) - 0.02, zd(38.5)), 0.6, wd)
    P += [Y.drift(a, b, y0, lambda d, y0=y0: W(d, (y0(d) if callable(y0) else y0) + 0.1) - 0.45, 180 + i, q, holes=[HATCH] if i == 0 else [], step=1.0) for i, (a, b, y0, q) in enumerate(((8.2, 22.0, t1, 0.12), (5.4, 22.0, FL, 0.35), (22.4, 31.4, FL, 0.3), (31.9, 40.0, lambda d: t1(d) + 0.1, 0.14)))]
    return P


# ── The wreck ────────────────────────────────────────────────────────────────
OUT = ("bitts", "capstan", "winch", "cowl", "boat", "door", "window", "porthole", "binnacle", "skylight")
LAY = Lay(L, math.radians(2.5), 0.0, L / 2, 300, trim=-0.012, warp=0.12)


def kinds(Q):
    for i in range(3): Q.add(f"plank{i}", bent(2.6 + 0.5 * i, 0.26, 0.1, 0.1 * (i - 1), C["rib"], 30 + i, 5), "steel")
    for i in range(2): Q.add(f"beam{i}", bent(3.4 + i, 0.24, 0.24, 0.12 * i, C["rib"], 40 + i, 5), "steel")
    return Q.add("crate", crate(), "steel").add("cask", barrel(), "steel").add("plate", lathe([(0, 0.004), (0.07, 0.0), (0.125, 0.022), (0.12, 0.03), (0, 0.012)], (0.78, 0.77, 0.72), seg=12), "china")


def fallen(r):
    """Masts, yards, funnel and ropes, where the images show them: over the port side, along the deck, on the bottom."""
    P = []; sp, rc = C["spar"], C["rope"]; y = lambda d: UPD(d) + LAY.lift; b = lambda x, h, d: np.array([x, h, zd(d)])
    P += [spar(b(0, y(FM) - 0.2, FM), b(0.35, y(FM) + 1.5, FM), 0.33, 0.31, sp, 11, broken=3), spar(b(0, y(MM) - 0.2, MM), b(0.25, y(MM) + 1.1, MM + 0.1), 0.32, 0.3, sp, 11, broken=4), spar(b(0, y(ZM) + 0.9, ZM), b(-0.4, y(ZM) + 3.0, ZM + 0.5), 0.3, 0.28, sp, 11, broken=5)]
    P += [spar(b(2.2, y(9) + 1.35, 8.6), b(5.6, 0.28, 2.4), 0.3, 0.24, sp, 11, 7, broken=6), spar(b(6.6, 0.3, 10.8), b(9.2, 0.22, -1.6), 0.24, 0.14, sp, 10, 7), spar(b(-0.9, y(20) + 0.42, 21.4), b(1.5, y(12) + 1.0, 8.2), 0.31, 0.24, sp, 11, 8, broken=7),
          spar(b(1.2, y(24) + 1.0, 21.6), b(3.9, y(30) + 1.15, 33.8), 0.3, 0.22, sp, 11, 8, broken=8), spar(b(-1.9, y(26) + 0.36, 20.6), b(-2.3, y(31) + 0.6, 31.0), 0.2, 0.12, sp, 9, 6), spar(b(-0.2, y(36) + 3.1, 33.4), b(3.6, y(40) + 2.05, 42.6), 0.17, 0.1, sp, 9, 5),
          spar(b(3.3, y(15) + 1.2, 12.0), b(8.4, 0.2, 16.8), 0.18, 0.1, sp, 9, 7, mid=True), spar(b(3.0, y(22) + 0.6, 23.0), b(7.6, 0.2, 27.6), 0.19, 0.12, sp, 9, 6), spar(b(6.2, 0.2, 20.4), b(11.4, 0.18, 29.6), 0.17, 0.08, sp, 8, 7, mid=True), spar(b(-6.0, 0.18, 12.0), b(-8.2, 0.16, 21.5), 0.16, 0.08, sp, 8, 6, mid=True), spar(b(1.4, y(2) + 1.5, 2.6), b(4.6, 0.5, -4.6), 0.25, 0.2, sp, 10, 6, broken=9)]
    f = keep(Y.funnel(L / 2, 0, 0.62, 0.62, 6.4, 0, rot=0.16, pipe=False, seg=20)); f = f.T(0, -3.2, 0).R(P2, 0, 0).R(0, 0.5, 0).T(0.7, y(29) + 1.35, zd(28.6)); P.append(f)
    for i in range(26):                                                # rigging, slack over the rails
        e = 1 if i % 4 else -1; d = r.uniform(3, 41); x = W(d, UPD(d)); h = y(d) + (1.2 if d < PO else 1.65); ln = r.uniform(2.5, 6.5); pts = [b(e * (x - r.uniform(0.3, 1.4)), y(d) + (0.1 if d < PO else 1.3), d + r.normal(0, 0.5)), b(e * (x - 0.05), h + 0.08, d), b(e * (x + 0.22), h - 0.7, d)] + [b(e * (x + 0.25 + 0.02 * q * q), max(0.08, h - q), d + 0.16 * q * (1 if i % 2 else -1)) for q in np.arange(1.6, ln, 0.9)]
        P.append(tube(pts, r.uniform(0.03, 0.045), rc, seg=4))
    for i in range(13):                                                # coils and tangles on deck
        d = r.uniform(4, 42); u = r.uniform(-1.9, 1.9); yy = y(d) + (0.98 if d < FCE else 1.2 if d > PO else 0.04) + 0.05; q = r.uniform(0.25, 0.6); P.append(tube([b(u + q * (1 + 0.05 * t) * math.cos(t), yy + 0.05 * abs(math.sin(2.3 * t)) + 0.012 * t, d + q * math.sin(t)) for t in np.linspace(0, r.uniform(7, 13), 22)], 0.035, rc, seg=4))
    return P


def wreck():
    Y.mode(False); r = np.random.default_rng(1915); T = Things(L, LAY, LAY.turn, OUT); Q = kinds(Copies(L, LAY, LAY.turn)); G = kinds(Copies(L, Lay(L, 0, 0, L / 2, 1, warp=0), _q(0.0, 0)))
    h = keep(hull(T, r)); i = keep(inside(T, Q, r)); q = dist(h.v); LAY.rest(h.v[(h.v[:, 1] < 1.2) & (q > 8) & (q < 38)], 1.7, 1.0); h.v, i.v = LAY(h.v), LAY(i.v); print("lift", round(float(LAY.lift), 2))
    g = fallen(r); rud = timber([(0, 0, -2.2), (0, 0, 0), (0, 0, 2.2)], [1.4, 1.3, 0.5], 0.26, C["low"]).R(0.05, 0.6, 0.1).T(-1.6, 0.3, zd(45.2)); g.append(rud)
    lift = LAY.lift
    for _ in range(150):                                               # timbers on the bottom, most on the port side
        e = 1 if r.random() < 0.72 else -1; d = r.uniform(0, 42); G.flat(r.choice(["plank0", "plank1", "plank2", "beam0", "beam1"], p=[0.27, 0.27, 0.24, 0.12, 0.1]), d, e * (W(min(max(d, 1), 43), 5.5) + 0.9 + abs(r.normal(0, 2.4))), -0.02, r.uniform(0, 6.28), r.normal(0, 0.05), s=r.uniform(0.7, 1.25))
    for _ in range(190):                                               # and on the decks
        d = r.uniform(2, 42); up = UPD(d) + (0.95 if d < FCE else 1.15 if d > PO else 0); u = r.uniform(-1, 1) * max(0.2, W(d, up) - 1.2)
        q = np.array([[u, up, zd(d)]]); lost = BROKEN["fore" if d < FCE else "poop" if d > PO else "main"](q)[0] > -0.5 or any(a - 0.5 < d < b + 0.5 and abs(u) < c + 0.5 for a, b, c in (HATCH, SKY, (10.2, 14.6, 1.8), (24.0, 26.8, 1.3)) if FCE < d < PO)
        if lost or abs(d - FCE) < 0.8 or abs(d - PO) < 0.8 or (32.5 < d < 39.8 and abs(u) < 2.0) or (abs(d - 40.6) < 1.6 and abs(u) < 1.2): continue
        Q.flat(r.choice(["plank0", "plank1", "plank2", "beam0"], p=[0.32, 0.3, 0.28, 0.1]), d, u, up, r.normal(P2, 0.5), r.normal(0, 0.05), s=r.uniform(0.6, 0.95))
    for _ in range(7): d = r.uniform(33, 42); Q.put("plate", d, r.choice([-1, 1]) * r.uniform(1.8, 2.2), pd(d) + 0.02, 0)
    out = [("hull_section", h), ("hull_inside", i), ("debris_field", keep(g), "loose")]
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], (T,), Q.list("inside_") + G.list("loose_")


# ── In 1914 ──────────────────────────────────────────────────────────────────
def sail_(K):
    Y.mode(True); r = np.random.default_rng(1914); T = Things(L, lambda v: v, _q(0.0, 0), OUT); P = hull(T, r); P = Y.waterline(P[:2], WL - 0.5) + P[2:]; S, R, V = rig(T)
    for e, d in ((-1, 18.2), (1, 18.2), (-1, 27.8)):                                                    # the boats on their davits
        x = e * (W(d, 7) + 0.75); T.put("boat", d, x, UPD(d) + 1.75, 0.0, s=0.72); P += [tube([(e * (W(d + q, 7) - 0.1), UPD(d) - 0.05, zd(d + q)), (e * (W(d, 7) - 0.05), UPD(d) + 2.4, zd(d + q)), (e * W(d, 7) + e * 0.25, UPD(d) + 3.1, zd(d + q)), (x, UPD(d) + 3.35, zd(d + q))], 0.07, C["white"], seg=7) for q in (-2.2, 2.2)]; R += [tube([(x, UPD(d) + 3.3, zd(d + q)), (x, UPD(d) + 2.3, zd(d + q))], 0.03, C["rope"], seg=4) for q in (-2.2, 2.2)]
    P += [box(1.0, 0.8, 1.1, C["rib"]).T(e * (W(d, 6.4) - 0.85), UPD(d) - 0.03, zd(d)) for d in np.arange(10.6, 17.6, 1.25) for e in (-1, 1)]                          # the kennels of the dogs
    P += [crate().T(x, UPD(d) - 0.02 + q, zd(d)) for x, d, q in ((0.3, 14.9, 0), (-0.9, 19.0, 0), (0.7, 20.4, 0), (0.7, 20.4, 0.6))]
    fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)]; m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], fit
