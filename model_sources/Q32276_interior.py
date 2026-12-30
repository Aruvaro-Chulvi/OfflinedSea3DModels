"""
What there is inside the bow section of the SS Thistlegorm, so it can be explored: beams, pillars, stringers, pipes and
ladders of the holds, the silt on their floors, the forecastle store, the cabins and the bridge, the engine room's
gratings; and the war cargo (props baked in Blender, tools/blender/war_cargo.py) placed after the surveys.
Used by Q32276_thistlegorm.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.
The arrangement of the holds follows the published surveys and dive guides; fittings, cabins and pipes are a
reasonable reconstruction for a tramp steamer of 1940, not surveyed.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, grid, tube, sstep, fbm
from wreckkit import refine, tear, eaten, wall, sheet
import cargokit as CK

WOOD, SILT, ROPE = (0.36, 0.28, 0.19), (0.5, 0.45, 0.36), (0.4, 0.34, 0.24)


def interior(G):
    g = lambda *n: [G[k] for k in n]
    zd, hw, half, deck_y, dist, sag, knock = g("zd", "hw", "half", "deck_y", "dist", "sag", "knock")
    TW, TT, FC, HHW, BREAK, RIB, B, HATCHES, BULK = g("TW", "TT", "FC", "HHW", "BREAK", "RIB", "B", "HATCHES", "BULKHEADS")
    GREY_D, STEEL, GREY_L, RAILC = G["GREY_D"], G["STEEL"], G["GREY_L"], G["GREY"]
    r = np.random.default_rng(1940)
    P = []
    holds = [(14, 29.5, HATCHES[0]), (29.5, 46.5, HATCHES[1]), (46.5, 56.5, HATCHES[2])]
    wide = lambda d, y: hw(zd(d), y) - 0.1

    def bar(a, b, h, w, col, n=1):
        """An angle bar from a to b: a web h deep hanging down and a flange w wide along the bottom."""
        a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, n + 1)[:, None]; p = a + (b - a) * t
        s = np.cross(b - a, [0, 1, 0]); s /= np.linalg.norm(s)
        v = np.vstack([p, p - [0, h, 0], p - [0, h, 0] + s * w]); m = n + 1; i = np.arange(n)
        f = np.vstack([np.stack([i, i + 1, m + i + 1], 1), np.stack([i, m + i + 1, m + i], 1), np.stack([m + i, m + i + 1, 2 * m + i + 1], 1), np.stack([m + i, 2 * m + i + 1, 2 * m + i], 1)])
        return Mesh(v, f, col)

    # ── beams under both decks, girders along the hatches, brackets to the ribs ──
    beams = []
    for a, b, (h0, h1) in holds:
        for d in np.arange(math.ceil(a / RIB) * RIB, b, RIB):
            for yf in (lambda q: deck_y(q), lambda q: TW):
                y = yf(d) - 0.02; W = wide(d, y - 0.3)
                spans = [(-W, -HHW), (HHW, W)] if h0 <= d <= h1 else [(-W, W)]
                for x0, x1 in spans:
                    beams.append(bar((x0, y, zd(d)), (x1, y, zd(d)), 0.26, 0.12, GREY_D, 4 if spans[0][1] < 0 else 6))
                for s in (-1, 1):
                    beams.append(Mesh([(s * W, y - 0.02, zd(d)), (s * (W - 0.75), y - 0.02, zd(d)), (s * (W + 0.0), y - 0.95, zd(d))], [(0, 1, 2)], GREY_D))
        for yf in (lambda q: deck_y(q), lambda q: TW):
            for s in (-1, 1):
                beams.append(bar((s * HHW, yf(h0) - 0.02, zd(h0)), (s * HHW, yf(h1) - 0.02, zd(h1)), 0.48, 0.18 * s, GREY_D, 6))
            for q in (h0, h1):
                beams.append(bar((-HHW, yf(q) - 0.02, zd(q)), (HHW, yf(q) - 0.02, zd(q)), 0.4, 0.15, GREY_D, 4))
        for s in (-1, 1):                                                 # the lip of the 'tween deck hatch
            beams.append(box(0.08, 0.22, h1 - h0, GREY_D).T(s * (HHW + 0.04), TW, zd((h0 + h1) / 2)))
        for q in (h0, h1):
            beams.append(box(2 * HHW, 0.22, 0.08, GREY_D).T(0, TW, zd(q)))
    beams = merge(beams)
    lim = lambda p: np.where((p[:, 1] > TW + 1.5), sag(p), 0.0)
    beams.v[:, 1] -= lim(beams.v)                                         # what fell with the deck on the port side of hold 1
    P.append(beams)

    # ── pillars, stringers, the wooden battens that kept the cargo off the plating ──
    for a, b, (h0, h1) in holds:
        for q in (h0 + 0.1, h1 - 0.1):
            for s in (-1, 1):
                for y0, y1 in ((TT, TW - 0.35), (TW, deck_y(q) - 0.4)):
                    if s > 0 and q < 28 and y0 > TT:                      # gone with the deck
                        continue
                    lean = r.normal(0, 0.05)
                    P.append(tube([(s * (HHW + 0.2), y0, zd(q)), (s * (HHW + 0.2) + lean, (y0 + y1) / 2, zd(q)), (s * (HHW + 0.2), y1, zd(q))], 0.1, STEEL, seg=8))
                    P.append(box(0.42, 0.04, 0.42, STEEL).T(s * (HHW + 0.2), y0, zd(q)))
        ds = np.linspace(a + 0.3, b - 0.3, 9)
        for s in (-1, 1):
            for y in (3.4, 4.8, TW + 1.4):
                pts = [(s * (wide(d, y) - 0.36), y, zd(d)) for d in ds]
                for p0, p1 in zip(pts[:-1], pts[1:]):
                    P.append(bar(p0, p1, 0.18, 0.1 * s, GREY_D))
            for y in np.arange(2.2, TW - 0.5, 0.42):
                for d0, d1 in zip(ds[:-1], ds[1:]):
                    if r.random() < 0.42:
                        q0, q1 = (s * (wide(d0, y) - 0.5), y + r.normal(0, 0.03), zd(d0)), (s * (wide(d1, y) - 0.5), y + r.normal(0, 0.06) - (0.5 if r.random() < 0.15 else 0), zd(d1))
                        P.append(tube([q0, q1], 0.075, WOOD, seg=4))

    # ── stiffeners on the bulkheads, frames of the doors ──
    for bh in (14, 29.5, 46.5, 56.5):
        for x in np.arange(-7.2, 7.3, 0.9):
            yt = deck_y(bh) - 0.15; ylo = next((y for y in np.arange(TT, yt, 0.25) if wide(bh, y) > abs(x) + 0.4), None)
            if ylo is None or yt - ylo < 1:
                continue
            w = G["PASS"].get(bh)
            cuts = [(ylo, yt)]
            if w and abs(x - w[0]) < (0.95 if len(w) == 4 else 1.7):
                cuts = [(ylo, TW - 0.1), (TW + (2.3 if len(w) == 4 else 3.1), yt)]
            for s in (-1, 1):
                for y0, y1 in cuts:
                    v = [(x, y0, zd(bh)), (x, y1, zd(bh)), (x, y0, zd(bh) + s * 0.17), (x, y1, zd(bh) + s * 0.17), (x + 0.1, y0, zd(bh) + s * 0.17), (x + 0.1, y1, zd(bh) + s * 0.17)]
                    P.append(Mesh(v, [(0, 1, 3), (0, 3, 2), (2, 3, 5), (2, 5, 4)], GREY_D))
        w = G["PASS"].get(bh)
        if w and len(w) == 4:
            for s in (-1, 1):
                P.append(box(0.1, 2.15, 0.36, STEEL).T(w[0] + s * 0.68, TW, zd(bh)))
            P.append(box(1.46, 0.1, 0.36, STEEL).T(w[0], TW + 2.12, zd(bh)))
            P.append(refine(box(1.25, 2.05, 0.06, GREY_D), 0.7).R(0, 1.9, 0).T(w[0] - 0.95, TW + 0.05, zd(bh) + 0.62))        # the door, rusted open

    # ── ladders, pipes, cables hanging ──
    for (a, b, (h0, h1)), x in zip(holds, (2.7, -2.7, 2.7)):
        z = zd(h1 - 0.35)
        for y0, y1 in ((TT, TW + 0.4), (TW + 0.3, deck_y(h1) + 0.9)):
            for s in (-1, 1):
                P.append(tube([(x + s * 0.21, y0, z), (x + s * 0.21 + r.normal(0, 0.05), (y0 + y1) / 2, z + r.normal(0, 0.04)), (x + s * 0.21, y1, z)], 0.03, STEEL, seg=4))
            for y in np.arange(y0 + 0.3, y1, 0.31):
                if r.random() > 0.16:
                    P.append(tube([(x - 0.21, y, z), (x + 0.21, y - (0.12 if r.random() < 0.12 else 0), z)], 0.016, STEEL, seg=4))
    for s, y, rad in ((-1, -0.55, 0.085), (-1, -0.8, 0.05), (1, -0.6, 0.06)):
        ds = np.arange(15, 57, 1.3)
        pts = np.array([(s * (wide(d, deck_y(d) - 0.7) - 0.75), deck_y(d) + y - 0.06 * abs(math.sin(d * 0.9)), zd(d)) for d in ds])
        gone = (fbm(np.c_[ds, 0 * ds, 0 * ds + s * 9 + rad * 50], 0.12, 5, 2) > 0.6) | ((s > 0) & (ds < 29))
        k = 0
        while k < len(ds):
            j = k
            while j + 1 < len(ds) and not gone[j + 1]:
                j += 1
            if not gone[k] and j - k >= 2:
                q = pts[k:j + 1].copy(); q[-1, 1] -= 0.7 * r.random()      # a broken end hangs
                P.append(tube(q, rad, STEEL, seg=6))
                for m in range(k + 1, j, 3):
                    P.append(lathe([(rad * 1.7, -0.05), (rad * 1.7, 0.05)], STEEL, seg=6, axis="z").T(*pts[m]))
            k = j + 1
    for _ in range(26):
        a, b, (h0, h1) = holds[r.integers(3)]
        d, s = r.uniform(a + 1, b - 1), r.choice([-1, 1]); y = r.choice([deck_y(d), TW]) - 0.28
        x = s * r.uniform(HHW + 0.3, max(HHW + 0.5, wide(d, y) - 0.8)); ln = r.uniform(0.5, 1.7); sw = r.normal(0, 0.12, 2)
        if y > TW and sag(np.array([[x, y, zd(d)]]))[0] > 0.1:
            continue
        P.append(tube([(x, y, zd(d)), (x + sw[0] * 0.4, y - ln * 0.55, zd(d) + sw[1] * 0.4), (x + sw[0], y - ln, zd(d) + sw[1])], r.uniform(0.012, 0.03), (0.2, 0.17, 0.14), seg=4))

    # ── silt on the floors, fallen hatch boards and beams ──
    for a, b, (h0, h1) in holds:
        def h(X, Z, a=a, b=b):
            p = np.stack([X.ravel(), 0 * X.ravel(), Z.ravel()], 1); d = G["L"] / 2 - Z
            edge = np.exp(-(np.minimum(d - a, b - d) / 1.3)) * 0.55
            w = np.array([[wide(q, TT + 0.4) for q in row] for row in d]); side = np.exp(-np.maximum(w - np.abs(X), 0) / 1.6) * 0.8
            under = 0.16 * sstep(h0 - 1, h0 + 1.5, d) * sstep(h1 + 1, h1 - 1.5, d) * sstep(HHW + 1, HHW - 1, np.abs(X))      # what falls through the hatch
            return TT + 0.05 + edge * 0.6 + side + under + 0.35 * (fbm(p, 0.45, 31, 4).reshape(X.shape) - 0.42)
        gg = grid(-8.2, 8.2, zd(b - 0.1), zd(a + 0.1), 26, round((b - a) * 1.5), h, SILT)
        w = np.array([wide(d, TT + 0.9) for d in dist(gg.v)]); gg.v[:, 0] = np.clip(gg.v[:, 0], -w, w)
        P.append(Mesh(gg.v, gg.f[np.abs(gg.v[gg.f][:, :, 0]).max(1) - np.abs(gg.v[gg.f][:, :, 0]).min(1) > 1e-4], gg.c))
        for k in range(16):
            lv = TT if r.random() < 0.6 else TW
            x, d = (r.uniform(-HHW, HHW) if lv == TT else r.choice([-1, 1]) * r.uniform(HHW + 0.3, 6.2)), r.uniform(h0 + 0.5, h1 - 0.5)
            P.append(refine(box(r.uniform(1.2, 2.4), 0.07, 0.3, WOOD), 0.8).R(r.normal(0, 0.12), r.uniform(0, 6.28), r.normal(0, 0.16)).T(x, lv + (0.32 if lv == TT else 0.08), zd(d)))
        for k in range(1):                                               # hatch beams fallen in, leaning on the 'tween deck
            d = r.uniform(h0 + 1.5, h1 - 1.5); s = r.choice([-1, 1])
            hb = merge([box(0.03, 0.34, 6.4, GREY_D), box(0.18, 0.03, 6.4, GREY_D), box(0.18, 0.03, 6.4, GREY_D).T(0, 0.34, 0)])
            P.append(refine(hb, 0.9).R(0, math.pi / 2 + r.normal(0, 0.2), 0).R(0, 0, s * 0.78).T(-s * 1.2, TT + 1.9, zd(d)))

    # ── the forecastle: a store of ropes, lamps and paint; the chain pipes ──
    yf = lambda d: deck_y(d)
    fl = G["strip"](2.0, 13.0, yf, lambda d: half(d) - 0.03, [], G["DECKC"]); P.append(refine(fl, 1.6))
    for d in np.arange(3.9, 13, RIB / 2):
        W = half(d) - 0.12
        P.append(bar((-W, yf(d) + FC - 0.02, zd(d)), (W, yf(d) + FC - 0.02, zd(d)), 0.2, 0.09, GREY_D, 3))
        for s in (-1, 1):
            P.append(tube([(s * W, yf(d), zd(d)), (s * W, yf(d) + FC - 0.05, zd(d))], 0.05, GREY_D, seg=4))
    P.append(tear(refine(wall((0, zd(12.8)), (0, zd(6.0)), yf(9), yf(9) + FC, [(2.0, 1.0, 0.95, 1.95)], GREY_L), 0.8), lambda p: eaten(p, 90, 0.35) * 6))
    for s in (-1, 1):
        P.append(tube([(s * 1.5, yf(6) + FC, zd(6.0)), (s * 1.3, yf(6), zd(6.4))], 0.3, STEEL, seg=9))
        for k, (d, x) in enumerate(((8.3, 2.0), (10.9, 5.0), (11.8, 1.6))):
            R0 = r.uniform(0.34, 0.5); n = 5
            for j in range(n):                                            # coils of rope
                a = np.linspace(0, 2 * math.pi, 15); P.append(tube([((R0 + 0.02 * (j % 2)) * math.cos(q) + s * x, yf(d) + 0.06 + 0.1 * j, (R0 + 0.02 * (j % 2)) * math.sin(q) + zd(d)) for q in a], 0.055, ROPE, seg=5))
        d = 9.4; W = half(d) - 0.55                                       # shelves with tins
        for y in (0.7, 1.35):
            P.append(refine(box(0.5, 0.04, 3.0, WOOD), 1.0).R(0, -s * 0.13, 0).T(s * W, yf(d) + y, zd(d)))
            for k in range(7):
                if r.random() < 0.7:
                    P.append(cyl(0.1, 0.1, r.uniform(0.16, 0.28), r.choice([GREY_L, STEEL, G["RED"]]) if False else STEEL, seg=9).T(s * (W - 0.02 + 0.13 * (0.9 - 0.3 * k) * -1 * 0), yf(d) + y + 0.04, zd(d) - 1.2 + 0.4 * k))
    # ── beside the engine casing: the alleyways of the crew, and the floor of the bridge island ──
    side = G["strip"](56.6, 75.0, yf, lambda d: half(d) - 0.03, [(59.5, 75.0, 4.4)], G["DECKC"])
    P.append(tear(refine(side, 1.4), lambda p: np.maximum(eaten(p, 91, 0.4) * 6, dist(p) - 73 + 3 * (fbm(p, 0.5, 92, 3) - 0.5))))
    for s in (-1, 1):
        a, b = ((s * 4.4, zd(73.0)), (s * 4.4, zd(59.5)))
        m = wall(*((a, b) if s > 0 else (b, a)), yf(66), yf(66) + FC, [(3.0, 1.0, 0.95, 1.95), (9.0, 1.0, 0.95, 1.95)], GREY_L)
        P.append(tear(refine(m, 0.9), lambda p: np.maximum(eaten(p, 93, 0.5) * 6, dist(p) - 71.5 + 3 * (fbm(p, 0.5, 94, 3) - 0.5))))
        for d in (61.5, 64.5, 67.5):                                      # bunks along the ship's side
            for y in (0.4, 1.35):
                W = half(d) - 0.55
                P.append(box(0.75, 0.05, 1.9, STEEL).T(s * W, yf(d) + y, zd(d)))
                for e in (-1, 1):
                    P.append(tube([(s * (W - 0.36), yf(d), zd(d) + e * 0.95), (s * (W - 0.36), yf(d) + 1.7, zd(d) + e * 0.95)], 0.022, STEEL, seg=4))
                P.append(box(0.05, 0.14, 1.9, STEEL).T(s * (W - 0.36), yf(d) + y, zd(d)))

    # ── the captain's quarters on the bridge deck, and the bridge over them ──
    yb = deck_y(66) + FC; hx = B * 0.35
    parts = [wall((0.4, zd(59.0)), (0.4, zd(65.9)), yb, yb + 2.4, [(2.2, 1.0, 0.95, 1.95)], GREY_L), wall((hx, zd(62.6)), (0.4, zd(62.6)), yb, yb + 2.4, [(4.6, 1.0, 0.95, 1.95)], GREY_L)]
    P.append(tear(refine(merge(parts), 0.9), lambda p: eaten(p, 95, 0.45) * 6))
    P.append(box(2.0, 0.42, 0.95, WOOD).T(-4.6, yb, zd(59.8))); P.append(refine(box(1.5, 0.05, 0.75, WOOD), 0.8).T(-1.4, yb + 0.74, zd(65.2)))        # bunk, desk
    for x in (-2.05, -0.75):
        P.append(box(0.06, 0.74, 0.6, WOOD).T(x, yb, zd(65.2)))
    P.append(box(1.1, 1.8, 0.45, WOOD).R(0.12, 0, 0).T(3.4, yb, zd(65.4)))                                                     # a wardrobe, leaning
    yw = yb + 2.5
    P.append(lathe([(0.24, 0), (0.2, 0.06), (0.15, 0.5), (0.17, 0.95), (0.22, 1.0), (0.2, 1.16), (0.1, 1.27), (0, 1.29)], G["BRONZE"], seg=12).T(-3.2, yw, zd(59.4)))   # binnacle
    P.append(lathe([(0.2, 0), (0.12, 0.08), (0.1, 0.8), (0.16, 0.9), (0.16, 1.1), (0, 1.12)], G["BRONZE"], seg=10).T(-3.2, yw, zd(60.9)))
    a = np.linspace(0, 2 * math.pi, 17); P.append(tube([(-3.2 + 0.45 * math.cos(q), yw + 1.0 + 0.45 * math.sin(q), zd(61.15)) for q in a], 0.03, WOOD, seg=5))
    for q in np.arange(8) * math.pi / 4:
        P.append(tube([(-3.2, yw + 1.0, zd(61.15)), (-3.2 + 0.6 * math.cos(q), yw + 1.0 + 0.6 * math.sin(q), zd(61.15))], 0.018, WOOD, seg=4))
    P.append(refine(box(2.0, 0.9, 0.8, WOOD), 1.0).T(3.2, yw, zd(63.6)))                                                     # chart table

    # ── the engine room: gratings and rails round the engine, steam pipes, a bench ──
    def grating(x0, x1, d0, d1, y):
        n = max(2, round((x1 - x0) / 0.24)); q = [bar((x, y, zd(d0)), (x, y, zd(d1)), 0.05, 0.02, STEEL) for x in np.linspace(x0, x1, n)]
        q += [bar((x0, y, zd(d)), (x1, y, zd(d)), 0.09, 0.05, STEEL) for d in np.arange(d0, d1 + 0.01, 0.9)]
        return merge(q)
    cut = lambda d: 74.6
    for s in (-1, 1):
        x0, x1 = (2.0, 3.5) if s > 0 else (-3.5, -2.0)
        P.append(grating(x0, x1, 67.8, 74.6, TT + 3.3))
        rail = [(s * 2.0, TT + 3.3, zd(d)) for d in np.arange(67.8, 74.7, 1.36)]
        for p in rail:
            P.append(tube([p, (p[0] + r.normal(0, 0.05), p[1] + 1.0, p[2])], 0.025, STEEL, seg=4))
        for h_ in (0.5, 1.0):
            P.append(tube([(p[0], p[1] + h_ - 0.04 * (k % 2), p[2]) for k, p in enumerate(rail)], 0.02, STEEL, seg=4))
        for d in (68.0, 71.2, 74.4):
            P.append(tube([(s * 3.5, TT, zd(d)), (s * 3.5, TT + 3.3, zd(d))], 0.07, STEEL, seg=6))
        P.append(tube([(s * 2.5, TT + 4.35, zd(64.6)), (s * 2.5, TT + 5.6, zd(65.0)), (s * 1.6, TT + 5.9, zd(67.0)), (s * 0.5, TT + 5.7, zd(68.8)), (0, TT + 5.3, zd(69.5))], 0.15, STEEL, seg=8))
        for k in range(9):                                               # stairs from the bottom plates
            P.append(box(0.62, 0.03, 0.22, STEEL).T(s * 4.1, TT + 0.36 * (k + 1), zd(70.2 + 0.3 * k)))
        for e in (-1, 1):
            P.append(tube([(s * 4.1 + e * 0.33, TT, zd(69.9)), (s * 4.1 + e * 0.33, TT + 3.3, zd(72.7))], 0.045, STEEL, seg=4))
        for k in range(4):                                               # valve wheels on the boiler fronts
            q = (s * 2.5 + (-0.6 + 0.4 * k), TT + 3.1 + 0.25 * (k % 2), zd(66.55))
            P.append(tube([(q[0] + 0.12 * math.cos(t), q[1] + 0.12 * math.sin(t), q[2]) for t in np.linspace(0, 2 * math.pi, 9)], 0.014, G["RED"], seg=4)); P.append(tube([(q[0], q[1], q[2] + 0.35), q], 0.02, STEEL, seg=4)); P.append(box(0.24, 0.024, 0.02, STEEL).T(q[0], q[1] - 0.012, q[2])); P.append(box(0.024, 0.24, 0.02, STEEL).T(q[0], q[1] - 0.12, q[2]))
    P.append(refine(box(0.8, 0.08, 3.2, WOOD), 1.2).T(-6.3, TT + 0.95, zd(72.0)))
    for d in (70.7, 73.3):
        P.append(box(0.7, 0.95, 0.08, STEEL).T(-6.3, TT, zd(d)))
    m = merge(P)
    # behind the dented plating, it goes in with it
    x = m.v[:, 0]; w = np.array([half(min(max(d, 0.0), G["L"])) for d in dist(m.v)]); near = np.clip(np.abs(x) / np.maximum(w, 0.5), 0, 1) ** 4
    m.v[:, 0] = x - np.sign(x) * near * np.minimum(knock(dist(m.v), m.v[:, 1], np.sign(x)), np.abs(x) * 0.6)
    return m


# ── The war cargo ────────────────────────────────────────────────────────────
def _quat(rx, ry, rz):
    """The turn of Mesh.R(rx, 0, rz) followed by R(0, ry, 0), as a quaternion."""
    h = lambda a, i: np.array([math.sin(a / 2) if k == i else 0.0 for k in range(3)] + [math.cos(a / 2)])
    def mul(a, b):
        x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
        return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
    return mul(h(ry, 1), mul(h(rx, 0), h(rz, 2)))


def cargo_instances(K, G, sink, dz):
    """Holds 1-3 after the surveys (what is in each and on which level); the exact place of each thing is approximate."""
    from scenekit import instances
    TW, TT, zd, BREAK = G["TW"], G["TT"], G["zd"], G["BREAK"]
    r = np.random.default_rng(1941); I = {}

    def put(kind, d, x, y, yaw=0.0, rx=0.0, rz=0.0, s=1.0, out=False):
        I.setdefault(kind, []).append(((x, y + (0 if out else sink), zd(d) + dz), _quat(rx, yaw, rz), s))

    def lorry(d, x, y, bikes=True, yaw=0.0, crushed=False):
        a = yaw + r.normal(0, 0.03); rz, rx = r.normal(0, 0.02), r.normal(0, 0.015)
        put("cargo_lorry_1" if crushed else "cargo_lorry_0", d, x, y, a, rx, rz)
        if bikes:                                                        # three motorcycles stood in the bed, some fallen over
            for k, u in enumerate((-0.68, 0.0, 0.68)):
                if r.random() < 0.12:
                    continue
                fall = r.choice([0.0, 0.0, r.choice([-0.3, 0.3])]) + r.normal(0, 0.04); v = -1.65 + r.normal(0, 0.12)
                put(f"cargo_moto_{k % 2}", d - (v * math.cos(a) - u * math.sin(a)), x + u * math.cos(a) + v * math.sin(a), y + 1.15, a + (math.pi if k == 1 else 0) + r.normal(0, 0.05), 0, fall)
    fl = TT + 0.16
    for d in (18.4, 25.1):                                               # hold 1: lorries with motorcycles in the lower hold…
        for x in (-1.35, 1.35):
            lorry(d, x, fl, yaw=0 if d < 20 else math.pi)
    lorry(17.9, 6.0, TW + 0.03, False, 0, True); lorry(24.6, 5.9, TW + 0.03, False, math.pi, True)       # …crushed where the deck fell in
    for d in np.arange(15.2, 28.6, 0.82):                                # …and rows of motorcycles in the 'tween deck
        put(f"cargo_moto_{int(d * 10) % 2}", d, -5.5 + r.normal(0, 0.06), TW + 0.02, math.pi / 2 + r.normal(0, 0.1), 0, 0.16 + r.normal(0, 0.07) + (1.1 if r.random() < 0.1 else 0))
    for d in (32.9, 39.6):                                               # hold 2
        for x in (-1.35, 1.35):
            lorry(d, x, fl, yaw=0)
    for x in (-1.4, 1.4):
        put("cargo_carrier", 44.3, x, fl, r.normal(0, 0.05))
    lorry(33.3, 6.1, TW + 0.03, True); lorry(40.0, 6.1, TW + 0.03, True)
    for d in np.arange(31.0, 45.6, 0.84):
        put(f"cargo_moto_{int(d * 10) % 2}", d, -6.5 + r.normal(0, 0.06), TW + 0.02, math.pi / 2 + r.normal(0, 0.1), 0, 0.16 + r.normal(0, 0.07) + (1.15 if r.random() < 0.1 else 0))
    for x in (-1.35, 1.35):                                              # hold 3
        lorry(51.4, x, fl, yaw=0)
    for s in (-1, 1):
        lorry(51.3, s * 6.3, TW + 0.03, s > 0)
    for d, x, y, rx in ((45.4, 4.6, TW + 0.75, 1.1), (45.7, 5.0, TW + 0.8, 1.15), (30.4, 5.2, TW + 0.7, -1.1)):
        put("cargo_wing", d, x, y, 0, rx)
    for x, d, y in ((-4.8, 21.0, fl + 0.55), (4.9, 36.0, fl + 0.5)):
        put("cargo_wing", d, x, y, math.pi / 2 + 0.1, 0.0, 0.35)
    for d0, x0, n, lv in ((28.4, 0.4, 60, TT), (15.3, -2.2, 45, TT), (28.6, -4.6, 26, TW), (55.2, -1.0, 40, TT)):        # boots
        for _ in range(n):
            a, q = r.uniform(0, 6.28), abs(r.normal(0, 0.62))
            put("cargo_boot", d0 + 0.7 * q * math.sin(a), x0 + 1.2 * q * math.cos(a), lv + (0.2 if lv == TT else 0.02) + max(0, 0.42 - 0.4 * q) * r.random() + 0.04, r.uniform(0, 6.28), r.choice([0, 0, 1.4, -1.2]) + r.normal(0, 0.2), r.choice([0, 1.45]) + r.normal(0, 0.2), r.uniform(0.95, 1.15))
    for d0, x0, lv, nx, ny in ((15.0, 1.4, TT + 0.2, 3, 3), (30.6, -2.0, TT + 0.2, 3, 2), (47.6, 0.5, TT + 0.2, 4, 3), (55.6, 4.6, TT + 0.35, 2, 2), (48.0, 4.9, TW, 2, 3)):
        for j in range(ny):
            for i in range(nx):
                if j == ny - 1 and r.random() < 0.45:
                    continue
                put("cargo_crate", d0 + r.normal(0, 0.05), x0 + (i - (nx - 1) / 2) * 1.27, lv + 0.36 * j, r.normal(0, 0.05) + (math.pi if r.random() < 0.5 else 0), 0, 0)
    for _ in range(9):
        a, b, (h0, h1) = ((14, 29.5, (16, 27)), (29.5, 46.5, (32, 45)), (46.5, 56.5, (48, 55)))[r.integers(3)]
        put("cargo_crate", r.uniform(h0, h1), r.choice([-1, 1]) * r.uniform(3.4, 4.6), fl + 0.05, r.uniform(0, 6.28), r.normal(0, 0.15), r.normal(0, 0.25))
    # thrown out of hold 4, on the sand: carriers (two upside down) and lorries
    put("cargo_carrier", 86, -8.5, 1.35, 0.7, 0, math.pi - 0.08, out=True); put("cargo_carrier", 90, 11.0, 1.3, 2.3, 0.05, math.pi, out=True); put("cargo_carrier", 83, 13.5, -0.1, 4.1, 0, 0.06, out=True)
    for d, x, yaw, rx, rz in ((81, -12, 0.6, 0.1, 0.35), (88, 7, 2.0, -0.15, -0.5), (94, -5, 3.7, 0.1, 0.2), (85, 18, 5.2, 0, 1.45)):
        put("cargo_lorry_1", d, x, 0.95 if rz > 1 else -0.25, yaw, rx, rz, out=True)
    fit = CK.join([K.part("bath").R(0, math.pi / 2, 0).T(4.4, 0, zd(60.2)), K.part("basin").T(2.4, 0, zd(62.2)), K.part("telegraph").T(-1.6, 2.5, zd(59.5)), K.part("telegraph").R(0, 0.4, 0).T(-5.0, 2.5, zd(59.6))])
    shapes = {"cargo_lorry_0": CK.lorry(K, 0.12), "cargo_lorry_1": CK.lorry(K, 1.0), "cargo_moto_0": CK.moto(K, 0.3), "cargo_moto_1": CK.moto(K, -0.42), "cargo_carrier": K.part("carrier"), "cargo_wing": K.part("wing"),
              "cargo_crate": K.part("crate"), "cargo_boot": K.part("boot")}
    out = []
    for k, L in I.items():
        out.append((k, shapes[k], instances(np.array([p for p, _, _ in L]), rot=np.array([q for _, q, _ in L]), scale=np.array([s for _, _, s in L]))))
        print(k, len(L), "x", len(shapes[k].f))
    out.append(("cargo_fittings", fit, instances([(0, G["deck_y"](66) + G["FC"] + sink + 0.02, dz)])))
    return out
