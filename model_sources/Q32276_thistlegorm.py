"""
SS Thistlegorm (Q32276) — the wreck of the British armed merchant ship in the Red Sea, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a shelter-deck steamer of the Albyn Line, built in Sunderland in 1940: length 126.5 m, beam 17.7 m,
one triple-expansion engine amidships, one screw. Forecastle, holds 1-3 forward of the midships island (bridge,
engine room, funnel), holds 4-5 aft of it, poop with the stern guns (a low-angle gun and an anti-aircraft gun).
On her last voyage (1941) she carried war supplies for the 8th Army: Bedford lorries, Norton and BSA motorcycles,
Universal (Bren) carriers, aircraft spares, rifles, boots, ammunition, and as deck cargo two LMS Stanier 8F
locomotives with their tenders and water wagons.

The wreck, after the published surveys and dive guides: on 6 October 1941, at anchor at Sha'ab Ali in the
Gulf of Suez, two German bombs hit hold 4; the ammunition there blew up and tore the ship apart aft of the
engine room. She lies at about 30 m, the bow section upright with the deck at about 17 m and holds 1-3 open
with their lorries and motorcycles in the 'tween deck and the lower hold; the main deck has fallen in on the
port side of hold 1. The midships superstructure was largely blown away (the bridge room survives), the
funnel is gone. Aft of the break, where hold 4 was, a field of torn plating, tracked carriers, tyres and
shells; beyond it the stern section, twisted onto its port side, with the guns, the propeller and the rudder.
The two locomotives were thrown off to either side: one off the port side level with the blast, the other
off the starboard side level with hold 2. The water wagons and coal tenders are still on deck forward.
Heading (bow to the north, after dive guides), the length of each piece, the angle of the stern, the exact
place of the cargo and of the debris are approximate.

    python model_sources/Q32276_thistlegorm.py   -> models/item/Q32276/model.glb (+ model_built.glb)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from meshkit import Mesh, merge, box, cyl, lathe, grid, quad, tube, crumple, sstep, fbm, noise3  # noqa: E402
from shipkit import install  # noqa: E402
from wreckkit import (weld, refine, tear, strakes, eaten, buckled, frames, sheet, torn_plate, bent_frame, wall, house, railing, rng_hash)  # noqa: E402

rng = np.random.default_rng(1941)

# ── The ship ─────────────────────────────────────────────────────────────────
L, B, D = 126.5, 17.7, 9.8                 # length, beam, depth to the main (shelter) deck
FC = 2.4                                   # forecastle, bridge deck and poop above the main deck
TW, TT = 6.0, 1.2                          # 'tween deck and tank top above the keel
WL = 6.2                                   # top of the red bottom paint
GREY, GREY_L, GREY_D = (0.44, 0.46, 0.47), (0.58, 0.6, 0.6), (0.3, 0.31, 0.32)
RED, DECKC, WOOD = (0.42, 0.13, 0.09), (0.33, 0.3, 0.27), (0.48, 0.38, 0.26)
BLACK, DARK, STEEL, BRONZE = (0.07, 0.07, 0.08), (0.03, 0.03, 0.035), (0.4, 0.4, 0.4), (0.55, 0.4, 0.2)
TARP, KHAKI, KHAKI2, RUBBER = (0.3, 0.29, 0.2), (0.33, 0.34, 0.24), (0.28, 0.3, 0.22), (0.06, 0.06, 0.06)
LOCO, BUFFER = (0.08, 0.08, 0.085), (0.5, 0.12, 0.08)

HHW = 3.6                                   # half width of the hatches
HATCHES = [(16, 27), (32, 45), (48, 55), (78, 89), (93, 104)]
BULKHEADS = [14, 29.5, 46.5, 56.5, 76.5, 91.5, 106]
RAISED = [(0, 13), (56.5, 76.5), (108, L)]  # forecastle, bridge deck (midships island), poop


def w_of(t):                                # a full tramp hull: fine entrance, cruiser stern
    w = 1.0
    if t > 0.8:
        w = math.sin(((1 - t) / 0.2) * math.pi / 2) ** 0.7
    if t < 0.22:
        w = min(w, 0.22 + 0.78 * math.sin((t / 0.22) * math.pi / 2) ** 0.8)
    return max(w, 0.004)


def yb_of(t):                               # keel: cut up under the stern (propeller, rudder), rounded forefoot
    y = 0.0
    if t < 0.1:
        y = D * 0.55 * ((0.1 - t) / 0.1)
    if t > 0.985:
        y = max(y, D * 0.6 * ((t - 0.985) / 0.015) ** 2)
    return y


def yd_of(t):                               # sheer: the deck rises towards the bow and the stern
    s = (t - 0.5) * 2
    return D + (2.0 if s > 0 else 1.0) * s * s


def k_of(t):
    return 2.5 + 7.0 * w_of(t) ** 4


def hull(d0, d1, NP=24):
    """The shell plating and bottom between d0 and d1 (open at both ends), up to the main deck."""
    ds = stations(d0, d1, 1.3, [b for b in BULKHEADS] + [h for hh in HATCHES for h in hh])[::-1]
    W = 2 * NP + 1
    v, f = [], []
    for d in ds:
        z = zd(d); t = t_of(z)
        yb, yd, w, k = yb_of(t), yd_of(t), w_of(t), k_of(t)
        rake = 3.0 * max(0.0, (t - 0.93) / 0.07)
        for j in range(W):
            side = -1 if j < NP else 1
            u = abs(NP - j) / NP
            y = yb + (yd - yb) * u
            v.append((side * B / 2 * w * (1 - (1 - u) ** k), y, z + rake * (y / yd) ** 1.5))
    for i in range(len(ds) - 1):
        for j in range(W - 1):
            a = i * W + j; b = a + W; c = a + 1; dd = b + 1
            f += [(a, c, b), (b, c, dd)]
    if d1 >= L - 0.01:                                       # the small flat of the cruiser stern
        c0 = len(v); z = zd(L); t = t_of(z)
        v.append((0, (yb_of(t) + yd_of(t)) / 2, z))
        f += [(c0, j + 1, j) for j in range(W - 1)]
    m = Mesh(v, f)
    m.paint(lambda p: np.where((p[:, 1] < WL)[:, None], RED, GREY))
    return m


# ── Fittings ─────────────────────────────────────────────────────────────────
def stern_gun(d, y):
    """The low-angle gun on its platform at the stern, trained aft."""
    P = [at(cyl(0.7, 0.9, 1.4, GREY_D, seg=12), d, y=y),
         at(cyl(2.4, 2.4, 0.25, GREY_D, seg=20), d, y=y + 1.4)]
    for k in range(8):                                                                       # platform rail
        a = 2 * math.pi * k / 8
        P.append(at(cyl(0.04, 0.04, 1.0, GREY_D, seg=4), d, x=2.3 * math.cos(a), y=y + 1.65).T(0, 0, 2.3 * math.sin(a)))
    gy = y + 1.65
    P += [at(cyl(0.45, 0.5, 0.9, STEEL, seg=12), d, y=gy),
          at(box(0.9, 0.7, 1.8, STEEL), d + 0.2, y=gy + 0.8),
          at(box(2.4, 1.6, 0.1, GREY_D), d - 0.6, y=gy + 0.5),                               # shield
          at(cyl(0.11, 0.09, 5.4, STEEL, seg=8).R(-math.pi / 2 + 0.12, 0, 0), d + 0.5, y=gy + 1.15)]
    return P


def aa_gun(d, y):
    """The anti-aircraft position: an open gun tub with a twin machine gun."""
    P = [at(cyl(1.7, 1.7, 1.2, GREY_D, seg=16, caps=False), d, y=y), at(cyl(1.7, 1.7, 0.05, GREY_D, seg=16), d, y=y)]
    P += [at(cyl(0.2, 0.2, 1.0, STEEL, seg=8), d, y=y),
          at(box(0.6, 0.35, 0.7, STEEL), d, y=y + 1.0)]
    for s in (-1, 1):
        P.append(at(cyl(0.05, 0.05, 1.5, STEEL, seg=5).R(math.pi / 2 - 0.5, 0, 0), d - 0.2, x=s * 0.15, y=y + 1.2))
    return P


# ── Cargo ────────────────────────────────────────────────────────────────────
def lorry(col=KHAKI, crushed=0.0, seed=0):
    """A Bedford lorry (cab, bonnet, chassis, a flat bed with low sides), bow-to-+Z, standing on y = 0."""
    P = [box(1.0, 0.25, 5.8, BLACK).T(0, 0.55, 0),
         box(2.2, 1.55, 1.6, col).T(0, 0.9, 1.05),
         box(1.5, 0.95, 1.4, col).T(0, 0.9, 2.5),
         box(1.9, 0.18, 1.5, col).T(0, 0.85, 2.5),
         quad(0, 1.95, 1.86, 1.8, 0.55, "+z", DARK),
         box(2.3, 0.12, 3.8, col).T(0, 1.15, -1.3)]
    for s in (-1, 1):
        P.append(box(0.08, 0.55, 3.8, col).T(s * 1.12, 1.25, -1.3))
        P.append(quad(s * 1.11, 1.95, 1.2, 0.8, 0.5, "+x" if s > 0 else "-x", DARK))
    P += [box(2.3, 0.55, 0.08, col).T(0, 1.25, 0.6), box(2.3, 0.55, 0.08, col).T(0, 1.25, -3.2)]
    for z in (2.4, -1.4):
        for s in (-1, 1):
            P.append(wheel(0.47, 0.3).T(s * 0.95 - 0.15, 0.47, z))
    m = merge(P)
    if crushed:
        crumple(m, 0.25 * crushed, 0.9, seed)
        m.v[:, 1] *= 1 - 0.35 * crushed * sstep(0.6, 2.5, m.v[:, 1])
    return m


def motorcycle(col=KHAKI2):
    P = [wheel(0.33, 0.1, seg=8).T(-0.05, 0.33, 0.7), wheel(0.33, 0.1, seg=8).T(-0.05, 0.33, -0.7),
         box(0.14, 0.35, 1.1, col).T(0, 0.45, 0), box(0.3, 0.22, 0.5, col).T(0, 0.72, 0.15),
         box(0.25, 0.1, 0.4, BLACK).T(0, 0.82, -0.3), box(0.3, 0.3, 0.4, STEEL).T(0, 0.3, 0.05),
         box(0.7, 0.05, 0.05, BLACK).T(0, 1.0, 0.62), box(0.18, 0.08, 0.6, col).T(0, 0.66, -0.75)]
    return merge(P)


def carrier(col=KHAKI):
    """A Universal (Bren) carrier: low armoured hull on tracks."""
    hull_ = box(1.9, 0.75, 3.6, col).T(0, 0.35, 0)
    hull_.v[:, 1] -= 0.25 * sstep(1.0, 1.8, hull_.v[:, 2]) * (hull_.v[:, 1] > 0.6)    # sloped front plate
    P = [hull_]
    for s in (-1, 1):
        P.append(box(0.32, 0.6, 3.7, DARK).T(s * 1.05, 0.05, 0))
        for z in (-1.1, 0, 1.1):
            P.append(wheel(0.28, 0.1, col=BLACK).T(s * 1.05 - 0.05, 0.33, z))
    return merge(P)


def shell_pile(n, seed, r=0.08, ln=0.5):
    rr = np.random.default_rng(seed)
    out = []
    for i in range(n):
        s = cyl(r, r * 0.55, ln, (0.42, 0.36, 0.2), seg=6).R(math.pi / 2, 0, 0)
        out.append(s.R(0, rr.uniform(0, 6.28), rr.uniform(-0.2, 0.2)).T(rr.normal(0, 0.7), r + rr.uniform(0, 0.25), rr.normal(0, 0.7)))
    return merge(out)


def boots(n, seed):
    rr = np.random.default_rng(seed)
    return merge([box(0.11, 0.2, 0.28, (0.12, 0.1, 0.08)).R(rr.uniform(-1.5, 1.5), rr.uniform(0, 6.28), 0)
                  .T(rr.normal(0, 0.8), rr.uniform(0, 0.4), rr.normal(0, 0.9)) for _ in range(n)])


def locomotive():
    """An LMS Stanier 8F 2-8-0 (without its tender), funnel to +Z, rails at y = 0."""
    P = [box(2.0, 0.9, 11.2, LOCO).T(0, 0.5, 0.4),
         box(2.7, 0.08, 10.6, LOCO).T(0, 1.55, 0.6),
         cyl(0.86, 0.86, 7.4, LOCO, seg=16).R(math.pi / 2, 0, 0).T(0, 2.6, -2.4),
         cyl(0.92, 0.92, 1.6, LOCO, seg=16).R(math.pi / 2, 0, 0).T(0, 2.6, 5.0),
         cyl(0.6, 0.6, 0.06, (0.12, 0.12, 0.12), seg=14).R(math.pi / 2, 0, 0).T(0, 2.6, 6.6),
         cyl(0.3, 0.26, 0.6, LOCO, seg=10).T(0, 3.4, 5.8),
         cyl(0.42, 0.36, 0.5, LOCO, seg=10).T(0, 3.35, 1.3),
         box(2.0, 1.9, 2.4, LOCO).T(0, 1.6, -3.6),
         box(2.7, 2.4, 2.3, LOCO).T(0, 1.6, -5.5), box(2.9, 0.1, 2.7, LOCO).T(0, 4.0, -5.5),
         box(2.6, 0.7, 0.2, BUFFER).T(0, 0.9, 6.9)]
    for s in (-1, 1):
        P.append(quad(s * 1.36, 3.1, -5.2, 0.8, 0.7, "+x" if s > 0 else "-x", DARK))
        P.append(cyl(0.36, 0.36, 1.9, LOCO, seg=10).R(math.pi / 2, 0, 0).T(s * 1.05, 1.2, 4.0))       # cylinders
        P.append(cyl(0.18, 0.18, 0.3, BLACK, seg=8).R(math.pi / 2, 0, 0).T(s * 0.85, 0.9, 7.0))      # buffers
        for z in (-2.5, -0.85, 0.8, 2.45):                                                          # eight coupled wheels
            P.append(wheel(0.72, 0.16, col=LOCO, seg=14).T(s * 0.75 - (0.16 if s < 0 else 0), 0.72, z))
        P.append(wheel(0.46, 0.14, col=LOCO, seg=10).T(s * 0.75 - (0.14 if s < 0 else 0), 0.46, 5.4))
        P.append(box(0.08, 0.12, 5.2, STEEL).T(s * 0.95, 0.66, 0))                                  # coupling rods
    return merge(P)


def coal_tender():
    P = [box(2.0, 0.6, 7.0, LOCO).T(0, 0.45, 0), box(2.6, 2.2, 6.6, LOCO).T(0, 1.0, 0),
         box(2.3, 0.4, 3.6, (0.05, 0.05, 0.05)).T(0, 3.1, 1.2)]
    for s in (-1, 1):
        for z in (-2.2, 0, 2.2):
            P.append(wheel(0.55, 0.14, col=LOCO, seg=10).T(s * 0.75 - (0.14 if s < 0 else 0), 0.55, z))
    return merge(P)


def water_wagon():
    P = [box(2.0, 0.55, 6.6, LOCO).T(0, 0.45, 0), cyl(1.15, 1.15, 5.8, LOCO, seg=14).R(math.pi / 2, 0, 0).T(0, 2.1, -2.9),
         cyl(0.35, 0.35, 0.4, LOCO, seg=8).T(0, 3.2, 0)]
    for s in (-1, 1):
        for z in (-2.0, 2.0):
            P.append(wheel(0.5, 0.14, col=LOCO, seg=10).T(s * 0.75 - (0.14 if s < 0 else 0), 0.5, z))
    return merge(P)


install(globals(), "zd t_of hw deck_y half at stations strip side_strips section face portholes anchor windlass chains bollards ventilator hatch_coaming mast lifeboat davit propeller rudder wheel crate tyre place")


def hold_cargo(wreck):
    """What is in holds 1-3 (lower hold and 'tween deck), after the surveys; positions approximate."""
    j = (lambda s: rng.normal(0, s)) if wreck else (lambda s: 0.0)
    P = []
    # hold 1: lorries in the lower hold and the 'tween deck, motorcycles, piles of boots, rifle crates
    for d in (17.6, 24.2):
        for x in (-1.4, 1.4):
            P.append(place(lorry(seed=int(d * 10 + x)), d, x + j(0.1), TT, j(0.05)))
    for d in (17.5, 24.0):                                   # port 'tween deck: lorries (crushed where the deck fell in)
        P.append(place(lorry(KHAKI2, 1.0 if wreck else 0.0, int(d)), d, 6.0, TW, j(0.04), (0, j(0.03))))
    for k, d in enumerate(np.arange(15.0, 27.5, 0.8)):       # starboard 'tween deck: rows of motorcycles
        P.append(place(motorcycle(), d, -5.6 + j(0.05), TW, math.pi / 2 + j(0.15)))
    P.append(boots(70, 5).T(0, TT, zd(28.0)))
    P += [crate(1.2, 0.5, 0.4).T(x, TT, zd(14.9)) for x in (-1.6, -0.3, 1.0)]
    # hold 2: lorries below, Universal carriers, rows of motorcycles in the 'tween deck, aircraft parts
    for d in (32.4, 39.0):
        for x in (-1.4, 1.4):
            P.append(place(lorry(), d, x + j(0.1), TT, j(0.05)))
    for x in (-1.3, 1.3):
        P.append(place(carrier(), 44.3, x, TT, j(0.05)))
    for d in (32.6, 39.4):
        P.append(place(lorry(KHAKI2), d, 6.0, TW, j(0.03)))
    for d in np.arange(30.2, 46.0, 0.8):
        P.append(place(motorcycle(), d, -6.1 + j(0.06), TW, math.pi / 2 + j(0.12)))
    for d in (30.3, 45.8):
        P.append(place(box(3.4, 0.3, 1.2, (0.5, 0.5, 0.45)), d, 6.0, TW + 0.6, 0, (0.4, 0)))       # aircraft wing pieces leaning
    # hold 3: lorries in both levels
    for x in (-1.4, 1.4):
        P.append(place(lorry(), 51.5, x, TT, j(0.05)))
    for s in (-1, 1):
        P.append(place(lorry(KHAKI2), 51.3, s * 6.0, TW, j(0.04)))
    return P


def engine_room():
    """Two Scotch boilers and the three-cylinder triple-expansion engine, seen through the break."""
    P = []
    for x in (-2.4, 2.4):
        P.append(cyl(2.1, 2.1, 3.6, GREY_D, seg=16).R(math.pi / 2, 0, 0).T(x, TT + 2.2, zd(64.5)))
    P.append(box(3.6, 3.2, 5.8, GREY_D).T(0, TT, zd(71.5)))
    for k, d in enumerate((69.5, 71.5, 73.5)):
        P.append(cyl(0.6 + 0.25 * k, 0.6 + 0.25 * k, 1.6, GREY_D, seg=12).T(0, TT + 3.2, zd(d)))
    P.append(cyl(0.4, 0.4, 1.0, STEEL, seg=8).R(math.pi / 2, 0, 0).T(0, TT + 0.9, zd(76.5)))
    return P


# ── The ship, piece by piece ─────────────────────────────────────────────────
def ship_part(d0, d1, built):
    """Everything of the ship between d0 and d1 (distance from the bow)."""
    P = [hull(d0, d1)]
    inr = lambda a, b=None: (d0 <= a <= d1) if b is None else (a < d1 and b > d0)
    clip = lambda a, b: (max(a, d0), min(b, d1))
    holes = [(a, b, HHW) for a, b in HATCHES]
    # main deck in the wells (between the raised parts), and the decks of the raised parts
    for a, b in ((13, 56.5), (76.5, 108)):
        a2, b2 = clip(a, b)
        if b2 - a2 > 0.3:
            P.append(strip(a2, b2, deck_y, half, holes, DECKC))
            P.append(side_strips(a2, b2, lambda d: deck_y(d), lambda d: deck_y(d) + 1.0, GREY, inset=0.0))        # bulwarks
    for a, b in RAISED:
        a2, b2 = clip(a, b)
        if b2 - a2 > 0.3:
            P.append(strip(a2, b2, lambda d: deck_y(d) + FC, half, [], WOOD if a == 56.5 else DECKC))
            P.append(side_strips(a2, b2, lambda d: deck_y(d), lambda d: deck_y(d) + FC, GREY))
            P.append(side_strips(a2, b2, lambda d: deck_y(d) + FC, lambda d: deck_y(d) + FC + 1.0, GREY))
            if a > 0 and inr(a):
                P += face(a, deck_y(a), deck_y(a) + FC, GREY_L, doors=(-3.5, 3.5), sign=1)
            if b < L and inr(b):
                P += face(b, deck_y(b), deck_y(b) + FC, GREY_L, doors=(-3.5, 3.5), sign=-1)
    for a, b in RAISED:
        a2, b2 = clip(a + 1, b - 1)
        if b2 > a2:
            P += [p.T(0, deck_y((a2 + b2) / 2) + FC * 0.55, 0) for p in portholes(a2, b2, 0, 2.6, lambda d: half(d) + 0.02)]
    # 'tween decks, tank tops and bulkheads
    for a, b in ((14, 56.5), (76.5, 106)):
        a2, b2 = clip(a, b)
        if b2 - a2 > 0.3:
            P.append(strip(a2, b2, lambda d: TW, lambda d: hw(zd(d), TW) - 0.05, holes, GREY_D))
            P.append(strip(a2, b2, lambda d: TT, lambda d: hw(zd(d), TT) - 0.05, [], (0.24, 0.22, 0.2)))
    a2, b2 = clip(56.5, 76.5)
    if b2 - a2 > 0.3:
        P.append(strip(a2, b2, lambda d: TT, lambda d: hw(zd(d), TT) - 0.05, [], (0.24, 0.22, 0.2)))
    for bh in BULKHEADS:
        if d0 + 0.2 < bh < d1 - 0.2 and (built or bh != 76.5):     # the engine room's after bulkhead went with the blast
            P.append(section(bh, deck_y(bh), GREY_D))
    # forecastle: windlass, chains, anchors in their hawse pipes, bollards, a short jack staff
    if inr(0, 13):
        if inr(6):
            P += windlass(6) + chains(6, built)
        for s in (-1, 1):
            if inr(3):
                z = zd(3.0); y = deck_y(3.0) - 0.4
                P.append(anchor().T(s * (hw(z, y) + 0.25), y, z))
        P += [p for p in bollards((4.0, 10.0), FC) if d0 <= L / 2 - p.v[:, 2].mean() <= d1]
        if not built and inr(11):
            P.append(at(ventilator(1.4), 11, x=2.5, y=deck_y(11) + FC))
    # hatches, masts, derricks
    for k, (a, b) in enumerate(HATCHES):
        if inr(a, b) and a >= d0 - 0.1 and b <= d1 + 0.1:
            P += hatch_coaming(a, b, built, wreck_beams=(2 if k in (0, 2) else 0))
    if inr(29.5):
        P += mast(29.5, 17.0 if built else 6.5, built)
    if built and inr(91.5):
        P += mast(91.5, 15.0, built)
    # the midships island: boat deck house, bridge house, wheelhouse, funnel, boats, ventilators
    if inr(56.5, 76.5) and d0 <= 57:
        yb = deck_y(66) + FC
        house = [box(B * 0.7, 2.5, 15.0, GREY_L).T(0, yb, zd(66.5))]
        house += [quad(s * B * 0.35, yb + 1.4, zd(d), 0.45, 0.45, "+x" if s > 0 else "-x", DARK) for s in (-1, 1) for d in np.arange(60, 74, 1.8)]
        bridge = [box(B * 0.86, 2.5, 6.5, GREY_L).T(0, yb + 2.5, zd(61.2)),
                  box(B * 1.0, 0.25, 3.0, GREY_L).T(0, yb + 5.0, zd(59.8))]                     # bridge wings
        bridge += [quad(x, yb + 3.9, zd(57.95), 0.9, 0.8, "+z", DARK) for x in np.arange(-6, 6.1, 1.5)]
        wheel_h = [box(7.0, 2.3, 3.4, GREY_L).T(0, yb + 5.0, zd(60.3))]
        wheel_h += [quad(x, yb + 6.4, zd(58.58), 0.8, 0.8, "+z", DARK) for x in np.arange(-3, 3.1, 1.0)]
        skylight = box(3.2, 1.1, 4.5, GREY_L).T(0, yb + 2.5, zd(70.5))
        if built:
            P += house + bridge + wheel_h + [skylight]
            fun = cyl(2.05, 2.0, 8.6, GREY, seg=20, sx=0.72).R(-0.08, 0, 0)
            fun.c[fun.v[:, 1] > 7.4] = BLACK
            P.append(fun.T(0, yb + 2.5, zd(67.2)))
            for d in (64.5, 72.0):
                for s in (-1, 1):
                    P.append(lifeboat().T(s * (B * 0.35 + 1.1), yb + 3.3, zd(d)))
                    P += [davit(s * (B * 0.35 + 0.2), yb + 2.5, zd(d + dd), s) for dd in (-2.6, 2.6)]
            for d, x in ((63, 3.2), (63, -3.2), (74.5, 3.0), (74.5, -3.0)):
                P.append(at(ventilator(2.6), d, x=x, y=yb + 2.5))
        else:                                                    # largely blown away: the house torn, the bridge level crumpled, no funnel
            hm = merge(house + [skylight]); crumple(hm, 0.5, 0.35, 61)
            keep = hm.v[hm.f][:, :, 2].mean(1) > zd(72.5)          # the after end of the house is gone
            hm.f = hm.f[keep]
            bm = merge(bridge); crumple(bm, 0.9, 0.3, 62); bm.R(0, 0, 0.05).T(-0.3, -0.5, 0)
            P += [hm, bm]
            stump = cyl(2.05, 2.0, 1.2, GREY, seg=20, sx=0.72, caps=False)
            crumple(stump, 0.4, 0.8, 63, sstep(0.2, 1.2, stump.v[:, 1]))
            P.append(stump.T(0, yb + 2.5, zd(67.2)))
            for d in (64.5, 72.0):
                for s in (-1, 1):
                    P += [davit(s * (B * 0.35 + 0.2), yb + 2.5, zd(d + dd), s, bent=rng.uniform(0.2, 1.4)) for dd in (-2.6, 2.6)]
            P.append(at(ventilator(1.6), 63, x=3.2, y=yb + 2.5))
    if inr(56.5, 76.5) and d0 <= 57:
        P += engine_room()
    # poop: steering house, the AA tub, the stern gun platform, bollards
    if inr(108, L) and d0 <= 109:
        yp = lambda d: deck_y(d) + FC
        P.append(at(box(5.0, 2.2, 4.0, GREY_L), 114.5, y=yp(114.5)))
        P += aa_gun(110.5, yp(110.5))
        P += stern_gun(121.0, yp(121.0))
        P += bollards((117.5, 123.5), FC, inset=1.1)
    if inr(L - 3):
        P += propeller(L - 4.0, 2.0) + rudder(L - 1.0, 0.5)
    return P


def deck_cargo(built):
    """The railway deck cargo still forward: two water wagons by hatch 1, two coal tenders by hatch 2."""
    P = []
    for s in (-1, 1):
        P.append(place(water_wagon(), 21.5, s * 6.05, deck_y(21.5)))
        P.append(place(coal_tender(), 38.5, s * 6.05, deck_y(38.5)))
    if built:                                                # the two locomotives were on deck by hatch 4
        for s in (-1, 1):
            P.append(place(locomotive(), 83.5, s * 5.95, deck_y(83.5), math.pi if s < 0 else 0.0))
    return P


# ── The wreck: thin steel that bends, tears and rusts through ───────────────
# (tools/wreckkit.py; where the holes are and the exact shape of the torn edges are made up, not surveyed)
BREAK, STERN0 = 77.0, 97.5
RIB = 2.6                                                                 # a rib every other frame of the real ship
dist = lambda p: L / 2 - p[:, 2]                                          # distance from the bow


def past_break(p, aft):
    """How far (m) each point is beyond the break: along the hull's plate rows for the skin, pulled back for the decks."""
    d = dist(p)
    pull = 3.0 * sstep(D - 1.0, D + 2.5, p[:, 1]) - 2.0 * sstep(2.0, 0.3, p[:, 1])
    return (STERN0 + pull * 0.7 - d if aft else d - BREAK + pull) + strakes(p, 5 if aft else 4)


def blown(m, aft):
    """The blast opened the ship like a flower: near the break the sides bend out and the decks up."""
    d = dist(m.v)
    k = sstep(STERN0 + 6, STERN0 - 3, d) if aft else sstep(BREAK - 6, BREAK + 3, d)
    x = np.clip(m.v[:, 0] / (B / 2), -1, 1)
    up = sstep(TW - 1, D, m.v[:, 1])
    m.v = m.v + np.stack([np.sign(x) * np.abs(x) ** 3 * k ** 2 * (1.0 + 1.3 * up), up * k ** 2 * 1.8 * (0.4 + noise3(m.v, 0.25, 8)), 0 * d], 1)
    return m


def sag(p):
    """The main deck fallen in on the port side of hold 1: torn off the hull's side, hanging from the hatch."""
    d, x = dist(p), p[:, 0]
    return sstep(14.5, 18.5, d) * sstep(28.5, 24.5, d) * sstep(HHW, HHW + 4.0, x) * (2.6 + 0.5 * np.sin(d * 0.9))


def steel(m, aft, rot=0.0, cell=1.5, fine=1.0, seed=1, blast=True, thick=0.05, where=None, inside=0.0):
    """One skin of the wreck: points where it needs them, blown open at the break, torn, with its rust holes.
    rot: how rusted through it is, 0…1 (more towards the break)."""
    m = weld(m)
    much = lambda p: rot * (0.55 + 0.45 * (sstep(STERN0 + 14, STERN0, dist(p)) if aft else sstep(BREAK - 22, BREAK, dist(p)))) * (where(p) if where else 1.0)
    hole = lambda p: eaten(p, seed, much(p)) * 6
    near = lambda p: np.abs(past_break(p, aft)) < 2.5
    m = refine(m, cell)
    m = refine(m, fine, lambda p: near(p) | (np.abs(hole(p)) < 0.3) if rot else near(p))
    f = lambda p: np.maximum(past_break(p, aft) if blast else -np.ones(len(p)), hole(p) if rot else -1.0)
    s_ = f(m.v)
    if inside is not None:
        give(m, inside)
    if blast:
        blown(m, aft)
    return tear(m, s_, thick=thick)


STRAKES = (0.0, 0.05, 0.13, 0.24, 0.38, 0.53, 0.68, 0.84, 1.0)             # the plate rows of the shell, as a share of its height
KNOCKS = ((1, 21.0, 7.4, 4.6, 0.75), (1, 41.0, 8.4, 3.6, 0.55), (-1, 12.5, 6.6, 4.2, 0.7), (-1, 33.0, 8.0, 5.0, 0.8),
          (-1, 50.5, 5.2, 4.0, 0.6), (1, 9.0, 4.2, 3.2, 0.45), (1, 60.0, 7.0, 4.4, 0.6))   # (side, d, y, radius, depth): where she was struck


def knock(d, y, side):
    """How far in (m) the side is pushed at each point by the blows."""
    out = np.zeros(len(y))
    for sd, kd, ky, kr, kk in KNOCKS:
        g = np.clip(1 - np.hypot(d - kd, (y - ky) * 1.3) / kr, 0, 1)
        out = out + (side == sd) * kk * g ** 0.8 * (1.5 - 0.5 * g)
    return out


def give(m, clear=0.0):
    """What is behind the plating (ribs, decks) or stands on its edge goes in with it; clear: how far inside it stays."""
    x = m.v[:, 0]; w = np.array([half(min(max(d, 0.0), L)) for d in dist(m.v)])
    near = np.clip(np.abs(x) / np.maximum(w, 0.5), 0, 1) ** 4
    m.v[:, 0] = x - np.sign(x) * near * np.minimum(knock(dist(m.v), m.v[:, 1], np.sign(x)) + clear, np.abs(x) * 0.6)
    return m


def plated(d0, d1):
    """The shell of the wreck in lapped rows of plates, each plate with its own dent, its place and its shade of paint."""
    ds = stations(d0, d1, 1.3, list(BULKHEADS) + [h for hh in HATCHES for h in hh])[::-1]
    us, row = [], []
    for k, (a, b) in enumerate(zip(STRAKES[:-1], STRAKES[1:])):           # two points at each lap: the step is seen
        us += [a + (0.004 if k else 0), b - (0.004 if b < 1 else 0)]; row += [k, k]
        if k > 3:
            us.insert(-1, (a + b) / 2); row.insert(-1, k)
    n = len(us); W = 2 * n - 1
    side = np.array([-1] * n + [1] * (n - 1)); u = np.array(us[::-1] + us[1:]); rw = np.array(row[::-1] + row[1:])
    v, c, f = [], [], []
    for d in ds:
        z = zd(d); t = t_of(z)
        yb, yd, w, k = yb_of(t), yd_of(t), w_of(t), k_of(t)
        y = yb + (yd - yb) * u
        plate = np.floor((d + 3.9 * (rw % 2)) / 7.8).astype(np.int64)     # plates 7.8 m long, the joints staggered
        q = rng_hash(rw, plate, side)
        lo, hi = np.array(STRAKES)[rw], np.array(STRAKES)[rw + 1]
        belly = np.sin(np.clip((u - lo) / (hi - lo), 0, 1) * math.pi) * np.sin(((d + 3.9 * (rw % 2)) / 7.8 % 1) * math.pi)
        out = 0.09 * (rw % 2) + 0.05 * (q - 0.5) - 0.34 * belly * np.maximum(0, q - 0.35)
        out = out - knock(np.full(W, d), y, side)
        x = side * B / 2 * w * (1 - (1 - u) ** k)
        rake = 3.0 * max(0.0, (t - 0.93) / 0.07)
        v.append(np.stack([x + side * out * np.minimum(1, np.abs(x) / 1.2) * (u > 0.02), y, z + rake * (y / yd) ** 1.5], 1))
        base = np.where((y < WL)[:, None], RED, GREY)
        rusty = (q > 0.8)[:, None]
        c.append(base * (0.74 + 0.5 * rng_hash(plate, rw, side + 7))[:, None] * np.where(rusty, (1.05, 0.8, 0.64), 1.0))
    for i in range(len(ds) - 1):
        for j in range(W - 1):
            a = i * W + j; b = a + W
            f += [(a, a + 1, b), (b, a + 1, b + 1)]
    m = Mesh(np.vstack(v), f)
    m.c = np.vstack(c)
    if d1 >= L - 0.01:                                                    # the small flat of the cruiser stern
        t = t_of(zd(L)); c0 = len(m.v)
        m = Mesh(np.vstack([m.v, (0, (yb_of(t) + yd_of(t)) / 2, zd(L))]), np.vstack([m.f, [(c0, j + 1, j) for j in range(W - 1)]]), np.vstack([m.c, GREY]))
    return m


def side_of(z, lo, n=7):
    """One side of the hull's section at z, from height lo to the deck: (x, y) points."""
    t = t_of(z); y = np.linspace(max(lo, yb_of(t) + 0.05), yd_of(t) - 0.05, n)
    return np.array([(hw(z, a), a) for a in y])


def ribs(d0, d1, lo, aft, seed):
    r_ = np.random.default_rng(seed)
    out = []
    for d in np.arange(math.ceil(d0 / RIB) * RIB, d1, RIB):
        for s in (-1, 1):
            P = side_of(zd(d), lo) * [s, 1]
            m = frames(lambda z: P, [zd(d)])
            q = past_break(np.array([[P[4, 0], P[4, 1], zd(d)]]), aft)[0]
            if q > -1.0:                                                  # beyond the edge: broken off somewhere
                top = r_.uniform(2.5, 8.5)
                m = tear(m, lambda p: p[:, 1] - top, thick=0, crumbs=0)
            out.append(m)
    m = give(merge(out), 0.34)
    return blown(m, aft)


def winch():
    P = [box(2.0, 0.25, 1.6, STEEL), cyl(0.28, 0.28, 2.4, STEEL, seg=10).R(0, 0, math.pi / 2).T(1.2, 0.75, 0)]
    for x in (-1.2, -0.55, 0.55, 1.1):
        P.append(cyl(0.55, 0.55, 0.1, STEEL, seg=12).R(0, 0, math.pi / 2).T(x + 0.05, 0.75, 0))
    P += [cyl(0.24, 0.24, 0.9, GREY_D, seg=8).R(math.pi / 2, 0, 0).T(s * 0.85, 0.5, 0.35) for s in (-1, 1)]
    return merge(P)


def engine_room_wreck():
    """Two Scotch boilers, their furnace mouths aft, and the open triple-expansion engine on its bed."""
    P = []
    for x in (-2.5, 2.5):
        P.append(lathe([(0, 0), (1.9, 0.0), (2.1, 0.12), (2.1, 1.15), (2.16, 1.2), (2.16, 1.3), (2.1, 1.35), (2.1, 2.4), (2.16, 2.45), (2.16, 2.55),
                        (2.1, 2.6), (2.1, 3.5), (1.9, 3.6), (0, 3.6)], GREY_D, seg=22, axis="z").T(x, TT + 2.2, zd(66.3)))
        for a, h in ((-0.95, -0.7), (0, -1.05), (0.95, -0.7)):
            P.append(lathe([(0.5, 0.0), (0.5, -0.25), (0.4, -0.25), (0.4, 0.15), (0, 0.15)], BLACK, seg=12, axis="z").T(x + a, TT + 2.2 + h, zd(66.3)))
    P.append(box(3.0, 0.45, 6.4, GREY_D).T(0, TT, zd(71.5))); P.append(box(3.3, 0.08, 6.7, GREY_D).T(0, TT + 0.45, zd(71.5)))
    ysh, yc = TT + 1.15, TT + 3.6                                         # the crankshaft, the foot of the cylinders
    P.append(cyl(0.2, 0.2, 9.0, STEEL, seg=10).R(math.pi / 2, 0, 0).T(0, ysh, zd(82.9 + 0.35)))
    P.append(cyl(0.62, 0.62, 0.35, STEEL, seg=20).R(math.pi / 2, 0, 0).T(0, ysh, zd(74.6)))      # the turning wheel
    for k in range(20):
        t = 2 * math.pi * k / 20
        P.append(box(0.1, 0.09, 0.35, STEEL).T(0, 0.6, -0.175).R(0, 0, t).T(0, ysh, zd(74.43)))
    for k, d in enumerate((69.5, 71.5, 73.5)):                            # high, intermediate and low pressure
        rad = 0.6 + 0.2 * k; t = 2.1 * k + 0.5; cx, cy = 0.42 * math.cos(t), 0.42 * math.sin(t)
        P.append(lathe([(0, 0), (rad + 0.1, 0), (rad + 0.1, 0.1), (rad, 0.12), (rad, 0.7), (rad + 0.03, 0.72), (rad + 0.03, 0.8), (rad, 0.82), (rad, 1.45), (rad + 0.1, 1.47), (rad + 0.1, 1.6),
                        (rad * 0.8, 1.66), (rad * 0.45, 1.78), (0.12, 1.8), (0.12, 1.95), (0, 1.97)], GREY_D, seg=24).T(0, yc, zd(d)))
        for j in range(14):                                               # studs of the cylinder head
            q = 2 * math.pi * j / 14
            P.append(cyl(0.035, 0.035, 0.08, STEEL, seg=5).T((rad + 0.05) * math.cos(q), yc + 1.6, zd(d) + (rad + 0.05) * math.sin(q)))
        P.append(box(0.62, 1.25, 0.75, GREY_D).T(-rad - 0.2, yc + 0.18, zd(d))); P.append(box(0.1, 1.4, 0.9, GREY_D).T(-rad - 0.55, yc + 0.1, zd(d)))     # its valve chest
        for s in (-1, 1):                                                 # cast columns, wide at the foot, with a rib
            for z in (-0.52, 0.52):
                o = np.array([(1.45, TT + 0.5), (0.95, TT + 0.5), (0.42, TT + 2.4), (0.42, yc + 0.02), (rad * 0.9, yc + 0.02), (0.72, TT + 2.5)])
                v = [(s * x, y, zd(d) + z + e) for e in (-0.09, 0.09) for x, y in o]
                f = []
                for i, j, l in ((0, 1, 2), (0, 2, 5), (5, 2, 3), (5, 3, 4)):
                    f += [(i, j, l), (i + 6, l + 6, j + 6)]
                for i in range(6):
                    j = (i + 1) % 6; f += [(i, i + 6, j + 6), (i, j + 6, j)]
                P.append(Mesh(v, f, GREY_D))
            P.append(box(0.08, 1.5, 0.9, GREY_D).T(s * 0.42, TT + 2.1, zd(d)))                     # the guide of the crosshead
        for z in (-0.2, 0.2):                                             # crank webs, pin, rods
            w = box(0.4, 0.85, 0.15, STEEL).T(0, -0.2, 0).R(0, 0, t - math.pi / 2).T(0, ysh, zd(d) + z); P.append(w)
        P.append(cyl(0.12, 0.12, 0.5, STEEL, seg=10).T(0, -0.25, 0).R(math.pi / 2, 0, 0).T(cx, ysh + cy, zd(d)))
        yx = ysh + cy + 1.35
        P.append(tube([(cx, ysh + cy, zd(d)), (0, yx, zd(d))], 0.1, STEEL, seg=8)); P.append(box(0.72, 0.28, 0.4, STEEL).T(0, yx - 0.14, zd(d))); P.append(tube([(0, yx, zd(d)), (0, yc + 0.05, zd(d))], 0.075, STEEL, seg=8))
        P.append(tube([(-0.42 - 0.2 * k * 0.5, ysh, zd(d) + 0.42), (-rad - 0.2, yc + 0.2, zd(d) + 0.1)], 0.045, STEEL, seg=6))                      # the valve rod
    for d in (68.5, 70.5, 72.5, 74.3):                                    # main bearings
        P.append(lathe([(0.2, -0.16), (0.36, -0.16), (0.36, 0.16), (0.2, 0.16)], GREY_D, seg=12, axis="z").T(0, ysh, zd(d))); P.append(box(0.72, 0.62, 0.32, GREY_D).T(0, TT + 0.5, zd(d)))
    P.append(cyl(0.7, 0.7, 5.2, GREY_D, seg=16).R(math.pi / 2, 0, 0).T(2.15, TT + 1.75, zd(74.2)))                                                # the condenser
    for d in (69.8, 73.2):
        P.append(box(1.1, 1.1, 0.3, GREY_D).T(2.15, TT, zd(d)))
    P.append(tube([(rad, yc + 0.5, zd(73.5)), (2.0, yc + 0.3, zd(73.5)), (2.15, TT + 2.3, zd(73.5))], 0.3, GREY_D, seg=10))
    P.append(tube([(1.0, TT + 4.6, zd(68.8)), (1.9, TT + 4.9, zd(70.5)), (1.9, TT + 4.6, zd(73)), (1.2, TT + 4.3, zd(74.2))], 0.17, STEEL, seg=6))
    return P


PASS = {29.5: (-4.4, TW + 0.02, 1.3, 2.1), 46.5: (-4.4, TW + 0.02, 1.3, 2.1), 56.5: (3.2, TW + 1.6, 1.35)}   # ways through the bulkheads: two doors and a rusted-out hole


def wreck_part(d0, d1, aft):
    """The steel of one piece of the wreck, between d0 and d1 from the bow (its torn end a little inside)."""
    P = []
    inr = lambda a, b=None: (d0 <= a <= d1) if b is None else (a < d1 and b > d0)
    clip = lambda a, b: (max(a, d0), min(b, d1))
    holes = [(a, b, HHW) for a, b in HATCHES]
    shell = buckled(plated(d0, d1), RIB, 0.12, phase=zd(0))
    P.append(steel(shell, aft, 0.66, inside=None, cell=3.0, fine=1.5, seed=41, where=lambda p: sstep(TW - 3.0, TW + 0.5, p[:, 1]) * (0.62 + 0.38 * (sstep(STERN0 + 18, STERN0, dist(p)) if aft else sstep(40, BREAK, dist(p))))))
    P.append(ribs(d0 + 3, d1, TT, aft, 6))
    for a, b in ((13, 56.5), (76.5, 108)):                                # the main deck and its bulwarks
        a2, b2 = clip(a, b)
        if b2 - a2 < 0.3:
            continue
        deck = steel(strip(a2, b2, deck_y, half, holes, DECKC), aft, 0.5, cell=2.6, fine=1.4, seed=42)
        if not aft:
            f = lambda p: np.where(sag(p) > 0.25, p[:, 0] - np.array([half(d) for d in dist(p)]) + 0.5 + 1.2 * (fbm(p, 0.6, 77, 3) - 0.4), -1.0)
            deck = tear(refine(deck, 0.9, lambda p: sag(p) > 0.05), f)
            deck.v[:, 1] -= sag(deck.v)
        P.append(deck)
        P.append(steel(side_strips(a2, b2, lambda d: deck_y(d), lambda d: deck_y(d) + 1.0, GREY), aft, 0.95, cell=2.2, fine=0.9, seed=43))
        for d in np.arange(a2 + 1.3, b2 - (0 if aft else 6), 2.6):        # the stays that hold the bulwark
            for s in (-1, 1):
                if aft and d < STERN0 + 5:
                    continue
                x, y, z = s * half(d), deck_y(d), zd(d)
                P.append(Mesh([(x, y - 0.03, z), (x - s * 0.55, y - 0.03, z), (x, y + 0.9, z)], [(0, 1, 2)], GREY_D))
    for a, b in RAISED:                                                   # forecastle, bridge deck, poop
        a2, b2 = clip(a, b)
        if b2 - a2 < 0.3:
            continue
        P.append(steel(strip(a2, b2, lambda d: deck_y(d) + FC, half, [], WOOD if a == 56.5 else DECKC), aft, 0.6 if a == 56.5 else 0.35, cell=2.6, fine=1.6, seed=44))
        P.append(steel(side_strips(a2, b2, lambda d: deck_y(d), lambda d: deck_y(d) + FC, GREY), aft, 0.5, cell=2.2, seed=45))
        for d, sg in ((a, 1), (b, -1)):
            if 0 < d < L and inr(d) and d != 76.5:                        # its end walls, the doors open
                w_ = half(d) - 0.02
                hs = [(w_ + x, 1.0, 0.85, 1.9) for x in (-3.5, 3.5)] + [(w_ + x, 1.5, 0.45, 0.45) for x in (-6.2, -1.2, 1.2, 6.2) if abs(x) < w_ - 0.5]
                P.append(steel(wall((sg * w_, zd(d)), (-sg * w_, zd(d)), deck_y(d), deck_y(d) + FC, hs, GREY_L), aft, 0.45, cell=1.4, seed=46))
        a3, b3 = a2 + 1.0, min(b2, 70.0 if not aft else b2) - 1.0
        P += [p.T(0, deck_y((a3 + b3) / 2) + FC * 0.55, 0) for p in portholes(a3, b3, 0, 4.2, lambda d: half(d) + 0.02)]
        lim = (a2 + 0.8, min(b2 - 0.4, BREAK - 7)) if not aft else (a2 + 0.6, b2 - 1.0)
        for s in (-1, 1):
            P.append(railing([(s * (half(d) - 0.2), deck_y(d) + FC, zd(d)) for d in np.linspace(*lim, 14)], 50 + int(a) + s, GREY, gap=0.32))
    for a, b in ((14, 56.5), (76.5, 106)):                                # 'tween decks and tank tops
        a2, b2 = clip(a, b)
        if b2 - a2 > 0.3:
            P.append(steel(strip(a2, b2, lambda d: TW, lambda d: hw(zd(d), TW) - 0.05, holes, GREY_D), aft, 0.45, cell=3.0, fine=1.7, seed=47, inside=0.34))
            P.append(steel(strip(a2, b2, lambda d: TT, lambda d: hw(zd(d), TT) - 0.05, [], (0.24, 0.22, 0.2)), aft, 0, cell=4.5, fine=1.6))
    a2, b2 = clip(56.5, 84)
    if b2 - a2 > 0.3 and not aft:
        P.append(steel(strip(a2, b2, lambda d: TT, lambda d: hw(zd(d), TT) - 0.05, [], (0.24, 0.22, 0.2)), aft, 0, cell=4.5, fine=1.6))
    for bh in BULKHEADS:
        if d0 + 0.2 < bh < d1 - 0.2 and bh != 76.5 and not (aft and bh < STERN0 + 2):
            way = lambda p, w=PASS.get(bh): np.full(len(p), -9.0) if w is None else (
                np.minimum(w[2] / 2 - np.abs(p[:, 0] - w[0]), w[3] / 2 - np.abs(p[:, 1] - w[1] - w[3] / 2)) if len(w) == 4
                else w[2] * (0.75 + 0.8 * (fbm(p, 0.8, 49, 3) - 0.5)) - np.hypot(p[:, 0] - w[0], p[:, 1] - w[1]))
            m = refine(give(refine(section(bh, deck_y(bh), GREY_D), 1.8), 0.34), 0.45, lambda p: np.abs(way(p)) < 0.6)
            P.append(tear(m, lambda p: np.maximum(eaten(p, 48, 0.35) * 6, way(p))))
    for k, (a, b) in enumerate(HATCHES):
        if inr(a, b) and (b <= BREAK if not aft else a >= STERN0):
            P += [refine(m, 1.6) for m in hatch_coaming(a, b, False, wreck_beams=(2 if k in (0, 2) else 0))]
    return P


def bow_fittings():
    P = windlass(6) + chains(6, False)
    for s in (-1, 1):
        z = zd(3.0); y = deck_y(3.0) - 0.4
        P.append(anchor().T(s * (hw(z, y) + 0.25), y, z))
    P += bollards((4.0, 10.0), FC)
    P.append(at(ventilator(1.4), 11, x=2.5, y=deck_y(11) + FC))
    # the forward mast: its house, the winches, a stump; its derricks fallen across the hatches
    y = deck_y(29.5)
    P.append(tear(refine(house(-2.0, 2.0, zd(31.0), zd(28.0), y, 2.2, GREY_L, windows=9), 0.8), lambda p: eaten(p, 60, 0.45) * 6))
    P += [at(winch(), d, x=x, y=y) for d in (27.6, 31.4) for x in (-4.6, 4.6) if not (x > 0 and d < 30)]
    P.append(refine(at(cyl(0.38, 0.33, 8.5, GREY, seg=10), 29.5, y=y), 1.5))
    for x0, x1, da, db in ((1.0, 3.0, 28.6, 17.0), (-1.2, -4.4, 28.4, 18.5), (1.4, -1.8, 31.0, 42.5)):
        P.append(tube([(x0, y + 2.3, zd(da)), ((x0 + x1) / 2, y + 1.55, zd((da + db) / 2)), (x1, deck_y(db) + 1.0, zd(db))], 0.17, GREY, seg=7))
    # the midships island: the house torn open, the bridge level crumpled over it, the stump of the funnel
    yb = deck_y(66) + FC
    hx = B * 0.35
    hm = house(-hx, hx, zd(74.0), zd(59.0), yb, 2.5, GREY_L)
    hm = merge([hm, wall((-hx, zd(66.0)), (hx, zd(66.0)), yb, yb + 2.5, [(3.0, 1.0, 0.8, 1.9)], GREY_L)])
    sk = house(-1.6, 1.6, zd(72.7), zd(68.2), yb + 2.5, 1.0, GREY_L, windows=1.1, size=(0.6, 0.45), cell=1.6)
    bm = merge([house(-B * 0.43, B * 0.43, zd(64.4), zd(58.0), yb + 2.5, 2.5, GREY_L, windows=1.5, size=(0.8, 0.8), sill=1.45),
                wall((0, zd(64.4)), (0, zd(58.0)), yb + 2.5, yb + 5.0, [], GREY_L)])
    for m, sd, amp, much in ((hm, 61, 0.6, 0.62), (sk, 64, 0.3, 0.5), (bm, 62, 0.9, 0.66)):
        m = refine(m, 1.45, lambda p: (eaten(p, sd, much) > -0.05) | (dist(p) > 68))
        end = 73.0 if m is not bm else 66
        f = np.maximum(eaten(m.v, sd, much) * 6, dist(m.v) - 72.0 - 4 * (fbm(m.v, 0.45, sd + 1, 3) - 0.5))
        top = sstep(yb + 0.3, yb + 2.5, m.v[:, 1])
        crumple(m, amp, 0.32, sd, top)
        if sd == 62:                                                      # the bridge leans and its roof has dropped in
            mid = 1 - np.clip(np.abs(m.v[:, 0]) / (B * 0.43), 0, 1) ** 2
            m.v[:, 1] -= 1.1 * mid * sstep(yb + 4.0, yb + 5.0, m.v[:, 1])
            m.v[:, 0] -= 0.35 * sstep(yb + 2.5, yb + 5.0, m.v[:, 1])
        P.append(tear(m, f))
    stump = refine(cyl(2.05, 2.0, 1.6, GREY, seg=20, sx=0.72, caps=False), 0.7)
    f = stump.v[:, 1] - 0.7 - 1.6 * (fbm(stump.v, 0.7, 66, 3) - 0.4)
    crumple(stump, 0.4, 0.8, 63, sstep(0.2, 1.2, stump.v[:, 1]))
    P.append(tear(stump, f).T(0, yb + 2.45, zd(67.2)))
    for d in (64.5, 72.0):
        for s in (-1, 1):
            P += [davit(s * (B / 2 - 1.2), deck_y(d) + FC, zd(d + dd), s, bent=rng.uniform(0.1, 1.2)) for dd in (-2.6, 2.6) if d + dd < 71]
    return P + engine_room_wreck()


# ── The railway cargo, as it lies ────────────────────────────────────────────
def spoked(rad, w=0.14, n=10, seg=16):
    """A spoked locomotive wheel in the y/z plane, centred, its flange inside."""
    rim = lathe([(rad * 0.86, 0), (rad, 0), (rad * 1.05, w * 0.75), (rad * 1.05, w), (rad * 0.86, w), (rad * 0.86, 0)], LOCO, seg=seg)
    P = [rim, lathe([(0, -0.02), (rad * 0.24, -0.02), (rad * 0.24, w + 0.02), (0, w + 0.02)], LOCO, seg=7)]
    for k in range(n):
        a = 2 * math.pi * k / n
        P.append(Mesh([(rad * 0.2, w * 0.5, -0.05), (rad * 0.88, w * 0.5, -0.04), (rad * 0.88, w * 0.5, 0.04), (rad * 0.2, w * 0.5, 0.05)], [(0, 1, 2), (0, 2, 3)], LOCO).R(0, a, 0))
    return merge(P).R(0, 0, math.pi / 2)


def locomotive_wreck(seed):
    """The Stanier 8F on the seabed: the boiler's lagging gone, the smokebox door gone, the cab torn. Funnel to +Z."""
    P = [refine(box(1.25, 0.7, 13.2, LOCO).T(0, 0.75, 0.0), 1.5)]
    P.append(lathe([(0.98, -2.4), (0.98, -1.2), (1.02, -1.18), (1.02, -1.08), (0.96, -1.06), (0.94, 0.4), (0.98, 0.42), (0.98, 0.52), (0.92, 0.54), (0.9, 2.0),
                    (0.94, 2.02), (0.94, 2.12), (0.88, 2.14), (0.86, 4.0), (0.96, 4.02), (0.96, 6.5), (0.99, 6.52), (0.99, 6.62), (0.86, 6.62), (0.86, 5.6), (0, 5.6)],
                   LOCO, seg=18, axis="z").T(0, 2.6, 0.2))
    rr = np.random.default_rng(seed)
    for a in np.linspace(0, 2 * math.pi, 9, endpoint=False):             # the ends of the boiler tubes, inside the smokebox
        for q in (0.3, 0.6):
            P.append(cyl(0.07, 0.07, 0.12, (0.02, 0.02, 0.02), seg=5).R(math.pi / 2, 0, 0).T(q * math.cos(a), 2.6 + q * math.sin(a), 5.78))
    P.append(lathe([(0.42, 0), (0.33, 0.12), (0.29, 0.35), (0.31, 0.6), (0.37, 0.72), (0.3, 0.74), (0.24, 0.3)], LOCO, seg=14).T(0, 3.5, 6.0))
    P.append(lathe([(0.5, 0), (0.46, 0.25), (0.34, 0.45), (0, 0.54)], LOCO, seg=14).T(0, 3.42, 1.6))
    fb = refine(box(2.0, 2.05, 2.9, LOCO).T(0, 1.55, -3.5), 0.8)          # the Belpaire firebox
    fb.v[:, 0] *= 1 - 0.12 * sstep(2.6, 3.6, fb.v[:, 1])
    P.append(fb)
    cab = [wall((sx * 1.33, zb), (sx * 1.33, za), 1.5, 3.8, [(1.05, 1.5, 0.85, 0.75)], LOCO, 0.6) for sx, zb, za in ((1, -7.0, -4.9), (-1, -4.9, -7.0))]
    cab += [wall((1.33, -4.9), (-1.33, -4.9), 1.5, 3.8, [(0.45, 1.65, 0.4, 0.5), (2.21, 1.65, 0.4, 0.5)], LOCO, 0.7), sheet(2.8, 2.5, 0.6, LOCO).T(0, 3.8, -6.05)]
    cab = weld(merge(cab))
    cab.v[:, 1] += 0.28 * (1 - (cab.v[:, 0] / 1.4) ** 2) * (cab.v[:, 1] > 3.7)                                                              # the roof is curved
    P.append(tear(crumple(cab, 0.18, 0.7, seed), lambda p: eaten(p, seed + 1, 0.5) * 6))
    for s in (-1, 1):
        rb = tear(refine(sheet(0.75, 11.4, 0.6, LOCO), 0.6).T(s * 1.05, 1.62, 1.0), lambda p: eaten(p, seed + 3 + s, 0.6) * 6, crumbs=0.4)   # running boards
        P.append(crumple(rb, 0.12, 0.8, seed + 4))
        P.append(lathe([(0, 0), (0.4, 0), (0.4, 0.12), (0.33, 0.16), (0.33, 1.6), (0.4, 1.64), (0.4, 1.76), (0, 1.76)], LOCO, seg=14, axis="z").T(s * 1.12, 1.05, 4.6))
        P.append(tube([(s * 0.9, 1.6, 5.4), (s * 1.05, 2.3, 5.6), (s * 0.85, 3.0, 5.6)], 0.13, LOCO, seg=7))                                    # steam pipe
        P.append(tube([(s * 1.02, 2.85, -2.0), (s * 1.0, 2.9, 1.0), (s * 0.95, 2.75, 3.4), (s * 0.8, 3.0, 4.6)], 0.05, STEEL, seg=5))
        P.append(lathe([(0.12, 0), (0.12, 0.3), (0.24, 0.32), (0.24, 0.38), (0, 0.42)], BLACK, seg=10, axis="z").T(s * 0.88, 0.95, 7.2))
        for z in (-2.5, -0.85, 0.8, 2.45):
            P.append(spoked(0.72).T(s * 0.82 + (0.07 if s > 0 else 0.07), 0.72, z))
        P.append(spoked(0.48, n=9, seg=16).T(s * 0.82 + 0.07, 0.48, 5.7))
        P.append(box(0.07, 0.14, 5.3, STEEL).T(s * 1.0, 0.62, 0))
        P.append(box(0.07, 0.16, 3.6, STEEL).R(-0.09, 0, 0).T(s * 1.12, 0.8, 2.9))
    P.append(refine(box(2.6, 0.55, 0.12, BUFFER).T(0, 0.8, 7.15), 0.7))
    m = merge(P)
    return crumple(m, 0.12, 0.5, seed)


def tender_wreck(seed):
    """A coal tender: an open bunker of thin plate, bulged, still with some coal."""
    P = [box(1.3, 0.5, 7.0, LOCO).T(0, 0.55, 0)]
    t_ = house(-1.3, 1.3, -3.3, 3.3, 1.0, 2.2, LOCO, windows=9, roof=False, cell=0.7)
    t_ = merge([t_, sheet(2.6, 6.6, 0.8, LOCO).T(0, 2.1, 0)])
    t_.v[:, 0] *= 1 + 0.07 * np.sin((t_.v[:, 1] - 1.0) / 2.2 * math.pi)
    P.append(tear(crumple(t_, 0.22, 0.6, seed), lambda p: eaten(p, seed, 0.55) * 6))
    coal = grid(-1.2, 1.2, -2.8, 2.6, 7, 14, lambda X, Z: 2.1 + 0.75 * np.exp(-((Z - 0.6) / 1.8) ** 2) * (1 - (X / 1.3) ** 2) + 0.12 * np.sin(X * 9) * np.sin(Z * 7), (0.05, 0.05, 0.05))
    P.append(coal)
    for s in (-1, 1):
        for z in (-2.2, 0, 2.2):
            P.append(spoked(0.55, n=9, seg=14).T(s * 0.82 + 0.07, 0.55, z))
    return merge(P)


def wagon_wreck(seed):
    P = [box(1.3, 0.45, 6.6, LOCO).T(0, 0.5, 0)]
    tank = lathe([(0, -2.95), (0.75, -2.9), (1.08, -2.72), (1.15, -2.5), (1.15, -1.3), (1.19, -1.28), (1.19, -1.18), (1.15, -1.16), (1.15, 0), (1.15, 1.16), (1.19, 1.18), (1.19, 1.28),
                  (1.15, 1.3), (1.15, 2.5), (1.08, 2.72), (0.75, 2.9), (0, 2.95)], LOCO, seg=20, axis="z").T(0, 2.1, 0)
    dent = np.exp(-(((tank.v - [0.7, 2.9, 0.8]) / [0.7, 0.7, 1.3]) ** 2).sum(1))
    tank.v -= np.array([0.6, 0.75, 0]) * 0.55 * dent[:, None]
    P += [tank, lathe([(0.36, -0.1), (0.36, 0.4), (0.42, 0.42), (0.42, 0.5), (0, 0.55)], LOCO, seg=10).T(0, 3.2, 0)]
    P += [box(1.7, 0.45, 0.2, LOCO).T(0, 0.9, z) for z in (-2.0, 0, 2.0)]
    for s in (-1, 1):
        for z in (-2.0, 2.0):
            P.append(spoked(0.5, n=9, seg=14).T(s * 0.82 + 0.07, 0.5, z))
    return crumple(merge(P), 0.08, 0.5, seed)


def deck_cargo_wreck():
    P = []
    for s in (-1, 1):
        w = wagon_wreck(70 + s)
        if s > 0:                                                         # the port one went down with the deck
            w.R(0, 0, -0.35).T(0, -1.75, 0)
        P.append(place(w, 21.5, s * 6.05, deck_y(21.5)))
        P.append(place(tender_wreck(75 + s), 38.5, s * 6.05, deck_y(38.5)))
    return P


from Q32276_interior import interior, cargo_instances  # noqa: E402
bow = merge(wreck_part(0, 84.0, False) + bow_fittings() + deck_cargo_wreck())
crumple(bow, 0.3, 0.16, 11)                                              # dents all over
crumple(bow, 0.9, 0.35, 12, sstep(BREAK - 6, BREAK + 1, dist(bow.v)))
SINK = -0.6                                                               # settled a little into the sand
bow_site = bow.T(0, SINK, 0)
inside = interior(globals()).T(0, SINK, 0)
crumple(inside, 0.3, 0.16, 11)                                           # (the same dents as the hull round it)

# ── Where hold 4 was: the bottom plating splayed open, debris all round ─────
blast = merge([hull(BREAK - 1, 97.0, NP=14)] + [frames(lambda z: side_of(z, 0.2, 12) * [s, 1], [zd(d)], 0.4) for d in np.arange(78.0, 97.0, 1.3) for s in (-1, 1)])
blast = refine(weld(blast), 2.0)
hy = blast.v[:, 1].copy()
far = np.abs(dist(blast.v) - 87) / 10
f = np.maximum(eaten(blast.v, 23, 0.5, 0.4) * 6, np.maximum(far + 0.9 * (fbm(blast.v, 0.35, 24, 3) - 0.5) - 1.0, (hy - 6.5) * 0.4 + 3.0 * (fbm(blast.v, 0.4, 25, 3) - 0.5)))
blast.v[:, 0] *= 1 + 0.55 * sstep(1.0, 9.0, hy)                           # the sides blown outwards…
blast.v[:, 1] = np.where(hy > 1.0, 1.0 + (hy - 1.0) * 0.3, hy)            # …and flattened down
crumple(blast, 1.5, 0.22, 21)
crumple(blast, 0.45, 0.7, 22)
blast = tear(blast, f, thick=0.05, crumbs=3.0)
blast.T(0, -0.7, 0)

r = np.random.default_rng(78)
deb = []
for i in range(38):                                                       # torn plates
    d, x = r.uniform(BREAK - 2, 101), r.normal(0, 13)
    big = i % 5 < 2
    p = torn_plate(r.uniform(4.5, 8.5) if big else r.uniform(1.3, 3.5), r.uniform(2.6, 5.5) if big else r.uniform(1.0, 2.6), GREY if r.random() < 0.6 else DECKC, 300 + i,
                   curl=r.uniform(0.2, 1.5), ribs=3 if big else int(r.integers(0, 3)), cell=0.8 if big else 0.7)
    if r.random() < 0.5:
        p.R(math.pi, 0, 0)
    p.R(r.uniform(-0.5, 0.5), r.uniform(0, 6.28), r.uniform(-0.5, 0.5))
    deb.append(p.T(x, -np.percentile(p.v[:, 1], 5 if big else 12), zd(d)))
for i in range(30):                                                       # ribs and beams
    p = bent_frame(r.uniform(2.0, 6.5), r.uniform(-1.3, 1.3), GREY_D, 700 + i).R(r.uniform(-0.4, 0.4), r.uniform(0, 6.28), r.uniform(-0.25, 0.25))
    deb.append(p.T(r.normal(0, 12), -np.percentile(p.v[:, 1], 25), zd(r.uniform(BREAK - 2, 101))))
for k, (d, x) in enumerate(((80, 4), (87, -3), (92, 9), (97, -10), (84, -15))):
    deb.append(shell_pile(int(r.integers(18, 34)), 500 + k).T(x, -0.2, zd(d)))        # half sunk in the sand
for k in range(10):
    deb.append(crate(r.uniform(0.6, 1.4), r.uniform(0.3, 0.6), r.uniform(0.4, 1.0)).R(0, r.uniform(0, 6.28), r.uniform(-0.3, 0.3)).T(r.normal(0, 9), -0.05, zd(r.uniform(79, 98))))
funnel = refine(cyl(2.05, 2.0, 7.0, GREY, seg=20, sx=0.72, caps=False), 1.2)          # the funnel, lying flattened off the port side
f = np.maximum(eaten(funnel.v, 79, 0.55) * 6, funnel.v[:, 1] - 6.4 + 1.6 * (fbm(funnel.v, 0.6, 80, 3) - 0.5))
crumple(funnel, 0.6, 0.3, 77)
funnel.v[:, 0] *= 0.6
deb.append(tear(funnel, f).R(0, 0, math.pi / 2).R(0, 0.4, 0).T(16.5, 0.8, zd(70)))
wh = house(-3.5, 3.5, -1.7, 1.7, 0, 2.3, GREY_L, windows=1.0, size=(0.7, 0.8), sill=1.4)   # what is left of the wheelhouse, on the sand
f = eaten(wh.v, 81, 0.6) * 6
crumple(wh, 0.6, 0.4, 78)
wh.v[:, 1] *= 0.6
deb.append(tear(wh, f).R(0.2, 0.9, 0.1).T(13.0, -0.3, zd(60.5)))
debris = merge(deb)

tyres = merge([tyre().R(r.uniform(-0.5, 0.5), r.uniform(0, 6.28), 0).T(r.normal(2, 10), 0.08, zd(r.uniform(79, 99))) for _ in range(26)])

# ── The two locomotives, thrown off either side ─────────────────────────────
loco_p = locomotive_wreck(81)
loco_p.R(0, 0, -0.12).R(0, 0.35, 0).T(29.0, 0.12, zd(86))                 # port side, level with the blast
loco_s = locomotive_wreck(91)
loco_s.R(0, 0, 0.18).R(0, math.pi - 0.25, 0).T(-30.0, 0.1, zd(38))       # starboard side, level with hold 2

# ── The stern section: from aft of hold 4 to the stern, twisted onto its port side ──
yp = lambda d: deck_y(d) + FC
stern = merge(wreck_part(92.0, L, True)
              + [tear(refine(house(-2.5, 2.5, zd(116.5), zd(112.5), yp(114.5), 2.2, GREY_L, windows=1.8), 0.8), lambda p: eaten(p, 68, 0.5) * 6)]
              + aa_gun(110.5, yp(110.5)) + stern_gun(121.0, yp(121.0)) + bollards((117.5, 123.5), FC, inset=1.1)
              + propeller(L - 4.0, 2.0) + rudder(L - 1.0, 0.5)
              + [crate(1.0, 0.6, 0.7).T(x, TT + 0.6 * k, zd(d)) for k in range(2) for d in (101.5, 104.5) for x in (-2.4, -1.2, 0, 1.2, 2.4)])
crumple(stern, 0.18, 0.12, 31)
crumple(stern, 0.9, 0.35, 32, sstep(STERN0 + 6, STERN0 - 1, dist(stern.v)))
MID = (96.0 + L) / 2
stern.T(0, 0, -zd(MID))
stern.R(0, 0, -0.85)                                                      # rolled onto her port side (port = +X)
stern.T(0, -np.percentile(stern.v[:, 1], 0.5) - 1.0, 0)                   # bedded into the sand
stern.R(0, 0.12, 0).T(1.5, 0, zd(MID) - 6.0)                              # a little skewed, a few metres aft of the debris

# ── Old sand: scour ridges along the hull ────────────────────────────────────
def sand_ridges():
    def h(X, Z):
        d_ = L / 2 - Z
        along = sstep(-6, 4, d_) * sstep(BREAK + 4, BREAK - 4, d_)
        side_ = 0.9 * np.exp(-((np.abs(X) - B / 2 - 2.0) / 3.0) ** 2) * along
        return side_ + 0.15 * (fbm(np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1), 0.2, 7).reshape(X.shape) - 0.5) - 0.4
    g = grid(-B / 2 - 9, B / 2 + 9, zd(BREAK + 6), zd(-6), 24, 70, h, (0.72, 0.67, 0.56))
    g.f = g.f[g.v[g.f][:, :, 1].max(axis=1) > 0.12]
    return g


# ── The ship as built ────────────────────────────────────────────────────────
from cargokit import Baked, DECK  # noqa: E402
from outfitkit import Outfit  # noqa: E402  (boats, davits, winches, windows, railings… with baked detail)
KD = Baked(ROOT / "model_sources" / "baked" / "deck")                   # made in Blender: tools/blender/deck_props.py
PLANK = (0.6, 0.49, 0.34)
O = Outfit(globals(), KD, white=(GREY_L,), deck=PLANK)
WORN, WOOD, DECKC = (WOOD, DECKC), PLANK, (0.34, 0.35, 0.35)
ship, FIT = O.build(lambda: ship_part(0, L, True) + deck_cargo(True))
WOOD, DECKC = WORN
WAR = {k: (0.74, 0.77, 0.79) for k in ("cowl", "winch", "block", "windlass", "davit", "boat", "hatch", "skylight", "rail", "window", "raft", "crane")} | {"door": (0.55, 0.6, 0.7), "porthole": (0.6, 0.65, 0.75)}   # wartime grey over everything
ship.c = np.clip(ship.c * (0.94 + 0.06 * fbm(ship.v, 0.05, 3)[:, None]), 0, 1)

# ── Write ────────────────────────────────────────────────────────────────────
# Origin under the middle of the bow section (the main piece).
Z0 = zd(BREAK / 2)
for m in (bow_site, inside, blast, debris, tyres, loco_p, loco_s, stern, ship):
    m.T(0, 0, -Z0)
for e in FIT:
    e[3]["t"][:, 2] -= Z0
ridges = sand_ridges().T(0, 0, -Z0)

from dresskit import dress_wreck, dress_built  # noqa: E402
from cargokit import Baked  # noqa: E402
K = Baked(ROOT / "model_sources" / "baked" / "war_cargo")               # made in Blender: tools/blender/war_cargo.py
out = ROOT / "models" / "item" / "Q32276" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
sites = [{"steel": [("bow_section", bow_site), ("interior", inside), ("stern_section", stern), ("hold4_bottom", blast), ("debris_field", debris, "loose"),
                    ("locomotive_port", loco_p), ("locomotive_starboard", loco_s)],
          "mud": [ridges],
          "plain": [("tyres", tyres, "artefact")],
          "cargo": cargo_instances(K, globals(), SINK, -Z0)}]
if os.environ.get("ONLY") != "built":
    dress_wreck(out, sites, depth=-30, kind="cargo", seed=1941, life="tropical", atlas=K.textures())
dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[PLANK], instanced=FIT, atlas=KD.textures(WAR, DECK))
