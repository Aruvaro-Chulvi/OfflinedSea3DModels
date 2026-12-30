"""
RMS Titanic as she sailed: what stands on her decks and sides (author: Álvaro C. Chulvi, with AI assistance; CC BY 4.0).
Used by Q25173_titanic.py for model_built.glb. The boats, davits, cranes, windows, railings… are copies of the pieces of
tools/blender/deck_props.py. The places follow the general plan of the ship; the small fittings are approximate.
"""
import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, tube
from outfitkit import Outfit, WIRE, turned, split_at

WHITE, PLANK, MAST = (0.82, 0.8, 0.75), (0.68, 0.57, 0.41), (0.62, 0.47, 0.27)
FWD, AFT = (65.5, 75.0, 84.5, 94.0), (166.0, 175.5, 185.0, 194.5)            # the sixteen boats, eight a side


def sail(g, K, L):
    """-> (the ship, its fittings). g: the globals of Q25173_titanic."""
    O = Outfit(g, K, white=(WHITE,), deck=PLANK, houses=False)
    old = {k: g[k] for k in ("WHITE", "DECK", "DARK", "hull", "SAILING")}
    hull0 = g["hull"]
    def hull(*a, **k):
        return split_at(hull0(*a, **k), g["WL"])                                  # the paint of the bottom, straight along the waterline
    g.update(WHITE=WHITE, DECK=PLANK, hull=hull, SAILING=O)
    try:
        ship, ins = O.build(lambda: g["ship_part"](0, L, True) + fittings(g, O) + screws(g, O))
    finally:
        g.update(old)
    return ship, ins


def fittings(g, O):
    zd, hw, yd, t_of, B, HA, HB, HT, H, L = (g[k] for k in ("zd", "hw", "yd_of", "t_of", "B", "HA", "HB", "HT", "H", "L"))
    M = O.mark; dy = lambda d: yd(t_of(zd(d))); ty = lambda d: dy(d) + HB - H; side = lambda d: B / 2 * g["w_of"](t_of(zd(d)))
    P = []
    # boats under their Welin davits; the railing between them
    for s in (-1, 1):
        x = s * B * 0.44
        for d in FWD + AFT:
            P.append(M("boat", (1.2, 1.15, 1.25)).T(x + s * 1.45, HA + 1.12, zd(d)))
            for dd in (-3.3, 3.3):
                P.append(M("welin").R(0, 0 if s > 0 else math.pi, 0).T(x, HA, zd(d + dd)))
        edge = s * B * 0.465
        P.append(O.rail([(edge, HA, zd(d)) for d in (99.5, 160.5)])); P.append(O.rail([(edge, HA, zd(200)), (edge, HA, zd(204.8)), (0, HA, zd(204.8))]))
        for d in (105, 113, 121, 137, 145, 153):
            P.append(turned(M("bench"), "+x" if s > 0 else "-x").T(s * 7.8, HA + 0.02, zd(d)))
        for d in (101, 117, 133, 149):
            P.append(turned(M("buoy"), "-x" if s > 0 else "+x").T(edge - s * 0.05, HA + 0.55, zd(d)))
        # railings of the forecastle, the after end of B and A decks, the wells and the poop
        for a, b, y in ((0.8, 38.7, ty), (227.3, L - 0.6, ty)):
            P.append(O.rail([(s * max(side(d) - 0.2, 0.05), y(d), zd(d)) for d in np.linspace(a, b, max(4, int((b - a) / 3)))]))
        for a, b in ((39.4, 57.6), (207.4, 226.6)):
            P.append(O.rail([(s * (side(d) - 0.15), dy(d) + 0.03, zd(d)) for d in np.linspace(a, b, 6)]))
        P.append(O.rail([(s * (side(38.7) - 0.2), ty(38.7), zd(38.7)), (0, ty(38.7), zd(38.7))])); P.append(O.rail([(s * (side(227.3) - 0.2), ty(227.3), zd(227.3)), (0, ty(227.3), zd(227.3))]))
        P.append(O.rail([(0, ty(L - 0.6), zd(L - 0.6)), (s * (side(L - 0.6) - 0.2), ty(L - 0.6), zd(L - 0.6))]))
        # moorings and anchors
        for d in (12.5, 21, 31, 232, 243, 254):
            P.append(M("bitts").T(s * (side(d) - 1.5), ty(d), zd(d)))
        for d, x_ in ((16.5, 4.2), (34, 3.4), (236, 5.2), (250, 4.4)):
            P.append(M("capstan").T(s * x_, ty(d), zd(d)))
        z = zd(8.5); P.append(M("anchor", 1.15).R(0, 0 if s > 0 else math.pi, 0).T(s * (hw(z, 16.6) + 0.2), 14.9, z))
        P.append(tube([(s * 1.15, ty(10) + 1.0, zd(10.2)), (s * 1.6, ty(7) + 0.25, zd(8)), (s * max(side(5.4) - 0.7, 0.4), ty(5.4) + 0.12, zd(5.4))], 0.13, WIRE, seg=5))
        for d, x_ in ((88, 5.8), (98, 5.8), (108, 5.6), (124, 5.6), (134, 5.6), (150, 5.6), (180, 6.2), (199, 6.0)):   # cowls against the houses
            P.append(M("cowl", (0.95, 0.95, 0.95)).T(s * (x_ + 2.6), HA, zd(d)))
    P.append(M("windlass").T(0, ty(10), zd(10.2)))
    # hatches and cranes, their jibs stowed low over the wells
    for d, w in ((26, 6.0), (49, 7.0), (217, 7.0), (240, 6.0)):
        P.append(M("hatch", (w / 8.0, 0.85, 0.6)).T(0, ty(d) if d < 39 or d > 227 else dy(d), zd(d)))
    for d, x_, fw in ((42, 5.4, 1), (55, 5.4, 1), (210, 5.0, -1), (224, 5.0, -1), (246, 5.2, -1)):
        for s in (-1, 1):
            y = (ty(d) if d > 227 else dy(d)); z = zd(d); k = 1 if d in (55, 224, 246) else -1; tip = np.array([s * (x_ - 0.6), y + 6.0, z + k * 7.6]); foot = np.array([s * x_, y + 1.5, z + k * 0.8])
            P.append((M("crane", 1.05) if k > 0 else turned(M("crane", 1.05), "-z")).T(s * x_, y, z))
            u = np.array([0.32, 0, 0])
            P += [tube([foot + q, tip], 0.075, WHITE, seg=6) for q in (u, -u)] + [tube([foot + (tip - foot) * t - u * (1 - t), foot + (tip - foot) * t + u * (1 - t)], 0.04, WHITE, seg=4) for t in np.arange(0.1, 0.9, 0.1)]
            P.append(tube([tip, (s * x_, y + 2.6, z)], 0.025, WIRE, seg=3)); P.append(tube([tip, tip - [0, 3.2, 0]], 0.02, WIRE, seg=3)); P.append(M("block", 0.9).T(*tip))
    # the forward deckhouses: rails round their roofs, skylights, the second dome, the compass platform
    for a, b, wf in ((60.5, 72, 0.62), (107.5, 124.5, 0.5), (133.5, 150.5, 0.5), (182.5, 199.5, 0.55)):
        w = B * wf / 2 - 0.1; P.append(O.rail([(-w, HT + 0.08, zd(a)), (w, HT + 0.08, zd(a)), (w, HT + 0.08, zd(b)), (-w, HT + 0.08, zd(b)), (-w, HT + 0.08, zd(a))]))
    for d, w, ln in ((111, 1.2, 1.0), (163, 1.3, 1.4), (170, 1.3, 1.4), (186, 1.1, 1.0), (195, 1.1, 1.0), (68, 0.8, 0.7)):
        P.append(M("skylight", (w, 1, ln)).T(0, HT + 0.06, zd(d)))
    for d, k in ((91, 1.0), (142, 0.8)):
        y = HT + 0.05; prof = [(4.2, 0.0), (4.15, 0.55), (3.75, 1.15), (2.9, 1.75), (1.7, 2.15), (0.5, 2.3)]
        P.append(lathe([(r * k, q * k) for r, q in prof] + [(0, 2.32 * k)], (0.72, 0.8, 0.8), seg=32).T(0, y, zd(d))); P.append(cyl(4.4 * k, 4.4 * k, 0.4, WHITE, seg=32).T(0, y, zd(d)))
        for a in np.linspace(0, 2 * math.pi, 17)[:-1]:
            P.append(tube([(r * k * math.cos(a) * 1.004, y + q * k + 0.02, zd(d) + r * k * math.sin(a) * 1.004) for r, q in prof], 0.045, WHITE, seg=4))
        P.append(tube([(3.75 * k * math.cos(a), y + 1.17 * k, zd(d) + 3.75 * k * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 33)], 0.05, WHITE, seg=4)); P.append(lathe([(0.55, 0), (0.5, 0.2), (0, 0.5)], (0.7, 0.55, 0.25), seg=10).T(0, y + 2.26 * k, zd(d)))
    P += [box(3.4, 2.4, 3.4, (0.42, 0.28, 0.16)).T(0, HT, zd(119)), box(3.6, 0.12, 3.6, PLANK).T(0, HT + 2.4, zd(119)), O.around(3.5, 3.5, HT + 2.52).T(0, 0, zd(119)), M("binnacle", 1.1).T(0, HT + 2.52, zd(119))]
    # the bridge: solid wings with their cabs, the wheelhouse in varnished wood, the bell on the fore mast
    y = HA + 0.5
    for s in (-1, 1):
        P += [box(9.0, 1.1, 0.06, WHITE).T(s * 9.5, y, zd(55.95)), box(9.1, 0.08, 0.2, (0.42, 0.28, 0.16)).T(s * 9.5, y + 1.1, zd(55.95)), box(0.06, 1.1, 2.5, WHITE).T(s * (B / 2 - 0.05), y, zd(57.2))]
        P.append(box(1.9, 2.5, 1.9, WHITE).T(s * (B / 2 - 1.0), y, zd(57.0))); P.append(box(2.2, 0.1, 2.2, WHITE).T(s * (B / 2 - 1.0), y + 2.5, zd(57.0)))
        P += [turned(M("window"), p).T(s * (B / 2 - 1.0) + dx, y + 1.1, zd(57.0) + dz) for p, dx, dz in (("+z", 0, 0.96), ("+x", 0.96, 0), ("-x", -0.96, 0), ("-z", 0, -0.96))]
        P.append(turned(M("bench"), "-z").T(s * 3.0, y - 0.5 + 0.02, zd(63.5)))
    # masts: shrouds with ratlines, stays, the crow's nest, the four wires of the wireless
    heads = []
    for d, h in ((45, 62.0), (222, 58.0)):
        foot = dy(d); z = zd(d); lean = 0.05; ax = lambda q: np.array([0, foot + q, z - math.sin(lean) * q]); H_ = h - foot
        P += [lathe([(0.62, 0), (0.62, 0.5), (0.48, 0.7)], MAST, seg=12).T(*ax(0))] + [tube([ax(q), ax(q + 0.25)], 0.5 - q * 0.0055, MAST, seg=12) for q in (H_ * 0.35, H_ * 0.62, H_ * 0.82)]
        for s in (-1, 1):
            hd = ax(H_ * 0.72) + [s * 0.3, 0, 0]; P += O.shrouds(hd, [(s * (side(d + k) - 0.35), dy(d) + (0.03), zd(d + k)) for k in (-1.0, 1.0, 3.0, 5.0, 7.0)], rung=0.55)
            P.append(tube([ax(H_ * 0.97), (s * (side(d + 9) - 0.4), dy(d + 9) + 0.05 + (HB - H if d < 100 and d + 9 > 58 or d > 227 - 9 else 0), zd(d + 9))], 0.03, WIRE, seg=3))
        heads.append(ax(H_ * 0.96))
    P.append(tube([heads[0], (0, ty(1.5) + 1.2, zd(1.5))], 0.035, WIRE, seg=4)); P.append(tube([heads[1], (0, HA + 1.0, zd(204))], 0.03, WIRE, seg=3))
    for k in (-1.5, -0.5, 0.5, 1.5):
        a, b = heads[0] + [k, -0.4, -2], heads[1] + [k, -0.4, 2]; P.append(tube([a, (a + b) / 2 - [0, 1.2, 0], b], 0.014, WIRE, seg=3))
    for hd, k in ((heads[0], -2), (heads[1], 2)):
        P.append(tube([hd + [-1.7, -0.4, k], hd + [1.7, -0.4, k]], 0.05, MAST, seg=5)); P += [tube([hd, hd + [s * 1.6, -0.4, k]], 0.015, WIRE, seg=3) for s in (-1, 1)]
    P += [cyl(0.95, 0.95, 1.2, MAST, seg=16, caps=False).T(0, 28.9, zd(45) + 0.0 - 0.6 + 0.9), cyl(0.95, 0.95, 0.06, MAST, seg=16).T(0, 28.9, zd(45) + 0.3), tube([(0.95 * math.cos(a), 30.1, zd(45) + 0.3 + 0.95 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 17)], 0.05, MAST, seg=5)]
    # poop: the docking bridge with its rail, the ensign staff
    y = ty(258) + 3.6; w = B * 0.3
    P.append(O.rail([(-w, y, zd(256.95)), (w, y, zd(256.95)), (w, y, zd(259.05)), (-w, y, zd(259.05)), (-w, y, zd(256.95))])); P.append(M("binnacle").T(1.2, y, zd(258))); P.append(tube([(0, ty(268), zd(267.8)), (0, ty(268) + 7, zd(269.6))], 0.09, WHITE, seg=6))
    # the open promenade of A deck: its railing between the columns
    for s in (-1, 1):
        P.append(O.rail([(s * B * 0.462, 25.0 + 0.09, zd(110.5)), (s * B * 0.462, 25.0 + 0.09, zd(204.5))]))
    return P


def screws(g, O):
    L = g["L"]; zs = g["zd"](L) + 1.5; out = [box(0.5, 22, 4.2, (0.42, 0.11, 0.07)).T(0, 0.5, zs - 1.0)]
    out[0].c = np.where((out[0].v[:, 1] > g["WL"])[:, None], (0.07, 0.07, 0.08), out[0].c); out[0] = split_at(out[0], g["WL"])
    for x, y, z, r, n in ((0, 5.0, zs + 4.5, 2.6, 4), (7.5, 5.5, zs + 12, 3.5, 3), (-7.5, 5.5, zs + 12, 3.5, 3)):
        out += O.propeller(L / 2 - z, y, r, x, blades=n, hub=0.75, shaft=False); out.append(tube([(x, y, z), (x * 0.8, y + 0.4, z + 13)], 0.45, (0.42, 0.11, 0.07), seg=10))
    return out
