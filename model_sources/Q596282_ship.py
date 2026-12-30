"""
The aircraft carrier Hermes (95): whole (mode(True)) as in 1940, or as the wreck. Used by Q596282_hms_hermes.py.
Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The ship after her published dimensions and photographs of 1924-40: plated up to the flight deck, one closed hangar, two lifts, the big island with its tripod and foretop, the crane behind it, six 5.5-inch guns
low in the sides, an open quarterdeck. The wreck after the accounts of divers (Fernando, 2002) and of the Sri Lanka Navy (2024), which do not agree in everything: on her port side, off Batticaloa, in some 53 m;
hangar and flight deck fallen in, the upper side holed by bombs, the island broken off and lying on the sand before the deck, one screw standing at the stern and a spare one on the sand some 70 m away.
The angle, how far she has sunk in, the holes and everything inside are approximate. A war grave: nothing of her crew is shown. Drawn anew, not traced.
Ship coordinates as in tools/hullkit.py: d from the stem, x (+ = port), y over the keel.
"""
import math

import numpy as np

from carrierkit import Carrier, gun, slab_funnel, swordfish, strokes
from hullkit import Things, bar, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep, crumple
from nagumo_carriers import Ship as Decks
from warkit import lamp, crane, steel_doors, rangefinder, rifle, shell, P2
from woodkit import Copies
from wreckkit import refine
from yardkit import keep, Fall, screw
from yorktown_class import C_NEW, C_OLD

L, B, WL, HD, FD, TOP, QD, STEP = 182.6, 21.4, 7.1, 13.9, 19.3, 18.7, 11.1, 158.0
D0, D1, H0, H1 = 1.2, 181.6, 32.0, 154.0
LIFTS = [(40.0, 51.0, -5.6, 5.6), (141.5, 152.5, -5.6, 5.6)]
IX, R0, R1, RX = -10.9, 12.6, 15.6, 8.0
C_NEW, C_OLD = dict(C_NEW), dict(C_OLD); C_NEW.update(hull=(0.5, 0.53, 0.55), sup=(0.54, 0.57, 0.59), fun=(0.54, 0.57, 0.59), deck=(0.32, 0.33, 0.34), low=(0.36, 0.12, 0.1))
CELLS = [(60.0, 66.0), (70.0, 76.0), (80.0, 86.0), (98.0, 108.5), (111.0, 122.0), (124.5, 135.0)]
GUNS = (28.0, 91.0, 146.0)
DK = [11.1, 8.4, 5.7]
SPEC = dict(top=lambda d: TOP if d < STEP else QD, bottom=1.5, decks=[(HD, 6, STEP), (DK[0], 7, STEP), (DK[1], 9, 174), (DK[2], 13, 60), (DK[2], 122, 168), (1.5, 19, 164)],
            bulks=[(d, 0.6, TOP, [HD, *DK, 1.5]) for d in (12, 22, 31)] + [(d, 0.6, HD, [*DK, 1.5]) for d in (44, 58, 134, 148)] + [(d, 0.6, HD, [DK[0], DK[1], 1.5]) for d in (72, 84, 98, 110, 122)] + [(d, 0.6, QD, [DK[1], DK[2], 1.5]) for d in (163,)],
            longs=[(58, 124, 6.6, 1.6, 8.2)], cabins=[(13, 58, 3.4, DK[0]), (124, 157, 3.4, DK[0]), (60, 122, 3.4, DK[0]), (24, 58, 3.2, DK[1]), (124, 170, 3.2, DK[1])], mess=[(60, 122, DK[0], 3.8, 7.6), (60, 122, DK[1], 2.0, 9.0), (24, 58, DK[1], 3.6, 8.0), (124, 157, DK[0], 3.8, 8.0)],
            boilers=[(d, x, 4.7, 5.4, 4.8) for d in (65, 78, 91) for x in (-3.3, 3.3)], turbines=[(d, x, 5.0, 4.6, 8.0) for d in (104, 116) for x in (-3.5, 3.5)], shafts=[(120, 160, 4.4, 2.7), (120, 160, -4.4, 2.7)], rounds=[(d, s * 3.4, DK[2], 7, 4, 0.14, 0.9) for d in (38, 50, 140) for s in (-1, 1)])


class Ship(Carrier):
    def guts(self, T, r, sp, a, b, lie=0, seed=100):
        P = super().guts(T, r, SPEC, a, min(b, 176.0), lie, seed)
        U = self.hangar(r, HD + 0.02, FD - 0.4, H0 + 0.3, H1 - 0.3, [(94.0, 5.4)], seed=200, junk=0) + [self.sheet(s, H0, H1, HD, FD - 0.5, [(d, d + 0.95, HD + 0.1, HD + 2.1) for d in np.arange(42, 150, 15.0)], side, C["in"], 140 + s) for s in (-1, 1)] + [self.across(d, HD, FD - 0.5, side(d), [(-3.2, 3.2, HD + 0.1, HD + 3.8)], C["in"], 146 + int(d), d == H0) for d in (H0, H1)]
        for s in (-1, 1): T.put("capstan", 17.0, s * 2.2, HD, 0.0, s=1.1); T.put("bitts", 22.0, s * 4.2, HD, 0.0); P.append(refine(tube([(s * 2.2, HD + 0.5, zd(16.0)), (s * 2.0, HD + 0.15, zd(12.0)), (s * 1.9, HD + 0.15, zd(8.5))], 0.15, C["black"], seg=7), 1.6))
        return P + self.lose(U)


Y = Ship(L, B, TOP, WL, C_NEW, C_OLD, stem=lambda y: np.interp(np.asarray(y, float), [0, 1.2, 3.2, 7.1, 14, 18.7], [8.0, 5.0, 4.0, 3.2, 1.0, 0.0]), rise=(0.86, 0.985, 5.6), sheer=(0.0, 0.0), ent=(88, 56), entp=(1.1, 0.62), enty=(2.5, 18.0),
         run=(0.62, 2.0, 0.3, 0.5), runy=(3.0, 10.0), bilge=(3.2, 1.5), full=(1.8, 8.0), rows=[0, 1.6, 3.3, 5.0, 6.7, 8.4, 10.1, 12.0, 14.0, 16.2, 18.9], plate=7.6)
_h = Y._half; Y.half = lambda d, y=None: np.maximum(np.asarray(_h(d, y)) * np.sqrt(np.clip(1 - np.clip((np.asarray(d, float) - (L - 9)) / 9, 0, 1) ** 2, 0, 1)), 0.002)
Y.stations = Y.sterns = [L - 0.02 - 9 * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]
C, W, zd, dist = Y.C, Y.W, Y.zd, Y.dist
Y.top = lambda d: (TOP if d < STEP else QD + 0.9) + 0.0
Y.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.3)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.5)[:, None], C["boot"], C["hull"]))
port = lambda d: W(max(d, 2.0), TOP) + 0.3 if d < 140 else float(np.interp(d, [140, 165, D1], [W(140, TOP) + 0.3, 10.0, 7.4]))
stbd = lambda d: port(d) + 2.9 * float(sstep(48, 58, d) * sstep(108, 98, d))
side = lambda d: min(W(d, HD) - 0.5, 7.6)
fy = lambda d: FD - 0.6 * float(np.clip((6.0 - d) / 5.0, 0, 1)) ** 2 - 1.2 * float(np.clip((d - 172.0) / 9.6, 0, 1)) ** 2
Y.fit(HD, FD, (D0, D1), port, stbd, side, (H0, H1), LIFTS, fy)
OUT = ("bitts", "anchor", "capstan", "door", "window", "porthole", "boat")


def rect(d, y, a, b, u, v, q=0.45):
    cx, cy, hx, hy = (a + b) / 2, (u + v) / 2, (b - a) / 2, (v - u) / 2; px, py = np.abs(d - cx) - hx + q, np.abs(y - cy) - hy + q; return q - np.hypot(np.maximum(px, 0), np.maximum(py, 0)) - np.minimum(np.maximum(px, py), 0)


def holes(p, s):
    d, y = dist(p), p[:, 1]; return np.maximum(np.max([rect(d, y, a, b, R0, R1) for a, b in CELLS] + [rect(d, y, g - 2.4, g + 2.4, 13.4, 16.6, 0.9) for g in GUNS], 0), -3.0)


BOMBS = ((52, 15.4, 3.6, 2.6), (74, 9.6, 3.0, 2.2), (103, 10.0, 4.2, 2.8), (128, 9.0, 2.6, 2.0), (138, 16.0, 4.0, 2.4), (20, 12.4, 2.6, 2.4), (166, 8.6, 2.4, 1.6))


def cut(p, s):
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.32, 41, 3) - 0.5; return np.max([holes(p, s)] + ([(1 - ((d - a) / u) ** 2 - ((y - b) / v) ** 2 + 1.6 * n) * 2.2 for a, b, u, v in BOMBS] if s < 0 else []), 0)


near = lambda d, s, y: any(a - 1 < d < b + 1 for a, b in CELLS) and R0 - 1 < y < R1 + 1 or any(abs(d - g) < 3.6 for g in GUNS) and y > 12.2


def gun55():
    """A 5.5-inch gun behind its shield, trained to +z."""
    s, g = C["sup"], C["grey"]; return keep([cyl(1.1, 1.0, 0.6, g, seg=14), shell([(0.8, 1.2), (1.35, 0.6), (1.45, -1.0)], [(0.7, 2.0, 0.8), (1.2, 2.1, 0.3), (1.3, 2.1, -0.9)], 0.35, s), rifle(C, 6.0, 0.07, 0.25, 0.08, seg=10).T(0, 1.35, 0.3)])


def gun4():
    g = C["grey"]; return keep([lathe([(0.95, 0), (0.95, 0.15), (0.5, 0.4), (0.4, 1.2)], g, seg=14), refine(box(0.9, 0.9, 1.5, g), 1.2).T(0, 1.0, -0.2), rifle(C, 4.3, 0.051, 0.17, 0.4, seg=10).T(0, 1.55, 0.3), box(0.7, 0.5, 0.12, C["black"]).T(0.6, 1.3, 0)])


def pieces(Q):
    m = "metal" if Y.NEW else "steel"; Q.add("gun55", gun55(), m).add("gun4", gun4(), m)
    if Y.NEW: Q.add("swordfish", swordfish(), "paint").add("folded", swordfish(fold=True), "paint")
    return Q


SQ, WD = (0.85, 0.75, 1.6, 1.25), (0.5, 0.5, 1.6, 2.6)
LEVELS = [(55.0, 92.0, 2.2, FD, FD + 2.6, WD, WD), (55.6, 90.0, 2.2, FD + 2.6, FD + 5.2, WD, WD), (56.0, 74.0, 2.2, FD + 5.2, FD + 7.8, WD, WD), (56.4, 66.0, 2.5, FD + 7.8, FD + 10.2, SQ, SQ)]


def island(T, r, dx=IX):
    """The island: bridge, funnel, the thick tripod with the overhanging foretop, the crane."""
    s, g = C["sup"], C["grey"]; P, I = Y.tower(T, LEVELS, dx, 60, r=r, wings=0.9); P += slab_funnel(Y, 79.5, dx, FD + 5.2, 11.2, 2.1, 7.6, 80, rake=0.0, cap=1.0 if Y.NEW else None, uptakes=2)
    P += [refine(tube([(dx, FD + 7.8, zd(69.4)), (dx, FD + 21.0, zd(68.8))], 0.95, s, seg=12), 2.6)] + [refine(tube([(dx + e * 1.8, FD + 7.8, zd(73.4)), (dx + e * 0.5, FD + 20.4, zd(70.0))], 0.5, s, seg=9), 2.8) for e in (-1, 1)]
    y = FD + 20.0; b, t = [(1.0, 2.2), (1.4, 1.2), (1.4, -1.6), (1.0, -2.4)], [(1.8, 2.4, 5.4), (2.6, 2.4, 4.0), (2.6, 2.4, -4.2), (1.8, 2.4, -5.2)]; t_ = Things(L, T.lay, T.turn, T.outside); TP = Y.house(t_, 63.8, 73.2, 2.5, y + 2.4, y + 5.2, SQ, bdoors=(0.0,), rot=0.05, seed=88, fwin=SQ) + [Y.floor(63.2, 73.8, y + 2.42, lambda d: 3.1, (), C["iron"], step=3.0), Y.floor(63.2, 73.8, y + 5.2, lambda d: 3.1, (), C["iron"], step=3.0)]
    for m in TP: m.v[:, 0] += dx
    P += [refine(shell(b, t, 0.0, s), 2).T(dx, y, zd(68.6))] + TP
    for n, E in t_.I.items():
        for e in E: T.put(n, L / 2 - e[2], e[0] + dx, e[1], q=e[3], s=e[4])
    P += [rangefinder(C, 1.2, 1.6, 2.6, 0.3).T(dx, y + 5.25, zd(67.0)), tube([(dx, y + 5.2, zd(71.6)), (dx, y + 13.0, zd(71.6))], 0.11, g, seg=6), refine(box(9.0, 0.13, 0.13, g), 2.4).T(dx, y - 0.4, zd(70.2))] + [lamp(C, 0.5).T(dx + e * 1.8, FD + 7.82, zd(72.6)) for e in (-1, 1)]
    return P + [crane(C, 4.4, 11.0, 0.55, 0.6).R(0, math.pi, 0).T(dx, FD, zd(95.0))], I


def hull(T, r, a, b, cut=None, Q=None, tops=True):
    new = Y.NEW; P = Y.hull(a, L - 0.02, 0.05, 21, cut=cut or holes, cell=3.6); k, s_, g = C["iron"], C["sup"], C["grey"]; P += [Y.transom(12), Y.Z(Y.cross(STEP - 0.1, QD - 0.1, FD - 0.6, [], C["hull"]), 0.05, 34), Y.plating(STEP - 0.2, L - 0.5, QD, rot=0.05, seed=33)]
    P += [] if new else Y.beams(STEP + 1, L - 2, QD, 2.4, 0.26, n=3); U = Y.flight((), 31, (), shut=new) + Y.posts([163.0, 170.0, 177.0], lambda d: [min(W(d, QD) - 0.8, 6.4)], lambda d: QD, w=0.5)
    for s in (-1, 1):
        P += [Y.sheet(s, 59.2, 135.8, R0 - 0.1, HD + 0.4, [], RX, C["hull"], 40 + s)]
        for i, (u, v) in enumerate(CELLS):
            fl = Y.sheet_floor(s, u - 0.5, v + 0.5, R0 - 0.02, RX - 0.1, lambda d: W(d, R0) - 0.03, k, 300 + i); P += [fl, Mesh(fl.v - [0, 0.1, 0], fl.f[:, ::-1], k)] + [refine(box(W(d, 14) - RX, R1 - R0 + 0.4, 0.12, C["hull"]), 2.4).T(s * (W(d, 14) + RX) / 2, R0 - 0.1, zd(d)) for d in (u - 0.4, v + 0.4)] + Y.rail([(s * (W(d, R0) - 0.15), R0, zd(d)) for d in np.linspace(u + 0.3, v - 0.3, 4)], 60 + i * 3 + s, 0.4, post=2.4)
            if new and i > 2: T.put("boat", (u + v) / 2, s * 9.4, R0 + 0.1, 0.0, s=0.9)
        for d in GUNS: fl = Y.sheet_floor(s, d - 3, d + 3, 13.38, W(d, 13.4) - 3.0, lambda q: W(q, 13.4) + 0.5, k, 330 + int(d)); P += [fl, Mesh(fl.v - [0, 0.12, 0], fl.f[:, ::-1], k)]; Q.put("gun55", d, s * (W(d, 13.4) - 1.0), 13.4, s * P2 if new else s * P2 + r.normal(0, 0.25))
        T.put("anchor", 9.0, s * (W(9.0, 12.0) + 0.3), 10.4, 0.0, s=1.3); P += Y.rail(Y.edge(STEP + 0.6, L - 1.4, lambda d: QD + 0.9, s, 0.15, n=6), 80 + s, 0.4, post=2.4)
        for d in (164.0, 176.0): T.put("bitts", d, s * (W(d, QD) - 1.3), QD, 0.0)
        for y, p, q, e in ((10.6, 10, 176, 4.2), (16.9, 9, 26, 3.8), (8.7, 14, 170, 4.6), (17.2, 100, 156, 4.8)): Y.row(T, p, q, y, e, sc=0.9, s=(s,), skip=lambda d, s_: near(d, s_, y))
        if new: P += Y.gallery(s, 100, 154, Y.wide[s], FD - 1.3, 0.9, shield=0, foot=lambda d: W(d, TOP - 1.5))
    P += Y.bilge_keels(60, 128) + Y.twin(168.0, 4.6, 2.7, 2.3, 3, sides=(-1, 1) if new else (-1,)) + Y.rudder(176.0, 1.0, 6.4, 4.4, t=0.35)
    for d, x, yaw in ((104.5, -9.2, -P2), (114.0, -9.0, -P2), (160.0, 0.0, math.pi)): Q.put("gun4", d, x, FD + 0.05, yaw) if new else None
    U2, In = island(T, r) if tops else ([], []); global INNER; INNER = In; return P + (U + U2 if new else Y.lose(U))


INNER = []


# ── The wreck ────────────────────────────────────────────────────────────────
class Side(Fall):
    def bend(self, o, d, v):
        """What stood over the hangar deck sinks towards the sand; the hull a little twisted at the bow."""
        u = np.clip((o[:, 1] - HD) / (FD - HD), 0, 1.3); f = (2.6 + 2.4 * (fbm(o * [0.6, 0, 1], 0.05, 7, 2) - 0.5)) * sstep(24, 40, d) * sstep(160, 146, d) * sstep(12, -8, o[:, 0]); w = v.copy(); w[:, 1] -= f * u ** 1.3; w[:, 0] -= 0.25 * f * u; return w


LAY = Side(L, 1.74, 0.0, 95.0, 300, trim=0.008, warp=0.14)


def fallen(p):
    """What is left of flight deck and hangar: ribs and rags, more of it at both ends."""
    d, y = dist(p), p[:, 1]; n = fbm(p, 0.11, 47, 3) - 0.5; q = fbm(p, 0.5, 48, 2) - 0.5; e = sstep(34, 20, d) + sstep(148, 158, d); return np.where(y < HD + 0.7, -3.0, 3.0 + 8.0 * n + 3.0 * q - 4.5 * e - 1.2 * sstep(HD + 3.4, HD + 1.0, y))


def wreck():
    global near
    Y.mode(False); r = np.random.default_rng(1924); near0 = near; near = lambda d, s, y: near0(d, s, y) or bool(cut(np.array([[s * W(d, y), y, zd(d)]]), s).max() > -1.0); LAY.on = 1; Y.lost = fallen; T = Things(L, LAY, LAY.turn, OUT); Q = pieces(Copies(L, LAY, LAY.turn))
    h, i = Y.section(T, r, hull, dict(slim=0.05, web=50), 0.02, L, 2, cut, [], Q=Q, tops=False); Y.seated(Q, [h, i]); LAY.rest(h.v, 5.4, 0.4); h.v, i.v = LAY(h.v), LAY(i.v); out = [("hull", h), ("inside", i)]; print("lift", round(float(LAY.lift), 2)); Y.lost = None
    sx = -1.0 if float(LAY(np.array([[0, FD, 0.0]]))[0, 0]) < float(LAY(np.array([[0, 0, 0.0]]))[0, 0]) else 1.0; ed = float((h.v[:, 0] * sx).max()) * sx; print("deck side", sx, "edge", round(ed, 1))
    t = Things(L, lambda v: v, _q(0.0, 0)); b, k = island(t, r, 0.0); b = keep(b + k); b.v -= [0, FD, zd(76.0)]; crumple(b, 0.4, 0.22, 77); b.R(0, 0.14, 0).R(0, 0, -sx * 1.42); b.T(ed + sx * 5.0, -np.percentile(b.v[:, 1], 1.5) - 0.9, zd(80.0)); out.append(("island_section", b))
    P = []
    for j, (d, x, w, ln, yaw) in enumerate(((44, 8, 13, 17, 0.2), (112, 10, 14, 20, -0.15), (132, 7, 12, 15, 0.3), (28, 6, 10, 12, -0.4), (150, 13, 11, 13, 0.8), (100, 26, 9, 11, 1.1))): m = Decks.deck_piece(Y, w, ln, 500 + 3 * j, 0.9); m.R(0.05 * (j % 3), yaw, sx * -0.22); m.T(ed + sx * x, -np.percentile(m.v[:, 1], 6) - 0.5, zd(d)); P.append(m)
    P += Y.scraps(r, 60, 20, 172, (ed + sx * 13, 8), 700, 0.35, (1.2, 5.2), ("hull", "deck", "sup"), 0.8) + Y.scraps(r, 18, 30, 160, (-sx * 16, 5), 740, 0.35, (1.0, 3.6), ("hull", "sup"), 0.8); out.append(("debris_field", keep(P), "loose"))
    sp = keep([screw(2.3, 3, C["brass"]).R(P2 - 0.12, 0.4, 0.08)]); sp.T(sx * 24, -sp.v[:, 1].min() - 0.35, zd(236.0)); gw = [gun4().R(0.4, y, 1.3).T(ed + sx * x, 0.35, zd(d)) for d, x, y in ((106, 16, 0.4), (118, 20, 2.0))]; out.append(("spare", keep([sp] + gw), "loose"))
    for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
    return out, [], [T], Q.list()


# ── In 1940 ──────────────────────────────────────────────────────────────────
def sail(K):
    Y.mode(True); r = np.random.default_rng(1924); T = Things(L, lambda v: v, _q(0.0, 0), OUT); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0))); P = hull(T, r, 0.02, L, Q=Q); P = Y.waterline(Y.waterline(P[:2], WL - 0.3), WL + 0.5) + P[2:]; y = FD + 0.03
    P += [bar((0, y, zd(d)), (0, y, zd(d + 5)), 0.05, 0.35, C["white"], 2) for d in np.arange(10, 170, 10.0) if not any(h[0] - 5 < d < h[1] for h in LIFTS)] + [Y._pole([(0, FD - 0.6, zd(3.0)), (0, FD + 6, zd(3.0))], np.array([0.09, 0.05]), C["grey"], 6)]
    for i, d in enumerate((122.0, 134.5, 147.0)): Q.put("folded", d, 4.2, y, 0.05); Q.put("folded", d + 3, -3.4, y, -0.04)
    Q.put("swordfish", 108.0, 1.8, y, 0.03); P += steel_doors(T, C); m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(n, part, "cargo", inst) for n, part, inst in T.out(K)] + Q.list("fit_"); print("sailing", len(m.f)); return m, fit
