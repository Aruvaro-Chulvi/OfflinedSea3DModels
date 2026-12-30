"""
dreadkit — battleships and cruisers from a list of what they carried: turrets, casemates, houses, funnels, masts, engines (needs numpy).

    Y = Capital(L, B, SH, WL, new, old, …lines of tools/yardkit.py…).plan(steps=[…], turrets=[…], cases=[…], houses=[…], funnels=[…], masts=[…], …)
    steel, plain, TT, copies = Y.lie([dict(name="hull", a=0, b=L, roll=…, sink=…, holes=[…])], debris=…)      the wreck in one or more pieces
    ship, fit = Y.sail_(K)                                                                                       as she sailed
    publish(root, q, wreck, sail, depth, seed)                                                                   write both models
Ship coordinates as in tools/hullkit.py: d = metres from the stem, x (+ = port), y over the keel. Author: Álvaro C. Chulvi (with AI assistance). MIT.
"""
import math
import os

import numpy as np

from carrierkit import Carrier, gun
from hullkit import Things, corrode, bar, _q
from meshkit import Mesh, box, cyl, lathe, tube, fbm, sstep
from warkit import steel_doors, turret, mount, rangefinder, lamp, catapult, crane, floatplane, rifle, shell, P2, DARK
from wreckkit import refine
from yardkit import keep, Lay, things

OUT = ("bitts", "anchor", "capstan", "boat", "door", "window", "porthole")


def colours(hull=(0.42, 0.44, 0.46), sup=None, **k):
    """The paint of the ship and the colours of her wreck."""
    sup = sup or hull; g = tuple(0.92 * np.array(hull)); n = dict(hull=hull, low=(0.38, 0.13, 0.1), boot=(0.09, 0.09, 0.1), deck=(0.56, 0.47, 0.34), iron=g, sup=sup, black=(0.08, 0.08, 0.09), grey=g, wood=(0.45, 0.32, 0.19), fun=sup, buff=sup, brass=(0.68, 0.52, 0.2), bag=(0.72, 0.7, 0.62), glass=(0.1, 0.12, 0.14), plane=(0.5, 0.52, 0.54), plane2=(0.6, 0.62, 0.62), shell=(0.5, 0.45, 0.25), white=(0.85, 0.85, 0.82)); n["in"] = (0.76, 0.76, 0.7); n.update(k)
    o = dict(hull=(0.4, 0.36, 0.3), low=(0.41, 0.32, 0.25), boot=(0.28, 0.24, 0.2), deck=(0.42, 0.36, 0.28), iron=(0.37, 0.34, 0.3), sup=(0.44, 0.41, 0.35), black=(0.3, 0.25, 0.2), grey=(0.41, 0.37, 0.32), wood=(0.34, 0.27, 0.19), fun=(0.43, 0.4, 0.34), buff=(0.43, 0.4, 0.34), brass=(0.5, 0.42, 0.24), bag=(0.34, 0.31, 0.25), glass=(0.16, 0.17, 0.17), plane=(0.42, 0.42, 0.38), plane2=(0.45, 0.45, 0.41), shell=(0.44, 0.38, 0.24), white=(0.52, 0.51, 0.46)); o["in"] = (0.5, 0.47, 0.4); return n, o


def gunhouse(C, n=2, gap=1.2, ln=12.0, bore=0.15, w=4.6, l=11.0, h=2.9, elev=0.03, rf=None, bags=True, hood=True):
    """A turret w half wide, l long, h high with n guns `gap` apart; rf: half length of the arms of its rangefinder."""
    xs = [(i - (n - 1) / 2) * gap * (2 if n == 2 else 1) for i in range(n)]; z = lambda k: l * k
    base = [(0.6 * w, z(0.46)), (0.93 * w, z(0.3)), (w, z(-0.05)), (0.9 * w, z(-0.42)), (0.55 * w, z(-0.54))]; roof = [(0.55 * w, 0.84 * h, z(0.38)), (0.86 * w, 0.93 * h, z(0.25)), (0.93 * w, h, z(-0.06)), (0.83 * w, h, z(-0.4)), (0.5 * w, 0.97 * h, z(-0.5))]
    return turret(C, base, roof, xs, ln, bore, bore * 3.3, 0.46 * h, elev, rf=(h - 0.55, z(-0.32), rf, 0.45) if rf else None, hoods=((0.6 * w, z(0.18)), (-0.6 * w, z(0.18))) if hood else (), bags=bags)


def casemate(C, ln=6.0, bore=0.075, r=1.35, h=2.1, el=0.05):
    """A gun in its casemate, trained to +z, the drum's axis at the origin."""
    return keep([lathe([(r, 0), (r, h * 0.92), (r * 0.8, h), (0, h * 1.02)], C["sup"], seg=16), refine(rifle(C, ln, bore, bore * 3.2, el, seg=10), 2.6).T(0, h * 0.52, r * 0.66), lathe([(bore * 6, -0.1), (bore * 5.6, 0.25), (bore * 3.4, 0.55)], C["bag"], seg=10, axis="z").T(0, h * 0.52, r * 0.9)])


class Capital(Carrier):
    """plan(): steps [(a, b, height)] stretches of deck higher than SH; rise_ (fore, aft) sheer; turrets [dict(d, x, up, yaw, r, **gunhouse)]; cases [(d, y, yaw off the beam, dict for casemate)] on both sides;
    belt (a, b, y0, y1); bulge (a, b, width, y0, y1); houses [(a, b, half width, y0, y1, window)]; funnels [(d, y, rx, rz, height, rake)]; masts [dict(d, y, top, r, legs, tops=[(height, radius)], yard)]; tower [(…)] as houses with walks;
    guns [(kind, d, x, y, yaw)]; boats [(d, x, y, s)]; screws [(d, x, y, r)]; mid (d, y, r) a middle screw; rudders [(d, x, y0, y1, w)]; ports [(y, a, b, one every)]; boilers, turbines [(d, x)]; decks: heights of the decks inside; extra(Y, T) more meshes."""
    lay_, low_cut = None, 1.3

    def plan(self, **k):
        self.p = k; S = self.g("steps"); f, a = self.g("rise_", (0.0, 0.0)); L, SH = self.L, self.MD
        def deck(d):
            d = np.asarray(d, float); y = SH + f * np.clip(1 - d / (0.42 * L), 0, 1) ** 2 + a * np.clip((d / L - 0.6) / 0.4, 0, 1) ** 2
            for u, v, h in S: y = y + h * sstep(v, v - 0.05, d) * (sstep(u - 0.05, u, d) if u > 0 else 1.0)
            return y
        self.deck_at = self.deck = deck; self.up = lambda d: float(deck(d)); self.top = lambda d: self.up(d) + 0.05; e = self.end or 6.0
        self.stations = [L - 0.02 - e * q for q in (1.0, 0.8, 0.62, 0.46, 0.32, 0.2, 0.11, 0.045, 0.012)]; self.sterns = sorted(self.stations + [q + o for u, v, _ in S for q in (u, v) if 1 < q < L - 1 for o in (-0.06, 0.02)]); C, WL = self.C, self.WL
        self.livery = lambda d, y: np.where((np.asarray(y) < WL - 0.3)[:, None], C["low"], np.where((np.asarray(y) < WL + 0.5)[:, None], C["boot"], C["hull"])); return self

    def g(self, k, v=()): return self.p.get(k, v)
    def barbs(self): return [(t["d"], t.get("x", 0.0), t.get("r", 4.6), t.get("up", 0.6)) for t in self.g("turrets")]

    # ── the hull ──
    def hull(self, T, r, a, b, cut=None, tops=True):                                                       # (the shell itself: Warship.hull)
        new, C, L, zd, W, up = self.NEW, self.C, self.L, self.zd, self.W, self.up; Z = self.Z; i = lambda d, m=0.0: a + m < d < b - m; s_, g_, k = C["sup"], C["grey"], C["black"]; P = super().hull(a, min(b, L - 0.02), 0.08, 21, cut=cut, cell=3.4); self.shells = len(P)
        if b > L - 1: P.append(self.transom(12))
        if a < 1: q = refine(tube([(0, y, zd(float(self.stem(y)) - 0.02)) for y in np.linspace(1.2, up(0), 14)], 0.2, C["hull"], seg=6), 2); q.c = self.livery(self.dist(q.v), q.v[:, 1]) if new else q.c; P.append(q)
        if self.g("bulge"): P += self.bulges(*self.g("bulge"), a, b, cut)
        if self.g("belt"):
            u, v, y0, y1 = self.g("belt"); u, v = max(u, a + 1), min(v, b - 1)
            if v - u > 6:
                for m in self.belt(u, v, y0, y1, 0.1, 6.0): s = 1 if m.v[0, 0] > 0 else -1; P.append(corrode(m, 0.03, 60, cell=2.9, fine=1.1, cut=(lambda p, s=s: cut(p, s)) if cut else None) if not new and len(m.f) > 200 else m)
        rings = [(d, x, q - 0.1) for d, x, q, _ in self.barbs()]; ed = sorted({0.0, L} | {q for u, v, _ in self.g("steps") for q in (u, v) if 0 < q < L})
        for u, v in zip(ed[:-1], ed[1:]):
            u1, v1 = max(u + (0.1 if u else 0.6), a), min(v - (0.12 if v < L else 0.5), b)
            if v1 - u1 > 2: P.append(self.plating(u1, v1, up, holes=() if new else self.g("wells"), rings=rings, rot=0.05, seed=31 + int(u), col=C["deck"])); P += [] if new else self.beams(u1 + 0.8, v1 - 0.8, up, 2.4, 0.28, holes=[(d - q, d + q, q) for d, x, q, _ in self.barbs() if abs(x) < 1], n=3)
        for q in ed[1:-1]:
            if i(q, 2): y0, y1 = sorted((up(q - 0.3), up(q + 0.3))); P.append(Z(self.cross(q - 0.1, y0, y1, [], s_), 0.05, 33)) if y1 - y0 > 0.4 else None
        dk = [y for y in self.g("decks")]
        for t, (d, x, q, u) in zip(self.g("turrets"), self.barbs()):
            if i(d, -3): P += self.barbette(d, q, up(d), up(d) + u, 1.6 if abs(x) < 1 else up(d) - 5, x=x, open_=not new, seed=int(d + 9 * x), seg=36, doors=[(o, y + 0.05, 1.9, 2.0) for y in dk if y < up(d) - 2.2 for o in (0.0, math.pi, P2)])
            if i(d, 4) and not t.get("off") : P.append(gunhouse(C, **t["gun"]).R(0, t.get("yaw", 0.0), 0).T(x, up(d) + u + 0.02, zd(d)))
        sk = (lambda d, s: cut(np.array([[s * W(d, self.WL + 2), self.WL + 2, zd(d)]]), s)[0] > -1.2) if cut else None
        for y, u, v, e in self.g("ports"):
            if min(v, b - 1) - max(u, a + 1) > e: self.row(T, max(u, a + 1), min(v, b - 1), y, e, sc=0.85, skip=sk)
        for d, y, o, q in self.g("cases"):
            for s in (-1, 1):
                if i(d, 1) and not (sk and sk(d, s)): rr = q.get("r", 1.35); P.append(casemate(C, **q).R(0, s * (P2 - o), 0).T(s * (W(d, y + 1) - 0.72 * rr), y, zd(d)))
        an = self.g("anchor", 11.0); cp = self.g("capstan", 22.0)
        for s in (-1, 1):
            if i(an, 1): y = up(an) - 2.6; T.put("anchor", an, s * (W(an, y + 1.5) + 0.3), y - 0.9, 0.0, s=1.2); T.put("capstan", cp, s * 2.3, up(cp), 0.0, s=1.15); P.append(refine(tube([(s * 2.3, up(cp) + 0.5, zd(cp)), (s * 2.6, up(cp - 6) + 0.14, zd(cp - 6)), (s * max(0.4, W(an, up(an) - 0.3) - 0.6), up(an) + 0.14, zd(an))], 0.16, k, seg=7), 1.6))
            for d in (6.5, an + 5, cp + 7, L * 0.8, L - 16, L - 7):
                if i(d, 1): T.put("bitts", d, s * (W(d, up(d) - 0.2) - 1.1), up(d), 0.0, s=1.0)
            for u, v in zip(ed[:-1], ed[1:]):
                for q in np.arange(max(u + 3, a + 0.5), min(v - 1.0, b - 1) - 6, 46.0): w = min(q + 45, v - 1.0, b - 1); P += self.rail(self.edge(q, w, up, s, 0.25, n=max(5, int((w - q) / 5))), 36 + s + int(q), 0.5, post=2.3) if w - q > 6 else []
            for d, x in self.g("vents", ()): P += [refine(box(1.4, 0.55, 1.8, g_), 1.2).T(s * x, up(d) - 0.03, zd(d)), box(1.5, 0.1, 1.9, k).T(s * x, up(d) + 0.52, zd(d))] if i(d, 2) else []
        u, v = self.g("bilge", (0.33 * L, 0.68 * L)); u, v = max(u, a), min(v, b); P += self.bilge_keels(u, v, y=1.5, w=0.8) if v - u > 8 else []
        for d, x, y, q in self.g("screws"): P += self.twin(d, x, y, q, 3, sides=self.g("have", (-1, 1))) if i(d, 1) else []
        if self.g("mid") and i(self.g("mid")[0], 1): from yardkit import screw; d, y, q = self.g("mid"); P += [refine(tube([(0, y, zd(d + 0.8)), (0, y, zd(d - 9))], 0.45, C["low"], seg=10), 2.4), screw(q, 3, C["brass"]).T(0, y, zd(d))]
        for d, x, y0, y1, w in self.g("rudders"): P += [m.T(x, 0, 0) for m in self.rudder(d, y0, y1, w, t=0.28)] if i(d, 1) else []
        if self.g("fin"): u, v, h = self.g("fin"); P.append(refine(box(0.5, h, v - u, C["low"]), 1.8).T(0, 0.3, zd((u + v) / 2))) if i(u, 1) and i(v, 0) else None
        if a < 60 < b: P += [refine(box(1.2, 0.05, 2.2, DARK), 2).T(x, float(self.keel(d)) - 0.02, zd(d)) for d in np.linspace(0.42, 0.66, 5) * L for x in (-0.22 * self.B, -0.09 * self.B, 0.11 * self.B, 0.2 * self.B) if i(d, 2)]
        if not tops: return P
        U = self.upper(T, r); U = [m for m in U if m is not None and len(m.f)]
        if not new: U = [m for m in U if i(L / 2 - float(m.v[:, 2].mean()))]
        return P + self.lose(U)

    def bulges(self, u, v, w, y0, y1, a, b, cut):
        """Anti-torpedo bulges, w wide."""
        P = []; C = self.C; t = np.linspace(max(u, a), min(v, b), max(4, int((min(v, b) - max(u, a)) / 4) + 1)) if min(v, b) - max(u, a) > 8 else (); q = np.linspace(0, math.pi, 9); m_ = (y0 + y1) / 2; h = (y1 - y0) / 2
        for s in (-1, 1) if len(t) else ():
            p = [(s * (self.W(d, m_ - h * math.cos(e)) + 0.03 + w * min(1.0, max(0.0, min((d - u) / 14, (v - d) / 14))) ** 0.6 * math.sin(e) ** 0.8), m_ - h * math.cos(e), self.zd(d)) for d in t for e in q]; n = len(q); f = [x for i in range(len(t) - 1) for j in range(n - 1) for k in [i * n + j] for x in (((k, k + n, k + 1), (k + 1, k + n, k + n + 1)) if s > 0 else ((k, k + 1, k + n), (k + 1, k + n + 1, k + n)))]; m = Mesh(p, f, C["low"])
            if self.NEW: m.c = self.livery(self.dist(m.v), m.v[:, 1])
            P.append(corrode(refine(m, 3.0), 0.05, 66 + s, cell=3.0, fine=1.2, cut=lambda p, s=s: cut(p, s)) if cut else m)
        return P

    # ── above the deck ──
    def upper(self, T, r):
        new, C, L, zd = self.NEW, self.C, self.L, self.zd; s_, g_, k = C["sup"], C["grey"], C["black"]; WD, FEW = (0.5, 0.5, 1.6, 2.5), (0.5, 0.5, 1.6, 5.5); U = []; FW = (1.0, 0.75, 1.55, 1.35)
        for n, e in enumerate(self.g("houses")):
            u, v, x, y0, y1 = e[:5]; w = {"few": FEW, "none": (0.5, 0.5, 1.6, 0), "bridge": WD}.get(e[5] if len(e) > 5 else "", WD); br = len(e) > 5 and e[5] == "bridge"; o = 1.1 if br else 0.7
            U += self.house(T, u, v, x, y0 - 0.04, y1, w, doors=tuple(np.arange(u + 3.0, v - 1.6, 10.0)), bdoors=(0.0,), rot=0.05, seed=60 + n, fwin=FW if br else w, round_=not br, dh=min(1.95, y1 - y0 - 0.3)); fl = self.Z(self.floor(u - o, v + o, y1, lambda d, x=x, o=o: x + o, (), C["deck"] if y0 < self.MD + 3.4 and v - u > 14 else C["iron"], step=3.0), 0.05, 80 + n); U += [fl, Mesh(fl.v - [0, 0.09, 0], fl.f[:, ::-1], s_)]
            for q in (-1, 1): U += self.rail([(q * (x + o - 0.12), y1, zd(d)) for d in np.linspace(u - o + 0.1, v + o - 0.1, max(3, int((v - u) / 6)))], 91 + n + q, 0.4, post=2.3)
            U += self.rail([(x_, y1, zd(u - o + 0.1)) for x_ in (-x - o + 0.12, 0, x + o - 0.12)], 191 + n, 0.4, post=2.0)
        for d, y, rx, rz, h, *rk in self.g("funnels"):
            cap = [refine(tube([(1.06 * rx * math.sin(t), y + h + 0.05, zd(d) + 1.06 * rz * math.cos(t) - (rk[0] if rk else 0)) for t in np.linspace(0, 2 * math.pi, 25)], 0.12, k, seg=5), 2)]; U += self.funnel(d, y, rx, rz, h, rk[0] if rk else 0.0, bands=[(h - 1.2, h, k)] if new and self.g("caps", True) else (), seg=26) + cap + [refine(lathe([(1.18, 0), (1.12, 0.7), (1.02, 0.8)], s_, seg=22), 2).S(rx, 1.6, rz).T(0, y - 0.05, zd(d))]
        for m in self.g("masts"): U += self.mast_(T, **m)
        if self.g("conn"): d, y, q, h = self.g("conn"); U += [refine(lathe([(q, 0), (q, h * 0.85), (q * 0.9, h), (0, h * 1.03)], s_, seg=20), 1.8).T(0, y, zd(d))] + [box(0.8, 0.16, 0.06, DARK).R(0, t, 0).T(q * math.sin(t), y + h * 0.7, zd(d) + q * math.cos(t)) for t in (-1.1, -0.4, 0.4, 1.1)]
        for d, x, y, s in self.g("boats"):
            for e in ((-1, 1) if x else (1,)):
                U += [refine(box(1.6, 0.6, 0.25, g_), 2).T(e * x, y - 0.02, zd(d + q)) for q in (-2.0, 2.0)]
                if new: T.put("boat", d, e * x, y + 0.45, 0.0, s=s)
        G = {}
        for kd, d, x, y, o in self.g("guns"):
            if not new and kd not in ("twin105", "twin4", "twin127", "case"): continue
            if kd not in G: G[kd] = gun(C, kd) if kd in ("us538", "us525", "q11", "o20", "q40", "us5tw", "dir", "d25") else self.g("made")[kd](C) if kd in self.g("made", {}) else mount(C, kd, 0.25)
            for e in ((-1, 1) if x else (1,)): U += [G[kd].copy().R(0, e * o, 0).T(e * x, y, zd(d))] + ([refine(cyl(q_ := float(np.hypot(G[kd].v[:, 0], np.minimum(np.abs(G[kd].v[:, 2]), 2.0)).max()) + 0.3, q_, 0.18, s_, seg=18), 2).T(e * x, y - 0.17, zd(d)), refine(cyl(1.0, 1.1, y - self.up(d), s_, seg=12, caps=False), 2).T(e * x, self.up(d) - 0.05, zd(d))] if y - self.up(d) > 0.5 and x > 0 and not self.under(d, x, y) else [])
        for d, x, y in self.g("lamps", ()):
            for e in ((-1, 1) if x else (1,)): f = max([h[4] for h in self.g("houses") if h[0] - 0.7 < d < h[1] + 0.7 and x < h[2] + 0.7 and h[4] < y + 0.2] + [self.up(d)]); U += ([lamp(C, 0.6).R(0, e * P2, 0).T(e * x, y, zd(d))] if new else []) + ([refine(cyl(0.22, 0.28, y - f, s_, seg=8, caps=False), 2.4).T(e * x, f - 0.05, zd(d)), cyl(1.0, 0.9, 0.12, s_, seg=14).T(e * x, y - 0.12, zd(d))] if y - f > 0.4 else [])
        for d, y, q, h, arm in self.g("directors", ()): U += [rangefinder(C, q, h, arm, 0.4).T(0, y, zd(d))]
        return U + (self.g("extra")(self, T) if self.g("extra", None) else [])

    def under(self, d, x, y): return any(e[0] - 0.7 < d < e[1] + 0.7 and x < e[2] + 0.75 and abs(e[4] - y) < 0.4 for e in self.g("houses"))

    def mast_(self, T, d, y, top, r=0.4, legs=None, tops=(), yard=None, rake=0.0, head=None):
        """legs: (metres aft (+) or forward (-) of the pole, half spread, height they meet at)."""
        C, zd = self.C, self.zd; s_, g_ = C["sup"], C["grey"]; at = lambda h: zd(d + rake * (h - y) / max(1.0, top - y)); P = self.mast(d, y, top, r, rake=rake)
        if legs: a, w, h = legs; P += [refine(tube([(e * w, y - 0.1, zd(d + a)), (e * w * 0.5, (y + h) / 2, zd(d + a / 2)), (e * 0.15, h, at(h))], r * 0.8, s_, seg=8), 3) for e in (-1, 1)]
        for h, q in tops: P += [refine(cyl(q, q * 0.92, 0.16, s_, seg=18), 2).T(0, h - 0.16, at(h)), refine(cyl(q, q, 1.15, s_, seg=18, caps=False), 2).T(0, h - 0.05, at(h)), refine(lathe([(q * 0.72, 0), (q * 0.72, 1.7), (q * 1.0, 1.75), (0, 1.95)], s_, seg=14), 2).T(0, h, at(h))]
        if yard: h, w = yard; P += [refine(tube([(-w, h, at(h)), (0, h + 0.1, at(h)), (w, h, at(h))], 0.09, g_, seg=5), 3)] + ([tube([(e * w * 0.95, h, at(h)), (e * 2.0, y, zd(d + 3))], 0.025, C["black"], seg=3) for e in (-1, 1)] if self.NEW else [])
        if head and self.NEW: P.append(tube([(0, top - 0.3, zd(d + rake)), (0, head[1] - 0.6, zd((d + head[0]) / 2)), (0, head[1], zd(head[0]))], 0.03, C["black"], seg=4))
        return P

    # ── on the bottom ──
    def inside_(self, lie):
        L, up = self.L, self.up; dk = list(self.g("decks")); rings = [(d, x, q - 0.4) for d, x, q, _ in self.barbs() if abs(x) < 1]; free = [d for d in np.arange(12.0, L - 12, self.g("frame", 12.0)) if all(abs(d - e[0]) > e[2] + 0.8 for e in rings)]
        far = lambda y, m: (next((float(d) for d in np.arange(4, L / 2, 1.0) if self.W(d, y) > m), 20.0), next((float(d) for d in np.arange(L - 4, L / 2, -1.0) if self.W(d, y) > m and self.keel(d) < y - 0.8), L - 20.0)); H, bw, bl = self.g("boiler", (5.2, 5.2, 5.4)); bo = [(d, x, bw, H, bl) for d, x in self.g("boilers")]; tu = [(d, x, 5.0, 4.8, 8.2) for d, x in self.g("turbines")]; mach = (min(d for d, *_ in bo + tu) - 5, max(d for d, *_ in bo + tu) + 6) if bo or tu else (0, 0)
        D = []
        for y in dk:
            u, v = far(y, 2.2)
            if y < H + 2.4 and mach[1]: D += [(y, u, mach[0]), (y, mach[1], v)]
            else: D.append((y, u, v))
        D.append((1.5, *far(1.6, 2.0))); hi = [y for y in dk if y >= H + 2.4]; t2 = hi[0] if hi else dk[0]
        br = self.barbs() or [(0.3 * L, 0, 0, 0), (0.7 * L, 0, 0, 0)]; cab = [(q0, q1, 0.2 * self.B * 0.5 + 0.6, t2) for q0, q1 in ((far(t2, 4.5)[0], br[0][0] - br[0][2] - 1), (br[-1][0] + br[-1][2] + 1, far(t2, 4.5)[1])) if q1 - q0 > 7]
        return dict(top=up, bottom=1.5, decks=[e for e in D if e[2] - e[1] > 5], rings=rings, bulks=[(d, 0.6, up, dk + [1.5]) for d in free], longs=[(mach[0], mach[1], 0.37 * self.B, 1.6, H + 2.2)] if mach[1] else [], cabins=cab, mess=[(mach[0], mach[1], t2, 0.2 * self.B, 0.42 * self.B)] if mach[1] else [], boilers=bo, turbines=tu,
                    rounds=[(d, s * 0.25 * self.B, dk[-1], 4, 4, 0.33, 1.3) for d, *_ in rings for s in (-1, 1)], shafts=[(q[0] - 45, q[0] - 14, s * q[1], q[2] + 0.3) for q in self.g("screws") for s in (-1, 1)], slim=0.05, web=44, cell=4.4)

    def cutter(self, holes, rough=0.0, extra=None):
        """Holes [(d, x, y, half length, half width, half height)] as ragged ellipsoids; rough: how much of the plating has gone everywhere; extra(p): another field."""
        def cut(p, s):
            d = self.dist(p); n = fbm(p, 0.3, 41, 3) - 0.5; q = [-1.7 + rough + 2.6 * (fbm(p, 0.16, 47, 3) - 0.5) + 1.1 * n]
            for a, x, y, u, w, h in holes: q.append((1 - np.abs((d - a) / u) ** 2.6 - np.abs((p[:, 0] - x) / w) ** 2.6 - np.abs((p[:, 1] - y) / h) ** 2.6 + 1.1 * n) * 1.6)
            if extra: q.append(extra(p))
            return np.max(q, 0)
        return cut

    def lie(self, pieces, seed=300, debris=None, scraps=60, spread=None):
        """pieces: dict(name, a, b, roll, sink, trim, yaw, to, holes, rough, tops, lie, crush); + roll = to port. crush: metres of the upperworks left under the seabed; stump(p): > 0 where the upperworks of an upright wreck are gone; p: what the plan() of this piece has different."""
        self.mode(False); out, TT = [], []; r = np.random.default_rng(seed); L = self.L; self.lays = {}
        plan = self.p
        for n, q in enumerate(pieces):
            self.p = plan | q.get("p", {})
            a, b = q.get("a", 0.0), q.get("b", L); mid = (max(a, 0) + min(b, L)) / 2; LY = q.get("cls", Lay)(L, math.radians(q["roll"]), math.radians(q.get("yaw", 0)), mid, seed + 10 * n, trim=q.get("trim", 0.0), warp=0.14); LY.to = q.get("to", (0.0, 0.0)); ds = np.linspace(max(a, 3), min(b, L - 3), 60)
            pts = np.array([(s * self.W(d, y), y, self.zd(d)) for d in ds for s in (-1, 1) for y in np.linspace(float(self.keel(d)) + 0.2, self.up(d), 9)]); LY.rest(pts, q.get("sink", 1.0), 3.0); cr = q.get("crush", self.low_cut); LY.on = 1; self.lost = lambda p, LY=LY, cr=cr, q=q: -LY(p)[:, 1] - cr + 1.6 * (fbm(p, 0.3, 47, 3) - 0.5) if q.get("stump") is None else np.maximum(q["stump"](p), -LY(p)[:, 1] - cr); self.lays[q["name"]] = LY
            T = Things(L, LY, LY.turn, OUT); base = self.cutter(q.get("holes", ()), q.get("rough", 0.0), q.get("extra")); low = lambda p, s, LY=LY, base=base: np.maximum(base(p, s), np.where(np.abs(p[:, 0]) > 0, -LY(p)[:, 1] - 4.2, -9)); E = [(a, -1)] if a > 1 else []; E += [(b, 1)] if b < L - 1 else []
            h, i = self.section(T, r, lambda *z, **w: self.hull(*z, **w), self.inside_(q.get("lie", 1)), a, b, q.get("lie", 1), low, E, tops=q.get("tops", True)); h.v, i.v = LY(h.v), LY(i.v)
            if n == 0 and len(pieces) == 1: out += [("hull", h), ("inside", i)]
            else: out += [(q["name"], h), (q["name"].replace("_section", "") + "_inside", i)]
            T.I = {k: E_ for k in T.I if (E_ := [e for e in T.I[k] if LY(np.array([e[:3]]))[0, 1] > -0.6])}   # nothing under the sand
            TT.append(T); print(q["name"], "lift", round(float(LY.lift), 2))
        self.p = plan; self.lost = None; w = spread or (0.6 * self.B, 0.35 * self.B); g = []
        if scraps: g = self.scraps(r, scraps, 0.1 * L, 0.9 * L, (-w[0] - 6, w[1]), 700, 0.35, (1.2, 5.0), ("sup", "hull", "deck"), 0.8) + self.scraps(r, scraps // 2, 0.1 * L, 0.9 * L, (w[0] + 6, w[1]), 740, 0.35, (1.0, 4.2), ("sup", "hull", "deck"), 0.8)
        if debris: g += debris(r)
        if g: out.append(("debris_field", keep(g), "loose"))
        for n, m, *_ in out: print(n, len(m.f), "lo", m.v.min(0).round(1), "hi", m.v.max(0).round(1))
        return out, [], TT, []

    # ── as she sailed ──
    def sail_(self, K):
        self.mode(True); r = np.random.default_rng(5); T = Things(self.L, lambda v: v, _q(0.0, 0), OUT); P = self.hull(T, r, 0.02, self.L - 0.02); n = self.shells + 1; P = self.waterline(self.waterline(P[:n], self.WL - 0.3), self.WL + 0.5) + P[n:] + steel_doors(T, self.C); L = self.L
        P += [tube([(0, self.up(L - 2), self.zd(L - 1.5)), (0, self.up(L - 2) + 6.5, self.zd(L + 0.2))], 0.08, self.C["grey"], seg=5), tube([(0, self.up(1.5), self.zd(1.5)), (0, self.up(1.5) + 5.5, self.zd(0.4))], 0.07, self.C["grey"], seg=5)]
        m = keep(P); m.c = np.clip(m.c * (0.95 + 0.05 * fbm(m.v, 0.05, 3)[:, None]), 0, 1); fit = [(q, part, "cargo", inst) for q, part, inst in T.out(K)]; print("sailing", len(m.f)); return m, fit


def shielded(C, ln=6.6, bore=0.075, w=1.7, l=3.4, h=2.5):
    """A single gun behind a big shield open at the back."""
    return keep([lathe([(1.2, 0), (1.2, 0.15), (0.8, 0.3), (0.7, 0.9)], C["grey"], seg=14), shell([(0.55 * w, 0.42 * l), (w, 0.2 * l), (w, -0.5 * l)], [(0.5 * w, 0.85 * h, 0.3 * l), (0.88 * w, h, 0.1 * l), (0.88 * w, h, -0.45 * l)], 0.35, C["sup"], cell=1.3), refine(rifle(C, ln, bore, bore * 3, 0.06, seg=10), 2.6).T(0, 0.55 * h, 0.35 * l)])


def tubes_(C, n=4):
    """A bank of torpedo tubes on its turntable, trained to +z."""
    xs = [(i - (n - 1) / 2) * 0.66 for i in range(n)]; return keep([refine(cyl(1.3, 1.4, 0.5, C["grey"], seg=16), 1.6), refine(box(0.6 * n, 0.5, 3.2, C["grey"]), 1.8).T(0, 0.45, 0)] + [m for x in xs for m in (refine(tube([(x, 1.2, -3.9), (x, 1.2, 3.7)], 0.3, C["sup"], seg=10), 2), cyl(0.23, 0.23, 0.03, DARK, seg=9).R(P2, 0, 0).T(x, 1.2, 3.72))])


def broken_masts(L, *cuts, seed=3):
    """For stump: what stands higher than y between a and b is gone: cuts [(a, b, y)]."""
    def f(p):
        g = np.full(len(p), -9.0); n = 2.4 * (fbm(p, 0.25, seed, 3) - 0.5)
        for a, b, y in cuts: g = np.maximum(g, np.where((p[:, 2] < L / 2 - a) & (p[:, 2] > L / 2 - b), p[:, 1] - y + n, -9.0))
        return g
    return f


def fallen_turret(Y, i, x, z, yaw, tip=2.6, depth=6.0):
    """A turret that fell out of her, upside down in the sand: its number, where it lies, how it is tipped."""
    from warkit import stalk
    t = Y.g("turrets")[i]; m = keep([gunhouse(Y.C, **t["gun"]), stalk(Y.C, t.get("r", 4.6) * 0.92, depth, 400 + i)]).R(0, 0, tip).R(0, yaw, 0); m.T(x, -np.percentile(m.v[:, 1], 4) - 0.6, z); return m


def publish(root, q, wreck, sail, depth, seed, life="normal", scraps=6.0, rust=0.5, dull=(0.72, 0.68, 0.58), **k):
    """Write both models of the item q; ONLY=wreck / built writes one."""
    from cargokit import Baked, LINER, DECK
    from dresskit import dress_wreck, dress_built
    out = root / "models" / "item" / q / "model.glb"; out.parent.mkdir(parents=True, exist_ok=True)
    if os.environ.get("ONLY") != "built":
        K = Baked(root / "model_sources" / "baked" / "liner"); steel, plain, TT, copies = wreck(); d = {n: dull for n in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch")}
        dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": things(K, TT), "copies": copies}], depth=depth, kind="cargo", seed=seed, life=life, atlas=K.textures(d, LINER), **({"lighten": 0.03, "rust": rust, "scraps": scraps} | k))
    if os.environ.get("ONLY") != "wreck":
        KD = Baked(root / "model_sources" / "baked" / "deck"); r = sail(KD); ship, fit = r[:2]; c = tuple(np.clip(np.array(ship_grey(r)), 0, 1)); dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[r[2] if len(r) > 2 else (0.56, 0.47, 0.34)], instanced=fit, atlas=KD.textures({"capstan": c, "bitts": c}, DECK))


def ship_grey(r): return r[3] if len(r) > 3 else (0.45, 0.47, 0.49)
