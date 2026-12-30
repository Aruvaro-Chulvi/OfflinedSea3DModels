"""
outfitkit — a ship as she sailed, with real fittings on her decks (MIT).

    O = Outfit(globals(), K, white=(GREY_L,), deck=WOOD)
    ship, ins = O.build(lambda: ship_part(True))
    dress_built(out, [("main", ship)], deck_colors=[O.deck], instanced=ins, atlas=K.textures(tint, DECK))

The model script goes on saying where everything goes with its simple shapes. While build() runs, those shapes (a dark
quad for a window, a cylinder for a ventilator, a box for a house…) are swapped for the pieces with baked detail of
tools/blender/deck_props.py. A piece that repeats is a mark (four points: where it is, and its three axes) that follows
every .T() and .R() of the script; build() takes the marks out at the end and turns them into copies.
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, box, cyl, lathe, quad, tube
from scenekit import instances, quat_from_axes

GLASS = (0.05, 0.06, 0.07)
WIRE = (0.12, 0.11, 0.1)


def curve(P, n):
    P = np.asarray(P, float); u = np.linspace(0, len(P) - 1, n)
    return np.stack([np.interp(u, range(len(P)), P[:, k]) for k in range(3)], 1)


def turned(m, plane):
    """Something that faces +z, facing '+x', '-x' or '-z'."""
    if plane == "+z":
        return m
    want = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "-z": (0, 0, -1)}[plane]
    a = math.pi if plane == "-z" else math.pi / 2
    if np.dot(Mesh([(0, 0, 1)]).R(0, a, 0).v[0], want) < 0.5:
        a = -a
    return m.R(0, a, 0)


def split_at(m, y):
    """The mesh cut at a height, so that two paints meet in a straight line."""
    V, C, F = list(m.v), list(m.c), []
    for f in m.f:
        up = m.v[f, 1] > y
        if up.all() or not up.any():
            F.append(f); continue
        k = next(i for i in range(3) if up[i] != up[(i + 1) % 3] and up[i] != up[(i + 2) % 3])       # the corner left alone
        a, b, c = f[k], f[(k + 1) % 3], f[(k + 2) % 3]; q = []
        for e in (b, c):
            t = (y - m.v[a, 1]) / (m.v[e, 1] - m.v[a, 1]); q.append(m.v[a] + (m.v[e] - m.v[a]) * t)
        i = len(V); V += [q[0], q[1], q[0], q[1]]; C += [m.c[a], m.c[a], m.c[b], m.c[b]]
        F += [(a, i, i + 1), (i + 2, b, c), (i + 2, c, i + 3)]
    return Mesh(np.array(V), np.array(F), np.array(C))


class Outfit:
    def __init__(self, g, K, white, deck, glass_r=0.27, houses=True, swap=("box", "cyl", "quad")):
        self.g, self.K, self.white, self.deck, self.houses, self.swap = g, K, [tuple(w) for w in white], tuple(deck), houses, swap
        self.kinds = []

    # ── marks ──
    def mark(self, kind, s=1.0):
        if kind not in self.kinds:
            self.kinds.append(kind)
        sx, sy, sz = (s, s, s) if np.isscalar(s) else s
        return Mesh([(0, 0, 0), (sx, 0, 0), (0, sy, 0), (0, 0, sz)], [(0, 1, 2), (0, 1, 3)], (-1 - self.kinds.index(kind), 0, 0))

    def rail(self, pts, every=2.0, kind="rail"):
        """Railing along a polyline (its feet)."""
        P = [np.asarray(p, float) for p in pts]; out = []
        for a, b in zip(P[:-1], P[1:]):
            L = np.linalg.norm(b - a)
            if L < 0.2:
                continue
            n = max(1, round(L / every)); z = (b - a) / L; x = np.cross((0, 1, 0), z); x /= np.linalg.norm(x); y = np.cross(z, x)
            for k in range(n):
                o = a + (b - a) * k / n; m = self.mark(kind); m.v = np.array([o, o + x, o + y, o + z * L / n / 2.0]); out.append(m)
        return merge(out)

    def around(self, w, d, y=0.0, inset=0.08):
        x, z = w / 2 - inset, d / 2 - inset
        return self.rail([(-x, y, -z), (-x, y, z), (x, y, z), (x, y, -z), (-x, y, -z)])

    # ── shapes with more to them ──
    def funnel(self, r1, r2, h, c, seg=20, caps=True, sx=1.0):
        """Rings, a lip, a hollow top, the steam pipe with its whistle, a ladder and the stays."""
        P = [cyl(r1, r2, h, c, seg=40, caps=False, sx=sx), cyl(r2 * 0.94, r2 * 0.94, 0.05, (0.02, 0.02, 0.02), seg=40, sx=sx).T(0, h - 0.7, 0)]
        inner = cyl(r2 * 0.95, r2 * 0.95, 0.75, (0.05, 0.045, 0.04), seg=40, caps=False, sx=sx).T(0, h - 0.73, 0); inner.f = inner.f[:, ::-1]; P.append(inner)
        at_ = lambda y: r1 + (r2 - r1) * y / h
        el = lambda y, o=0.0, n=41: [((at_(y) + o) * sx * math.cos(a), y, (at_(y) + o) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n)]
        for y in np.arange(1.6, h - 0.8, 2.4):
            P.append(tube(el(y, 0.02), 0.045, c, seg=4))
        P.append(tube(el(h - 0.02), 0.09, c, seg=6)); P.append(cyl(r1 * 1.12, r1 * 1.05, 0.35, c, seg=40, sx=sx))
        for s, top in ((1, h + 1.1), (-1, h + 0.7)):
            z = s * (r1 + 0.22)
            P.append(tube([(0, 0, z), (0, top, z - s * (r1 - r2))], 0.13, c, seg=8)); P.append(tube([(0, h * 0.8, z - s * 0.05), (0, h * 0.8, s * at_(h * 0.8) * 0.97)], 0.05, c, seg=5))
        z = r1 + 0.45
        P += [cyl(0.12, 0.12, 0.5, (0.66, 0.5, 0.2), seg=9).T(0, h * 0.82, z), tube([(0, h * 0.82, z), (0, h * 0.82, z - 0.3)], 0.05, (0.66, 0.5, 0.2), seg=5)]
        P += [tube([(x, 0, -r1 - 0.02), (x, h - 0.3, -r2 - 0.02)], 0.03, c, seg=4) for x in (0.45 * sx + 0.25, 0.45 * sx - 0.15)]
        P += [tube([(0.45 * sx - 0.15, y, -at_(y) - 0.02), (0.45 * sx + 0.25, y, -at_(y) - 0.02)], 0.02, c, seg=3) for y in np.arange(0.5, h - 0.4, 0.45)]
        for s in (-1, 1):
            for z in (-1, 1):
                a = math.atan2(z * 0.75, s * 1.0); q = (at_(h * 0.86) * sx * math.cos(a), h * 0.86, at_(h * 0.86) * math.sin(a))
                P.append(tube([q, (q[0] * 1.2 + s * 2.0, 0.05, q[2] * 1.5 + z * 1.2)], 0.022, WIRE, seg=3))
        return merge(P)

    def eaves(self, w, h, d, c):
        """A deckhouse: overhanging roof with its planks, a skirting, a ladder, a railing on top."""
        P = [box(w, h, d, c), box(w + 0.3, 0.09, d + 0.3, c).T(0, h - 0.02, 0), box(w + 0.22, 0.02, d + 0.22, self.deck).T(0, h + 0.07, 0), box(w + 0.06, 0.14, d + 0.06, c)]
        P.append(tube([(-w / 2 - 0.04, h - 0.22, -d / 2 - 0.04), (-w / 2 - 0.04, h - 0.22, d / 2 + 0.04), (w / 2 + 0.04, h - 0.22, d / 2 + 0.04), (w / 2 + 0.04, h - 0.22, -d / 2 - 0.04), (-w / 2 - 0.04, h - 0.22, -d / 2 - 0.04)], 0.035, c, seg=4))
        if self.houses:
            P.append(self.around(w + 0.2, d + 0.2, h + 0.08))
        x = w * 0.32
        P += [tube([(x + s * 0.2, 0, -d / 2 - 0.14), (x + s * 0.2, h + 0.9, -d / 2 - 0.14)], 0.025, c, seg=4) for s in (-1, 1)]
        P += [tube([(x - 0.2, y, -d / 2 - 0.14), (x + 0.2, y, -d / 2 - 0.14)], 0.016, c, seg=3) for y in np.arange(0.3, h + 0.7, 0.32)]
        return merge(P)

    def shrouds(self, top, feet, rung=0.45):
        """Standing rigging from a point of the mast to its chain plates, with ratlines."""
        top = np.asarray(top, float); F = [np.asarray(f, float) for f in feet]
        P = [tube([top, f], 0.028, WIRE, seg=3) for f in F]
        H = top[1] - F[0][1]
        P += [cyl(0.06, 0.06, 0.45, WIRE, seg=5).T(*f) for f in F]
        for y in np.arange(1.0, H * 0.9, rung):
            P.append(tube([f + (top - f) * (y / (top[1] - f[1])) for f in F], 0.013, WIRE, seg=3))
        return P

    def mast(self, d, h, built=True, house=(4.0, 2.2, 3.0), reach=10.5, col=None):
        g = self.g; y = g["deck_y"](d); z = g["zd"](d); c = col or g["GREY"]; w, hh, ln = house; hw = g["half"](d) - 0.25
        P = [self.eaves(w, hh, ln, g["GREY_L"]).T(0, y, z)]
        P += [turned(self.mark("door"), p).T(x, y + 0.06, z + dz) for p, x, dz in (("+x", w / 2 + 0.01, 0.4), ("-x", -w / 2 - 0.01, -0.4))]
        for s in (-1, 1):
            for dd in (-1, 1):
                P.append((self.mark("winch") if dd < 0 else turned(self.mark("winch"), "-z")).T(s * (w / 2 + 1.55), y, z + dd * 1.0))
        r0, r1 = 0.4, 0.2; base = y + hh; rad = lambda q: r0 + (r1 - r0) * q
        P += [cyl(r0, r1, h, c, seg=16).T(0, base, z), lathe([(0.3, 0), (0.3, 0.12), (0.12, 0.2), (0, 0.22)], c, seg=10).T(0, base + h, z)]
        P += [cyl(rad(q) + 0.05, rad(q) + 0.05, 0.16, c, seg=16).T(0, base + h * q, z) for q in (0.02, 0.3, 0.6, 0.64, 0.85)]
        yt = base + h * 0.62
        P += [box(3.8, 0.16, 0.5, c).T(0, yt, z), self.around(3.8, 0.9, yt + 0.16, 0.04).T(0, 0, z), box(3.8, 0.04, 0.9, c).T(0, yt + 0.13, z)]
        for s in (-1, 1):
            for dd in (-1, 1):                                                         # four derricks, topped, with their tackle
                heel, head = np.array([s * 0.95, y + hh + 0.9, z + dd * 0.35]), np.array([s * 2.2, y + hh + 0.9 + reach * 0.62, z - dd * reach * 0.82])
                t = (head - heel) / np.linalg.norm(head - heel); L = np.linalg.norm(head - heel)
                P.append(tube([heel, heel + t * L * 0.5, head], 0.15, c, seg=9)); P.append(cyl(0.2, 0.2, 0.5, c, seg=9).T(heel[0], heel[1] - 0.45, heel[2]))
                P.append(tube([(0, heel[1] - 0.35, heel[2]), (heel[0], heel[1] - 0.35, heel[2])], 0.09, c, seg=5))
                for q in (0.05, 0.5, 0.95): P.append(tube([heel + t * L * (q - 0.008), heel + t * L * (q + 0.008)], 0.19, c, seg=9))
                P.append(tube([head, (s * 1.7, yt + 0.05, z)], 0.02, WIRE, seg=3))                       # topping lift
                P.append(self.mark("block").T(*(head - [0, 0.12, 0]))); P.append(self.mark("block", 0.8).T(s * 1.7, yt, z))
                P.append(tube([head - [0, 0.5, 0], (head[0], y + 1.6, head[2])], 0.018, WIRE, seg=3)); P.append(lathe([(0, -0.18), (0.13, -0.1), (0.13, 0.08), (0, 0.18)], WIRE, seg=6).T(head[0], y + 1.6, head[2]))
                P.append(tube([head - t * 0.4, (s * hw, y + 1.0, z - dd * reach * 0.45)], 0.016, WIRE, seg=3))        # guy
        for s in (-1, 1):
            P += self.shrouds((s * rad(0.6), base + h * 0.6, z), [(s * hw, y + 1.0, z + k) for k in (-2.1, -0.7, 0.7, 2.1)])
            P.append(tube([(s * 0.1, base + h * 0.97, z), (s * hw, y + 1.0, z + 3.4)], 0.02, WIRE, seg=3))
        return P

    def propeller(self, d, y, r=1.9, x=0.0, blades=4, hub=0.5, shaft=True):
        g = self.g; z = g["zd"](d); c = (0.66, 0.5, 0.24); P = [lathe([(hub * 0.8, 0.7), (hub, 0.2), (hub * 0.95, -0.4), (hub * 0.5, -0.95), (0, -1.1)], c, seg=16, axis="z").T(x, y, z)]
        n, m = 9, 6; R, U = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, m), indexing="ij")
        w = r * 0.36 * np.sqrt(np.maximum(1 - (2 * np.clip(R * 1.02, 0, 1) - 0.98) ** 2, 0.02)) * (0.8 + 0.35 * R); rad = hub * 0.6 + R * (r + 0.3 - hub * 0.6); a = np.arctan2(r * 0.75, rad * 1.7 + 0.4)
        V = np.stack([rad, U * w * np.cos(a), U * w * np.sin(a) - R * 0.25], 2)
        i = np.arange(n * m).reshape(n, m); A, B, D, E = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel(); f = np.vstack([np.stack([A, B, D], 1), np.stack([A, D, E], 1)])
        nz = np.array([0, 0, 0.05]); th = V * 1.0
        blade = Mesh(np.vstack([(V + nz * (1 - R[..., None])).reshape(-1, 3), (th - nz * (1 - R[..., None])).reshape(-1, 3)]), np.vstack([f, f[:, ::-1] + n * m]), c)
        P += [blade.copy().R(0, 0, 2 * math.pi * k / blades).T(x, y, z) for k in range(blades)]
        return P + (g["kit_shaft"](d, y, x) if shaft and "kit_shaft" in g else [])

    # ── the script's own words, with the new meaning ──
    def words(self):
        g, M = self.g, self.mark; white = self.white
        near = lambda c, k: len(np.shape(c)) == 1 and max(abs(a - b) for a, b in zip(c, k)) < 1e-6
        iswhite = lambda c: any(near(c, w) for w in white)
        def q(cx, cy, cz, w, h, nrm, c, eps=0.04):
            if np.mean(c) > 0.06 or nrm == "+y" or w > 1.6:
                return quad(cx, cy, cz, w, h, nrm, c, eps)
            if h > 1.6:
                return turned(M("door", (w / 0.86, h / 2.05, 1)).T(-w / 2, -h / 2, 0.01), nrm).T(cx, cy, cz)
            m = M("porthole", w / 0.46) if max(w, h) < 0.56 else M("window", (w / 0.8 * 1.1, h / 1.1 * 1.1, 1)).T(0, -h * 0.55, 0)
            return turned(m, nrm).T(cx, cy, cz)
        def bx(w, h, d, c, bottom=True):
            if bottom and iswhite(c):
                if 2.0 <= h <= 4 and w > 2.9 and d > 2:
                    return self.eaves(w, h, d, c)
                if 0.8 <= h <= 1.2 and 2.5 < w < 4 and 4 < d < 6:
                    return M("skylight", (w / 3.0, 1, d / 5.0))
                if h < 0.4 and w > 12 and d < 5 and self.houses:                                          # the wings of the bridge
                    return merge([box(w, h, d, c), box(w - 0.1, 0.03, d - 0.1, self.deck).T(0, h, 0)] + [box(w, 1.05, 0.05, c).T(0, h, d / 2 - 0.03), box(w, 0.08, 0.16, self.deck).T(0, h + 1.05, d / 2 - 0.03)]
                                 + [box(0.05, 1.05, d, c).T(s * (w / 2 - 0.03), h, 0) for s in (-1, 1)] + [M("binnacle").T(s * (w / 2 - 1.4), h + 0.02, 0.3) for s in (-1, 1)] + [M("buoy").R(0, math.pi, 0).T(s * w * 0.4, h + 0.45, d / 2 - 0.06) for s in (-1, 1)])
            return box(w, h, d, c, bottom)
        def cy(r1, r2, h, c, seg=12, caps=True, sx=1.0):
            return self.funnel(r1, r2, h, c, seg, caps, sx) if r1 > 1.9 and h > 6 and sx < 1 else cyl(r1, r2, h, c, seg, caps, sx)
        W = {"quad": q, "box": bx, "cyl": cy}; W = {k: v for k, v in W.items() if k in self.swap}
        if "shipkit_half" in g or "half" in g and "face" in g:
            zd, half, dy, FC = g["zd"], g["half"], g["deck_y"], g["FC"]
            W["windlass"] = lambda d: [M("windlass").T(0, dy(d) + FC, zd(d))]
            W["bollards"] = lambda ds, yoff, inset=1.3: [M("bitts").T(s * (half(d) - inset), dy(d) + yoff, zd(d)) for d in ds for s in (-1, 1)]
            W["ventilator"] = lambda h=2.2, r=0.38, col=None: M("cowl", (r / 0.42, h / 2.3, r / 0.42))
            W["lifeboat"] = lambda: M("boat")
            W["davit"] = lambda x, y, z, s, bent=0.0: turned(M("davit"), "+z").R(0, 0 if s > 0 else math.pi, 0).T(x, y, z)
            W["anchor"] = lambda: M("anchor", 0.85).T(0, -2.6, 0)
            W["mast"] = self.mast; W["propeller"] = self.propeller
            W["hatch_coaming"] = lambda a, b, built, wreck_beams=0: [M("hatch", ((g["HHW"] + 0.12) / 4.07, 1, (b - a + 0.25) / 10.14)).T(0, dy((a + b) / 2), zd((a + b) / 2))]
            slope = lambda d: math.atan2(half(d + 0.6) - half(d - 0.6), 1.2)                       # how the side turns in towards the ends
            W["portholes"] = lambda d0, d1, y, every, xfn, r=0.22: [turned(M("porthole", r / 0.21), "+x" if s > 0 else "-x").R(0, -s * slope(d), 0).T(s * xfn(d), y, zd(d)) for d in np.arange(d0, d1, every) for s in (-1, 1)]
            hull0, strips0 = g["hull"], g["side_strips"]
            def hull(*a, **k):
                m = hull0(*a, **k); wl = g["WL"]
                m.c = np.where((m.v[:, 1] < wl)[:, None], g["RED"], g.get("HULLC", g["GREY"])); m = split_at(m, wl)
                lo = m.v[m.f][:, :, 1].mean(1) < wl; keep = m.c.copy(); keep[m.f[lo].ravel()] = g["RED"]; keep[m.f[~lo].ravel()] = g.get("HULLC", g["GREY"])
                m.c = keep + 10; return m                                                          # (+10: the shell has its rake already)
            def side_strips(d0, d1, ybot, ytop, col, step=1.5, inset=0.0):
                m = strips0(d0, d1, ybot, ytop, col, step=step, inset=inset); dm = (d0 + d1) / 2
                if d1 >= g["L"] - 0.1:                                                              # closed across the stern
                    w, z, a, b = half(d1) - inset, zd(d1), ybot(d1), ytop(d1); m = merge([m, Mesh([(-w, a, z), (w, a, z), (w, b, z), (-w, b, z)], [(0, 2, 1), (0, 3, 2)], col)])
                if not 0.9 < ytop(dm) - ybot(dm) < 1.2:
                    return m
                P = [m]; ds = np.linspace(d0, d1, max(2, int((d1 - d0) / 1.8)))                      # a bulwark: its rail and its stays
                for s in (-1, 1):
                    P.append(tube([(s * (half(d) - inset - 0.03), ytop(d), zd(d)) for d in ds], 0.075, tuple(np.clip(np.array(col) * 1.0 + 0.02, 0, 1)), seg=6))
                    for d in ds[1:-1]:
                        x = half(d) - inset; P.append(Mesh([(s * (x - 0.01), ybot(d), zd(d)), (s * (x - 0.5), ybot(d), zd(d)), (s * (x - 0.01), ytop(d) - 0.05, zd(d))], [(0, 1, 2)], col))
                return merge(P)
            W["hull"], W["side_strips"] = hull, side_strips
            old = g["face"]
            def face(d, y0, y1, col, doors=(), sign=1):
                p = "+z" if sign > 0 else "-z"
                return old(d, y0, y1, col, (), sign) + [turned(M("door").T(-0.43, 0, 0.02), p).T(x, y0 + 0.03, zd(d)) for x in doors] + [turned(M("porthole", 1.0), p).T(x, y0 + (y1 - y0) * 0.6, zd(d)) for x in (-6, -1.6, 1.6, 6) if abs(x) < half(d) - 0.5]
            W["face"] = face
        return W

    def build(self, fn, extra=()):
        """fn() -> list of meshes, with the new words -> (the steel, [(name, piece, "cargo", instances)])."""
        W = self.words(); old = {k: self.g[k] for k in W if k in self.g}
        self.g.update(W)
        try:
            m = merge(list(fn()) + list(extra))
        finally:
            self.g.update(old)
        k = np.round(-m.c[:, 0] - 1).astype(int); is_ = m.c[:, 0] < -0.5
        shell = m.c[:, 0] > 5; m.c[shell] -= 10
        if "yd_of" in self.g and shell.any():                                                      # the raised bow follows the rake of the stem
            t = self.g["t_of"](m.v[:, 2]); z = 3.0 * np.maximum(0, (np.minimum(t, 1.0) - 0.93) / 0.07) * (np.maximum(m.v[:, 1], 0) / np.array([self.g["yd_of"](min(q, 1.0)) for q in t])) ** 1.5
            i = np.flatnonzero(is_); z[i] = np.repeat(z[i].reshape(-1, 4)[:, 0], 4)                   # (a piece moves whole)
            m.v[:, 2] += np.where(shell, 0, z)
        ins = []
        for i, name in enumerate(self.kinds):
            q = m.v[is_ & (k == i)].reshape(-1, 4, 3)
            if not len(q):
                continue
            ax = q[:, 1:] - q[:, :1]; s = np.linalg.norm(ax, axis=2); ax = ax / s[..., None]
            ins.append((name, self.K.part(name), "cargo", instances(q[:, 0], rot=quat_from_axes(ax[:, 0], ax[:, 1], np.cross(ax[:, 0], ax[:, 1])), scale=s)))
            print(f"  {name}: {len(q)} x {len(self.K.part(name).f)}")
        f = m.f[~is_[m.f].any(1)]; u, inv = np.unique(f, return_inverse=True)
        return Mesh(m.v[u], inv.reshape(-1, 3), m.c[u]), ins
