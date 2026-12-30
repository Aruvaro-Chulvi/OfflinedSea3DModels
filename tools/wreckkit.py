"""
wreckkit — steel that looks torn, bent and eaten through, not cut out of boxes (MIT).

The primitives of meshkit have points only at their corners, so they can be moved but not bent. Here:
- weld / refine: one skin with points close enough together to bend it (only where it is needed);
- tear: cuts a skin along a field (s < 0 stays), through the triangles, so the edge is a clean torn line; the edge
  gets the thickness of a plate, and crumbs that hang from nothing are left out;
- strakes: where a riveted ship breaks: plate row by plate row, not along a line;
- eaten: rust holes, more where `where` says;
- frames: the ribs of the hull, seen through the holes and sticking out at the break;
- torn_plate, bent_frame: pieces of a ship on the seabed; wall: a wall with real openings (windows, doors).

    skin = refine(weld(hull(0, 80)), 0.7, near_the_break)
    skin = tear(skin, lambda p: ..., thick=0.05)
"""
from __future__ import annotations

import math

import numpy as np

from meshkit import Mesh, merge, normals, fbm, noise3, sstep, _hash


def rng_hash(a, b, c, seed=3):
    """A fixed number in 0..1 for each trio of whole numbers (a plate, a row, a side)."""
    return _hash(np.asarray(a, np.int64), np.asarray(b, np.int64), np.asarray(c, np.int64), seed)


def weld(m, eps=1e-3):
    """Points in the same place become one (the colour of the first)."""
    k = np.round(m.v / eps).astype(np.int64)
    _, first, inv = np.unique(k, axis=0, return_index=True, return_inverse=True)
    f = inv.ravel()[m.f]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    return Mesh(m.v[first], f[ok], m.c[first])


def refine(m, size, where=None, passes=7):
    """Split every edge longer than `size` (a number, or fn(points) -> size at each point) until none is left.
    where: fn(points) -> bool, only edges whose middle is there."""
    v, f, c = m.v, m.f, m.c
    for _ in range(passes):
        E = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        uE, inv = np.unique(E, axis=0, return_inverse=True)
        inv = inv.ravel()
        a, b = v[uE[:, 0]], v[uE[:, 1]]
        md = (a + b) / 2
        lim = size(md) if callable(size) else size
        cut = np.linalg.norm(a - b, axis=1) > lim
        if where is not None:
            cut &= where(md)
        if not cut.any():
            break
        mid = np.full(len(uE), -1)
        mid[cut] = len(v) + np.arange(cut.sum())
        v = np.vstack([v, md[cut]]); c = np.vstack([c, (c[uE[cut, 0]] + c[uE[cut, 1]]) / 2])
        n = len(f)
        M = np.stack([mid[inv[:n]], mid[inv[n:2 * n]], mid[inv[2 * n:]]], 1)
        nc = (M >= 0).sum(1)
        out = [f[nc == 0]]
        s = nc == 3
        F, Q = f[s], M[s]
        out += [np.stack([F[:, 0], Q[:, 0], Q[:, 2]], 1), np.stack([Q[:, 0], F[:, 1], Q[:, 1]], 1), np.stack([Q[:, 2], Q[:, 1], F[:, 2]], 1), Q]
        for k in range(3):                                      # one edge cut: k
            s = (nc == 1) & (M[:, k] >= 0)
            F = f[s]; q = M[s, k]; i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
            out += [np.stack([i, q, o], 1), np.stack([q, j, o], 1)]
            s = (nc == 2) & (M[:, k] < 0)                       # two cut: all but k
            F = f[s]; i, j, o = F[:, k], F[:, (k + 1) % 3], F[:, (k + 2) % 3]
            q1, q2 = M[s, (k + 1) % 3], M[s, (k + 2) % 3]
            out += [np.stack([i, j, q1], 1), np.stack([i, q1, q2], 1), np.stack([q2, q1, o], 1)]
        f = np.vstack(out)
    return Mesh(v, f, c)


def _pieces(f, n):
    """Connected pieces by shared vertices -> label per face."""
    lab = np.arange(n)
    while True:
        lo = lab[f].min(1)
        new = lab.copy()
        for k in range(3):
            np.minimum.at(new, f[:, k], lo)
        new = new[new]
        if (new == lab).all():
            return lab[f[:, 0]]
        lab = new


def tear(m, field, thick=0.05, crumbs=1.5, lip=None):
    """Keep what is where field(points) < 0, cutting through the triangles. thick: the torn edge shown as the edge of a
    plate this thick (0: none). crumbs: loose pieces smaller than this many m² are left out."""
    s = np.asarray(field(m.v) if callable(field) else field, float)
    s = np.where(np.abs(s) < 1e-6, 1e-6, s)
    keep = s < 0
    k = keep[m.f].sum(1)
    out, v, c = [m.f[k == 3]], [m.v], [m.c]
    base = len(m.v); cache = {}; add = []; rim = []

    def cutpt(i, j):
        key = (i, j) if i < j else (j, i)
        if key not in cache:
            t = s[i] / (s[i] - s[j])
            cache[key] = base + len(add)
            add.append(np.concatenate([m.v[i] + (m.v[j] - m.v[i]) * t, m.c[i] + (m.c[j] - m.c[i]) * t]))
        return cache[key]

    nf = []
    for tri in m.f[(k == 1) | (k == 2)]:
        kk = keep[tri]
        r = int(np.nonzero(kk)[0][0]) if kk.sum() == 1 else int(np.nonzero(~kk)[0][0])
        a, b, d = int(tri[r]), int(tri[(r + 1) % 3]), int(tri[(r + 2) % 3])
        p, q = cutpt(a, b), cutpt(a, d)
        if kk.sum() == 1:
            nf.append((a, p, q)); rim.append((p, q))
        else:
            nf += [(p, b, d), (p, d, q)]; rim.append((q, p))
    if add:
        A = np.array(add); v.append(A[:, :3]); c.append(A[:, 3:]); out.append(np.array(nf, np.int64))
    V, C, F = np.vstack(v), np.vstack(c), np.vstack(out)
    if crumbs and len(F):
        lab = _pieces(F, len(V))
        ar = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        tot = np.bincount(lab, ar, minlength=len(V))
        F = F[tot[lab] > crumbs]
    r = Mesh(V, F, C)
    used = np.zeros(len(V), bool); used[F.ravel()] = True
    if thick and rim:
        n = normals(r)
        rim = np.array([e for e in rim if used[e[0]] and used[e[1]]], np.int64).reshape(-1, 2)
        if len(rim):
            i, j = rim[:, 0], rim[:, 1]
            o = np.arange(len(rim)) * 4
            LV = np.stack([V[i], V[j], V[j] - n[j] * thick, V[i] - n[i] * thick], 1).reshape(-1, 3)
            LC = np.repeat(C[i], 4, 0) * 0.55
            lp = Mesh(LV, np.vstack([np.stack([o, o + 1, o + 2], 1), np.stack([o, o + 2, o + 3], 1)]), LC)
            r = merge([r, lp])
    return compact(r)


def compact(m):
    used = np.unique(m.f)
    remap = np.full(len(m.v), -1); remap[used] = np.arange(len(used))
    return Mesh(m.v[used], remap[m.f], m.c[used])


def strakes(p, seed, high=1.9, amp=2.5, fine=0.9):
    """How much farther (m) the tear runs at each point: a jump per row of plates, and a ragged line."""
    row = np.floor(p[:, 1] / high + 0.15 * np.sin(p[:, 0] * 0.4)).astype(np.int64)
    side = np.floor(p[:, 0] / 6.0).astype(np.int64)
    j = _hash(row, side, row * 0, seed) - 0.5
    return 2 * amp * j + fine * 2 * (fbm(p, 0.9, seed + 5, 3) - 0.5) + 0.8 * fine * (fbm(p, 0.28, seed + 9, 2) - 0.5)


def eaten(p, seed, much, size=0.55):
    """Field of rust holes: positive in a hole. much: 0 (none) … 1 (more hole than steel), a number or one per point.
    size: about how many holes in 10 m."""
    n = fbm(p, size, seed, 3) * 0.75 + fbm(p, size * 3.1, seed + 3, 2) * 0.25
    return n - (0.86 - 0.42 * np.asarray(much, float))


def buckled(m, every=2.6, deep=0.07, where=None, phase=0.0):
    """The plating sunk between its ribs ("hungry horse"), as on every old steel hull. Along z."""
    n = normals(m)
    w = np.sin((m.v[:, 2] - phase) / every * math.pi) ** 2 * (np.abs(n[:, 0]) ** 1.5)
    if where is not None:
        w = w * where(m.v)
    m.v = m.v - n * (deep * w * (0.5 + noise3(m.v, 0.35, 5)))[:, None]
    return m


def frames(at_section, zs, deep=0.28, col=(0.2, 0.19, 0.18), bend=None):
    """The ribs: for each z, a flat band `deep` metres wide just inside the section at_section(z) -> (N,2) points
    (x, y) from one gunwale to the other."""
    out = []
    for z in zs:
        P = np.asarray(at_section(z), float)
        t = np.gradient(P, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        nn = np.stack([-t[:, 1], t[:, 0]], 1)
        c0 = np.array([0.0, P[:, 1].max() * 0.6])
        nn *= np.sign(((c0 - P) * nn).sum(1))[:, None]           # inwards
        Q = P + nn * deep
        n = len(P)
        v = np.vstack([np.c_[P, np.full(n, z)], np.c_[Q, np.full(n, z)], np.c_[Q, np.full(n, z - 0.12)]])
        i = np.arange(n - 1)
        f = np.vstack([np.stack([i, i + 1, n + i + 1], 1), np.stack([i, n + i + 1, n + i], 1),
                       np.stack([n + i, n + i + 1, 2 * n + i + 1], 1), np.stack([n + i, 2 * n + i + 1, 2 * n + i], 1)])
        out.append(Mesh(v, f, col))
    return merge(out)


def sheet(w, d, cell, col):
    """A flat plate in the x/z plane, with points every `cell` metres."""
    nx, nz = max(1, round(w / cell)), max(1, round(d / cell))
    X, Z = np.meshgrid(np.linspace(-w / 2, w / 2, nx + 1), np.linspace(-d / 2, d / 2, nz + 1))
    v = np.stack([X.ravel(), 0 * X.ravel(), Z.ravel()], 1)
    a = (np.arange(nz)[:, None] * (nx + 1) + np.arange(nx)[None]).ravel()
    return Mesh(v, np.vstack([np.stack([a, a + nx + 1, a + 1], 1), np.stack([a + 1, a + nx + 1, a + nx + 2], 1)]), col)


def torn_plate(w, d, col, seed, curl=0.5, ribs=2, cell=0.7):
    """A plate torn off a ship: ragged outline, rolled up along one way, with what is left of its stiffeners."""
    r = np.random.default_rng(seed)
    m = sheet(w, d, min(cell, min(w, d) / 3.2), col)               # (three rows at least: an edge to tear and a middle)
    edge = lambda p: np.maximum(np.abs(p[:, 0]) / (w / 2), np.abs(p[:, 2]) / (d / 2)) - 0.98 + 0.75 * (fbm(p + seed * 7.3, 0.55, seed, 3) - 0.42) * min(1.0, d / 2.0)
    m = tear(m, edge, thick=0.05, crumbs=0.3)
    P = [m]
    for k in range(ribs):
        x = (k + 0.5) / ribs * w * 0.8 - w * 0.4
        ln = d * r.uniform(0.5, 0.85); n = max(3, round(ln / cell))
        z = np.linspace(-ln / 2, ln / 2, n)
        v = np.vstack([np.c_[np.full(n, x), np.zeros(n), z], np.c_[np.full(n, x), np.full(n, -0.18), z], np.c_[np.full(n, x + 0.12), np.full(n, -0.18), z]])
        i = np.arange(n - 1)
        P.append(Mesh(v, np.vstack([np.stack([i, i + 1, n + i + 1], 1), np.stack([i, n + i + 1, n + i], 1),
                                    np.stack([n + i, n + i + 1, 2 * n + i + 1], 1), np.stack([n + i, 2 * n + i + 1, 2 * n + i], 1)]), np.array(col) * 0.6))
    m = merge(P)
    a = r.uniform(0, math.pi); u = m.v[:, 0] * math.cos(a) + m.v[:, 2] * math.sin(a)       # rolled along u
    R = max(w, d) / max(0.05, curl) / 2
    th = np.sign(u) * np.maximum(0, np.abs(u) - 0.15 * w) / R
    m.v[:, 1] += R * (1 - np.cos(th))
    k = np.where(np.abs(th) > 1e-6, (np.sin(th) * R + np.sign(u) * np.minimum(np.abs(u), 0.15 * w)) / np.where(np.abs(u) > 1e-6, u, 1), 1.0)
    du = u * (k - 1)
    m.v[:, 0] += du * math.cos(a); m.v[:, 2] += du * math.sin(a)
    m.v += np.stack([fbm(m.v + seed, 0.45, seed + q, 2) - 0.5 for q in (1, 2, 3)], 1) * 0.45
    return m


def bent_frame(ln, bend, col, seed, deep=0.22):
    """A rib or a beam torn off: an angle bar, bent and twisted."""
    r = np.random.default_rng(seed)
    n = max(5, int(ln / 0.6))
    a = np.cumsum(np.linspace(0, 1, n) * 0 + bend / n * (1 + r.normal(0, 0.5, n)))
    tw = np.linspace(0, r.normal(0, 1.2), n)
    st = ln / (n - 1)
    p = np.zeros((n, 3))
    for i in range(1, n):
        p[i] = p[i - 1] + st * np.array([math.cos(a[i]), math.sin(a[i]), 0.35 * math.sin(tw[i])])
    up = np.stack([-np.sin(a) * np.cos(tw), np.cos(a) * np.cos(tw), np.sin(tw)], 1)
    sd = np.stack([np.sin(a) * np.sin(tw), -np.cos(a) * np.sin(tw), np.cos(tw)], 1)
    v = np.vstack([p + up * deep, p, p + sd * deep * 0.7])
    i = np.arange(n - 1)
    f = np.vstack([np.stack([i, i + 1, n + i + 1], 1), np.stack([i, n + i + 1, n + i], 1),
                   np.stack([n + i, n + i + 1, 2 * n + i + 1], 1), np.stack([n + i, 2 * n + i + 1, 2 * n + i], 1)])
    m = Mesh(v, f, col)
    m.v -= [m.v[:, 0].mean(), 0, m.v[:, 2].mean()]
    return m


def wall(p0, p1, y0, y1, holes, col, cell=1.1):
    """An upright wall from p0 to p1 (x, z), y0 to y1, its outside to the left going from +X to -X at +Z, with real openings: holes = [(along, centre height over y0, width, height)]."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ln = float(np.linalg.norm(p1 - p0)); h = y1 - y0
    def cuts(total, marks):
        c = sorted({0.0, total} | {round(float(np.clip(x, 0, total)), 3) for x in marks})
        out = [c[0]]
        for a, b in zip(c[:-1], c[1:]):
            n = max(1, round((b - a) / cell)); out += [a + (b - a) * (k + 1) / n for k in range(n)]
        return np.array(out)
    us = cuts(ln, [x for a, _, w, _ in holes for x in (a - w / 2, a + w / 2)])
    vs = cuts(h, [x for _, b, _, g in holes for x in (b - g / 2, b + g / 2)])
    U, W = np.meshgrid(us, vs)
    d = (p1 - p0) / ln
    v = np.stack([p0[0] + d[0] * U.ravel(), y0 + W.ravel(), p0[1] + d[1] * U.ravel()], 1)
    f, nx = [], len(us)
    for j in range(len(vs) - 1):
        for i in range(nx - 1):
            um, vm = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
            if any(abs(um - a) < w / 2 and abs(vm - b) < g / 2 for a, b, w, g in holes):
                continue
            a = j * nx + i
            f += [(a, a + nx + 1, a + 1), (a, a + nx, a + nx + 1)]
    return compact(Mesh(v, f, col))


def house(x0, x1, z0, z1, y0, h, col, windows=1.9, size=(0.5, 0.6), sill=None, doors=(), roof=True, cell=1.1):
    """A deckhouse of thin walls with open windows all round and a roof; hollow."""
    sill = h * 0.6 if sill is None else sill
    P = []
    for a, b in (((x1, z1), (x0, z1)), ((x0, z1), (x0, z0)), ((x0, z0), (x1, z0)), ((x1, z0), (x1, z1))):
        ln = math.hypot(b[0] - a[0], b[1] - a[1]); n = int((ln - 0.8) / windows)
        hs = [((k + 0.5) * ln / n, sill, size[0], size[1]) for k in range(n)] if n else []
        P.append(wall(a, b, y0, y0 + h, hs, col, cell))
    if roof:
        P.append(sheet(x1 - x0 + 0.3, z1 - z0 + 0.3, cell, col).T((x0 + x1) / 2, y0 + h, (z0 + z1) / 2))
    return weld(merge(P))


def railing(pts, seed, col, h=1.0, gap=0.3, post=1.7, wire=0.03):
    """An old rail along the points (x, y, z): posts leaning every way, two wires sagging, stretches gone."""
    r = np.random.default_rng(seed)
    from meshkit import tube
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(s[-1] / post))
    q = np.stack([np.interp(np.linspace(0, s[-1], n), s, pts[:, k]) for k in range(3)], 1)
    there = noise3(np.c_[np.arange(n) * 0.3, np.zeros(n), np.zeros(n)], 1.0, seed) > gap
    top = q + np.c_[r.normal(0, 0.22, n), np.full(n, h) * r.uniform(0.7, 1.0, n), r.normal(0, 0.22, n)]
    P = [tube([q[i] - [0, 0.06, 0], top[i]], 0.045, col, seg=4) for i in range(n) if there[i]]
    for i in range(n - 1):
        if there[i] and there[i + 1]:
            for k in (1.0, 0.55):
                a, b = q[i] + (top[i] - q[i]) * k, q[i + 1] + (top[i + 1] - q[i + 1]) * k
                P.append(tube([a, (a + b) / 2 - [0, r.uniform(0.02, 0.16), 0], b], wire, col, seg=3))
    return merge(P)
