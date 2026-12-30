"""
cargokit — props with baked detail (tools/blender/*.py) placed in a model built by code (MIT).

    K = Baked(ROOT / "model_sources" / "baked" / "war_cargo")
    lorry = K.join([K.part("lorry"), K.part("lorry_wheel").T(0.86, 0.47, 2.15), …])
An UvMesh carries its own uv and normals; scenekit.write_model draws it with the material "cargo" (the atlas).
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from meshkit import Mesh


class UvMesh(Mesh):
    def __init__(self, v, f, uv, n, c=(1, 1, 1)):
        super().__init__(v, f, c)
        self.uv, self.n = np.asarray(uv, float), np.asarray(n, float)

    def copy(self):
        return UvMesh(self.v.copy(), self.f.copy(), self.uv.copy(), self.n.copy(), self.c.copy())

    def R(self, rx=0.0, ry=0.0, rz=0.0):
        t = Mesh(self.n); t.R(rx, ry, rz); self.n = t.v
        return super().R(rx, ry, rz)

    def mirror(self):
        """The other half (x -> -x), sharing the same pixels."""
        return UvMesh(self.v * [-1, 1, 1], self.f[:, ::-1], self.uv, self.n * [-1, 1, 1], self.c)

    def bend(self, fn):
        """Move the points and turn the normals with them (fn(v) -> v)."""
        e = 1e-3; p = fn(self.v.copy())
        t = np.where(np.abs(self.n[:, 1:2]) < 0.9, np.cross(self.n, [0, 1, 0]), np.cross(self.n, [1, 0, 0])); t /= np.linalg.norm(t, axis=1, keepdims=True)
        b = np.cross(self.n, t)
        n = np.cross(fn(self.v + t * e) - p, fn(self.v + b * e) - p); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.v, self.n = p, n
        return self


def join(ms):
    o = np.cumsum([0] + [len(m.v) for m in ms])
    return UvMesh(np.vstack([m.v for m in ms]), np.vstack([m.f + k for m, k in zip(ms, o)]), np.vstack([m.uv for m in ms]), np.vstack([m.n for m in ms]), np.vstack([m.c for m in ms]))


class Baked:
    def __init__(self, path):
        self.path = Path(path); self.z = np.load(str(path) + ".npz"); self.half = set(self.z["half"].tolist())

    def part(self, name):
        z = self.z
        m = UvMesh(z[name + "_v"], z[name + "_f"], z[name + "_uv"], z[name + "_n"])
        if name == "boat" and np.einsum("ij,ij->i", m.v[m.f[:, 0]], np.cross(m.v[m.f[:, 1]], m.v[m.f[:, 2]])).sum() < 0:
            m.f = m.f[:, ::-1].copy(); m.n = -m.n                          # baked inside out: it looked black
        return join([m, m.mirror()]) if name in self.half else m

    def textures(self, tint=None, rects=None):
        """The atlas (PNG bytes). tint: {part: (r, g, b)} multiplies the colour of some parts (rects: where they are)."""
        from PIL import Image
        out = {"tile": 1.0}
        for k, s in (("map", "_c.png"), ("normal", "_n.png")):
            b = io.BytesIO(); im = Image.open(str(self.path) + s).convert("RGB")
            if k == "map" and tint:
                a = np.asarray(im).astype(float); H, W = a.shape[:2]
                for n, c in tint.items():
                    r = rects[n]; a[H - round((r[1] + r[3]) * H):H - round(r[1] * H), round(r[0] * W):round((r[0] + r[2]) * W)] *= c
                im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
            im.save(b, "PNG"); out[k] = b.getvalue()
        return out


def combine(srcs, out, rects=None):
    """Bakes made apart (ONLY=…) with the same atlas size -> one."""
    from PIL import Image
    data, half, A = {}, set(), {}
    for s in srcs:
        z = np.load(str(s) + ".npz"); half |= set(z["half"].tolist())
        for k in z.files:
            if k != "half":
                data[k] = z[k]
        for q, bg in (("_n", (128, 128, 255)), ("_c", None)):
            a = np.asarray(Image.open(str(s) + q + ".png").convert("RGB"))
            if q not in A:
                A[q] = a.copy()
            else:
                H, W = a.shape[:2]
                for n in [k[:-3] for k in z.files if k.endswith("_uv")]:
                    r = (rects or RECTS)[n]
                    x0, x1 = round(r[0] * W), round((r[0] + r[2]) * W); y0, y1 = H - round((r[1] + r[3]) * H), H - round(r[1] * H)
                    A[q][y0:y1, x0:x1] = a[y0:y1, x0:x1]
    np.savez_compressed(str(out) + ".npz", half=np.array(sorted(half)), **data)
    for q, a in A.items():
        Image.fromarray(a).save(str(out) + q + ".png")


RECTS = {k: tuple(q / 64 for q in v) for k, v in dict(lorry=(0, 0, 40, 40), carrier=(40, 0, 24, 28), moto=(40, 28, 24, 24), lorry_wheel=(0, 40, 12, 12), moto_wheel=(12, 40, 10, 10),
         wing=(0, 52, 22, 12), crate=(22, 40, 9, 9), boot=(31, 40, 6, 6), bath=(22, 52, 12, 12), basin=(34, 54, 8, 10), telegraph=(42, 54, 8, 10), steering=(50, 54, 6, 6)).items()}


def shelf(sizes, w=64):
    """{name: (w, h)} -> {name: (x, y, w, h)} in 0..1 of the atlas, the tallest first, row by row."""
    x = y = row = 0; out = {}
    for n, (a, b) in sorted(sizes.items(), key=lambda e: (-e[1][1], -e[1][0], e[0])):
        if x + a > w:
            x, y, row = 0, y + row, 0
        out[n] = (x / w, y / w, a / w, b / w); x += a; row = max(row, b)
    assert y + row <= w, f"the atlas is full ({y + row})"
    return out


# The fittings of an ocean liner (tools/blender/liner_props.py)
LINER = shelf(dict(boiler=(22, 22), crane=(12, 20), winch=(16, 12), fireplace=(16, 14), anchor=(10, 16), capstan=(9, 12), bitts=(8, 8), cowl=(10, 12), telemotor=(6, 10),
                   bed=(16, 14), washstand=(10, 14), door=(8, 16), panel=(10, 18), column=(10, 20), lamp=(8, 8), leaded=(10, 18), porthole=(6, 6), window=(6, 8), liner_bath=(12, 12), liner_basin=(8, 10), liner_telegraph=(8, 10), chair=(8, 10)))


# The Umbria: her cargo and the fittings she shares with the liner (tools/blender/umbria_props.py)
UMBRIA = shelf(dict(fiat=(26, 22), oven=(16, 15), range=(14, 11), bomb=(14, 9), reel=(9, 9), tyre=(9, 9), car_wheel=(8, 8), cement=(8, 8), wine=(10, 9),
                    boiler=(18, 18), winch=(14, 10), anchor=(9, 14), capstan=(7, 10), bitts=(7, 7), cowl=(8, 10), door=(7, 14), bed=(12, 11), washstand=(9, 12), porthole=(6, 6), window=(6, 8),
                    lamp=(6, 6), chair=(7, 9), liner_bath=(10, 10), liner_basin=(7, 9), liner_telegraph=(7, 9)))


# The deck of a ship as she sailed (tools/blender/deck_props.py)
DECK = shelf(dict(boat=(30, 16), hatch=(24, 20), skylight=(14, 13), windlass=(16, 13), davit=(10, 12), welin=(12, 14), crane=(12, 18), winch=(14, 11), anchor=(8, 13), capstan=(8, 11), bitts=(7, 7),
                  cowl=(9, 11), door=(7, 13), porthole=(5, 5), window=(7, 9), rail=(5, 5), buoy=(6, 6), bench=(8, 7), raft=(9, 9), block=(4, 4), binnacle=(5, 7)))


# The Zenobia: the lorries and machines of her car decks, her engines and what is in her rooms (tools/blender/zenobia_props.py)
ZENOBIA = shelf(dict(cab=(20, 20), cover=(24, 16), flat=(19, 9), engine=(19, 17), lada=(16, 14), roller=(12, 11), forklift=(11, 11), truck_wheel=(8, 8), genset=(12, 10), boat=(16, 10), winch=(12, 9), console=(12, 8),
                     bed=(10, 9), washer=(8, 10), vending=(7, 11), table=(8, 6), seat=(6, 8), toilet=(6, 8), liner_basin=(6, 8), door=(6, 12), window=(5, 6), lamp=(5, 5), bitts=(5, 5), carton=(6, 6), can=(5, 5), bottle=(3, 4), vent=(6, 6)))


def strut(a, b, r, like):
    """A plain square bar from a to b, with the colour of one point of another part (like)."""
    a, b = np.asarray(a, float), np.asarray(b, float); t = (b - a) / np.linalg.norm(b - a)
    p = np.cross(t, [0, 1, 0]) if abs(t[1]) < 0.9 else np.cross(t, [1, 0, 0]); p /= np.linalg.norm(p); q = np.cross(t, p)
    v, n, f = [], [], []
    for k in range(4):
        d = [p, q, -p, -q][k]; e = [q, -p, -q, p][k]; i = len(v)
        v += [a + r * (d - e), a + r * (d + e), b + r * (d + e), b + r * (d - e)]; n += [d] * 4
        f += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    v, n, f = np.array(v), np.array(n), np.array(f)
    if np.dot(np.cross(v[1] - v[0], v[2] - v[0]), n[0]) < 0:
        f = f[:, ::-1]
    return UvMesh(v, f, np.tile(like, (len(v), 1)), n)


def tie(m, gap=0.035, r=0.022, reach=0.6):
    """Brackets for what was modelled apart (a wheel without its axle, a tank beside its frame): a short bar from each loose
    group of pieces to the nearest of the others, until all hang together."""
    from geomcheck import components, closest
    cid = components(m.v, m.f); T = m.v[m.f]; lo, hi = T.min(1), T.max(1); n = cid.max() + 1; g = np.arange(n); out = [m]

    def near(c, other):
        """The shortest way from piece c to the triangles in other: (distance, from, to, whose)."""
        P = np.unique(np.vstack([T[cid == c].reshape(-1, 3), T[cid == c].mean(1)]).round(3), axis=0); P = P[:: len(P) // 300 + 1]
        k = np.nonzero(other & ((hi > P.min(0) - reach) & (lo < P.max(0) + reach)).all(1))[0]
        if not len(k):
            return 9.0, None, None, -1
        d, q = closest(P, T[k, 0], T[k, 1], T[k, 2]); a, b = np.unravel_index(int(np.argmin(d)), d.shape); return d[a, b], P[a], q[a, b], cid[k[b]]

    def unite(a, b): g[g == g[a]] = g[b]
    for c in range(n):                                                     # what already touches
        while True:
            e = near(c, g[cid] != g[c])
            if e[0] > gap: break
            unite(c, e[3])
    area = np.bincount(cid, minlength=n); big = int(np.argmax(area))
    for _ in range(n):
        rest = [q for q in np.unique(g) if q != g[big]]; done = True
        for q in rest:
            if q not in g or q == g[big]: continue
            e = min((near(c, g[cid] != q) for c in np.nonzero(g == q)[0]), key=lambda e: e[0])
            if e[3] < 0: continue
            a, b = e[1], e[2]; t = (b - a) / np.linalg.norm(b - a); out.append(strut(a - t * 0.06, b + t * 0.06, r, _dark(m, a))); g[g == q] = g[e[3]]; done = False
        if done: break
    return join(out)


def _dark(m, at):
    return m.uv[np.linalg.norm(m.v - at, axis=1).argmin()]


# ── The whole vehicles ───────────────────────────────────────────────────────
def lorry(K, roof=0.0):
    """roof: how far the cab roof has dropped in (0..1)."""
    w = K.part("lorry_wheel"); L = [K.part("lorry")]
    x, rr = w.v[:, 0], np.hypot(w.v[:, 1], w.v[:, 2]); disc = (x > -0.08) & (x < -0.05) & ((rr > 0.24) | (rr < 0.02))      # the brake drum, against the rim
    w.v[disc] = w.v[disc] * [1, 1.05, 1.05] - [0.035, 0, 0]
    dk = _dark(L[0], (0.42, 0.62, -3.0))
    for z in (2.15, -1.75):
        L += [w.copy().T(0.86, 0.47, z), w.mirror().T(-0.86, 0.47, z)]
    for s in (-1, 1):                                                     # brackets: lamps, running boards, tank, hubs
        for a, b, r in (((0.42, 0.68, 2.7), (0.42, 0.68, 3.08), 0.035), ((0.8, 1.0, 2.6), (0.8, 1.2, 2.8), 0.018), ((0.4, 0.7, 0.7), (0.9, 0.585, 0.7), 0.025), ((0.4, 0.7, 1.35), (0.9, 0.585, 1.35), 0.025), ((0.4, 0.75, -0.55), (0.7, 0.75, -0.55), 0.03),
                        ((0.4, 0.75, -0.15), (0.7, 0.75, -0.15), 0.03), ((0.7, 0.47, 2.15), (0.93, 0.47, 2.15), 0.05), ((0.7, 0.47, -1.75), (0.93, 0.47, -1.75), 0.05)):
            L.append(strut((s * a[0], *a[1:]), (s * b[0], *b[1:]), r, dk))
    L.append(K.part("steering").R(-0.9, 0, 0).T(-0.42, 1.52, 1.12))
    m = join(L)
    if roof:
        def f(v):
            k = np.clip((v[:, 1] - 1.6) / 0.7, 0, 1) * (v[:, 2] > 0.2) * (1 - 0.55 * np.clip(np.abs(v[:, 0]) / 0.95, 0, 1) ** 2)
            return v - np.stack([0 * k, 0.75 * roof * k, -0.2 * roof * k], 1)
        m.bend(f)
    return m


def moto(K, steer=0.25):
    b = K.part("moto")
    k = np.clip((b.v[:, 2] - 0.33) / 0.06, 0, 1) * (np.abs(b.v[:, 0]) < 1) * ((b.v[:, 2] > 0.42) | (b.v[:, 1] > 0.88))
    w = K.part("moto_wheel")
    def turn(m, k):                                                     # the fork, the lamp and the front wheel turned
        c, s = np.cos(steer * k), np.sin(steer * k); z0 = 0.44
        for a, o in ((m.v, z0), (m.n, 0)):
            x, z = a[:, 0].copy(), a[:, 2] - o
            a[:, 0] = x * c + z * s; a[:, 2] = -x * s + z * c + o
        return m
    dk = _dark(b, (0, 0.2, -0.22))
    stays = [strut((s * 0.11, 0.745, z), (s * 0.075, 0.335, -0.68), 0.007, dk) for s in (-1, 1) for z in (-0.9, -0.66)]
    return join(stays + [turn(b, k), turn(w.copy().T(0, 0.335, 0.69), 1.0), w.copy().T(0, 0.335, -0.68)])
