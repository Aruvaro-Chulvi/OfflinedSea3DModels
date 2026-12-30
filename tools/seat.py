"""
seat — the pieces that tools/geomcheck.py finds in the air or off their surface are put where they belong, in the model
already written (needs numpy).

    python tools/seat.py Q25173 L1        -> model.glb and model_built.glb of each
    python tools/seat.py --dry Q25173     -> only says what it would do

A loose piece goes the shortest way (60 cm at most) onto what it nearly touches; a decal is laid along its surface. Only
positions change: no piece is added or taken away. Something wrong in the shape of a repeated object is put right once,
in the shape, and one copy badly placed is moved on its own. Run it after building a model, before geomcheck.py.
"""
from __future__ import annotations

import json
import struct
import sys

import numpy as np

import geomcheck as gc
from fixkit import _nearest_move
from geomkit import closest, components, thickness

REACH, OUT = 0.6, 0.008


def lay(P, T, cand, conform, over=False):
    """New places for the points P of a decal: along its normal, onto the faces cand (over: it hangs past the
    edge of its surface, and goes in from it first)."""
    best, Q = np.full(len(P), np.inf), np.zeros_like(P)
    for s in range(0, len(cand), 2000):
        cc = cand[s:s + 2000]
        d, q = closest(P, T[cc, 0], T[cc, 1], T[cc, 2])
        j = d.argmin(1); r = np.arange(len(P)); k = d[r, j] < best
        best[k], Q[k] = d[r, j][k], q[r, j][k]
    if over:
        return lay(P + 1.1 * np.median(Q - P, axis=0), T, cand, conform)
    _, _, n = thickness(P)
    h = (P - Q) @ n                                             # how far off each point is
    if np.median(h) < 0:
        n, h = -n, -h
    c = P.mean(0)
    if conform:
        return P + n * (OUT - h)[:, None]
    A = np.c_[np.ones(len(P)), P - c - np.outer((P - c) @ n, n)]   # its plane is tilted to that of the surface
    k = np.linalg.lstsq(A, h, rcond=1e-3)[0]
    new = P - n * (A @ k)[:, None]
    return new + n * (OUT - min(0.0, float(np.percentile((new - Q) @ n, 5))))


def one_round(path, built, allow, dry, last=False):
    GROWN.clear()
    det, src = [], []
    probs = gc.check(path, built=built, detail=det)
    todo = [(p, d) for p, d in zip(probs, det) if not any(np.linalg.norm(np.array(p["center"]) - c) < 1 for c in allow)]
    if not todo:
        return 0, 0
    frames = gc.load(path, src)
    g, binc = gc._read(path); binc = bytearray(binc)
    rng, moved, seen, views = np.random.default_rng(3), 0, set(), {}
    for m in g["meshes"]:
        for pr in m["primitives"]:
            v = g["accessors"][pr["attributes"]["POSITION"]]["bufferView"]; views[v] = views.get(v, 0) + 1
    for fr in {d[0] for _, d in todo}:
        V, F, G = frames[fr]; T = V[F]; cid = components(V, F)
        S = src[fr]; v0 = np.cumsum([0] + [s[5] for s in S]); f0 = np.cumsum([0] + [s[6] for s in S])
        thin = {}
        for p, (f, fl) in todo:
            if f != fr:
                continue
            own = np.unique(F[fl]); P = V[own]; c = cid[fl[0]]
            parts = np.unique(np.searchsorted(v0, own, "right") - 1)
            keys = [(S[k][1], S[k][2], tuple(own[(own >= v0[k]) & (own < v0[k + 1])] - v0[k])) for k in parts]
            if any(k in seen for k in keys):                    # the same piece of another copy: done already
                continue
            cand = np.nonzero(np.all((T.max(1) >= P.min(0) - REACH) & (T.min(1) <= P.max(0) + REACH), axis=1) & (cid != c))[0]
            th = thickness(P) if len(fl) <= 3000 else (1, 0)
            flat = th[0] < 0.04 and th[1] > 0.12
            if flat:
                for x in np.unique(cid[cand]):                  # a decal lies on something solid, not on another decal
                    if x not in thin:
                        w = np.nonzero(cid == x)[0]; th = thickness(V[np.unique(F[w])]) if len(w) <= 3000 else (1, 0)
                        thin[x] = th[0] < 0.04 and th[1] > 0.12
                solid = cand[[not thin[x] for x in cid[cand]]]
            if flat and p["kind"] == "floating":                # nor does a sheet hold up another sheet
                cand = solid
            paint = S[parts[0]][0] == "paint"
            if p["kind"] == "decal" and len(solid) and (paint or p["gap"] <= gc.SHEET_GAP) and p["gap"] < 0.25:
                new = lay(P, T, solid, len(fl) >= 100 or (last and paint), last and paint)
            else:
                mv = _nearest_move(V, F, T, fl, cand, rng, REACH)
                if mv is None:
                    print("     nothing near", p); continue
                # a loose piece touches; a sheet that stands off on purpose (the skirts of a tank) comes just near enough
                new = P + mv * (1 + (0.004 if p["kind"] == "floating" else -0.012) / max(np.linalg.norm(mv), 0.012))
            for k, key in zip(parts, keys):
                mat, node, ai, inst, W, nv, nf = S[k]
                mine = (own >= v0[k]) & (own < v0[k + 1]); idx = own[mine] - v0[k]
                n = g["nodes"][node]
                whole = inst is not None and len(np.unique(F[f0[k]:f0[k + 1]])) == len(idx)
                if whole:                                       # one copy: its place
                    ti = n["extensions"]["EXT_mesh_gpu_instancing"]["attributes"]["TRANSLATION"]
                    dv = np.linalg.solve(world(g, node)[:3, :3], (new[mine] - P[mine]).mean(0))
                    write(g, binc, ti, np.array([inst]), gc._acc(g, binc, ti)[[inst]] + dv)
                else:                                           # its shape
                    if views[g["accessors"][ai]["bufferView"]] > 1:
                        print("     shared shape, left", p); continue
                    seen.add(key)
                    write(g, binc, ai, idx, (new[mine] - W[:3, 3]) @ np.linalg.inv(W[:3, :3]).T)
            moved += 1
            print(f"     {p['kind']} {S[parts[0]][0]} at {p['center']}: {np.linalg.norm(new - P, axis=1).max() * 100:.1f} cm")
    if not dry:
        js = json.dumps(g, ensure_ascii=False, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
        binc += b"\0" * (-len(binc) % 4)
        path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(binc)) + struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(binc), b"BIN\0") + bytes(binc))
    return len(todo), moved


def world(g, node):
    """Matrix of a node, without the transform of a piece placed apart (its frame is its own)."""
    up = {c: i for i, n in enumerate(g["nodes"]) for c in n.get("children", [])}
    M = np.eye(4)
    while node is not None:
        M = gc._trs(g["nodes"][node]) @ M; node = up.get(node)
    return M


GROWN = {}                                                      # meshes whose box has grown in this round


def write(g, binc, ai, idx, val):
    val = val / GROWN.get(ai, 1.0)
    a = g["accessors"][ai]; v = g["bufferViews"][a["bufferView"]]; dt = np.dtype(gc.CT[a["componentType"]])
    if a.get("normalized"):
        val = val * gc.NORM[gc.CT[a["componentType"]]]
    if dt.kind != "f":
        val = np.round(val); lim = np.iinfo(dt)
        if val.min() < lim.min or val.max() > lim.max:         # it leaves the box of its mesh: the box grows
            users = [n for n in g["nodes"] if "mesh" in n and any(pr["attributes"]["POSITION"] == ai for pr in g["meshes"][n["mesh"]]["primitives"])]
            k = float(np.abs(val).max()) / 32000
            if a.get("normalized") or len(users) != 1 or users[0].get("extensions") or "matrix" in users[0] or users[0].get("children") or len(g["meshes"][users[0]["mesh"]]["primitives"]) > 1:
                raise SystemExit(f"accessor {ai}: a piece leaves the box of its mesh ({val.min():.0f} .. {val.max():.0f})")
            users[0]["scale"] = [x * k for x in users[0].get("scale", [1, 1, 1])]
            whole = gc._acc(g, bytes(binc), ai) / k; f = GROWN.pop(ai, 1.0); write(g, binc, ai, np.arange(a["count"]), whole)
            GROWN[ai] = f * k; val = np.round(val / k)
        val = np.clip(val, lim.min + 1, lim.max)
    off, st = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or dt.itemsize * 3
    for i, q in zip(idx, val.astype(dt)):
        binc[off + i * st:off + i * st + dt.itemsize * 3] = q.tobytes()
    if "min" in a:
        raw = gc._acc(g, bytes(binc), ai) * (gc.NORM[gc.CT[a["componentType"]]] if a.get("normalized") else 1)
        a["min"], a["max"] = [[x if dt.kind == "f" else int(round(x)) for x in w.tolist()] for w in (raw.min(0), raw.max(0))]


def main():
    dry = "--dry" in sys.argv; want = [a for a in sys.argv[1:] if not a.startswith("--")]
    A = json.loads((gc.ROOT / "tools" / "geomcheck_allow.json").read_text("utf-8"))
    for q in want:
        q, _, only = q.partition("/")
        for p in sorted(gc.ROOT.glob(f"models/*/{q}/model*.glb")):
            if only and p.name != only:
                continue
            allow = [np.array(a["center"]) for a in A.get(f"{q}/{p.name}", [])]
            print(f"{q}/{p.name}", flush=True); left = 0
            for i in range(1 if dry else 4):
                n, m = one_round(p, "built" in p.name, allow, dry, i > 0)
                if not n or not m:
                    left = n; break
                left = n
            print(f"  -> {left} left before the last pass" if left else "  -> clean", flush=True)


if __name__ == "__main__":
    main()
