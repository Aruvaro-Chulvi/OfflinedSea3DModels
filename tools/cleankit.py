"""
cleankit — take away the scraps that corrosion left hanging in the water (after fixkit, which could not lay them on
anything).

    from cleankit import clean
    clean(path, parts, write, small=2.2)

path: the model already written; parts: what was given to write_model (its meshes are changed); write(): writes it
again. Only whole pieces of a mesh smaller than `small` metres that tools/geomcheck.py finds in the air go; anything
bigger, and the instanced fittings (but the rust and the portholes given in `instanced`), are left for a person to look at.
"""
from __future__ import annotations

import numpy as np

from geomcheck import check, components, _q


def clean(path, parts, write, small=2.2, rounds=3, log=print, instanced=()):
    for _ in range(rounds):
        bad = [q for q in check(path) if max(q["size"]) < small or (sorted(q["size"])[1] < 0.25 and max(q["size"]) < 6)]
        if not bad:
            return
        C = np.array([q["center"] for q in bad]); S = np.array([q["size"] for q in bad]); n = 0
        for p in parts:
            for m in ([it[0] for it in p[1]] if isinstance(p[1], list) else [p[1]]):
                if not len(m.f):
                    continue
                cid = components(m.v, m.f); k = cid.max() + 1
                lo, hi = np.full((k, 3), np.inf), np.full((k, 3), -np.inf)
                for j in range(3):
                    np.minimum.at(lo, cid, m.v[m.f[:, j]]); np.maximum.at(hi, cid, m.v[m.f[:, j]])
                c, s = (lo + hi) / 2, hi - lo
                hit = ((np.abs(c[:, None] - C[None]).max(2) < 0.03) & (np.abs(s[:, None] - S[None]).max(2) < 0.03)).any(1)
                n += int(hit.sum()); m.f = m.f[~hit[cid]]
                T = m.v[m.f]                                            # nothing touches a floating scrap: what is inside its box is it
                for q in bad:
                    if q["kind"] == "floating" and len(m.f):
                        e = np.array(q["size"]) / 2 + 0.02; ins = (np.abs(T - np.array(q["center"])) < e).all((1, 2))
                        if ins.any():
                            n += 1; m.f = m.f[~ins]; T = T[~ins]
        for name, base, ins in ((e[0], e[1], e[3]) for e in instanced):        # rust hanging where there is nothing to hang from
            if not name.startswith(("rust", "fittings_porthole")):
                continue
            keep = np.ones(len(ins["t"]), bool)
            for i, (t, q, sc) in enumerate(zip(ins["t"], ins["r"], ins["s"])):
                if np.abs(C - t).max(1).min() > 3:
                    continue
                v = (np.asarray(base.v) * sc) @ _q(q).T + t; lo, hi = v.min(0), v.max(0)
                keep[i] = not ((np.abs((lo + hi) / 2 - C).max(1) < 0.04) & (np.abs(hi - lo - S).max(1) < 0.05)).any()
            if not keep.all():
                n += int((~keep).sum())
                for k in ("t", "r", "s"): ins[k] = ins[k][keep]
        log(f"cleankit: {n} loose scraps taken away ({len(bad)} found)")
        if not n:
            return
        write()
