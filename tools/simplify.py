"""
simplify — fewer triangles where nobody sees the difference (needs Node and tools/meshopt/node_modules).

    from simplify import simplify
    mesh = simplify(mesh, err=0.03)

err: how far the surface may move, in metres; colour: how much a change of vertex colour counts (a colour step of 1.0
weighs as much as `colour` metres). Holes and edges keep their shape within the same error. Without Node the mesh comes
back as it was.
"""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from meshkit import Mesh

HERE = Path(__file__).resolve().parent


def simplify(m, err=0.03, colour=0.25):
    v, c = np.asarray(m.v, np.float32), np.asarray(m.c, np.float32); f = np.asarray(m.f, np.uint32)
    # vertices with the same place and the same colour are one
    key = np.hstack([np.round(v * 2000), np.round(c * 255)]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    v, c, f = v[first], c[first], inv[f].astype(np.uint32)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "a.bin"), os.path.join(d, "b.bin")
        with open(a, "wb") as h:
            h.write(struct.pack("<IIff", len(v), len(f), err, colour)); h.write(v.tobytes()); h.write(c.tobytes()); h.write(f.tobytes())
        try:
            subprocess.run(["node", str(HERE / "meshopt" / "simplify.mjs"), a, b], check=True, cwd=str(HERE / "meshopt"))
        except (OSError, subprocess.CalledProcessError) as e:
            print("simplify: not done,", e); return m
        f = np.fromfile(b, np.uint32).reshape(-1, 3).astype(np.int64)
    used, idx = np.unique(f, return_inverse=True)
    out = Mesh(v[used].astype(float), idx.reshape(-1, 3), None); out.c = c[used].astype(float)
    return out
