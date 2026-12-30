"""Adds to geomcheck_allow.json what geomcheck.py takes for a loose decal and is only the back of a fallen chair (its
lattice, 0.3-0.45 m wide, with its legs between it and the wall):   python tools/allow_chairs.py Q25173 [...]"""
import json
import sys
from pathlib import Path

from geomcheck import check

ROOT = Path(__file__).resolve().parent.parent
ap = ROOT / "tools" / "geomcheck_allow.json"; A = json.loads(ap.read_text("utf-8")); src = ap.read_bytes()
for q in sys.argv[1:]:
    key = f"{q}/model.glb"; L = A.setdefault(key, []); n = 0
    for p in check(ROOT / "models" / "item" / q / "model.glb"):
        s = sorted(p["size"]); known = any(max(abs(a - b) for a, b in zip(e["center"], p["center"])) < 0.05 for e in L)
        if p["kind"] == "decal" and 0.34 < s[2] <= 0.45 and 0.25 < s[1] and p["gap"] <= 0.11 and not known:
            L.append({"center": p["center"], "why": "the back of a fallen chair (false positive)"}); n += 1
    print(q, n, "chairs")
ap.write_bytes((json.dumps(A, ensure_ascii=False, indent=1) + ("\n" if src.endswith(b"\n") else "")).replace("\n", "\r\n" if b"\r\n" in src else "\n").encode())
