"""
SS President Coolidge (Q7394233) — the American liner lost at Espiritu Santo in 1942, and her wreck, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

A liner of 199 m launched in 1931, a troopship in the war; on 26 October 1942 she struck two mines of her own side at the entrance of Luganville. Of more than 5,000 aboard two died. She lies whole on her port side.
NOT AS IT IS: in truth she lies on a slope, the bow at some 21 m and the stern at some 73 m; here on a level bottom, and the pin stands where the relief has the middle depth, some kilometres from the published point.
Approximate: the holes, what has fallen, the place of each thing inside.

    python model_sources/Q7394233_president_coolidge.py      -> models/item/Q7394233/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q7394233_ship as G  # noqa: E402

publish(ROOT, "Q7394233", G.wreck, G.sail, depth=-45, seed=1942, life="tropical")
