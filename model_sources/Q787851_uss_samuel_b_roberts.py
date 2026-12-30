"""
USS Samuel B. Roberts (Q787851) — the destroyer escort that fought like a battleship, and her wreck off Samar, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

DE-413, a John C. Butler class escort of 93 m, sunk on 25 October 1944 in the battle off Samar after attacking a far stronger Japanese fleet; 89 of her crew died. Found in June 2022 by the
expedition of Victor Vescovo at 6,895 m, she was the deepest wreck identified until then: two pieces about 10 m apart on a slope, the stern badly damaged, the mast fallen.
NOT KNOWN: the exact position has not been published (the pin stands where the relief has that depth, near the battle). Approximate: each shell hole, the camouflage, the inside.

    python model_sources/Q787851_uss_samuel_b_roberts.py      -> models/item/Q787851/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q787851_ship as G  # noqa: E402

publish(ROOT, "Q787851", G.wreck, G.sail, depth=-6895, seed=1944, life="normal")
