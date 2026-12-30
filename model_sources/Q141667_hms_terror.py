"""
HMS Terror (Q141667) — the second ship of Franklin's lost expedition, in Terror Bay, King William Island, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a bomb vessel of 1813, some 31 m long and 8.2 m in the beam, strengthened for the ice, with an engine and a small propeller for the voyage of 1845.
The wreck, after Parks Canada: found on 3 September 2016, upright in some 24 m (another account says 48 m), whole from stem to stern; the bowsprit and the wheel in place, a boat
alongside, silt on the deck; inside, partitions, cabins with bunks and desks, plates and bottles on the shelves, the captain's desk with its drawers shut. The exact position is kept
secret: the model stands near the middle of the bay. The stumps of the masts, the plan of the cabins and the heading (0) are approximate.

    python model_sources/Q141667_hms_terror.py   -> models/item/Q141667/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import franklin_ships as G  # noqa: E402

Y, wreck, sail = G.terror()
publish(ROOT, "Q141667", wreck, sail, depth=-24, seed=1848, life="normal", deck=(0.6, 0.5, 0.35))
