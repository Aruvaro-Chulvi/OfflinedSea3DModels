"""USS Johnston (DD-557) (Q5229080) — the wreck of the US destroyer sunk off Samar in 1944, the deepest wreck ever dived, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Fletcher-class destroyer commissioned in 1943: about 115 m long, beam 12 m, five single enclosed 5-inch
gun mounts (two forward, three aft), two raked funnels, a pole foremast over the bridge, two quintuple torpedo-tube
mounts amidships, 40 mm and 20 mm anti-aircraft guns, two screws.

The wreck, after the published descriptions of Victor Vescovo's dives in the submersible Limiting Factor (March
2021) and of the Naval History and Heritage Command (H-Gram 060): in the Battle off Samar on 25 October 1944,
under Commander Ernest Evans, she charged the Japanese battleships and cruisers to cover the escort carriers, and
was sunk by gunfire; 186 of her 327 men died. Her forward two thirds lie upright and intact at 6,456 m in the
Philippine Sea, having slid down a cliff face into deeper water; the hull is peppered with shell holes and clearly
identified by the hull number 557 at the bow; the bow, the bridge, gun mounts, the starboard 20 mm guns and the aft
quintuple torpedo mount can be seen. The after third lies apart, broken up, up the slope (here drawn beside her). The
exact damage and heading are approximate.

    python model_sources/Q5229080_uss_johnston.py   -> models/item/Q5229080/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q5229080_ship as G  # noqa: E402

publish(ROOT, "Q5229080", G.wreck, G.sail, depth=-6456, seed=1944, life="normal")
