"""
HMAS Sydney (Q1031986) — the wreck of the Australian light cruiser off Western Australia, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Modified Leander-class light cruiser of 1935 (ex HMS Phaeton): length 171.4 m, beam 17.3 m; four
twin 6-inch turrets (A and B forward, X and Y aft), a bridge tower with the director control tower on top, a
tripod foremast, two widely spaced funnels with the aircraft catapult (and its Walrus) between them, four twin
4-inch guns about the after funnel, two quadruple torpedo-tube mounts, four screws.

The wreck, after the Finding Sydney Foundation's final report (2008): lost with all 645 aboard after her fight
with the raider Kormoran on 19 November 1941, she lies at about 2,470 m, 11.4 nautical miles south-east of the
Kormoran. The hull is upright, oriented north-west/south-east with the stern to the north, about 166 m long and
14 m high, its lower hull exposed rather than buried; the stern is buckled. The bow broke off forward of
A turret (the torpedo hit) and lies upside down some 450 m to the north-north-west, about 28 m long and 10.5 m
high. Between them, the debris field: a 27-ft whaler, a boat lying across a 36-ft motor pinnace, a berthing drum
and wire, one of the quadruple torpedo-tube mounts, the aircraft catapult with a boat, the director control
tower and the bridge roof, and beyond the bow the foremast. A turret is wrecked and B turret has lost its roof;
X and Y were left trained to port; shell holes run along the starboard side and through the bridge. The funnels
are not described: here they are collapsed stumps. Headings of the pieces, the shape of each piece of debris and
the damage in detail are approximate. She is a war grave.

    python model_sources/Q1031986_sydney.py   -> models/item/Q1031986/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q1031986_ship as G  # noqa: E402

publish(ROOT, "Q1031986", G.wreck, G.sail, depth=-2468, seed=1941, life="normal")
