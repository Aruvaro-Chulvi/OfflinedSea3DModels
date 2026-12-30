"""USS Atlanta (Q281442) — the wreck of the US light cruiser lost off Guadalcanal in 1942, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the lead ship of the Atlanta class of anti-aircraft light cruisers, completed in December 1941: about 165 m
long and 16.2 m in the beam, sixteen 5-inch guns in eight twin mounts (three on the centre line forward, three aft,
two wing mounts abreast the after superstructure), a bridge and tripod foremast, two funnels, two screws.

The wreck, after the published descriptions (Wikipedia, the Naval History and Heritage Command, Pacific Wrecks, the
US Navy and National Geographic on the 2025 Ironbottom Sound expedition): in the night action of 13 November 1942
(First Naval Battle of Guadalcanal) she was hit by a torpedo from the destroyer Akatsuki and by the gunfire of
Japanese ships and, in the confusion, of the cruiser San Francisco; Rear Admiral Norman Scott died on her bridge with
much of her crew. Taken in tow, she was scuttled that evening off Lunga Point. Robert Ballard's Lost Ships of
Guadalcanal expedition found her in 1992; she lies on her port side at about 130 m (430 ft) in Ironbottom Sound, and
his team returned in 2025 to survey the battle's wrecks again. The damage and the heading (not published here: 0)
are approximate.

    python model_sources/Q281442_uss_atlanta.py   -> models/item/Q281442/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q281442_ship as G  # noqa: E402

publish(ROOT, "Q281442", G.wreck, G.sail, depth=-131, seed=1942, life="tropical")
