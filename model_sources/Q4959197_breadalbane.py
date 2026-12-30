"""
Breadalbane (Q4959197) — the wreck of the barque lost in the Arctic ice off Beechey Island, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a three-masted wooden barque built at Dundee in 1843 (about 38 m), taken up in 1853 as a supply ship for
the Royal Navy's search for Sir John Franklin's lost expedition: square sails on the fore and main masts, a gaff
sail on the mizzen, a bowsprit with jibs, copper sheathing below the waterline.

The wreck, after the published descriptions: just after midnight on 21 August 1853, half a mile south of Beechey
Island, a slab of ice knifed through her starboard bow and she sank within fifteen minutes; her 21 men got off.
Joe MacInnis's team found her in 1980 with side-scan sonar at about 100 m, some 1.5 km south of Beechey Island:
upright and intact on the bottom, two of her three masts still standing, her fractured bowsprit pointing east,
one of the best-preserved wooden wrecks known (the cold water has no shipworm). The most northerly known
shipwreck and a National Historic Site of Canada. Which mast fell, the state of the yards and the size of the
hole in the bow are approximate.

    python model_sources/Q4959197_breadalbane.py   -> models/item/Q4959197/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import Q4959197_ship as G  # noqa: E402

publish(ROOT, "Q4959197", G.wreck, G.sail, depth=-100, seed=1853, life="normal", deck=G.NEW["deck"])
