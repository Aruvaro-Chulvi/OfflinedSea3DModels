"""USS Juneau (Q2003934) — the wreck of the US light cruiser lost off Guadalcanal in 1942, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: an Atlanta-class anti-aircraft light cruiser completed in 1942: about 165 m long and 16.2 m in the beam,
sixteen 5-inch guns in eight twin mounts (three on the centre line forward, three aft, two wing mounts abreast the
after superstructure), a bridge and tripod foremast, two funnels, two screws.

The wreck, after the published descriptions (Wikipedia, the R/V Petrel expedition, the Naval History and Heritage
Command, Smithsonian): damaged in the Naval Battle of Guadalcanal, she was hit by a torpedo from the Japanese
submarine I-26 on 13 November 1942; it struck near the forward magazine and she blew up and sank in about 20 seconds;
687 died, among them the five Sullivan brothers, and only ten were rescued. R/V Petrel found her on 17 March 2018 at
about 4,200 m off the Solomon Islands, broken into several large pieces, the bow and stern not far apart and debris
spread over more than a mile. The number and layout of the pieces and the heading (not published here: 0) are
approximate.

    python model_sources/Q2003934_uss_juneau.py   -> models/item/Q2003934/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q2003934_ship as G  # noqa: E402

publish(ROOT, "Q2003934", G.wreck, G.sail, depth=-4200, seed=1942, life="normal")
