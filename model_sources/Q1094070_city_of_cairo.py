"""SS City of Cairo (Q1094070) — the wreck of the Ellerman liner sunk in the South Atlantic in 1942, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: an Ellerman Lines passenger-cargo steamer built in 1915: about 137 m long and 16.8 m in the beam, a
forecastle, two hatches forward, a long midship superstructure with a single funnel, two hatches aft, a poop, two
masts, one screw.

The wreck, after the published descriptions (Wikipedia, Deep Ocean Search, Guinness World Records, Gard): on 6
November 1942, sailing from Bombay to England with passengers and 100 tonnes of silver coin, she was torpedoed by
U-68 some 480 miles south of St Helena; most aboard got away in the boats, but over the following weeks of drifting
104 died. Deep Ocean Search found the wreck in 2011 at 5,150 m on a slope in the foothills of the Mid-Atlantic Ridge:
broken in two and deeply buried in silt, with metres of mud heaped on parts of her. In 2013 they raised most of the
silver from her, the deepest salvage of cargo ever made. The break, the burial and the heading (not published here:
0) are approximate, and so is the catalog pin.

    python model_sources/Q1094070_city_of_cairo.py   -> models/item/Q1094070/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1094070_ship as G  # noqa: E402

publish(ROOT, "Q1094070", G.wreck, G.sail, depth=-5150, seed=1942, life="normal")
