"""
Admiral Graf Spee (Q154115) — the wreck of the German "pocket battleship" off Montevideo, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Deutschland-class Panzerschiff completed in 1936: about 186 m long, beam 21.6 m, six 28 cm guns in two
triple turrets (fore and aft), the tower mast with the main rangefinder on top, one funnel with the aircraft
catapult behind it, 15 cm guns along the sides, diesel engines and two screws, the eagle on the stern.

The wreck, after the published descriptions: after the Battle of the River Plate she was scuttled by her own crew
off Montevideo on 17 December 1939 and burned for days. She settled upright in the soft bottom of the estuary in
about 11 m of muddy water; she was partially broken up in situ in 1942-43; in 2004 the main rangefinder and a
27-ton part of the command tower were raised, and the eagle from the stern was recovered before Uruguay stopped
further work. What is left is the hull deep in the mud with its turrets and the stumps of the superstructure,
the after part wrecked by the scuttling charges. The degree of burial, the heading (not published: 0) and what
the scrappers took are approximate.

    python model_sources/Q154115_graf_spee.py   -> models/item/Q154115/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q154115_ship as G  # noqa: E402

publish(ROOT, "Q154115", G.wreck, G.sail, depth=-11, seed=1939, life="normal")
