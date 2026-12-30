"""
MV Bianca C (Q3273207) — the wreck of the Costa liner off Grenada, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: laid down in France as Maréchal Pétain, completed in 1949 as La Marseillaise, later Arosa Sky and,
from 1959, Bianca C of the Costa Line: about 180 m long, beam 23.8 m, twin screws, one large funnel, two masts,
a long superstructure with the swimming pools on the after decks.

The wreck, after the published descriptions and dive guides: an engine-room explosion and fire on 22 October 1961
in St George's harbour; towed out, she sank off Pink Gin Beach; she is called the Titanic of the Caribbean. She
sits upright on her keel at about 50 m, the superstructure and bow from about 27 m, the pools at about 40 m.
The fire and the years have taken their toll: parts of the superstructure have fallen in, most of the
starboard side has collapsed onto the seabed, the masts have toppled and the fantail has broken away among
plates from the superstructure. Strong currents. The heading (not published: 0), the colours and the extent of
the collapse are approximate.

    python model_sources/Q3273207_bianca_c.py   -> models/item/Q3273207/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q3273207_ship as G  # noqa: E402

publish(ROOT, "Q3273207", G.wreck, G.sail, depth=-50, seed=1961)
