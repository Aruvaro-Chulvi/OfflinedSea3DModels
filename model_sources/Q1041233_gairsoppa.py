"""SS Gairsoppa (Q1041233) — the wreck of the British India cargo steamer sunk in 1941 with a cargo of silver, built by
code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a British India Steam Navigation Company cargo steamer built in 1919: about 125 m long and 16.6 m in the
beam, a forecastle, two hatches forward, the bridge and engine house amidships with a single funnel, three hatches
aft and a poop, two masts with derricks, one screw.

The wreck, after the published descriptions (Wikipedia, Odyssey Marine Exploration, gCaptain): straggling from convoy
SL-64 in a storm, she was torpedoed by U-101 on 17 February 1941 some 300 miles south-west of Galway; one of her 86
crew survived. Odyssey Marine Exploration found her in September 2011 at nearly 4,700 m: she sits upright on the
bottom, intact, her holds open, the lifeboat cradles and the engine-room skylight still there. In 2012-2013 Odyssey
cut into her holds with its remotely operated vehicles and raised some 110 tonnes of silver. The exact position is
not published (the catalog pin is approximate); the damage, the openings cut into the holds and the heading (not
published here: 0) are approximate.

    python model_sources/Q1041233_gairsoppa.py   -> models/item/Q1041233/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1041233_ship as G  # noqa: E402

publish(ROOT, "Q1041233", G.wreck, G.sail, depth=-4700, seed=1941, life="normal")
