"""MV Wilhelm Gustloff (Q155014) — the wreck of the German liner sunk in the Baltic in 1945, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a "Strength Through Joy" cruise liner completed in 1938: about 208.5 m long, beam 23.6 m, a long white
superstructure of promenade and boat decks, a single funnel, two masts, two screws. In the war she was a hospital
ship, then an accommodation ship at Gotenhafen (Gdynia), painted grey.

The wreck, after the published descriptions and the HMS Echo sonar survey (2021): evacuating refugees, wounded and
naval personnel from East Prussia, she was hit by three torpedoes from the Soviet submarine S-13 on the port side on
the night of 30 January 1945 and sank in under 40 minutes, listing to port; some 9,000 died, the greatest loss of
life in a single sinking. She lies some 19 nautical miles north of Łeba in about 45-47 m, broken in three parts.
Declared a war grave in 1994: diving is forbidden within 500 m. The side she lies on, the gaps between the parts and
the heading are approximate.

    python model_sources/Q155014_wilhelm_gustloff.py   -> models/item/Q155014/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q155014_ship as G  # noqa: E402

publish(ROOT, "Q155014", G.wreck, G.sail, depth=-45, seed=1945, life="baltic")
