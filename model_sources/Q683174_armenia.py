"""Armenia (Q683174) — the wreck of the Soviet hospital ship sunk off Crimea in 1941, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Black Sea passenger motor ship of the Adzharia class, built in Leningrad in 1928: about 108 m long,
beam 15.5 m, a white superstructure of three decks, a single funnel, two masts, two screws. In the war she served as
a hospital transport, marked with red crosses.

The wreck, after the descriptions of the Russian Geographical Society, whose underwater research centre identified
it in April 2020 with an underwater robot after Russian Navy sonar found it in March: evacuating wounded, medical
staff and civilians from Yalta, she was sunk by a German torpedo bomber on 7 November 1941; perhaps 5,000-7,000 or
more died, one of the worst losses at sea. She lies some 15 nautical miles off Yalta at about 1,500 m: the ship
did not split, and stands on an even keel in one piece; two zones of bomb (torpedo) damage were found. The exact
damage, the state of her masts and the heading are approximate.

    python model_sources/Q683174_armenia.py   -> models/item/Q683174/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q683174_ship as G  # noqa: E402

publish(ROOT, "Q683174", G.wreck, G.sail, depth=-1500, seed=1928, life="normal")
