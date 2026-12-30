"""SS General von Steuben (Q703586) — the wreck of the German liner sunk in the Baltic in 1945, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Norddeutscher Lloyd liner completed in 1923 as München, rebuilt after a fire and renamed General von
Steuben in 1931 (Steuben from 1938): about 168 m long and 19.8 m in the beam, a long white superstructure, two
funnels, two masts, two screws. In the war an accommodation ship and then a transport for the wounded, painted grey.

The wreck, after the published descriptions (Wikipedia, the 2004 Polish Navy identification, the remote-sensing study
of the wreck in Geosciences, 2020): carrying wounded soldiers and refugees from Pillau, she was hit by two torpedoes
from the Soviet submarine S-13 on the starboard bow, below the bridge, shortly after midnight on 10 February 1945 and
sank in about 20 minutes; some 4,000 died. Found in May 2004, she lies on her port side at about 70 m, her hull
rising to about 50 m. A war grave. The masts, the davits
and the houses are still there and the funnels are gone. The rooms, the decay and the heading (0 here) are approximate.

    python model_sources/Q703586_steuben.py   -> models/item/Q703586/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q703586_ship as G  # noqa: E402

publish(ROOT, "Q703586", G.wreck, G.sail, depth=-70, seed=1923, life="baltic")
