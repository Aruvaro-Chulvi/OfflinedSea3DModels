"""RMS Lancastria (Q701654) — the wreck of the Cunard liner bombed off Saint-Nazaire in 1940, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a Cunard liner completed in 1922 as Tyrrhenia, renamed Lancastria in 1924: about 176 m long and 21.3 m in
the beam, a long superstructure of promenade and boat decks, a single funnel, two masts, two screws. Taken up as a
troopship in 1940 and painted grey.

The wreck, after the published descriptions (Wikipedia, the UK government, the Royal Navy, the National Archives):
on 17 June 1940, during the evacuation of British troops and civilians from France (Operation Aerial), she was hit by
German bombs off Saint-Nazaire and rolled over as she sank in about 20 minutes; at least 1,738 died and probably
several thousand, the greatest loss of life in British maritime history. She lies in about 24-26 m, some 17 km south
of Saint-Nazaire and 7 km west of Pointe Saint-Gildas, marked by a buoy. A war grave protected by the French
government since 2006: diving is not allowed. The published sources do not describe her attitude on the bottom: the
model lays her over on her port side, nearly keel up, as she rolled when she sank. The attitude, collapse and heading
(not published here: 0) are approximate.

    python model_sources/Q701654_lancastria.py   -> models/item/Q701654/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q701654_ship as G  # noqa: E402

publish(ROOT, "Q701654", G.wreck, G.sail, depth=-25, seed=1940, life="normal")
