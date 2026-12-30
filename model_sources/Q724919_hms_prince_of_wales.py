"""
HMS Prince of Wales (Q724919) — the wreck of the British battleship off Kuantan, Malaysia, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a King George V-class battleship completed in 1941: about 227 m long, beam 31.4 m, ten 14-inch guns in
two quadruple turrets (A forward, Y aft) and one twin (B, superfiring forward), sixteen 5.25-inch guns in eight
twin turrets, the bridge tower, two funnels, pole masts, four screws. She fought the Bismarck in May 1941.

The wreck, after the published descriptions: sunk by Japanese torpedo bombers with HMS Repulse on 10 December
1941 (327 of her men died), she lies upside down in about 68 m of water off Kuantan. In the 21st century she has
been illegally salvaged by scrap-metal dealers; shells and cordite lie scattered about the site. A "Protected
Place" under the Protection of Military Remains Act. The angle at which she lies, the heading (not published: 0),
the torpedo damage and the extent of the looting are approximate.

    python model_sources/Q724919_hms_prince_of_wales.py   -> models/item/Q724919/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q724919_ship as G  # noqa: E402

publish(ROOT, "Q724919", G.wreck, G.sail, depth=-68, seed=1941, life="tropical")
