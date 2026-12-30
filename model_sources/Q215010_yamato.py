"""
Yamato (Q215010) — the wreck of the battleship in the East China Sea, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: length 263.0 m overall (256 m on the waterline), beam 38.9 m, draught about 10.4–11 m, flush deck
with a strong sheer forward and a step down to the aviation deck aft; bulbous bow, four shafts with
three-bladed propellers of about 5 m, a main and an auxiliary rudder. Three triple 46 cm turrets (two
forward, one aft), two triple 15.5 cm turrets on the centreline superfiring over them, the tower bridge,
one big funnel raked aft, the mainmast and the after fire-control tower; as she sailed on her last sortie
(April 1945): twelve twin 12.7 cm mounts on the superstructure and some 150 triple 25 mm mounts, two
catapults and the aircraft crane on the quarterdeck.

The wreck, after the published surveys (1985, 1999 and the Kure city survey of May 2016) at about 345 m:
- the bow section (about 90 m, broken between the barbettes of turrets No. 1 and No. 2) points north-west
  (~310°); upright with a list in 1999, in 2016 it had fallen over on its starboard side; turret No. 1 is
  gone but its barbette is intact; the bulbous bow is cracked and its tip is crumbling; a gap has opened
  between the upper and lower parts of the bow; the chrysanthemum crest is still on the stem (its gold leaf
  peeled off); one anchor is missing; the tower bridge lies crushed under the starboard side;
- the after part (midships and stern, ~170 m) lies capsized, keel up and almost level, running west–east
  with the rudders to the east, less than 50 m from the bow section; the midships part is shattered and
  joined to the stern by only a little structure (the two sank "arched"); a large hole in the port bottom
  shows the shafts and boilers; three of the four propellers are still on, the starboard outer one lies
  stuck in the seabed; both rudders are intact and amidships; the after fire-control tower lies by the
  propellers;
- every main and secondary turret fell out when she capsized: the 2016 survey found the three main turrets
  in the order No. 2, No. 3, No. 1 from north to south, upside down with their barrels in the mud (No. 1
  standing upside down, the best preserved, with its rangefinder; No. 2 badly broken, its handling room
  tilted; No. 3 half buried), the top of No. 2 about 170 m from the bow section; a 15.5 cm turret with its
  middle muzzle burst; heavily damaged midships wreckage as three mounds about 70 m south of the hull;
  main-gun powder cans scattered everywhere.
Headings, the length of each section, the exact spots of the turrets and mounds are approximate.

See Q215010_ship.py for what is a reconstruction.

    python model_sources/Q215010_yamato.py   -> models/item/Q215010/model.glb (+ model_built.glb; ONLY=built / wreck)

The file is laid out with +Z pointing to 310° (the heading of the bow section, meta.json "heading"), +X to
port of it, the origin under the middle of the capsized after part (the biggest piece). Everything lies
within ~250 m of the origin (the 2016 survey area was 400 × 450 m), so there are no separate "pieces".
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q215010_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q215010" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, TT = G.wreck()
    dull = {k: (0.72, 0.68, 0.58) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp")}
    dress_wreck(out, [{"steel": steel, "mud": getattr(G, "muds", list)(), "plain": [], "cargo": things(K, TT)}], depth=-345, kind="cargo", seed=1945, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
