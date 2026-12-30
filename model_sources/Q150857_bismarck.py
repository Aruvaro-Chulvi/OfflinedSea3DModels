"""
Battleship Bismarck (Q150857) — the wreck as it lies today, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: Bismarck-class battleship of 1940, length 250.5 m overall (241.55 m at the waterline), beam 36 m,
depth 15 m to the upper deck amidships, draught 9.3 m, clipper bow, a deck sheer rising towards the bow.
Four twin 38 cm turrets — Anton and Bruno forward, Caesar and Dora aft (frames 192.55, 174.35, 64.35, 46.15,
frames counted in metres from the aft perpendicular), barrels 19.6 m long; six twin 15 cm turrets (three a
side), eight twin 10.5 cm flak mounts (four a side), 3.7 cm twin mounts; the armoured conning tower with the
forward fire-control cupola, the tower mast with the foretop cupola, one large funnel with a silver-grey cap,
single aircraft hangars abreast the funnel, a double-ended catapult across the ship, the double hangar under the
mainmast, the after fire-control cupola, two aircraft cranes, Arado Ar 196 floatplanes; three propellers and
two rudders.
The wreck, after the published surveys (Ballard 1989; the 2001 and 2002 expeditions; Cameron et al. 2002):
she lies upright at about 4,790 m on the flank of an extinct seamount, about two-thirds of the way down a slope
she slid down after hitting it bow first, which started a landslide some 2 km long; the hull sits deep in the
sediment and its bow is nearly buried in the avalanche debris; the stern broke away at frame 10.5 (the
after armoured bulkhead) and has not been found; the four main turrets fell out when she capsized and lie upside
down on the bottom; the secondary turrets and most flak guns are still in place; the conning towers and the
bridge are heavily damaged but attached; the foremast top, mainmast, funnel and rangefinders lie in the
debris field around the hull; shell holes in the superstructure and above the waterline, long gashes along
the lower edge of the armour belt; teak decks and paint mostly survive at that depth.
See Q150857_ship.py for what is a reconstruction. The heading, the direction of the slope, the places of the turrets and of the debris are approximate.

    python model_sources/Q150857_bismarck.py      -> models/item/Q150857/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q150857_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q150857" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    h, u, i, g, tur, muds, TT = G.wreck()
    dull = {k: (0.72, 0.7, 0.62) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp")}
    dress_wreck(out, [{"steel": [("hull_section", h), ("superstructure", u), ("interior", i)] + [(f"turret_{n}", m) for n, m in tur.items()] + [("debris_field", g, "loose")], "mud": muds, "plain": [], "cargo": things(K, TT)}],
                depth=-4791, kind="cargo", seed=1941, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.6)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
