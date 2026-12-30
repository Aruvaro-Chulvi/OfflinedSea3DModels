"""
Endurance (Q911858) — Shackleton's ship and her wreck in the Weddell Sea, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a three-masted barquentine with an auxiliary steam engine, built in 1912 at Framnæs (Sandefjord,
Norway) as Polaris and renamed Endurance for Ernest Shackleton's Imperial Trans-Antarctic Expedition; about
44 m long and 7.6 m in the beam, her oak and greenheart hull made for the ice; square sails on the foremast,
fore-and-aft sails on the main and mizzen, a funnel abaft the mainmast, deckhouses on the deck, the ship's boats,
a black hull with her name in gold letters arched across the counter stern, over a five-pointed star (the
Polaris star). The hull lines, the deckhouses and the rig follow the photographs of Frank Hurley; approximate.
She was beset in the ice of the Weddell Sea in January 1915, crushed by it and abandoned in October, and sank on
21 November 1915; all her men survived. The Endurance22 expedition found the wreck on 5 March 2022 at 3,008 m:
upright, intact and well kept (no wood-eating animals live there); the masts are down and broken, as in
Hurley's last photographs, with the spars, booms and rigging lying over the deck and beside her; the bow is
damaged by the ice; the aft deckhouse (the wardroom) was crushed by the fallen mast; the ship's wheel still
stands on the after deck; ENDURANCE is plain to see across the stern; the rudder lies in the mud beneath it.
The heading and the places of the fallen spars are approximate.

    python model_sources/Q911858_endurance.py      -> models/item/Q911858/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q911858_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q911858" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT, copies = G.wreck()
    dull = {k: (0.72, 0.6, 0.46) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand", "boiler")}
    cargo = things(K, TT) if TT else []
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": cargo, "copies": copies}], depth=-3008, kind="cargo", seed=1915, wood=True, life="normal", atlas=K.textures(dull, LINER) if cargo else None, lighten=0.02, rust=0, scraps=1.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    parts, fit = G.sail_(KD)
    atlas = KD.textures({"capstan": (0.4, 0.34, 0.26), "bitts": (0.4, 0.34, 0.26)}, DECK) if any(e[2] == "cargo" for e in fit) else None
    dress_built(out.with_name("model_built.glb"), parts, deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=atlas)
