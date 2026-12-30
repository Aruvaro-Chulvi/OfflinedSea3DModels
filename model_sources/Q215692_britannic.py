"""
HMHS Britannic (Q215692) — the wreck of the hospital ship in the Kea Channel (Aegean Sea), built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: the third Olympic-class liner, the Titanic's younger sister (269 m long, 28.65 m in the beam), finished in 1915 as a hospital ship.
Of the eight sets of gantry davits planned she got five.

The wreck: sunk by a mine on 21 November 1916 in 55 minutes. She lies on her starboard side at some 120 m, nearly whole: she was longer than the
water is deep, so the bow struck the bottom first and is almost torn away at a great hole under the forward well deck. See Q215692_ship.py for what
is a reconstruction; the heading and the places of the funnels are approximate.

    python model_sources/Q215692_britannic.py   -> models/item/Q215692/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q215692_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q215692" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    h, i, g, TT = G.wreck()
    pale = {k: (0.8, 0.76, 0.66) for k in ("bitts", "winch", "cowl", "capstan", "anchor", "crane", "bed", "boiler")} | {k: (0.85, 0.8, 0.7) for k in ("panel", "door", "column", "washstand", "telemotor", "liner_telegraph")}
    dress_wreck(out, [{"steel": [("hull_section", h), ("interior", i), ("debris_field", g, "loose")], "mud": [], "plain": [], "cargo": things(K, TT, ("winch",))}],
                depth=-122, kind="cargo", seed=1916, life="normal", atlas=K.textures(pale, LINER), lighten=0.03, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
