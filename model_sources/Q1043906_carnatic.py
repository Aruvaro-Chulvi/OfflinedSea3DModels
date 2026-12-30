"""
SS Carnatic (Q1043906) — the wreck of the P&O steamer on Sha'ab Abu Nuhas, Red Sea, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a P&O mail steamer built by Samuda Brothers in 1862: iron frames planked with wood, 89.4 m long and 11.6 m in the
beam, a compound engine and one screw, and two masts with square sails.

The wreck: she ran onto Sha'ab Abu Nuhas on 13 September 1869 and broke in two after a day and a half on the reef; 31 people
died. She lies on her port side at the foot of the reef, down to 25-27 m, bows to the east: the bow and stern nearly whole,
the engine room a heap between them; the planks have gone and the iron ribs and beams stand open. See Q1043906_ship.py for
what is a reconstruction.

    python model_sources/Q1043906_carnatic.py   -> models/item/Q1043906/model.glb (+ model_built.glb; ONLY=built / wreck)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, UMBRIA, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q1043906_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q1043906" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K, KD = Baked(ROOT / "model_sources" / "baked" / "umbria"), Baked(ROOT / "model_sources" / "baked" / "deck")
    b, s, i, m, h, TT = G.wreck()
    for T in TT:                                                            # of the deck fittings only those in the atlas of the wreck
        for k in ("windlass", "skylight"): T.I.pop(k, None)
    dress_wreck(out, [{"steel": [("bow_section", b), ("stern_section", s), ("interior", i), ("debris_side", m, "loose"), ("debris_field", h, "loose")], "mud": [], "plain": [("bottles", G.bottles(np.random.default_rng(5)), "glass")], "cargo": things(K, TT)}],
                depth=-26, kind="liner", seed=1869, life="tropical", atlas=K.textures({k: (0.72, 0.66, 0.56) for k in ("bitts", "capstan", "wine")}, UMBRIA), lighten=0.015, rust=0.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, cloth, rope, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship), ("sails", cloth, "rope"), ("rigging", rope, "rope")], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures(None, DECK))
