"""
HMS Hood (Q220239) — the wreck of the battlecruiser in the Denmark Strait, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: Admiral-class battlecruiser of 1920, length 262.3 m overall, beam 31.8 m, draught about 9.8 m; a long
raised forecastle with a step down to the quarterdeck aft; four twin 15-inch turrets (A and B forward, X and Y
aft), the armoured conning tower, the bridge with the tripod foremast and its spotting top, two funnels, the
tripod mainmast; as she sailed in May 1941: twin 4-inch high-angle mounts and multiple 2-pounder «pom-poms»
along the superstructure, wooden decks. Four propellers and one rudder. The guns and fittings come from the
Bismarck's model (Q150857_bismarck.py), with the Hood's own sizes.
She blew up and sank in three minutes on 24 May 1941 in the Battle of the Denmark Strait, fired on by Bismarck
and Prinz Eugen; three of her 1,418 men survived. The wreck was found by David Mearns in 2001 at about
2,800 m, in pieces among two debris fields: the after magazine explosion destroyed the after part of the ship;
the bow section, sheared off just ahead of A turret, lies on its port side; the long midships section, the
biggest piece, lies upside down in a large impact crater south of the eastern debris field; a small piece of
the stern rises from the bottom at an angle; the conning tower lies by itself, away from the rest; the
propellers lie in the eastern field, a 4-inch director in the western one.
The headings and the distances between the pieces are approximate.

See Q220239_ship.py for what is a reconstruction.

    python model_sources/Q220239_hood.py      -> models/item/Q220239/model.glb (+ model_built.glb; ONLY=built / wreck)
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
import Q220239_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q220239" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, TT = G.wreck()
    dull = {k: (0.72, 0.68, 0.58) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp")}
    dress_wreck(out, [{"steel": steel, "mud": getattr(G, "muds", list)(), "plain": [], "cargo": things(K, TT)}], depth=-2838, kind="cargo", seed=1941, life="normal", atlas=K.textures(dull, LINER), lighten=0.03, rust=0.5, scraps=6.0)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    ship, fit = G.sail(KD)
    dress_built(out.with_name("model_built.glb"), [("main", ship)], deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=KD.textures({"capstan": (0.55, 0.57, 0.59), "bitts": (0.55, 0.57, 0.59)}, DECK))
