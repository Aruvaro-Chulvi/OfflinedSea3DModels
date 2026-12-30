"""Antikythera wreck (Q2616711) — the Roman-era shipwreck off Antikythera that gave the Antikythera mechanism, built by
code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a large merchant ship of the first half of the 1st century BC, carrying a cargo of luxury goods from the
eastern Mediterranean towards Rome: bronze and marble statues, glassware, fine pottery, amphorae of wine, jewellery,
coins and the Antikythera mechanism, the astronomical calculator.

The site, after the published descriptions (Wikipedia, the Swiss School of Archaeology in Greece and the University
of Geneva, Smithsonian, Live Science, the Maritime Executive): found by sponge divers in 1900, it was salvaged in
1900-1901 (the Antikythera Youth, the philosopher's head, the mechanism), visited by Cousteau in 1953 and 1976, and
since 2014 excavated by Greek and international teams. It lies on a steep slope of the island's east coast at some
45-55 m: a field of broken amphorae and pottery, lead anchor stocks, bronze nails and fragments of the hull, partly
covered by large boulders fallen from the cliff (up to 8.5 tonnes, some moved with lift bags in 2022 to reach parts of
the wreck never seen before), with marble statues still turning up — in 2022 the head that belongs to the headless
Herakles in the National Archaeological Museum. A part of the hull was raised in 2025. The model sets the site at
about 50 m by the rocky foot of the cliff: the slope, the layout and the heading (not published here: 0) are
approximate. The ship as built is a reconstruction: nobody knows her lines.

    python model_sources/Q2616711_antikythera_wreck.py   -> models/item/Q2616711/model.glb (+ model_built.glb)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from cargokit import Baked, LINER, DECK  # noqa: E402
from dresskit import dress_wreck, dress_built  # noqa: E402
from yardkit import things  # noqa: E402
import Q2616711_ship as G  # noqa: E402

out = ROOT / "models" / "item" / "Q2616711" / "model.glb"
out.parent.mkdir(parents=True, exist_ok=True)
if os.environ.get("ONLY") != "built":
    K = Baked(ROOT / "model_sources" / "baked" / "liner")
    steel, plain, TT, copies = G.wreck()
    dull = {k: (0.72, 0.6, 0.46) for k in ("bitts", "capstan", "anchor", "porthole", "door", "lamp", "winch", "cowl", "bed", "washstand", "boiler")}
    cargo = things(K, TT) if TT else []
    dress_wreck(out, [{"steel": steel, "mud": [], "plain": plain, "cargo": cargo, "copies": copies}], depth=-50, kind="cargo", seed=65, wood=True, life="none", atlas=K.textures(dull, LINER) if cargo else None, lighten=0.02, rust=0, scraps=0.0, drift=0.25)
if os.environ.get("ONLY") != "wreck":
    KD = Baked(ROOT / "model_sources" / "baked" / "deck")
    parts, fit = G.sail_(KD)
    atlas = KD.textures({"capstan": (0.4, 0.34, 0.26), "bitts": (0.4, 0.34, 0.26)}, DECK) if any(e[2] == "cargo" for e in fit) else None
    dress_built(out.with_name("model_built.glb"), parts, deck_colors=[G.C_NEW["deck"]], instanced=fit, atlas=atlas)
