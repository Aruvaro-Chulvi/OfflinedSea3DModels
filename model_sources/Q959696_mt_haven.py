"""
MT Haven (Q959696) — the tanker lost off Genoa in 1991, and her wreck off Arenzano, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The largest shipwreck one can dive on in the Mediterranean: a tanker of 334 by 51 m that exploded on 11 April 1991 and sank three days later; six of her crew died. The main section, some 250 m
(220 m after other sources), stands upright off Arenzano with its bottom at some 75-83 m; the bow lies elsewhere, in some 490 m, and is not modelled.
Approximate: the tears of the hull and the deck, the way she lies, the inside.

    python model_sources/Q959696_mt_haven.py      -> models/item/Q959696/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q959696_ship as G  # noqa: E402

publish(ROOT, "Q959696", G.wreck, G.sail, depth=-78, seed=1991, life="normal")
