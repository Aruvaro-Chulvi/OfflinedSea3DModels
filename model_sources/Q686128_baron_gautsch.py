"""SS Baron Gautsch (Q686128) — the wreck of the Austrian Lloyd passenger steamer lost off Rovinj in 1914, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: a passenger steamer built in 1908 for the Austrian Lloyd's Dalmatian service: about 84.5 m long and 11.6 m
in the beam, a forecastle, a long white superstructure with the promenade deck, two funnels, two masts, three
screws.

The wreck, after the published descriptions (Wikipedia, the Istria tourist board, PADI, Total Croatia News): on 13
August 1914, two weeks into the First World War, she strayed into an Austro-Hungarian minefield off Rovinj, struck a
mine on her port side and sank in a few minutes; some 147 died. She sits upright and well preserved in 38-40 m, her
upper deck at about 28 m: the railings, portholes, davits and promenade deck are still there, the masts broken, the
propellers removed, and the hole made by the mine is still clearly visible. A protected cultural monument: diving only
with permitted dive centres. The heading (not published here: 0) is approximate.

    python model_sources/Q686128_baron_gautsch.py   -> models/item/Q686128/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q686128_ship as G  # noqa: E402

publish(ROOT, "Q686128", G.wreck, G.sail, depth=-40, seed=1914, life="normal")
