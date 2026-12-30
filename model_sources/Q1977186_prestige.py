"""
MV Prestige (Q1977186) — the wreck of the single-hull tanker off Galicia, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: single-hull Aframax tanker of 1976, length 243.5 m, beam 34.4 m, depth 18.7 m, draught 14 m
(bulbous bow, forecastle, long tank deck with a centre catwalk and cargo pipelines, manifold with two hose
cranes amidships, accommodation block and funnel aft, one propeller).
The wreck, after the published surveys: she broke in two on 19 November 2002, some 250 km west of Cape
Finisterre, and sank on the south-western flank of the Galicia Bank: the bow section at 3,830 m, the stern
section at 3,565 m, a few kilometres apart. In 2003 the French submersible Nautile sealed the leaking cracks,
and in 2004 the fuel left in the tanks was pumped out through fittings fixed on the deck. Headings, lengths
of each section and the exact layout of cracks, patches and fittings are approximate.

    python model_sources/Q1977186_prestige.py   -> models/item/Q1977186/model.glb (+ model_built.glb)

Both sections lie side by side in the model, though in truth they are some four kilometres apart.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q1977186_ship as G  # noqa: E402

publish(ROOT, "Q1977186", G.wreck, G.sail, depth=-3830, seed=2002, life="normal")
