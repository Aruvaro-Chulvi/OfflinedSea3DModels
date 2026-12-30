"""SS Sirio (Q654430) — the wreck of the Italian emigrant liner lost off Cabo de Palos in 1906, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: an iron passenger steamer built in Glasgow in 1883 for Navigazione Generale Italiana on the run from Genoa to
South America: about 115.8 m long and 12.8 m in the beam, a straight stem, a long flush deck with deck houses, two
funnels, three masts that could still set sail, one screw.

The wreck, after the published descriptions (Wikipedia, the Murcia tourist board, the Cabo de Palos-Islas Hormigas
marine reserve, the history of the disaster in Navegación e historia de la ciencia): on 4 August 1906, carrying some
1,700 people, most of them emigrants, she ran at full speed onto the Bajo de Fuera, a ridge of rocks off the Hormigas
islands, and sank by the stern within minutes, her bow left out of the water and listing; somewhere between 150 and
more than 500 died. Beaten by the sea since, she lies broken on the steep flanks of the shoal between about 40 and 70
m, her stern the deepest. The model sets the two halves on flat ground at about 50 m: the slope, the break and the
heading (not published here: 0) are approximate.

    python model_sources/Q654430_sirio.py   -> models/item/Q654430/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q654430_ship as G  # noqa: E402

publish(ROOT, "Q654430", G.wreck, G.sail, depth=-50, seed=1906, life="normal")
