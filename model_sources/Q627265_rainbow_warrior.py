"""Rainbow Warrior (Q627265) — the wreck of the Greenpeace ship scuttled off the Cavalli Islands, New Zealand, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: built in 1955 as the British research trawler Sir William Hardy, bought by Greenpeace in 1977 and turned
into the Rainbow Warrior: about 40 m long, a high bow, the wheelhouse and accommodation amidships with the funnel
behind them, rigged with two masts for sail, the hull painted green with a rainbow and a white dove at the bow.

The wreck, after the published descriptions and dive guides (Divernet, PADI, NZ Geographic, NZ History): sunk by two
bombs placed by French secret-service agents in Auckland harbour on 10 July 1985 (the photographer Fernando Pereira
died), she was raised, judged beyond repair and scuttled on 12 December 1987 between Matauri Bay and the Cavalli
Islands as a dive wreck and fish sanctuary. She sits almost upright on the sand at about 26-27 m with a slight list to
starboard, her masts removed; the superstructure rises to within about 15 m of the surface. The heading and the exact
list are approximate.

    python model_sources/Q627265_rainbow_warrior.py   -> models/item/Q627265/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from merchantkit import publish  # noqa: E402
import Q627265_ship as G  # noqa: E402

publish(ROOT, "Q627265", G.wreck, G.sail, depth=-26, seed=1987, life="normal")
