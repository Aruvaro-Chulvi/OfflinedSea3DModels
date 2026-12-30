"""Queen Anne's Revenge (Q247567) — the wreck of Blackbeard's flagship in Beaufort Inlet, North Carolina, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: built in England around 1710, taken by the French as the slave ship La Concorde, she was captured by the
pirate Edward Teach, Blackbeard, in November 1717 and armed as his flagship with some 40 guns: about 31 m long and
7.6 m in the beam, three masts, a single gun deck under the open upper deck, a quarterdeck aft.

The wreck, after the published descriptions (Wikipedia, the North Carolina Department of Natural and Cultural
Resources' Queen Anne's Revenge Project): she ran aground on a sandbar at Beaufort Inlet in June 1718 and was
abandoned. Found in 1996 by Intersal, the site in 6-8 m of water was a low mound of ballast stones with cannon, four
large anchors and a section of the lower hull buried beneath; it was mapped and then excavated by the state's
archaeologists from 1997: some 30 guns were found (24 raised by 2015), and the anchors and some hundreds of thousands
of objects have been raised and conserved, so the model shows the site as it was recorded during the excavations. The layout of the guns,
anchors and ballast and the heading (not published here: 0) are approximate.

    python model_sources/Q247567_queen_annes_revenge.py   -> models/item/Q247567/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from timberkit import publish  # noqa: E402
import Q247567_ship as G  # noqa: E402

publish(ROOT, "Q247567", G.wreck, G.sail, depth=-8, seed=1718, life="normal", deck=G.NEW["deck"], drift=0.15)
