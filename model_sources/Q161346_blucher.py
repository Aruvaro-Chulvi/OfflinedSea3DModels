"""Blücher (Q161346) — the wreck of the German heavy cruiser sunk in the Oslofjord in 1940, built by code.

Author: Álvaro C. Chulvi (with AI assistance). Licence of the resulting model: CC BY 4.0.

The ship: an Admiral Hipper-class heavy cruiser completed in 1939: about 203 m long, beam 22 m, eight 20.3 cm guns
in four twin turrets (two forward, two aft, the inner ones superfiring), twelve 10.5 cm anti-aircraft guns in six
twin mounts along the sides, a tower bridge, a single large funnel with a cap, a mainmast aft with the aircraft
catapult between them, three screws.

The wreck, after the published descriptions: leading the German invasion force to Oslo on 9 April 1940, she was hit
at close range in the Drøbak Sound by the 28 cm guns of Oscarsborg fortress and by two torpedoes from its shore
battery on the port side, burned, capsized and sank with some 800-1,000 dead. She lies upside down at about 90 m on
the bottom of the fjord. Oil was pumped out of her in 1994, when one of her Arado 196 floatplanes was also raised;
oil still seeps from her. Protected as cultural heritage: diving needs permission. The exact angle and heading are
approximate.

    python model_sources/Q161346_blucher.py   -> models/item/Q161346/model.glb (+ model_built.glb)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from dreadkit import publish  # noqa: E402
import Q161346_ship as G  # noqa: E402

publish(ROOT, "Q161346", G.wreck, G.sail, depth=-90, seed=1940, life="normal")
