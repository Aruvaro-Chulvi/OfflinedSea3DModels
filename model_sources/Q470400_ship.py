"""
SMS Kronprinz Wilhelm: whole, or as the wreck of Scapa Flow. Used by Q470400_sms_kronprinz_wilhelm.py; the ship herself is in konig_class.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The wreck after the published descriptions: upturned on her starboard side, her armour belt taken by salvors and the engine and boiler rooms blasted open amidships, the after guns reaching out under the overhanging side.
The exact angle, the size of the openings and everything inside are approximate.
"""
from konig_class import ship

Y = ship(True); S = -1


def wreck():
    H = [(104.0, 3.0, 0.5, 9.5, 8.0, 5.0), (74.0, 6.0, 1.0, 6.5, 6.0, 4.2), (88.0, 13.0, 4.0, 5.0, 5.0, 3.2), (28.0, 4.0, 3.0, 4.0, 4.0, 2.6)]; p = dict(Y.p); Y.p = p | dict(belt=(), have=(1,))
    try: return Y.lie([dict(name="hull", roll=-155.0, sink=2.4, trim=-0.003, holes=H + [(d, 14.6, 9.0, 5.0, 2.0, 1.9) for d in (52.0, 66.0, 80.0, 96.0, 118.0)], rough=0.1, crush=1.0)], seed=1919, scraps=60)
    finally: Y.p = p


def sail(K): return Y.sail_(K)
