"""
USS Atlanta: whole as in 1942, or as the wreck off Lunga Point. Used by Q281442_uss_atlanta.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The ship: atlanta_class.py. The wreck: on her port side at some 130 m. The place of each hole, what is left of the masts and funnels and everything inside are approximate. A war grave: nothing of the crew is shown.
"""
from atlanta_class import L, ship
from dreadkit import broken_masts

Y = ship()


def wreck():
    H = [(83.0, 7.0, 4.4, 5.0, 4.0, 3.2), (83.0, -7.0, 3.0, 2.6, 4.0, 2.2), (57.0, -7.4, 7.6, 1.8, 3.0, 1.3), (108.0, -7.4, 6.4, 2.2, 3.0, 1.5), (124.0, -2.0, 0.6, 3.0, 3.0, 2.0), (40.0, -5.0, 6.0, 2.0, 3.0, 1.6)]
    tilt = dict(turrets=[t | dict(yaw=t.get("yaw", 0) + o) for t, o in zip(Y.p["turrets"], (0.2, -0.5, 0.1, 0.4, -0.3, 0.2, 0.0, 0.3))], wells=((26.0, 27.6, 1.0), (140.0, 141.6, 1.0)))
    return Y.lie([dict(name="hull", roll=84.0, sink=1.6, trim=0.004, lie=2, holes=H, rough=0.1, stump=broken_masts(L, (0, 70.5, 22.0), (70.5, 84.0, 16.0), (84.0, 170, 18.5)), p=tilt)], seed=1942, scraps=70)


def sail(K): return Y.sail_(K)
