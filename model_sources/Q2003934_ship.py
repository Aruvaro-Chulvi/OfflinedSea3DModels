"""
USS Juneau: whole as in 1942, or as the wreck off the Solomon Islands. Used by Q2003934_uss_juneau.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

The ship: atlanta_class.py. The wreck: broken into large pieces by the explosion of her magazine. How many there are, where each lies (in truth the debris covers more than a mile) and everything inside are approximate. A war grave of 687 men,
the five Sullivan brothers among them: nothing of them is shown.
"""
import math

from atlanta_class import L, ship
from dreadkit import broken_masts, fallen_turret, tubes_
from meshkit import cyl
from wreckkit import refine

Y = ship((0.37, 0.41, 0.46)); A, S = 38.0, 100.0


def debris(r):
    C = Y.C; zd = Y.zd; f = lambda x, d, a, h: refine(cyl(1.7, 1.8, h, C["fun"], seg=20, caps=False), 1.6).S(1, 1, 0.55).R(math.pi / 2, 0, 0).R(0, a, 0).T(x, 0.75, zd(d))
    return [f(-17.0, 70, 0.9, 9.0), f(19.0, 96, 2.2, 8.0), tubes_(C).R(0.1, 0.8, 0.5).T(-15.0, 0.3, zd(88.0)), refine(cyl(0.36, 0.2, 18.0, C["grey"], seg=10), 3).R(math.pi / 2, 0, 0).R(0, 0.5, 0).T(16.0, 0.3, zd(52.0))]


def wreck():
    cut = broken_masts(L, (0, 66.0, 19.5), (66.0, 100, 13.5), (100, 170, 17.0)); T = Y.p["turrets"]
    return Y.lie([dict(name="hull_section", a=A + 8, b=S - 4, roll=-22.0, sink=1.8, lie=0, holes=[(60.0, 6.4, 6.0, 3.0, 4.0, 2.6), (86.0, -7.0, 5.0, 3.0, 4.0, 2.4)], rough=0.5, stump=cut), dict(name="bow_section", b=A, roll=80.0, sink=1.2, yaw=-34.0, to=(27.0, 6.0), lie=2, holes=[(24.0, 4.0, 5.0, 2.2, 4.0, 2.0)], rough=0.3, stump=cut),
                  dict(name="stern_section", a=S, roll=12.0, sink=2.4, yaw=26.0, to=(15.0, -13.0), lie=0, holes=[(134.0, -6.0, 6.0, 2.2, 3.0, 1.8)], rough=0.2, stump=cut, p=dict(turrets=T[:3] + [T[3] | dict(yaw=math.pi - 0.6), T[4] | dict(yaw=math.pi + 0.4)] + T[5:]))], seed=687, scraps=130, debris=debris, spread=(22.0, 12.0))


def sail(K): return Y.sail_(K)
