"""
The San José: whole as in 1708, or as her site off Cartagena de Indias. Used by Q5874775_san_jose.py. Author: Álvaro C. Chulvi (with AI assistance). CC BY 4.0.

No drawing of her survives: a Spanish ship of 64 guns with her published measures (71 cubits of length, 22 of beam) and the look of her time. The site after the films of the Colombian Navy: bronze guns with dolphins half sunk in the
mud, the timbers of the bottom, jars, porcelain and bottles. The real place is kept secret. How the pieces lie is approximate. A grave of nearly six hundred people: nothing of them is shown.
"""
import numpy as np

from hullkit import _q
from meshkit import box
from sailwarkit import Warship, Heap, pieces
from timberkit import colours, man_of_war, rig_out, floor_timbers, cobble, settle, mound, jars
from woodkit import Copies, anchor, P2
from yardkit import keep

L, B, MD, WL = 40.8, 12.6, 7.3, 4.8
NEW, OLD = colours((0.4, 0.34, 0.25), hull=(0.42, 0.28, 0.15), low=(0.72, 0.69, 0.58), upper=(0.5, 0.15, 0.1), trim=(0.86, 0.67, 0.22), red=(0.55, 0.12, 0.08))
Y = Warship(L, B, MD, WL, NEW, OLD, tiers=[(0, 8.2, MD + 2.15), (24.4, L, MD + 2.15), (33.4, L, MD + 4.3)], rows=[(5.75, list(np.arange(5.4, 38.6, 2.72)), 0.85, 0.78, 1.0), (8.05, list(np.arange(6.6, 38.0, 2.72)), 0.75, 0.7, 0.86), (10.15, [26.0, 28.4, 30.8, 33.2, 35.6], 0.55, 0.52, 0.6)], rail=1.1, stem=lambda y: 4.4 * np.clip(1 - np.asarray(y, float) / 8.4, 0, 1) ** 1.8,
            post=lambda y: 1.3 * np.clip(1 - np.asarray(y, float) / 7.4, 0, 1), sheer=(0.9, 1.8), bow=(12.0, 6.6, 0.9, 0.5), bowy=(1.2, 5.4), stern=(13.6, 10.4, 0.04, 0.64, 1.1, 0.8), sterny=(2.8, 6.6), bilge=3.4, full=(2.0, 3.9), tumble=(5.2, 13.6, 0.34), rise=(0.9, 1.0, 0.25), strake=0.42, wales=((4.6, 4.95), (6.6, 6.9), (8.9, 9.1)), wale=0.11)
C = Y.C


def livery(d, y):
    r = Y.r_of(d, y); w = np.any([(r > a) & (r < b) for a, b in Y.wales], 0); return np.where(w[:, None], C["wale"], np.where((r < WL - 0.2)[:, None], C["low"], np.where((r > MD + 1.9)[:, None], C["upper"], C["hull"])))


Y.livery = livery


def burgundy(u, v):
    """The raguly saltire of Burgundy, red on white."""
    a = (abs(u - v), abs(u + v - 1)); k = min(a); t = (u * 9) % 1; return (0.62, 0.1, 0.08) if k < (0.085 if t < 0.5 else 0.045) else (0.88, 0.86, 0.8)


def sail(K):
    from sailkit import cannon
    Y.mode(True); Q = pieces(Copies(L, lambda v: v, _q(0.0, 0)), C); Q.add("gun", cannon(2.6, 0.085, True), "metal"); P = man_of_war(Y, Q, stern=((8.7, 6), (11.0, 6)), out=0.8, lanterns=3, hatch=((11.0, 12.8, 0.95), (17.4, 20.0, 1.2), (22.0, 23.6, 0.9)), chan=((7.4, 18.6, 30.6), 8.75), gallery=(36.8, 8.2, 1.9, 2))
    M = [dict(d=7.2, top=14.4, tm=25.0, tg=31.4, yards=[(12.0, 7.8), (22.6, 5.4), (29.6, 3.4)], chan=8.75, foot=1.5, n=6, r=0.38, crow=1.25), dict(d=18.4, top=18.4, tm=30.4, tg=37.6, yards=[(15.6, 9.2), (27.6, 6.2), (35.6, 3.9)], chan=8.75, foot=3.6, n=7, r=0.45, crow=1.5), dict(d=30.8, top=12.4, tm=20.4, yards=[(11.2, 5.0), (18.6, 3.6)], crossjack=True, chan=9.0, n=5, r=0.3, crow=1.0, lateen=(8.6, 12.8, 9.8))]
    S, R, V = rig_out(Y, M, (3.8, Y.top(3) + 0.1, 14.0, 0.5, 4.7, []), burgundy, ens=(6.0, 3.2)); m = keep(P); print("sailing", len(m.f)); return [("main", m, "wood"), ("rig", keep(S), "rope"), ("rigging", keep(R), "rope"), ("sails", keep(V), "cloth")], Q.list("fit_")


def wreck():
    Y.mode(False); r = np.random.default_rng(1708); Q = jars(pieces(Copies(L, lambda v: v, _q(0.0, 0)), C), C); cobble(Q)
    h = keep(floor_timbers(Y, 5.0, 31.0, 2.5, 71, gap=0.16)).R(0, 0, 0.12).T(0.0, -0.5, 0.0); mud = (0.46, 0.42, 0.34); M = [mound(-1.0, 8.2, 2.4, 3.4, 0.55, 0.4, 24, 8, (0.38, 0.36, 0.31)), mound(0.9, -6.6, 2.2, 3.6, 0.5, -0.3, 24, 9, (0.38, 0.36, 0.31))]
    H = Heap(-28, 28, -40, 40, 0.13); H.under(h); [H.under(m) for m in M]; A = [anchor(4.4, C["iron"], C["rib"], s).R(P2 - 0.07, 0, 0).R(0, a, 0).T(x, 0.24, z) for x, z, a, s in ((8.6, 17.0, 0.6, False), (-9.4, 13.6, 2.2, True))]; [H.under(m) for m in A]
    n = 0
    for i in range(400):
        if n >= 38: break
        u = r.random() < 0.72; n += H.drop(Q, "gun", r.normal(0, 3.6) if u else r.normal(0, 9), r.normal(0, 8.5) if u else r.normal(0, 15), r.uniform(0, 6.28), r.choice([0.72, 0.92, 1.12]), 0.35, 0.16)
    for k, m, sx, sz, s0, s1 in (("amphora", 120, 4.4, 9.0, 0.8, 1.2), ("bowl", 170, 2.6, 4.0, 0.9, 1.6), ("bottle", 60, 4.0, 7.0, 0.9, 1.3), ("stone", 300, 3.6, 8.0, 0.5, 1.1), ("ball", 60, 4.0, 8.0, 1.0, 1.2)):
        for _ in range(m): x, z = (r.normal(-1.2, sx * 0.5), r.normal(8.0, sz * 0.4)) if k in ("bowl", "amphora") and r.random() < 0.6 else (r.normal(0, sx), r.normal(0, sz)); H.drop(Q, k, x, z, r.uniform(0, 6), r.uniform(s0, s1), 1.2, {"stone": 0.2, "amphora": 0.16, "ball": 0.1}.get(k, 0.05))
    for k, m in dict(plank0=30, plank1=26, plank2=12, beam0=14, frame=22, knee=14, carriage=5).items():
        for _ in range(m): H.drop(Q, k, r.normal(0, 6.5), r.normal(0, 12), r.uniform(0, 6), r.uniform(0.65, 1.0), 0.4, 0.12)
    settle(H, Q, [h, *M, *A], ["gun", "beam0", "beam1", "frame", "knee", "plank2", "plank1", "plank0", "carriage", "stone", "amphora", "bottle", "bowl", "ball"]); print("lift", 0.0); return [("hull_section", h)], [("ballast", keep(M), "artefact"), ("anchors", keep(A), "artefact")], (), Q.list("loose_")
