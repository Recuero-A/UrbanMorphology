"""Milestone 21, exploratory prototype (KAIST only; no claim, nothing here feeds a decision): town STRUCTURE for the
whole-town generator. The M20 whole-town sampler with the H3 density gate builds many small, wiggly, disconnected
fragments (one independent start per 512 m window, no hierarchy). This prototype adds, as a sampler mixin placed in
front of the M20 bases (the H3 gate is the template), and as post-processing:

  A  grow only from the network: the window start head is not used; after the first seed (or the arterials) every new
     start is a BRANCH POINT, an existing degree-2 street node that is re-opened (queued with its street as heading,
     the M10 "start on a given network" convention), chosen outward from the centre, at least ``branch_gap`` m from
     any junction or other branch point and only where the H3 density at the node is below ``room`` x its threshold.
     Connected by construction (one component, plus the arterials when they are disconnected).
  B  minimum spacing: an extension whose end lies within ``spacing`` m of a street that is NOT local to its start
     (network distance from the start node > LOCAL_M) is snapped onto that street as a T-junction when the junction
     angle is >= SNAP_DEG and the face rule passes, else infeasible; a closure (merge, T-junction, crossing) inside one
     component that closes a face smaller than ``face_min`` m2 (shortest-path cycle) is infeasible.
  C  arterials first, as a fixed given network (GenState.add_given, the M16 anchor mechanism): "real" = the real OSM
     major roads of the KAIST record (classes 0-1: motorway / trunk / primary / secondary / tertiary + links), "proc" =
     procedural arterials from terrain only (a centre on flat land, grade-aware least-cost routes to the domain edges
     and to distant flat areas, plus ring links).
  D  straightening: displacement temperature ``temp`` (M20: 0.5), a soft turn penalty on continuation steps
     (``turn_lam`` x (turn / 30 deg)^2 for turns < 60 deg), and Douglas-Peucker ``dp_m`` on degree-2 chains after.
  E  clean-up: fragments < ``min_frag`` m are dropped; the other components are joined to the largest one by H1's
     grade-aware router (m20_hybrid.route + shape + commit_stretch), component to component.
  F  the H3 gate with the real train-H rho_c, kappa (1.25), optionally x a radial factor (1 inside ``fall_r0``, falling
     linearly to ``fall_min`` at ``fall_r1`` from the centre).
  then optionally H1 + H2 (m20_devlook.run_compact, as the M20 hybrid).

    python scripts/m21_structure.py arterials            procedural + real arterials -> data/processed/m21/arterials_*.pkl
    python scripts/m21_structure.py run --config NAME --seed S [--rounds N]
    python scripts/m21_structure.py real                 the real network's metrics
    python scripts/m21_structure.py table                metrics table of every finished run

Writes only under data/processed/m21/ (and outputs/m21/ for figures). One process, nice 10, torch 1 thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import heapq
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

OUT = ROOT / "data" / "processed" / "m21" / "structure"
FIGS = ROOT / "outputs" / "m21" / "figures"
RHO = ROOT / "data" / "processed" / "m20" / "h3" / "rho_c_trainh.json"
M20_GATE = ROOT / "data" / "processed" / "m20" / "h3" / "kaist_fit_k1.25" / "J_delta-none" / "KAIST"
SID, SPLIT, DELTA = "KAIST", "kaist", "none"
NEG_INF = -math.inf
EXT = ("new_node", "struct_new")
CLOSE = ("merge_node", "t_junction", "crossing_split", "crossing_endpoint")
LOCAL_M = 80.0          # B: a street within this network distance of the step's start is "local" (not a neighbour)
SNAP_DEG = 45.0         # B: least junction angle of a snapped T-junction
SNAP_MAX = 60.0         # B: longest snapped step
GRID_M = 450.0         # C-proc: collector lattice spacing on flat land
FACE_CUT = 600.0        # B: shortest-path search radius for the face rule (a longer cycle is a large face)

BASE = {"gate": True, "kappa": 1.25, "falloff": False, "fall_r0": 500.0, "fall_r1": 1900.0, "fall_min": 0.45,
        "grow": False, "branch_gap": 60.0, "dead_tries": 2, "branch_cls": 9, "prune_m": 0.0, "jmin": 0.0, "room": 0.85, "branch_d0": 900.0, "max_rounds": 60000,
        "spacing": 0.0, "snap": True, "face_min": 0.0,
        "temp": 0.5, "turn_lam": 0.0, "dp_m": 0.0,
        "clean": False, "min_frag": 200.0, "connect_max": 400.0,
        "art": None, "hybrid": False}
CONFIGS = {
    "A": {"grow": True},
    "AB": {"grow": True, "spacing": 30.0, "face_min": 1500.0},
    "ABD": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0},
    "ABDE": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0,
             "clean": True},
    "ABDEF": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0,
              "clean": True, "branch_cls": 2, "prune_m": 60.0, "falloff": True},
    "CrealF": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0,
               "clean": True, "branch_cls": 2, "prune_m": 60.0, "falloff": True, "art": "real"},
    "CprocF": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0,
               "clean": True, "branch_cls": 2, "prune_m": 60.0, "falloff": True, "art": "proc"},
    "Creal": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0,
              "clean": True, "art": "real"},
    "Cproc": {"grow": True, "spacing": 30.0, "face_min": 1500.0, "temp": 0.3, "turn_lam": 1.0, "dp_m": 4.0,
              "clean": True, "art": "proc"},
}


def cfg_of(name: str, extra: dict | None = None) -> dict:
    base = name.split("+")[0]
    c = {**BASE, **CONFIGS[base]}
    for tok in name.split("+")[1:]:                       # suffixes: +F (falloff), +H (hybrid), +k1.6, +sp40, +t0.2 ...
        if tok == "F":
            c["falloff"] = True
        elif tok == "H":
            c["hybrid"] = True
        elif tok.startswith("k"):
            c["kappa"] = float(tok[1:])
        elif tok.startswith("sp"):
            c["spacing"] = float(tok[2:])
        elif tok.startswith("fa"):
            c["face_min"] = float(tok[2:])
        elif tok == "tc":
            c["turn_mode"] = "cont"
        elif tok.startswith("tl"):
            c["turn_lam"] = float(tok[2:])
        elif tok.startswith("dp"):
            c["dp_m"] = float(tok[2:])
        elif tok.startswith("t"):
            c["temp"] = float(tok[1:])
        elif tok.startswith("j"):
            c["jmin"] = float(tok[1:])
        elif tok.startswith("pr"):
            c["prune_m"] = float(tok[2:])
        elif tok == "ca":
            c["centre_art"] = True
        elif tok.startswith("bt"):
            c["br_tries"] = int(tok[2:])
        elif tok.startswith("dt"):
            c["dead_tries"] = int(tok[2:])
        elif tok.startswith("bd"):
            c["branch_d0"] = float(tok[2:])
        elif tok.startswith("ch"):
            c["chaikin"] = int(tok[2:])
        elif tok.startswith("bc"):
            c["branch_cls"] = int(tok[2:])
        elif tok.startswith("g"):
            c["branch_gap"] = float(tok[1:])
        elif tok.startswith("r"):
            c["room"] = float(tok[1:])
        else:
            raise SystemExit(f"unknown config token {tok}")
    c.update(extra or {})
    c["name"] = name
    return c


# ---------------------------------------------------------------- io
def put_pkl(f: Path, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL), 3))
    tmp.replace(f)


def get_pkl(f: Path):
    return pickle.loads(gzip.decompress(Path(f).read_bytes()))


def guard_out(p: Path):
    if not str(Path(p).resolve()).startswith(str((ROOT / "data" / "processed" / "m21").resolve())):
        raise SystemExit(f"refused: {p}")


def devlook():
    from m20_h3 import devlook as dv
    return dv()


def load_real():
    import m20_towns as MT
    from m20_kaist_wholetown import kaist_paths
    return MT.load_town(SID, kaist_paths())


# ---------------------------------------------------------------- terrain on an 8 m grid (arterials)
def grid8(real, res: float = 8.0):
    from scipy import ndimage
    t32 = real["terrain32"]
    L = float(real["L"])
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    xs = np.arange(0, L, res) + res / 2
    ys = L - (np.arange(0, L, res) + res / 2)
    RR, CC = np.meshgrid((t32["y1"] - ys) / t32["res"] - 0.5, (xs - t32["x0"]) / t32["res"] - 0.5, indexing="ij")
    z = ndimage.map_coordinates(Z, [RR, CC], order=3, mode="nearest")
    wat = ndimage.map_coordinates(np.asarray(t32["water"], float), [RR, CC], order=0, mode="nearest") > 0.5
    return z, wat, xs, ys


def slope32(real):
    t32 = real["terrain32"]
    s = np.asarray(t32["slope_pct"], float)
    return s, np.isfinite(s) & ~np.asarray(t32["water"], bool)       # (t32["land"] is the unit's land only)


def town_centre(real) -> np.ndarray:
    """Terrain-only town centre: the 32 m pixel maximising (share of buildable land, slope < 8 %, within 400 m) x
    exp(-(d / 1500 m)^2), d = distance to the domain centre."""
    from scipy import ndimage
    t32 = real["terrain32"]
    L = float(real["L"])
    s, land = slope32(real)
    b = (np.nan_to_num(s, nan=99) < 8.0) & land
    r = int(round(400 / t32["res"]))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = (xx ** 2 + yy ** 2 <= r * r).astype(float)
    frac = ndimage.convolve(b.astype(float), k / k.sum(), mode="constant")
    H, W = s.shape
    X = t32["x0"] + (np.arange(W) + 0.5) * t32["res"]
    Y = t32["y1"] - (np.arange(H) + 0.5) * t32["res"]
    XX, YY = np.meshgrid(X, Y)
    inside = (XX > 200) & (XX < L - 200) & (YY > 200) & (YY < L - 200)
    sc = frac * np.exp(-((XX - L / 2) ** 2 + (YY - L / 2) ** 2) / 1500 ** 2) * inside * b
    i = int(np.argmax(sc))
    return np.array([XX.ravel()[i], YY.ravel()[i]])


# ---------------------------------------------------------------- C-proc: procedural arterials
NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def grid_graph(z, wat, res, cap, mult=None, g0=0.08, water_x=6.0):
    from scipy.sparse import coo_matrix
    H, W = z.shape
    idx = np.arange(H * W).reshape(H, W)
    I, J, C = [], [], []
    m_ = np.ones((H, W)) if mult is None else mult
    for dr, dc in NB8:
        ra, rb = max(0, -dr), H - max(0, dr)
        ca, cb = max(0, -dc), W - max(0, dc)
        A = (slice(ra, rb), slice(ca, cb))
        B = (slice(ra + dr, rb + dr), slice(ca + dc, cb + dc))
        Ls = res * math.hypot(dr, dc)
        g = np.abs(z[B] - z[A]) / Ls
        ok = g <= cap
        w = Ls * (1 + (g / g0) ** 2) * np.maximum(m_[A], m_[B]) * np.where(wat[A] | wat[B], water_x, 1.0)
        I.append(idx[A][ok])
        J.append(idx[B][ok])
        C.append(w[ok])
    I, J, C = map(np.concatenate, (I, J, C))
    return coo_matrix((C, (I, J)), shape=(H * W, H * W)).tocsr()


def cell_of(p, xs, ys, res):
    c = int(np.clip(round((p[0] - xs[0]) / res), 0, len(xs) - 1))
    r = int(np.clip(round((ys[0] - p[1]) / res), 0, len(ys) - 1))
    return r, c


def path_cells(pred, src, dst):
    out, x = [], dst
    while x != src and x >= 0:
        out.append(x)
        x = pred[x]
    if x < 0:
        return None
    out.append(src)
    return out[::-1]


def arterials_proc(real, seed: int = 0, res: float = 8.0, cap: float = 0.12) -> dict:
    """Procedural arterials from the terrain only (no street data). Returns {"graph": RoadGraph, "centre", "routes"}."""
    from scipy import ndimage
    from scipy.sparse.csgraph import dijkstra
    rng = np.random.default_rng(1000 + seed)
    z, wat, xs, ys = grid8(real, res)
    H, W = z.shape
    L = float(real["L"])
    c0 = town_centre(real)
    rc0 = cell_of(c0, xs, ys, res)
    s0 = rc0[0] * W + rc0[1]
    XX, YY = np.meshgrid(xs, ys)
    G = grid_graph(z, wat, res, cap)
    D, pred = dijkstra(G, indices=s0, return_predecessors=True)
    D = D.reshape(H, W)
    # exits: per 45 deg sector, the cheapest boundary cell
    bd = np.zeros((H, W), bool)
    bd[0, :] = bd[-1, :] = bd[:, 0] = bd[:, -1] = True
    ang = np.degrees(np.arctan2(YY - c0[1], XX - c0[0])) % 360
    off = rng.uniform(0, 45)
    exits = []
    for k in range(8):
        a0 = (off + 45 * k) % 360
        m = bd & (((ang - a0 + 180) % 360 - 180) ** 2 <= 22.5 ** 2) & np.isfinite(D)
        if not m.any():
            continue
        eu = np.hypot(XX - c0[0], YY - c0[1])
        rel = np.where(m, D / np.maximum(eu, 1), np.inf)
        j = int(np.argmin(rel))
        if rel.ravel()[j] < 4.0:
            exits.append((j // W, j % W))
    ex2 = []                                              # exits closer than 700 m to a kept one are dropped
    for e in sorted(exits, key=lambda e: D[e]):
        p = np.array([xs[e[1]], ys[e[0]]])
        if all(np.hypot(*(p - np.array([xs[f[1]], ys[f[0]]]))) > 700 for f in ex2):
            ex2.append(e)
    # sub-centres: flat blobs >= 15 ha at >= 800 m
    s32, land = slope32(real)
    t32 = real["terrain32"]
    b = (np.nan_to_num(s32, nan=99) < 8.0) & land
    frac = ndimage.uniform_filter(b.astype(float), 7)
    X32 = t32["x0"] + (np.arange(s32.shape[1]) + 0.5) * t32["res"]
    Y32 = t32["y1"] - (np.arange(s32.shape[0]) + 0.5) * t32["res"]
    XX32, YY32 = np.meshgrid(X32, Y32)
    good = ((frac > 0.6) & (XX32 > 250) & (XX32 < L - 250) & (YY32 > 250) & (YY32 < L - 250)
            & (np.hypot(XX32 - c0[0], YY32 - c0[1]) < 1700))
    gp = np.c_[XX32[good], YY32[good]]
    subs = []                                             # farthest-point sampling of flat land, >= 900 m apart
    while len(subs) < 5 and len(gp):
        ref = np.vstack([c0[None]] + [p[None] for p in subs])
        dmin = np.min(np.hypot(gp[:, None, 0] - ref[None, :, 0], gp[:, None, 1] - ref[None, :, 1]), 1)
        j = int(np.argmax(dmin))
        if dmin[j] < 900:
            break
        subs.append(gp[j])
    used = np.zeros((H, W), bool)
    cls_r = np.full((H, W), 9, int)
    routes = []

    def add_route(src_rc, dst_rc, cls, mult):
        Gm = grid_graph(z, wat, res, cap, mult)
        s_ = src_rc[0] * W + src_rc[1]
        d_ = dst_rc[0] * W + dst_rc[1]
        Dm, pm = dijkstra(Gm, indices=s_, return_predecessors=True)
        if not np.isfinite(Dm[d_]):
            return None
        cells = path_cells(pm, s_, d_)
        rr, cc = np.divmod(np.array(cells), W)
        used[rr, cc] = True
        cls_r[rr, cc] = np.minimum(cls_r[rr, cc], cls)
        P = np.c_[xs[cc], ys[rr]]
        routes.append({"cls": cls, "poly": P})
        return P

    reuse = lambda: np.where(used, 0.35, 1.0)
    radials = []
    for e in ex2:                                         # radials: centre -> exits (class 0)
        P = add_route(rc0, e, 0, reuse())
        if P is not None:
            radials.append(P)
    for p in subs:                                        # centre -> sub-centres (class 1), sharing trunks
        add_route(rc0, cell_of(p, xs, ys, res), 1, reuse())
    # ring links between angular neighbours at ~650 m from the centre (no reuse discount, the core x 3)
    core = np.where(np.hypot(XX - c0[0], YY - c0[1]) < 350, 3.0, 1.0)
    ring = []
    for P in radials:
        dd = np.hypot(*(P - c0).T)
        k = int(np.argmin(np.abs(dd - 650)))
        if abs(dd[k] - 650) < 250 and all(np.hypot(*(P[k] - x)) > 250 for x in ring):
            ring.append(P[k])
    ring.sort(key=lambda p: math.atan2(p[1] - c0[1], p[0] - c0[0]))
    for a, b_ in zip(ring, ring[1:] + ring[:1]):
        da = (math.degrees(math.atan2(b_[1] - c0[1], b_[0] - c0[0]) - math.atan2(a[1] - c0[1], a[0] - c0[0]))) % 360
        if len(ring) > 2 and da <= 130:
            add_route(cell_of(a, xs, ys, res), cell_of(b_, xs, ys, res), 1, core)
    # collector lattice on large flat areas: lines every GRID_M (orientation = the mean radial bearing mod 90),
    # each flat run (>= 300 m of slope < 6 % land) routed end to end (cap 8 %, reuse discount), class 1
    flat = ndimage.uniform_filter(((np.nan_to_num(s32, nan=99) < 6.0) & land).astype(float), 5) > 0.7
    if radials:
        th = np.array([math.atan2(*(P[min(len(P) - 1, 60)] - c0)[::-1]) for P in radials])
        th = math.atan2(np.sin(4 * th).mean(), np.cos(4 * th).mean()) / 4
    else:
        th = 0.0
    u_, v_ = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    flat8 = ndimage.map_coordinates(flat.astype(float), [(t32["y1"] - YY) / t32["res"] - 0.5,
                                                         (XX - t32["x0"]) / t32["res"] - 0.5], order=0) > 0.5
    lat = []
    for dirv, nv in ((u_, v_), (v_, u_)):
        for off in np.arange(-3000, 3000, GRID_M):
            base = c0 + nv * (off + GRID_M / 2)
            t = np.arange(-3000, 3000, 16.0)
            P = base[None] + t[:, None] * dirv[None]
            ins = (P[:, 0] > 30) & (P[:, 0] < L - 30) & (P[:, 1] > 30) & (P[:, 1] < L - 30)
            f_ = np.zeros(len(P), bool)
            rc = [cell_of(p, xs, ys, res) for p in P[ins]]
            f_[ins] = [flat8[r, c] for r, c in rc]
            m = np.r_[False, f_, False].astype(int)
            for a, b in zip(np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)):
                if (b - a) * 16.0 >= 300:
                    lat.append((P[a], P[b - 1]))
    gmult = lambda: np.where(used, 0.35, 1.0)
    for a, b in lat:
        Gm_ = grid_graph(z, wat, res, 0.08, gmult())
        s_, d_ = (lambda r: r[0] * W + r[1])(cell_of(a, xs, ys, res)), (lambda r: r[0] * W + r[1])(cell_of(b, xs, ys, res))
        Dm, pm = dijkstra(Gm_, indices=s_, return_predecessors=True)
        if not np.isfinite(Dm[d_]) or Dm[d_] > 2.5 * np.hypot(*(b - a)):
            continue
        cells = path_cells(pm, s_, d_)
        rr, cc = np.divmod(np.array(cells), W)
        used[rr, cc] = True
        cls_r[rr, cc] = np.minimum(cls_r[rr, cc], 1)
        routes.append({"cls": 1, "poly": np.c_[xs[cc], ys[rr]]})
    g = skeleton_graph(used, cls_r, xs, ys, res, L, spur_m=150.0)
    g, _ = drop_fragments(g, 800.0)
    return {"graph": g, "centre": c0, "routes": routes, "exits": [(xs[e[1]], ys[e[0]]) for e in ex2],
            "subs": [p.tolist() for p in subs], "ring": [p.tolist() for p in ring], "cap": cap, "res": res}


def skeleton_graph(used, cls_r, xs, ys, res, L, spur_m: float = 40.0):
    """Rasterised routes -> skeleton -> chains between junctions -> DP 6 m + Chaikin 2 -> nodes every <= 25 m."""
    import networkx as nx
    from scipy import ndimage
    from skimage.morphology import skeletonize
    import m20_hybrid as hy
    sk = skeletonize(ndimage.binary_dilation(used, iterations=1))
    rr, cc = np.nonzero(sk)
    G = nx.Graph()
    S = set(zip(rr.tolist(), cc.tolist()))
    for r, c in S:
        G.add_node((r, c))
        for dr, dc in NB8:
            q = (r + dr, c + dc)
            if q in S:
                if dr and dc and ((r + dr, c) in S or (r, c + dc) in S):
                    continue                              # a diagonal with an orthogonal detour: drop (no triangles)
                G.add_edge((r, c), q)
    for _ in range(3):                                    # prune short spurs
        rm = []
        for v in [v for v in G if G.degree(v) == 1]:
            chain, x, prev = [v], v, None
            while True:
                nb = [w for w in G[x] if w != prev]
                if len(nb) != 1 or G.degree(nb[0]) != 2:
                    if len(nb) == 1:
                        chain.append(nb[0])
                    break
                prev, x = x, nb[0]
                chain.append(x)
            if len(chain) * res < spur_m and G.degree(chain[-1]) >= 3:
                rm += chain[:-1]
        G.remove_nodes_from(rm)
    key = {v for v in G if G.degree(v) != 2}
    seen = set()
    chains = []
    for v in key:
        for w in G[v]:
            if (v, w) in seen:
                continue
            ch = [v, w]
            seen.add((v, w))
            seen.add((w, v))
            prev, x = v, w
            while x not in key:
                nxt = [y for y in G[x] if y != prev][0]
                seen.add((x, nxt))
                seen.add((nxt, x))
                prev, x = x, nxt
                ch.append(x)
            chains.append(ch)
    comps = [c for c in nx.connected_components(G) if not (set(c) & key)]       # pure loops
    for c in comps:
        c = list(c)
        v = c[0]
        ch, prev, x = [v], None, v
        while True:
            nxt = [y for y in G[x] if y != prev and (y not in ch or (y == v and len(ch) > 2))]
            if not nxt:
                break
            prev, x = x, nxt[0]
            ch.append(x)
            if x == v:
                break
        chains.append(ch)
    nodes, edges, cls = [], [], []
    nid = {}

    def node(p):
        k = (round(p[0], 2), round(p[1], 2))
        if k not in nid:
            nid[k] = len(nodes)
            nodes.append(p)
        return nid[k]
    for ch in chains:
        P = np.array([[xs[c], ys[r]] for r, c in ch], float)
        if len(P) < 2:
            continue
        D = hy.douglas_peucker(P, lambda A, B: True, 6.0)
        C = hy.chaikin(D, 2) if len(D) > 2 else D
        seg = np.hypot(*np.diff(C, axis=0).T)
        s_ = np.r_[0, np.cumsum(seg)]
        n = max(1, int(math.ceil(s_[-1] / 25.0)))
        t = np.linspace(0, s_[-1], n + 1)
        Q = np.c_[np.interp(t, s_, C[:, 0]), np.interp(t, s_, C[:, 1])]
        Q[0], Q[-1] = P[0], P[-1]
        Q = np.clip(Q, 0.5, L - 0.5)
        c_ = int(np.median([cls_r[r, c] for r, c in ch]))
        ids = [node(q) for q in Q]
        for a, b in zip(ids[:-1], ids[1:]):
            if a != b:
                edges.append((min(a, b), max(a, b)))
                cls.append(min(c_, 1))
    return roadgraph(np.array(nodes), np.array(edges), np.array(cls))


def roadgraph(nodes, edges, cls, levels=None, structs=None):
    from urbanmorph.graphs.road_graph import RoadGraph
    from urbanmorph.graphs.generate import is_border
    edges = np.asarray(edges, int).reshape(-1, 2)
    cls = np.asarray(cls, int)
    key, first = np.unique(np.sort(edges, 1), axis=0, return_index=True)
    first = np.sort(first)
    e = np.sort(edges[first], 1)
    kw = {"edge_class": cls[first]}
    if levels is not None:
        kw["edge_level"] = np.asarray(levels, int)[first]
    if structs is not None:
        kw["edge_struct"] = np.asarray(structs, int)[first]
    return RoadGraph(np.asarray(nodes, float), e, np.asarray(is_border(np.asarray(nodes, float), size=4096.0)), **kw)


def art_centre(g, L, r: float = 700.0) -> np.ndarray:
    """The 32 m grid point (>= 600 m from the domain edge) with the most main-road length within r."""
    import shapely
    S = shapely.linestrings(g.nodes[g.edges])
    tree = shapely.STRtree(S)
    best, bp = -1.0, None
    for x in np.arange(600, L - 600, 64.0):
        for y in np.arange(600, L - 600, 64.0):
            disc = shapely.Point(x, y).buffer(r, 16)
            idx = tree.query(disc)
            v = float(shapely.length(shapely.intersection(S[idx], disc)).sum()) if len(idx) else 0.0
            if v > best:
                best, bp = v, np.array([x, y])
    return bp


def arterials_real(real, step: float = 25.0):
    """The real OSM major roads of the record (vehicular classes 0-1 = motorway / trunk / primary / secondary /
    tertiary + links), densified to nodes every <= ``step`` m (levels / structures kept)."""
    g = real["vehicular"]["native"]
    c = np.asarray(g.classes())
    lv = np.asarray(g.levels()) if hasattr(g, "levels") else np.zeros(len(c), int)
    st = np.asarray(g.structs()) if hasattr(g, "structs") else np.zeros(len(c), int)
    keep = np.flatnonzero(c <= 1)
    nodes = [p for p in g.nodes]
    edges, cls, lvs, sts = [], [], [], []
    for k in keep:
        a, b = g.edges[k]
        A, B = g.nodes[a], g.nodes[b]
        n = max(1, int(math.ceil(np.hypot(*(B - A)) / step)))
        ids = [a]
        for j in range(1, n):
            nodes.append(A + (B - A) * j / n)
            ids.append(len(nodes) - 1)
        ids.append(b)
        for u, v in zip(ids[:-1], ids[1:]):
            edges.append((u, v))
            cls.append(c[k])
            lvs.append(lv[k])
            sts.append(st[k])
    nodes = np.array(nodes)
    used = np.unique(np.array(edges).ravel())
    remap = -np.ones(len(nodes), int)
    remap[used] = np.arange(len(used))
    return roadgraph(nodes[used], remap[np.array(edges)], cls, lvs, sts)


# ---------------------------------------------------------------- the sampler mixin
def seg_dist(q, A, B):
    d = B - A
    t = np.clip(((q - A) * d).sum(1) / np.maximum((d * d).sum(1), 1e-12), 0, 1)
    P = A + t[:, None] * d
    return np.hypot(*(P - q).T), P


def netdist(s, u, cutoff):
    """Bounded Dijkstra over the state's street graph: {node: (dist, pred)}."""
    nodes = s.nodes
    out = {u: (0.0, -1)}
    h = [(0.0, u)]
    while h:
        d, x = heapq.heappop(h)
        if d > out[x][0]:
            continue
        px = nodes[x]
        for y in s.adj[x]:
            nd = d + math.hypot(nodes[y][0] - px[0], nodes[y][1] - px[1])
            if nd <= cutoff and (y not in out or nd < out[y][0]):
                out[y] = (nd, x)
                heapq.heappush(h, (nd, y))
    return out


class Structure:
    """Mixin placed in front of the M20 sampler bases (after RoundLog). ``self.m21`` = the config dict (None = off)."""

    m21: dict | None = None
    centre = None
    rules_on = True

    # -- caches
    def _nd(self, s, u, cutoff):
        c = self.__dict__.setdefault("_nd_cache", {})
        k = (id(s), s.t, u, len(s.edges), s.n, cutoff)       # s.t: no stale entry after id reuse by resampling
        if k not in c:
            if len(c) > 4000:
                c.clear()
            c[k] = netdist(s, u, cutoff)
        return c[k]

    # -- A: starts only from the network
    def do_starts(self, need, gen, rng):
        o = self.m21
        if not o or not o.get("grow"):
            return super().do_starts(need, gen, rng)
        for i, p, s in need:
            d = s.__dict__
            if not any(len(a) for a in s.adj[:s.n]):     # no street yet: seed at (near) the centre
                k = d.get("_m21_seeds", 0)
                if k >= 8:
                    s.done = True
                    continue
                d["_m21_seeds"] = k + 1
                off = self._r.normal(0, 40.0 * k, 2) if k else np.zeros(2)
                s.ncomp += 1
                self.place_start(i, s, *(np.asarray(self.centre) + off))
                self.mech["m21_seed"] += 1
                continue
            v = self._branch(s)
            if v is None:
                s.done = True
                continue
            self.mech["m21_branch"] += 1

    def _branch(self, s):
        o = self.m21
        d = s.__dict__
        n = s.n
        tried = d.get("_m21_tried")
        if tried is None or len(tried) < len(s.nodes):
            t2 = np.zeros(len(s.nodes), np.int8)
            if tried is not None:
                t2[:len(tried)] = tried
            tried = d["_m21_tried"] = t2
        br = d.get("_m21_br")
        if br is None or len(br) < len(s.nodes):
            b2 = np.zeros(len(s.nodes), bool)
            if br is not None:
                b2[:len(br)] = br
            br = d["_m21_br"] = b2
        deg = np.fromiter((len(a) for a in s.adj), int, n)
        pos = s.nodes[:n]
        ok = (((deg == 2) & (tried[:n] < o.get("br_tries", 1))) | ((deg == 1) & (tried[:n] < o["dead_tries"]))) & ~s.border[:n]
        if s.raised_nodes:
            ok[list(x for x in s.raised_nodes if x < n)] = False
        cand = np.flatnonzero(ok)
        if not len(cand):
            return None
        dc = np.hypot(*(pos[cand] - self.centre).T)
        w = np.exp(-dc / o["branch_d0"])
        k = min(40, len(cand))
        pick = self._r.choice(len(cand), k, replace=False, p=w / w.sum())
        gap = o["branch_gap"]
        g = self.h3
        for j in pick:
            v = int(cand[j])
            tried[v] += 1
            q = pos[v]
            if g is not None and g.field is not None and g.field.class_at(q) > o["branch_cls"]:
                tried[v] = 9                              # no branch / re-opened dead end on steep land
                continue
            if deg[v] == 2:                               # a branch: away from junctions and other branch points
                idx = s._ix_nodes_in(q[0] - gap, q[1] - gap, q[0] + gap, q[1] + gap)
                idx = idx[(np.hypot(*(s.nodes[idx] - q).T) < gap) & (idx != v)]
                if len(idx) and ((deg[idx[idx < n]] >= 3).any() or br[idx].any()):
                    tried[v] = 9
                    continue
            if g is not None and g.active and math.isfinite(g.kappa):
                x = g.quantities(s, v, q)
                if x["land_km2"] > 0 and x["density"] > o["room"] * x["thr"]:
                    tried[v] = 9
                    continue
            br[v] = deg[v] == 2
            nb = sorted(s.adj[v])
            w_ = nb[int(self._r.integers(len(nb)))]
            s.parent[v] = w_                              # heading along the street (M10 given-network start)
            s.reached.add(v)
            s.queue.append(v)
            return v
        return -1                                         # nothing this round; try again

    # -- B, D: commit rules
    def evaluate_candidate(self, i, s, u, dd, cls, st):
        o, st, lw, reason = super().evaluate_candidate(i, s, u, dd, cls, st)
        c = self.m21
        if not c or not self.rules_on or reason:
            return o, st, lw, reason
        k = o["kind"]
        if c["jmin"] > 0 and len(s.adj[u]) >= 2 and k != "dropped":     # u would become a junction
            from urbanmorph.graphs.junction_reuse import nearest_junction
            if nearest_junction(s, s.nodes[u], c["jmin"], exclude=(u,)) is not None:
                self.mech["m21_jmin"] += 1
                return o, st, NEG_INF, "jmin"
        if k in EXT and c["spacing"] > 0:
            hit = self._near_far(s, u, o["q"], c["spacing"])
            if hit is not None:
                if c["snap"]:
                    r = self._snap(i, s, u, hit, cls)
                    if r is not None:
                        self.mech["m21_snap"] += 1
                        return r
                self.mech["m21_spacing"] += 1
                return o, st, NEG_INF, "spacing"
        if k in CLOSE and c["face_min"] > 0 and self._small_face(s, u, o):
            self.mech["m21_face"] += 1
            return o, st, NEG_INF, "small_face"
        if k in EXT and c["turn_lam"] > 0 and s.parent[u] >= 0:
            a = s.nodes[u] - s.nodes[s.parent[u]]
            b = o["q"] - s.nodes[u]
            na, nb = math.hypot(*a), math.hypot(*b)
            if na > 0 and nb > 0:
                t = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b) / (na * nb)))))
                if c.get("turn_mode", "lt60") == "cont":
                    if len(s.adj[u]) == 1:                # a continuation (u is the street's open end): any turn
                        lw = lw - c["turn_lam"] * min((t / 30.0) ** 2, c.get("turn_cap", 4.0))
                elif t < 60:
                    lw = lw - c["turn_lam"] * (t / 30.0) ** 2
        return o, st, lw, reason

    def _near_far(self, s, u, q, R):
        idx = s._ix_live_in(q[0] - R, q[1] - R, q[0] + R, q[1] + R)
        if not len(idx):
            return None
        e = s._ix_edges()[0][idx, :2]
        dist, P = seg_dist(np.asarray(q, float), s.nodes[e[:, 0]], s.nodes[e[:, 1]])
        m = np.flatnonzero(dist < R)
        if not len(m):
            return None
        loc = self._nd(s, u, LOCAL_M)
        for j in m[np.argsort(dist[m])]:
            a, b = int(e[j, 0]), int(e[j, 1])
            if a in loc or b in loc:
                continue
            return a, b, P[j], float(dist[j])
        return None

    def _snap(self, i, s, u, hit, cls):
        a, b, p, _ = hit
        U = s.nodes[u]
        v = p - U
        L = math.hypot(*v)
        if L < 1.0 or L > SNAP_MAX:
            return None
        e = s.nodes[b] - s.nodes[a]
        cosang = abs(float(v @ e)) / (L * max(math.hypot(*e), 1e-9))
        if math.degrees(math.acos(min(1.0, cosang))) < SNAP_DEG:
            return None
        dd = v * (L + 1.5) / L
        o, st, lw, reason = super().evaluate_candidate(i, s, u, dd, cls, 0)
        if reason or o["kind"] not in CLOSE:
            return None
        if self.m21["face_min"] > 0 and self._small_face(s, u, o):
            return None
        return o, st, lw, reason

    def _small_face(self, s, u, o):
        from urbanmorph.graphs.density_gate import _find, _uf
        k = o["kind"]
        tg = [o["v"]] if k in ("merge_node", "crossing_endpoint") else list(o["edge"])
        par = _uf(s)
        if _find(par, u) != _find(par, tg[0]):
            return False
        q = np.asarray(o["q"], float)
        nd = self._nd(s, u, FACE_CUT)
        best = None
        for t in tg:
            if t in nd:
                tot = nd[t][0] + math.hypot(*(q - s.nodes[t]))
                if best is None or tot < best[0]:
                    best = (tot, t)
        if best is None:
            return False
        path, x = [], best[1]
        while x != -1:
            path.append(x)
            x = nd[x][1]
        P = np.vstack([s.nodes[path[::-1]], q[None]])
        area = 0.5 * abs(float(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1))))
        return area < self.m21["face_min"]


def radial_gate(gate, centre, r0, r1, fmin):
    """H3's Gate with the threshold x f(|q - centre|): 1 inside r0, linear to fmin at r1, fmin beyond."""
    base_q = gate.quantities

    def quantities(s, u, q):
        x = base_q(s, u, q)
        r = float(np.hypot(*(np.asarray(q, float) - centre)))
        f = 1.0 if r <= r0 else max(fmin, 1.0 - (1.0 - fmin) * (r - r0) / (r1 - r0))
        x["thr"] *= f
        return x
    gate.quantities = quantities
    return gate


def build_sampler(c: dict, seed: int, real, centre, anchor):
    """m20_devlook.a0_sampler's construction with Structure in front (and the anchor = arterials)."""
    import torch
    from dataclasses import replace
    DL = devlook()
    from m16_kaist_all import AnchoredGlobalNet
    from m19_arms import Arm
    from m20_towns import TownSite
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.density_gate import DensityGate
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    torch.set_num_threads(1)
    P = DL.paths(SPLIT)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method(DL.METHOD)
    model, names, norm, _ = load_backbone(DL.BB, "cpu")
    over = DL.a0_params(DELTA)
    cfg = net_preset(m.preset, **{**m.overrides, **over})
    cfg = replace(cfg, temperature=float(c["temp"]), junction_min_m=float(c["jmin"]))
    site = TownSite(SID, P)
    big = site.domain()

    class S_(DL.RoundLog, Structure, DensityGate, Arm, AnchoredGlobalNet):
        pass
    sm = S_(model, {**big, "site": f"{site.cfg['id']}_{DL.METHOD}"}, site.L, names, norm, pots, cfg)
    sm.anchor = anchor
    sm._arm_init("A0", seed)
    sm.voc_log = None
    sm.m21 = c
    sm.centre = np.asarray(centre, float)
    if c["gate"]:
        sm.h3 = DL.make_gate({"kappa": c["kappa"], "rho": str(RHO), "field": "t32"}, SID, P, site, big)
        if c["falloff"]:
            radial_gate(sm.h3, sm.centre, c["fall_r0"], c["fall_r1"], c["fall_min"])
    return sm, site


# ---------------------------------------------------------------- post-processing
def graph_of_state(s):
    g = s.graph(with_class=True)
    return g


def components(nodes, edges):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(nodes)
    if not len(edges):
        return 0, np.arange(n)
    E = np.asarray(edges)
    k, lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)), directed=False)
    return k, lab


def drop_fragments(g, min_m):
    L = np.hypot(*(g.nodes[g.edges[:, 0]] - g.nodes[g.edges[:, 1]]).T)
    _, lab = components(g.nodes, g.edges)
    clen = np.bincount(lab[g.edges[:, 0]], weights=L, minlength=len(g.nodes))
    keep = clen[lab[g.edges[:, 0]]] >= min_m
    return sub_edges(g, keep), int((clen[np.unique(lab[g.edges[:, 0]])] < min_m).sum())


def sub_edges(g, keep):
    from urbanmorph.graphs.road_graph import RoadGraph
    E = g.edges[keep]
    used = np.unique(E.ravel()) if len(E) else np.zeros(0, int)
    remap = -np.ones(len(g.nodes), int)
    remap[used] = np.arange(len(used))
    meta = {k: (np.asarray(v)[keep] if v is not None else None) for k, v in g._meta().items()}
    return RoadGraph(g.nodes[used], remap[E].reshape(-1, 2), g.border[used], **meta)


def prune_spurs(g, min_m, iters=2):
    """Remove dead-end chains (degree-1 node .. first junction) shorter than ``min_m``; ``iters`` passes."""
    tot = 0
    for _ in range(iters):
        n = len(g.nodes)
        adj = [[] for _ in range(n)]
        for k, (a, b) in enumerate(g.edges):
            adj[a].append((b, k))
            adj[b].append((a, k))
        drop = np.zeros(len(g.edges), bool)
        for v in range(n):
            if len(adj[v]) != 1:
                continue
            ks, x, prev, Ls = [], v, -1, 0.0
            while True:
                nxt = [(y, k) for y, k in adj[x] if y != prev]
                if len(adj[x]) > 2 or not nxt or (len(adj[x]) == 1 and x != v):
                    break
                y, k = nxt[0]
                ks.append(k)
                Ls += float(np.hypot(*(g.nodes[y] - g.nodes[x])))
                prev, x = x, y
                if len(adj[x]) != 2:
                    break
            if len(adj[x]) >= 3 and Ls < min_m:
                drop[ks] = True
        if not drop.any():
            break
        tot += int(drop.sum())
        g = sub_edges(g, ~drop)
    return g, tot


def simplify_chains(g, tol, fixed=None, zf=None, gmax=0.12):
    """Douglas-Peucker ``tol`` m on every degree-2 chain (junctions, dead ends and ``fixed`` nodes kept); the class of
    a chain is its first edge's."""
    import m20_hybrid as hy
    n = len(g.nodes)
    adj = [[] for _ in range(n)]
    cl = np.asarray(g.classes())
    st = np.asarray(g.structs()) if hasattr(g, "structs") else np.zeros(len(g.edges), int)
    for k, (a, b) in enumerate(g.edges):
        adj[a].append((b, k))
        adj[b].append((a, k))
    fixed = set() if fixed is None else set(fixed)
    key = {v for v in range(n) if len(adj[v]) != 2 or v in fixed}
    used = np.zeros(len(g.edges), bool)
    edges, cls, sts = [], [], []
    for v in sorted(key):
        for w, k in adj[v]:
            if used[k]:
                continue
            ch, ks = [v, w], [k]
            used[k] = True
            prev, x = v, w
            while x not in key:
                nxt = [(y, kk) for y, kk in adj[x] if kk != ks[-1]]
                if not nxt:
                    break
                y, kk = nxt[0]
                used[kk] = True
                ks.append(kk)
                ch.append(y)
                prev, x = x, y
            if st[ks].any():                              # bridges / tunnels unchanged
                for kk in ks:
                    edges.append(tuple(g.edges[kk]))
                    cls.append(cl[kk])
                    sts.append(st[kk])
                continue
            P = g.nodes[ch]
            if tol > 0 and len(P) > 2:
                if zf is None:
                    ok_ = lambda A, B: True
                else:
                    zz = zf(P[:, 0], P[:, 1])
                    gr0 = float(np.max(np.abs(np.diff(zz)) / np.maximum(np.hypot(*np.diff(P, axis=0).T), 1e-6)))
                    lim = max(gmax, gr0)

                    def ok_(A, B, lim=lim):           # a chord may not be steeper than the chain's own steepest edge
                        t = np.linspace(0, 1, max(2, int(np.hypot(*(B - A)) // 10) + 2))
                        Q = A + t[:, None] * (B - A)
                        z_ = zf(Q[:, 0], Q[:, 1])
                        return float(np.max(np.abs(np.diff(z_)) / max(np.hypot(*(B - A)) / (len(t) - 1), 1e-6))) <= lim + 1e-9
                D = hy.douglas_peucker(P, ok_, tol)
                keep_idx = [int(np.argmin(np.hypot(*(P - d).T))) for d in D]
                keep_idx = sorted(set(keep_idx) | {0, len(P) - 1})
                ch = [ch[j] for j in keep_idx]
            for a, b in zip(ch[:-1], ch[1:]):
                if a != b:
                    edges.append((a, b))
                    cls.append(cl[ks[0]])
                    sts.append(0)
    for k in np.flatnonzero(~used):                       # pure loops without a key node
        edges.append(tuple(g.edges[k]))
        cls.append(cl[k])
        sts.append(st[k])
    E = np.array(edges, int).reshape(-1, 2)
    used_n = np.unique(E.ravel())
    remap = -np.ones(n, int)
    remap[used_n] = np.arange(len(used_n))
    return roadgraph(g.nodes[used_n], remap[E], np.array(cls), structs=np.array(sts))


def state_from_graph(g, L, given=None):
    """A fresh GenState holding graph ``g`` (nodes not queued)."""
    from urbanmorph.graphs.generate import GenState
    s = GenState(size=L, max_nodes=len(g.nodes) + 20000)
    ids = [s.add_node(p, push=False) for p in g.nodes]
    st = np.asarray(g.structs()) if hasattr(g, "structs") else np.zeros(len(g.edges), int)
    for (a, b), c, x in zip(g.edges, g.classes(), st):
        s.connect(ids[a], ids[b], int(c))
        if x in (1, 2):
            s.raised[(min(ids[a], ids[b]), max(ids[a], ids[b]))] = (1, int(x))
    s.queue.clear()
    return s


def connect_components(s, T, evaluate, L, max_m=400.0, log=None):
    """E: join every component to the largest one by H1's router (m20_hybrid.route, shape, commit_stretch), largest
    remaining component first; each tries its 4 closest (own node, other node) pairs within ``max_m``."""
    import m20_hybrid as hy
    from scipy.spatial import cKDTree
    log = Counter() if log is None else log
    st = hy.State.start(s)
    geo = hy.Geo(T, hy.Params())
    segs = []
    for it in range(400):
        g = st.s.graph()
        n = st.s.n
        E = st.s.live_edges()
        k, lab = components(st.s.nodes[:n], E)
        used = np.zeros(n, bool)
        used[np.unique(E.ravel())] = True
        Ls = np.hypot(*(st.s.nodes[E[:, 0]] - st.s.nodes[E[:, 1]]).T)
        clen = np.bincount(lab[E[:, 0]], weights=Ls, minlength=n)
        comps = [c for c in np.argsort(-clen) if clen[c] > 0]
        if len(comps) <= 1:
            break
        main = comps[0]
        tried = log.setdefault("_tried", set()) if False else None
        done_any = False
        for c in comps[1:]:
            if (int(c), int(clen[c])) in log.get("_skip", set()):
                continue
            mine = np.flatnonzero((lab == c) & used)
            other = np.flatnonzero((lab != c) & used)
            tree = cKDTree(st.s.nodes[other])
            d, j = tree.query(st.s.nodes[mine], k=1)
            order = np.argsort(d)
            ok = False
            seen_t = set()
            for oi in order[:12]:
                if d[oi] > max_m:
                    break
                a, b = int(mine[oi]), int(other[j[oi]])
                if b in seen_t:
                    continue
                seen_t.add(b)
                if len(seen_t) > 4:
                    break
                net = hy.Net.of(st.s, st.kinds)
                R = hy.route(T, st.s.nodes[a], st.s.nodes[b], L, net)
                log["routes"] += 1
                if R is None or R["length"] > 2.5 * max(float(d[oi]), 30.0) + 60:
                    log["route_fail"] += 1
                    continue
                sh, info, _ = hy.shape(geo, R["poly"], net)
                if sh is None:
                    sh = R["poly"]
                    log["unshaped"] += 1
                seg = []
                rules = getattr(evaluate, "sampler", None)
                done, added, tip = st.commit_stretch(a, sh, evaluate, log, net, seg)
                segs += seg
                log["m_added"] += added
                if done:
                    log["joined"] += 1
                    ok = True
                    break
                log["partial"] += 1
            if ok:
                done_any = True
                break                                     # recompute components
            log.setdefault("_skip", set()).add((int(c), int(clen[c])))
        if not done_any:
            break
    log.pop("_skip", None)
    return st.s, segs, log


# ---------------------------------------------------------------- metrics
def graph_from_segments(S, tol=0.1):
    """(nodes, edges) from segments (k, 2, 2), endpoints snapped to ``tol``."""
    P = np.asarray(S, float).reshape(-1, 2)
    keyed = np.round(P / tol).astype(np.int64)
    _, inv = np.unique(keyed, axis=0, return_inverse=True)
    inv = inv.ravel()
    nodes = np.zeros((inv.max() + 1, 2))
    nodes[inv] = P
    E = inv.reshape(-1, 2)
    E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, 1), axis=0)
    return nodes, E


def metrics(S, box, L):
    """Metrics of a segment set: km (square / domain), components, largest share, intersections and dead-end share
    (in the square), median face area (faces whose centroid is in the square)."""
    import shapely
    S = np.asarray(S, float).reshape(-1, 2, 2)
    out = {}
    if not len(S):
        return {"km_sq": 0, "km_dom": 0}
    lines = shapely.linestrings(S)
    out["km_dom"] = float(shapely.length(lines).sum() / 1000)
    out["km_sq"] = float(shapely.length(shapely.intersection(lines, box)).sum() / 1000)
    nodes, E = graph_from_segments(S)
    Ls = np.hypot(*(nodes[E[:, 0]] - nodes[E[:, 1]]).T)
    k, lab = components(nodes, E)
    clen = np.bincount(lab[E[:, 0]], weights=Ls)
    nz = clen[clen > 0]
    out["components"] = int(len(nz))
    out["components_200"] = int((nz >= 200).sum())
    out["largest_share"] = float(nz.max() / nz.sum())
    deg = np.bincount(E.ravel(), minlength=len(nodes))
    inside = shapely.contains_xy(box, nodes[:, 0], nodes[:, 1])
    d1, d3 = int(((deg == 1) & inside).sum()), int(((deg >= 3) & inside).sum())
    out["intersections_sq"] = d3
    out["deadends_sq"] = d1
    out["deadend_share"] = d1 / max(d1 + d3, 1)
    sq_km2 = shapely.area(box) / 1e6
    out["intersections_per_km2"] = d3 / sq_km2
    polys = shapely.get_parts(shapely.polygonize(shapely.linestrings(nodes[E])))
    if len(polys):
        cen = shapely.centroid(polys)
        a = shapely.area(polys)[shapely.contains(box, cen)]
        out["faces_sq"] = int(len(a))
        out["face_median_ha"] = float(np.median(a) / 1e4) if len(a) else None
    else:
        out["faces_sq"], out["face_median_ha"] = 0, None
    return out


def segs_of_graph(g, sel=None):
    E = g.edges if sel is None else g.edges[sel]
    return g.nodes[E] if len(E) else np.zeros((0, 2, 2))


# ---------------------------------------------------------------- the run
def run_one(name: str, seed: int, rounds: int = 0, tag: str = "") -> dict:
    import shapely
    from urbanmorph.experiments.graph_io import graph_to_json
    try:
        os.nice(10)
    except OSError:
        pass
    c = cfg_of(name)
    real = load_real()
    L = float(real["L"])
    box = shapely.box(*real["polygon"].bounds)
    t0 = time.time()
    anchor, art = None, None
    centre = town_centre(real)
    if c["art"] == "real":
        anchor = arterials_real(real)
        if c.get("centre_art"):                           # the level designer's main roads also set the centre
            centre = art_centre(anchor, float(real["L"]))
    elif c["art"] == "proc":
        art = get_pkl(OUT / "arterials_proc.pkl.gz")
        anchor, centre = art["graph"], np.asarray(art["centre"])
    sm, site = build_sampler(c, seed, real, centre, anchor)
    t1 = time.time()
    gs = sm.run(seed, max_rounds=rounds or c["max_rounds"]) if c["grow"] else sm.run(seed)
    t_run = time.time() - t1
    S = sm.states[0]
    p = next((k for k, x in enumerate(S) if np.array_equal(x.graph(with_class=True).nodes, gs[0].nodes)
              and np.array_equal(x.graph(with_class=True).edges, gs[0].edges)), 0)
    st = S[p]
    g_raw = gs[0]
    rec = {"name": name, "cfg": c, "seed": seed, "centre": centre.tolist(), "rounds_used": int(sm._rounds),
           "run_s": t_run, "setup_s": t1 - t0, "mech": dict(sm.mech),
           "h3": sm.h3.summary() if getattr(sm, "h3", None) is not None else None,
           "raw": graph_to_json(g_raw), "done": bool(all(x.done for x in S))}
    rec["m_raw"] = metrics(segs_of_graph(g_raw), box, L)
    print(f"[{name} s{seed}] run {t_run:.0f} s, rounds {sm._rounds}, raw {rec['m_raw']}", flush=True)
    g = g_raw
    if anchor is not None:
        rec["anchor"] = graph_to_json(anchor)
    # post: E drop fragments, D Douglas-Peucker, E connect
    t2 = time.time()
    if c["clean"]:
        g, nd = drop_fragments(g, c["min_frag"])
        rec["dropped_fragments"] = nd
    if c["prune_m"] > 0:
        g, npr = prune_spurs(g, c["prune_m"])
        rec["pruned_spurs"] = npr
    if c["dp_m"] > 0:
        from m20_towns import terrain_of as _tof
        Tz = _tof(real["terrain32"])
        fixed = None
        if anchor is not None:                            # the given main roads keep their geometry
            from scipy.spatial import cKDTree
            d_, _ = cKDTree(anchor.nodes).query(g.nodes, distance_upper_bound=0.01)
            fixed = np.flatnonzero(np.isfinite(d_)).tolist()
        g = simplify_chains(g, c["dp_m"], fixed=fixed,
                            zf=lambda x, y: np.asarray(Tz.sample(np.asarray(x), np.asarray(y)), float))
    rec["post"] = graph_to_json(g)
    sm.rules_on = False                                   # post-processing steps use the sampler's own rules only
    sm.h3 = None
    import m20_hybrid as hy
    from m20_towns import terrain_of
    T = terrain_of(real["terrain32"])
    ev = hy.sampler_evaluator(sm, 0)
    s2 = state_from_graph(g, L)
    if c["clean"]:
        s2, csegs, clog = connect_components(s2, T, ev, L, c["connect_max"])
        rec["connect_log"] = {k: v for k, v in clog.items() if not k.startswith("_")}
        rec["connector_segs"] = np.asarray(csegs).tolist()
        g = s2.graph(with_class=True)
        g, nd2 = drop_fragments(g, c["min_frag"])          # what could not be joined and is still small
        s2 = state_from_graph(g, L)
    rec["clean"] = graph_to_json(g)
    rec["m_clean"] = metrics(segs_of_graph(g), box, L)
    rec["post_s"] = time.time() - t2
    print(f"[{name} s{seed}] clean {rec['m_clean']} ({rec['post_s']:.0f} s)", flush=True)
    if c["hybrid"]:
        DL = devlook()
        t3 = time.time()
        res = DL.run_compact(s2, T, DL.fab_grad(T), ev, hy.Params(), snap_every=10 ** 9, h2=True, unit=real["polygon"])
        hg = DL.typed_json_of(res["graph"], res["kind"])
        rec["hybrid"] = {"graph": hg, "km": res["km"], "log": {k: (dict(v) if isinstance(v, dict) else v)
                                                              for k, v in res["log"].items()},
                         "seconds": time.time() - t3}
        K = np.array(hg["kind"], int)
        N = np.array(hg["nodes"], float).reshape(-1, 2)
        E = np.array(hg["edges"], int).reshape(-1, 2)
        rec["m_hybrid"] = metrics(N[E[K == 0]], box, L)
        print(f"[{name} s{seed}] hybrid {rec['m_hybrid']} ({rec['hybrid']['seconds']:.0f} s)", flush=True)
    rec["wall_s"] = time.time() - t0
    f = OUT / "runs" / f"{name}{tag}__s{seed:02d}.pkl.gz"
    guard_out(f)
    put_pkl(f, rec)
    print(f"[{name} s{seed}] wall {rec['wall_s']:.0f} s -> {f}", flush=True)
    return rec


def stage_arterials() -> int:
    import shapely
    real = load_real()
    box = shapely.box(*real["polygon"].bounds)
    t0 = time.time()
    a = arterials_proc(real)
    a["seconds"] = time.time() - t0
    put_pkl(OUT / "arterials_proc.pkl.gz", a)
    g = a["graph"]
    print("proc:", len(g.nodes), "nodes", metrics(segs_of_graph(g), box, float(real["L"])), f"{a['seconds']:.0f} s")
    r = arterials_real(real)
    print("real major:", len(r.nodes), "nodes", metrics(segs_of_graph(r), box, float(real["L"])))
    return 0


def stage_real() -> int:
    import shapely
    real = load_real()
    box = shapely.box(*real["polygon"].bounds)
    L = float(real["L"])
    g = real["vehicular"]["native"]
    veh = segs_of_graph(g)
    ex = real["excluded"]
    svc = [np.asarray(l_) for l_, h in zip(ex["lines"], ex["highway"]) if h == "service"]
    svc_s = np.concatenate([np.stack([l_[:-1], l_[1:]], 1) for l_ in svc if len(l_) >= 2])
    out = {"real_vehicular": metrics(veh, box, L), "real_with_service": metrics(np.concatenate([veh, svc_s]), box, L)}
    M = DLm()
    for s in (1, 2):
        f = M20_GATE / "a0" / f"s{s:02d}.json.gz"
        if f.exists():
            gj = M.get_jgz(f)["graph"]
            N = np.array(gj["nodes"], float).reshape(-1, 2)
            E = np.array(gj["edges"], int).reshape(-1, 2)
            out[f"m20_gate_s{s}"] = metrics(N[E], box, L)
    (OUT / "real_metrics.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "real_metrics.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def DLm():
    import m20_devlook as DL
    return DL


def stage_table() -> int:
    rows = []
    for f in sorted((OUT / "runs").glob("*.pkl.gz")):
        r = get_pkl(f)
        m = r.get("m_hybrid") or r["m_clean"]
        rows.append((f.name, r["m_raw"], r["m_clean"], r.get("m_hybrid"), r["wall_s"], r["rounds_used"], r["mech"]))
    for n, a, b, h, w, ro, mech in rows:
        print(n, f"wall {w:.0f}s rounds {ro}", {k: v for k, v in mech.items() if k.startswith("m21")})
        for lab, m in (("raw", a), ("clean", b), ("hyb", h)):
            if m:
                print(f"   {lab:5s} km_sq {m['km_sq']:.1f} dom {m['km_dom']:.0f} comp {m['components']} "
                      f"lcc {m['largest_share']:.2f} int {m['intersections_sq']} de {m['deadend_share']:.2f} "
                      f"face {m['face_median_ha']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["arterials", "run", "real", "table"])
    ap.add_argument("--config", default="A")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.stage == "arterials":
        return stage_arterials()
    if a.stage == "real":
        return stage_real()
    if a.stage == "table":
        return stage_table()
    run_one(a.config, a.seed, a.rounds, a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
