"""M22 committee analyses (exploratory, train-H only): main roads vs ordinary streets, real and generated.

Questions (docs/M22_PLAN.md):
  Q1  On steep land / steep towns, are there fewer main roads, and do main roads differ from ordinary streets
      (grade, curvature, sinuosity, length between junctions, junction angles, contour alignment, continuity,
      spacing)?  Real OSM networks of the 26 train-H towns.
  Q2  Do the base neural generator's per-step road classes (graph.cls of the A0 records) reproduce each real
      class's distributions?  22 train-H towns x 4 seeds of the variance pilot.
  Q3  Is the OSM tag hierarchy consistent with a functional hierarchy (stroke length, betweenness)?  Per country.
  Q4  Density: multi-scale structure of real street density (variogram range; terrain-predictability of window
      density vs window size; within/between-town variance), to choose the density-control window.

Data rules: train-H only.  Town ids come from data/processed/m20/walk/train_accepted.csv and are refused if they are
not in configs/m20_pool/lists/train.csv.gz or are in the dev / hold / study lists.  Generated graphs are read only from
data/processed/m20/trainh/look/J_delta-none/<town>/a0/sNN.json.gz (never the ``sealed`` directory).  Nothing else.

Definitions (fixed before the numbers were read):
  Network: real = real.pkl vehicular unit_native (OSM vertices, training street tags, clipped to the unit polygon);
    generated = the A0 graph, edges whose midpoint lies in the unit polygon.  Classes = the training coding
    (urbanmorph.graphs.road_graph.highway_class): 0 major (motorway / trunk / primary + links), 1 mid (secondary /
    tertiary + links), 2 local (residential / unclassified / living_street / road), 3 minor (pedestrian).
    "Main" = 0 or 1 (the PI's trunk / primary / secondary / tertiary); "ordinary" = 2.
  Link: a chain of edges between nodes of degree != 2; class = its length-majority class.  Interior link = both ends
    are junctions (degree >= 3).  Cut ends (unit boundary) are never junctions or dead ends.
  Per link: length; sinuosity = length / chord (links >= 60 m); turning = sum |heading change| per 100 m on a 20 m
    arc-length resample; grades |dz|/ds on an 8 m resample, z bilinear on FABDEM 32 m (real.pkl terrain32); terrain
    slope under the link (mean, %); contour index = mean |cos(street direction, gradient direction)| over 8 m samples
    on land >= 10 % slope (0 = along contours, 1 = straight up the fall line, 0.64 = random direction).
  Junction (degree 3-4, not cut): smallest angle between incident links (directions to the point 20 m along each).
  Strokes (continuity): at each junction incident links are paired greedily by smallest deflection < 45 deg; strokes
    are the unions.  Betweenness: networkx edge betweenness on the link graph (each link split at its midpoint, length
    weights), k = min(400, nodes) sampled sources, seed 0.
  Spacing: mean distance from unit land points (32 m cells) to the nearest street of the group.
  Density per land-slope class: km of the class in 32 m cells of that slope class / land km2 of that class
    (classes 0-5 / 5-10 / 10-20 / 20-30 / > 30 %).

    python scripts/m22_road_classes.py real      [--workers 4]
    python scripts/m22_road_classes.py gen       [--workers 4]
    python scripts/m22_road_classes.py density   [--workers 4]
    python scripts/m22_road_classes.py report
    python scripts/m22_road_classes.py figs
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import pickle
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = ROOT / "outputs" / "m22" / "road_classes"
WALK = ROOT / "data" / "processed" / "m20" / "walk"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
TOWNS = ROOT / "data" / "processed" / "m20" / "towns"
LOOK = ROOT / "data" / "processed" / "m20" / "trainh" / "look" / "J_delta-none"
SLOPE_BINS = [0, 5, 10, 20, 30, np.inf]
SLOPE_NAMES = ["0-5", "5-10", "10-20", "20-30", ">30"]
CLS_NAMES = ["major", "mid", "local", "minor"]
FRES = 32.0
JTYPE = ["local only", "one main link", "local onto main", "main crossing"]   # by the number of main links (0, 1, 2, 3+)
WINDOWS = [64, 96, 128, 192, 256, 384, 512, 768, 1024]


# ---------------------------------------------------------------- towns (train-H only)
def train_table():
    import pandas as pd
    t = pd.read_csv(WALK / "train_accepted.csv")
    own = set(pd.read_csv(LISTS / "train.csv.gz", usecols=["id"]).id)
    sealed = set()
    for s in ("dev", "hold", "study"):
        sealed |= set(pd.read_csv(LISTS / f"{s}.csv.gz", usecols=["id"]).id)
    bad = [i for i in t.id if i not in own or i in sealed]
    if bad:
        raise SystemExit(f"refused: {bad}")
    return t.set_index("id")


def load_real(sid):
    return pickle.loads((TOWNS / sid / "real.pkl").read_bytes())


# ---------------------------------------------------------------- terrain sampling
class Field:
    def __init__(self, t32):
        z = np.array(t32["elev"], float)
        if np.isnan(z).any():
            from scipy import ndimage
            idx = ndimage.distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
            z = z[tuple(idx)]
        self.z, self.x0, self.y1, self.r = z, t32["x0"], t32["y1"], t32["res"]
        gy, gx = np.gradient(z, self.r)            # row axis points south
        self.gx, self.gy = gx, -gy                 # dz/dx east, dz/dy north
        self.slope = np.array(t32["slope_pct"], float)
        self.land, self.unit = t32["land"], t32["unit"]

    def rc(self, Q):
        return (self.y1 - Q[:, 1]) / self.r - 0.5, (Q[:, 0] - self.x0) / self.r - 0.5

    def sample(self, A, Q, order=1):
        from scipy import ndimage
        r, c = self.rc(Q)
        return ndimage.map_coordinates(A, [r, c], order=order, mode="nearest")

    def cell(self, Q):
        r, c = self.rc(Q)
        H, W = self.z.shape
        return np.clip(np.round(r).astype(int), 0, H - 1), np.clip(np.round(c).astype(int), 0, W - 1)


def resample(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] <= 0:
        return P[:1], np.zeros(0)
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], np.diff(t)


# ---------------------------------------------------------------- links
def links_of(nodes, edges, cls, cut):
    """Chains between nodes of degree != 2.  Returns (links, deg) with link = dict(idx=[node ids], cls, lens)."""
    adj = defaultdict(list)
    for k, (a, b) in enumerate(edges):
        adj[a].append((b, k))
        adj[b].append((a, k))
    deg = {n: len(v) for n, v in adj.items()}
    seen = set()
    links = []

    def walk(s, nb, k):
        path, eks = [s], [k]
        seen.add(k)
        prev, cur = s, nb
        while True:
            path.append(cur)
            if deg[cur] != 2 or cur == s:
                break
            nxt, k2 = next((n, kk) for n, kk in adj[cur] if kk not in seen)
            seen.add(k2)
            eks.append(k2)
            prev, cur = cur, nxt
        return path, eks

    starts = [n for n in adj if deg[n] != 2]
    for s in starts:
        for nb, k in adj[s]:
            if k not in seen:
                links.append(walk(s, nb, k))
    for s in adj:                                        # pure cycles (all degree 2)
        for nb, k in adj[s]:
            if k not in seen:
                links.append(walk(s, nb, k))
    out = []
    for path, eks in links:
        P = nodes[path]
        seg = np.hypot(*np.diff(P, axis=0).T)
        w = np.bincount(np.asarray(cls)[eks], weights=seg, minlength=4)
        out.append({"idx": path, "P": P, "cls": int(np.argmax(w)), "len": float(seg.sum())})
    return out, deg


def heading_from(P, d=20.0):
    """Unit vector from P[0] toward the point d metres along P."""
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    t = min(d, s[-1])
    q = np.array([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])])
    v = q - P[0]
    n = np.hypot(*v)
    return v / n if n > 0 else np.array([1.0, 0.0])


def analyse(nodes, edges, cls, cut_nodes, F: Field, functional: bool):
    """Per-link and per-junction tables + network summaries of one graph."""
    L, deg = links_of(nodes, edges, cls, cut_nodes)
    rows = []
    for i, lk in enumerate(L):
        P = lk["P"]
        a, b = lk["idx"][0], lk["idx"][-1]
        ja = deg[a] >= 3 and a not in cut_nodes
        jb = deg[b] >= 3 and b not in cut_nodes
        de = (deg[a] == 1 and a not in cut_nodes) or (deg[b] == 1 and b not in cut_nodes)
        Q8, ds8 = resample(P, 8.0)
        r = {"link": i, "cls": lk["cls"], "len": lk["len"], "interior": bool(ja and jb), "dead_end": bool(de),
             "cut": bool(a in cut_nodes or b in cut_nodes)}
        chord = float(np.hypot(*(P[-1] - P[0])))
        r["sinuosity"] = lk["len"] / chord if (lk["len"] >= 60 and chord > 1 and a != b) else np.nan
        Q20, _ = resample(P, 20.0)
        if len(Q20) >= 3:
            h = np.arctan2(*np.diff(Q20, axis=0).T[::-1])
            dh = np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi)
            r["turn_deg_100m"] = float(np.degrees(dh).sum() / lk["len"] * 100)
        else:
            r["turn_deg_100m"] = 0.0 if lk["len"] > 0 else np.nan
        if len(Q8) >= 2:
            z = F.sample(F.z, Q8)
            g = np.abs(np.diff(z)) / np.maximum(ds8, 1e-6)
            mid = (Q8[1:] + Q8[:-1]) / 2
            sl = F.sample(F.slope, mid)
            gx, gy = F.sample(F.gx, mid), F.sample(F.gy, mid)
            d = np.diff(Q8, axis=0)
            dn = np.hypot(*d.T)
            gn = np.hypot(gx, gy)
            cosv = np.abs(d[:, 0] * gx + d[:, 1] * gy) / np.maximum(dn * gn, 1e-9)
            st = sl >= 10
            r.update(grade_med=float(np.median(g)), grade_p90=float(np.percentile(g, 90)),
                     grade_mean=float(np.average(g, weights=ds8)), steep15=float(np.average(g > 0.15, weights=ds8)),
                     slope_mean=float(np.average(sl, weights=ds8)),
                     contour_idx=float(np.average(cosv[st], weights=ds8[st])) if st.sum() >= 2 else np.nan,
                     _g=g.astype(np.float32), _w=ds8.astype(np.float32))
        else:
            r.update(grade_med=np.nan, grade_p90=np.nan, grade_mean=np.nan, steep15=np.nan, slope_mean=np.nan,
                     contour_idx=np.nan, _g=np.zeros(0, np.float32), _w=np.zeros(0, np.float32))
        rows.append(r)
    # junctions and strokes
    inc = defaultdict(list)                                # node -> [(link id, unit dir)]
    for i, lk in enumerate(L):
        P = lk["P"]
        if len(P) < 2 or lk["len"] <= 0:
            continue
        inc[lk["idx"][0]].append((i, heading_from(P)))
        inc[lk["idx"][-1]].append((i, heading_from(P[::-1])))
    parent = list(range(len(L)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    junc = []
    for n, lst in inc.items():
        if len(lst) < 3 or n in cut_nodes:
            continue
        pairs = []
        for p in range(len(lst)):
            for q in range(p + 1, len(lst)):
                if lst[p][0] == lst[q][0]:
                    continue
                ang = np.degrees(np.arccos(np.clip(lst[p][1] @ lst[q][1], -1, 1)))
                pairs.append((180 - ang, ang, p, q))
        if not pairs:
            continue
        if len(lst) in (3, 4):
            c = [L[i]["cls"] for i, _ in lst]
            nm = sum(1 for x in c if x in (0, 1))
            junc.append({"node": int(n), "deg": len(lst), "min_angle": float(min(pp[1] for pp in pairs)),
                         "type": JTYPE[min(nm, 3)],
                         "main_through_defl": float(min([pp[0] for pp in pairs if L[lst[pp[2]][0]]["cls"] in (0, 1)
                                                         and L[lst[pp[3]][0]]["cls"] in (0, 1)], default=np.nan))})
        used = set()
        for defl, _, p, q in sorted(pairs):
            if defl >= 45:
                break
            if p in used or q in used:
                continue
            used |= {p, q}
            parent[find(lst[p][0])] = find(lst[q][0])
    slen = defaultdict(float)
    for i, lk in enumerate(L):
        slen[find(i)] += lk["len"]
    for i, r in enumerate(rows):
        r["stroke_len"] = slen[find(i)]
    if functional:
        import networkx as nx
        G = nx.Graph()
        for i, lk in enumerate(L):
            a, b = lk["idx"][0], lk["idx"][-1]
            m = ("m", i)
            G.add_edge(("n", a), m, weight=lk["len"] / 2, link=i)
            G.add_edge(m, ("n", b), weight=lk["len"] / 2, link=i)
        k = min(400, G.number_of_nodes())
        eb = nx.edge_betweenness_centrality(G, k=k, weight="weight", seed=0, normalized=True)
        bl = defaultdict(list)
        for (u, v), val in eb.items():
            bl[G[u][v]["link"]].append(val)
        for i, r in enumerate(rows):
            r["betweenness"] = float(np.mean(bl[i])) if bl[i] else 0.0
    return rows, junc


def spacing(rows_P, cls_of, F: Field, groups):
    """Mean distance from unit land cell centres to the nearest street point of each class group."""
    from scipy.spatial import cKDTree
    H, W = F.z.shape
    rr, cc = np.nonzero(F.unit & F.land)
    X = F.x0 + (cc + 0.5) * F.r
    Y = F.y1 - (rr + 0.5) * F.r
    pts = np.c_[X, Y]
    out = {}
    for name, cs in groups.items():
        Q = [resample(P, 8.0)[0] for P, c in zip(rows_P, cls_of) if c in cs]
        if not Q:
            out[name] = np.nan
            continue
        d, _ = cKDTree(np.concatenate(Q)).query(pts)
        out[name] = float(d.mean())
    return out


def density_by_slope(rows_P, cls_of, F: Field):
    """km per land km2 by land-slope class, per street class (0..3) and all."""
    lab = np.digitize(F.slope, SLOPE_BINS[1:-1])
    land = F.unit & F.land
    area = np.array([(land & (lab == k)).sum() * F.r ** 2 / 1e6 for k in range(5)])
    km = np.zeros((4, 5))
    for P, c in zip(rows_P, cls_of):
        Q, ds = resample(P, 8.0)
        if len(ds) == 0:
            continue
        mid = (Q[1:] + Q[:-1]) / 2
        r, cc = F.cell(mid)
        ok = land[r, cc]
        np.add.at(km[c], lab[r, cc][ok], ds[ok] / 1000)
    return {"land_km2": area.tolist(), "km": km.tolist()}


# ---------------------------------------------------------------- stages
def town_real(sid):
    import shapely
    real = load_real(sid)
    F = Field(real["terrain32"])
    g = real["vehicular"]["unit_native"]
    nodes, edges, cls = np.asarray(g.nodes, float), np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    bnd = real["polygon"].boundary
    cut = set(np.nonzero(shapely.distance(shapely.points(nodes), bnd) < 1.0)[0].tolist()) if len(nodes) else set()
    rows, junc = analyse(nodes, edges, cls, cut, F, functional=True)
    L, _ = links_of(nodes, edges, cls, cut)
    P_, c_ = [lk["P"] for lk in L], [lk["cls"] for lk in L]
    sp = spacing(P_, c_, F, {"main": {0, 1}, "local": {2}, "all": {0, 1, 2, 3}})
    dens = density_by_slope(P_, c_, F)
    return {"town": sid, "source": "real", "seed": 0, "rows": rows, "junc": junc, "spacing": sp, "density": dens,
            "unit_land_km2": float((F.unit & F.land).sum() * F.r ** 2 / 1e6)}


def town_gen(job):
    import shapely
    sid, seed = job
    real = load_real(sid)
    F = Field(real["terrain32"])
    d = json.load(gzip.open(LOOK / sid / "a0" / f"s{seed:02d}.json.gz"))["graph"]
    nodes = np.asarray(d["nodes"], float).reshape(-1, 2)
    edges = np.asarray(d["edges"], int).reshape(-1, 2)
    cls = np.asarray(d["cls"], int)
    mid = nodes[edges].mean(1)
    keep = shapely.contains_xy(real["polygon"], mid[:, 0], mid[:, 1])
    deg0 = np.bincount(edges.ravel(), minlength=len(nodes))
    E = edges[keep]
    deg1 = np.bincount(E.ravel(), minlength=len(nodes))
    cut = set(np.nonzero((deg1 > 0) & (deg1 < deg0))[0].tolist())
    rows, junc = analyse(nodes, E, cls[keep], cut, F, functional=False)
    L, _ = links_of(nodes, E, cls[keep], cut)
    P_, c_ = [lk["P"] for lk in L], [lk["cls"] for lk in L]
    sp = spacing(P_, c_, F, {"main": {0, 1}, "local": {2}, "all": {0, 1, 2, 3}})
    dens = density_by_slope(P_, c_, F)
    return {"town": sid, "source": "gen", "seed": seed, "rows": rows, "junc": junc, "spacing": sp, "density": dens,
            "unit_land_km2": float((F.unit & F.land).sum() * F.r ** 2 / 1e6)}


def run_pool(fn, jobs, workers):
    from multiprocessing import Pool
    os.nice(10)
    with Pool(workers) as p:
        return p.map(fn, jobs, chunksize=1)


def save(name, recs):
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / f"{name}.pkl.gz", "wb") as f:
        pickle.dump(recs, f)


def load(name):
    with gzip.open(OUT / f"{name}.pkl.gz", "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- density windows (Q4, real only)
def town_density(sid):
    real = load_real(sid)
    F = Field(real["terrain32"])
    g = real["vehicular"]["unit_native"]
    nodes, edges = np.asarray(g.nodes, float), np.asarray(g.edges, int)
    H, W = F.z.shape
    Dm = np.zeros((H, W))                                    # street metres per 32 m cell (all vehicular classes)
    Jn = np.zeros((H, W))                                    # junctions (degree >= 3) per cell
    for a, b in edges:
        Q, ds = resample(nodes[[a, b]], 4.0)
        if len(ds):
            r, c = F.cell((Q[1:] + Q[:-1]) / 2)
            np.add.at(Dm, (r, c), ds)
    deg = np.bincount(edges.ravel(), minlength=len(nodes))
    if len(nodes):
        r, c = F.cell(nodes[deg >= 3])
        np.add.at(Jn, (r, c), 1)
    land = F.unit & F.land
    pc = np.array(real["population_centroid_domain"])
    rr, cc = np.nonzero(land)
    X = F.x0 + (cc + 0.5) * F.r
    Y = F.y1 - (rr + 0.5) * F.r
    scale = np.sqrt(land.sum() * F.r ** 2)
    zmed, ziqr = np.median(F.z[land]), np.subtract(*np.percentile(F.z[land], [75, 25])) + 1e-6
    out = {"town": sid, "windows": {}}
    for w in WINDOWS:
        k = max(1, int(round(w / F.r)))                    # 64 m -> 2 cells; windows of k x k cells
        tiles = []
        for oi in range(0, k, max(1, k // 2)):             # two grid offsets (half-window shift) for more tiles
            for i0 in range(oi, H - k + 1, k):
                for j0 in range(oi, W - k + 1, k):
                    m = land[i0:i0 + k, j0:j0 + k]
                    if m.mean() < 0.75:
                        continue
                    area = m.sum() * F.r ** 2 / 1e6
                    dkm = Dm[i0:i0 + k, j0:j0 + k][m].sum() / 1000 / area
                    jn = Jn[i0:i0 + k, j0:j0 + k][m].sum() / area
                    sl = F.slope[i0:i0 + k, j0:j0 + k][m]
                    cx = F.x0 + (j0 + k / 2) * F.r
                    cy = F.y1 - (i0 + k / 2) * F.r
                    tiles.append([dkm, jn, sl.mean(), sl.std(), np.hypot(cx - pc[0], cy - pc[1]) / scale,
                                  (F.z[i0:i0 + k, j0:j0 + k][m].mean() - zmed) / ziqr,
                                  1 - m.mean() if True else 0, oi])
        out["windows"][w] = np.array(tiles, float).reshape(-1, 8)
    # variogram of the 32 m density field
    v = Dm[land] / 1000 / (F.r ** 2 / 1e6)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(v), size=min(len(v), 3000), replace=False)
    Px, Py, V = X[idx], Y[idx], v[idx]
    iu = np.triu_indices(len(idx), 1)
    h = np.hypot(Px[iu[0]] - Px[iu[1]], Py[iu[0]] - Py[iu[1]])
    sq = 0.5 * (V[iu[0]] - V[iu[1]]) ** 2
    bins = np.arange(0, 2048 + 64, 64)
    lab = np.digitize(h, bins) - 1
    ok = (lab >= 0) & (lab < len(bins) - 1)
    gam = np.bincount(lab[ok], weights=sq[ok], minlength=len(bins) - 1) / np.maximum(
        np.bincount(lab[ok], minlength=len(bins) - 1), 1)
    cnt = np.bincount(lab[ok], minlength=len(bins) - 1)
    out["variogram"] = {"h": ((bins[:-1] + bins[1:]) / 2).tolist(), "gamma": gam.tolist(), "n": cnt.tolist(),
                        "var": float(V.var()), "mean": float(V.mean())}
    out["town_density"] = float(Dm[land].sum() / 1000 / (land.sum() * F.r ** 2 / 1e6))
    return out


def fit_variogram(h, gam, n, var):
    """Exponential model with nugget: g(h) = c0 + c1 (1 - exp(-3 h / a)); grid search, weights n.  a = practical range."""
    h, gam, n = map(np.asarray, (h, gam, n))
    ok = n > 50
    h, gam, n = h[ok], gam[ok], n[ok]
    best = None
    for a in np.arange(32, 3001, 16):
        Bm = np.c_[np.ones_like(h), 1 - np.exp(-3 * h / a)]
        Wt = np.sqrt(n)
        coef, *_ = np.linalg.lstsq(Bm * Wt[:, None], gam * Wt, rcond=None)
        if (coef < 0).any():
            continue
        sse = float((((Bm @ coef) - gam) ** 2 * n).sum())
        if best is None or sse < best[0]:
            best = (sse, a, coef)
    if best is None:
        return {"range_m": np.nan, "nugget_share": np.nan}
    _, a, (c0, c1) = best
    return {"range_m": float(a), "nugget_share": float(c0 / (c0 + c1)), "sill_over_var": float((c0 + c1) / var)}


def design(T):
    """Polynomial (degree 2) features of the terrain / position covariates."""
    Xb = T[:, 2:7]
    cols = [np.ones(len(Xb))] + [Xb[:, i] for i in range(Xb.shape[1])]
    for i in range(Xb.shape[1]):
        for j in range(i, Xb.shape[1]):
            cols.append(Xb[:, i] * Xb[:, j])
    return np.stack(cols, 1)


def loto_r2(per_town, lam=1.0):
    """Leave-one-town-out ridge on log(1 + density): R2 of the tile density within towns (town mean removed from both
    truth and prediction: 'where in the town', not 'how dense is the town'), and overall."""
    towns = [t for t in per_town if len(per_town[t]) >= 4]
    res_w, tot_w, res_a, tot_a = 0.0, 0.0, 0.0, 0.0
    yall = np.concatenate([np.log1p(per_town[t][:, 0]) for t in towns])
    gm = yall.mean()
    for t in towns:
        tr = np.concatenate([per_town[u] for u in towns if u != t])
        Xtr, ytr = design(tr), np.log1p(tr[:, 0])
        mu, sd = Xtr[:, 1:].mean(0), Xtr[:, 1:].std(0) + 1e-9
        Z = np.c_[np.ones(len(Xtr)), (Xtr[:, 1:] - mu) / sd]
        A = Z.T @ Z + lam * np.eye(Z.shape[1])
        A[0, 0] -= lam
        beta = np.linalg.solve(A, Z.T @ ytr)
        Xte = design(per_town[t])
        p = np.c_[np.ones(len(Xte)), (Xte[:, 1:] - mu) / sd] @ beta
        y = np.log1p(per_town[t][:, 0])
        res_w += (((y - y.mean()) - (p - p.mean())) ** 2).sum()
        tot_w += ((y - y.mean()) ** 2).sum()
        res_a += ((y - p) ** 2).sum()
        tot_a += ((y - gm) ** 2).sum()
    return {"r2_within_town": 1 - res_w / tot_w, "r2_overall": 1 - res_a / tot_a, "towns": len(towns)}


# ---------------------------------------------------------------- statistics
def cliffs_delta(a, b, cap=4000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    if len(a) > cap:
        a = rng.choice(a, cap, replace=False)
    if len(b) > cap:
        b = rng.choice(b, cap, replace=False)
    s = np.sign(a[:, None] - b[None, :])
    return float(s.mean())


def wilcoxon(d):
    from scipy.stats import wilcoxon as W
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 5:
        return {"n": int(len(d)), "p": np.nan}
    return {"n": int(len(d)), "p": float(W(d).pvalue), "pos": int((d > 0).sum()), "median": float(np.median(d))}


def auc(score, label):
    from scipy.stats import rankdata
    score, label = np.asarray(score, float), np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


FEATS = ["len", "sinuosity", "turn_deg_100m", "grade_med", "grade_p90", "contour_idx", "stroke_len", "slope_mean"]


def frame(recs):
    import pandas as pd
    out = []
    for R in recs:
        for r in R["rows"]:
            out.append({k: v for k, v in r.items() if not k.startswith("_")} | {"town": R["town"], "seed": R["seed"],
                                                                                 "source": R["source"]})
    df = pd.DataFrame(out)
    df["group"] = np.where(df.cls.isin([0, 1]), "main", np.where(df.cls == 2, "ordinary", "minor"))
    df["slope_cls"] = pd.cut(df.slope_mean, SLOPE_BINS, labels=SLOPE_NAMES, right=False)
    return df


def pooled_grades(recs, groups):
    """Length-weighted pooled grade samples per group (list of arrays)."""
    out = {k: ([], []) for k in groups}
    for R in recs:
        for r in R["rows"]:
            for k, cs in groups.items():
                if r["cls"] in cs:
                    out[k][0].append(r["_g"]), out[k][1].append(r["_w"])
    return {k: (np.concatenate(v[0]) if v[0] else np.zeros(0), np.concatenate(v[1]) if v[1] else np.zeros(0))
            for k, v in out.items()}


def wq(x, w, q):
    if len(x) == 0:
        return np.nan
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def report():
    import pandas as pd
    T = train_table()
    real, gen = load("real"), load("gen")
    dfr, dfg = frame(real), frame(gen)
    S = {"what": "M22 exploratory analyses of real vs generated road classes, train-H only", "machine": platform.node(),
         "python": platform.python_version(), "towns_real": len(real), "towns_gen": len({R['town'] for R in gen}),
         "gen_records": len(gen)}

    # ---- Q1a: amount of main road vs slope
    q1 = {}
    tl = []
    for R in real:
        km = np.array(R["density"]["km"])
        area = np.array(R["density"]["land_km2"])
        tot = km.sum(1)
        tl.append({"town": R["town"], "country": T.loc[R["town"], "iso3"], "wmedian_slope": T.loc[R["town"], "wmedian_slope"],
                   "median_slope": T.loc[R["town"], "median_slope"],
                   "main_km_per_km2": (tot[0] + tot[1]) / area.sum(), "all_km_per_km2": tot.sum() / area.sum(),
                   "main_share": (tot[0] + tot[1]) / max(tot.sum(), 1e-9),
                   **{f"main_dens_{s}": (km[0, k] + km[1, k]) / area[k] if area[k] > 0.05 else np.nan
                      for k, s in enumerate(SLOPE_NAMES)},
                   **{f"ord_dens_{s}": km[2, k] / area[k] if area[k] > 0.05 else np.nan for k, s in enumerate(SLOPE_NAMES)},
                   **{f"main_share_{s}": (km[0, k] + km[1, k]) / max(km[:3, k].sum(), 1e-9) if area[k] > 0.05 else np.nan
                      for k, s in enumerate(SLOPE_NAMES)}})
    tl = pd.DataFrame(tl)
    tl.to_csv(OUT / "town_level_real.csv", index=False)
    from scipy.stats import spearmanr
    ul = {}
    for sid in tl.town:
        t32 = load_real(sid)["terrain32"]
        ul[sid] = float(np.median(np.asarray(t32["slope_pct"])[t32["unit"] & t32["land"]]))
    tl["unit_land_median_slope"] = tl.town.map(ul)
    tl.to_csv(OUT / "town_level_real.csv", index=False)
    for xcol in ("unit_land_median_slope", "wmedian_slope", "median_slope"):     # three town-slope definitions, all reported
        for col in ("main_km_per_km2", "main_share", "all_km_per_km2"):
            rho, p = spearmanr(tl[xcol], tl[col])
            q1[f"spearman_{xcol}_vs_{col}"] = {"rho": float(rho), "p": float(p), "n": len(tl)}
    q1["unit_land_median_slope_range"] = [float(tl.unit_land_median_slope.min()), float(tl.unit_land_median_slope.max())]
    q1["by_land_slope_class_median_over_towns"] = {
        s: {"main_km_per_km2": float(tl[f"main_dens_{s}"].median()), "ordinary_km_per_km2": float(tl[f"ord_dens_{s}"].median()),
            "main_share": float(tl[f"main_share_{s}"].median()), "towns": int(tl[f"main_dens_{s}"].notna().sum())}
        for s in SLOPE_NAMES}
    # paired over towns: main share on 20-30 / >30 land vs 0-5 / 5-10 land
    flat = tl[["main_share_0-5", "main_share_5-10"]].mean(axis=1)
    steep = tl[["main_share_20-30", "main_share_>30"]].mean(axis=1)
    q1["main_share_steep_minus_flat_paired"] = wilcoxon(steep - flat)
    q1["town_table_median"] = {c: float(tl[c].median()) for c in ("main_km_per_km2", "all_km_per_km2", "main_share")}

    # ---- Q1b: main vs ordinary link features, town-level paired
    feats = {}
    for f in FEATS:
        sub = dfr if f not in ("len",) else dfr[dfr.interior]
        sub = sub[np.isfinite(sub[f])]
        tm = sub.groupby(["town", "group"])[f].median().unstack()
        d = (tm.get("main") - tm.get("ordinary")).dropna()
        feats[f] = {"real_median_main": float(sub[sub.group == "main"][f].median()),
                    "real_median_ordinary": float(sub[sub.group == "ordinary"][f].median()),
                    "cliffs_delta_main_vs_ordinary_pooled": cliffs_delta(sub[sub.group == "main"][f],
                                                                          sub[sub.group == "ordinary"][f]),
                    "town_paired_main_minus_ordinary": wilcoxon(d)}
        # by land slope class of the link
        feats[f]["by_link_slope_class"] = {}
        for s in SLOPE_NAMES:
            ss = sub[sub.slope_cls == s]
            feats[f]["by_link_slope_class"][s] = {
                "main_median": float(ss[ss.group == "main"][f].median()) if (ss.group == "main").sum() else np.nan,
                "ordinary_median": float(ss[ss.group == "ordinary"][f].median()) if (ss.group == "ordinary").sum() else np.nan,
                "n_main": int((ss.group == "main").sum()), "n_ordinary": int((ss.group == "ordinary").sum()),
                "cliffs_delta": cliffs_delta(ss[ss.group == "main"][f], ss[ss.group == "ordinary"][f])}
    q1["link_features"] = feats
    # length-weighted grades (pooled) and steep share by link slope class
    pg = pooled_grades(real, {"main": {0, 1}, "ordinary": {2}})
    q1["grade_length_weighted"] = {k: {"p50": wq(g, w, 0.5), "p90": wq(g, w, 0.9), "share_gt15": float(np.average(g > 0.15, weights=w)),
                                       "share_gt12": float(np.average(g > 0.12, weights=w))} for k, (g, w) in pg.items()}
    # junctions
    J = pd.DataFrame([j | {"town": R["town"]} for R in real for j in R["junc"]])
    q1["junctions"] = {t: {"n": int((J.type == t).sum()), "min_angle_median": float(J[J.type == t].min_angle.median()),
                           "share_min_angle_ge_60": float((J[J.type == t].min_angle >= 60).mean())}
                       for t in JTYPE}
    q1["junctions"]["main_through_deflection_median_deg"] = float(J.main_through_defl.median())
    q1["spacing_mean_dist_m_median_over_towns"] = {k: float(np.median([R["spacing"][k] for R in real])) for k in ("main", "local", "all")}
    q1["dead_end_share"] = {g: float(dfr[dfr.group == g].dead_end.mean()) for g in ("main", "ordinary")}
    S["Q1"] = q1

    # ---- Q2: generated per class vs real per class
    q2 = {}
    lenshare = lambda df: (df.groupby("cls")["len"].sum() / df["len"].sum()).reindex(range(4)).fillna(0)
    q2["length_share_by_class"] = {"real": dict(zip(CLS_NAMES, lenshare(dfr).round(4).tolist())),
                                   "gen": dict(zip(CLS_NAMES, lenshare(dfg).round(4).tolist()))}
    common = sorted(set(dfg.town))
    rsub, gsub = dfr[dfr.town.isin(common)], dfg
    q2["towns"] = len(common)
    comp = {}
    for f in FEATS:
        comp[f] = {}
        for gname, cs in (("major", [0]), ("mid", [1]), ("main", [0, 1]), ("ordinary", [2]), ("minor", [3])):
            a = rsub[rsub.cls.isin(cs)]
            b = gsub[gsub.cls.isin(cs)]
            if f == "len":
                a, b = a[a.interior], b[b.interior]
            a, b = a[np.isfinite(a[f])], b[np.isfinite(b[f])]
            ta = a.groupby("town")[f].median()
            tb = b.groupby(["town", "seed"])[f].median().groupby("town").median()
            d = (tb - ta).dropna()
            comp[f][gname] = {"real_median": float(a[f].median()) if len(a) else np.nan,
                              "gen_median": float(b[f].median()) if len(b) else np.nan,
                              "cliffs_delta_gen_vs_real": cliffs_delta(b[f], a[f]),
                              "town_paired_gen_minus_real": wilcoxon(d), "n_real": int(len(a)), "n_gen": int(len(b))}
        # does the generator separate its own classes the way real data does?
        b = gsub[np.isfinite(gsub[f])]
        bb = b if f != "len" else b[b.interior]
        comp[f]["gen_main_vs_ordinary_cliffs_delta"] = cliffs_delta(bb[bb.group == "main"][f], bb[bb.group == "ordinary"][f])
        a = rsub[np.isfinite(rsub[f])]
        aa = a if f != "len" else a[a.interior]
        comp[f]["real_main_vs_ordinary_cliffs_delta"] = cliffs_delta(aa[aa.group == "main"][f], aa[aa.group == "ordinary"][f])
    q2["features"] = comp
    pr = pooled_grades([R for R in real if R["town"] in common], {"main": {0, 1}, "ordinary": {2}, "minor": {3}, "all": {0, 1, 2, 3}})
    pgn = pooled_grades(gen, {"main": {0, 1}, "ordinary": {2}, "minor": {3}, "all": {0, 1, 2, 3}})
    q2["grade_length_weighted"] = {src: {k: {"p50": wq(g, w, 0.5), "p90": wq(g, w, 0.9),
                                             "share_gt15": float(np.average(g > 0.15, weights=w)) if len(w) else np.nan}
                                         for k, (g, w) in P.items()} for src, P in (("real", pr), ("gen", pgn))}
    dens = {}
    for src, recs in (("real", [R for R in real if R["town"] in common]), ("gen", gen)):
        per = defaultdict(list)
        for R in recs:
            km, area = np.array(R["density"]["km"]), np.array(R["density"]["land_km2"])
            per[R["town"]].append([(km[0] + km[1]).sum() / area.sum(), km[2].sum() / area.sum(), km.sum() / area.sum(),
                                   km[3].sum() / area.sum()])
        m = np.array([np.mean(v, 0) for v in per.values()])
        dens[src] = {"main_km_per_km2": float(np.median(m[:, 0])), "ordinary_km_per_km2": float(np.median(m[:, 1])),
                     "minor_km_per_km2": float(np.median(m[:, 3])),
                     "all_km_per_km2": float(np.median(m[:, 2]))}
    q2["density_median_over_towns"] = dens
    Jg = pd.DataFrame([j | {"town": R["town"]} for R in gen for j in R["junc"]])
    q2["junctions_gen"] = {t: {"n": int((Jg.type == t).sum()), "min_angle_median": float(Jg[Jg.type == t].min_angle.median())}
                           for t in JTYPE}
    q2["junctions_real_same_towns"] = {t: {"min_angle_median": float(J[(J.type == t) & J.town.isin(common)].min_angle.median())}
                                       for t in JTYPE}
    q2["spacing_median_over_towns"] = {src: {k: float(np.nanmedian([R["spacing"][k] for R in recs])) for k in ("main", "local", "all")}
                                       for src, recs in (("real", [R for R in real if R["town"] in common]), ("gen", gen))}
    q2["dead_end_share"] = {src: {g: float(df[df.group == g].dead_end.mean()) for g in ("main", "ordinary", "minor")}
                            for src, df in (("real", rsub), ("gen", gsub))}
    jd = {}
    for src, recs in (("real", [R for R in real if R["town"] in common]), ("gen", gen)):
        per = defaultdict(list)
        for R in recs:
            per[R["town"]].append(len(R["junc"]) / R["unit_land_km2"])
        jd[src] = {t: float(np.mean(v)) for t, v in per.items()}
    q2["junctions_3_4_way_per_land_km2_median_over_towns"] = {k: float(np.median(list(v.values()))) for k, v in jd.items()}
    q2["junction_density_ratio_gen_over_real_median"] = float(np.median([jd["gen"][t] / jd["real"][t] for t in jd["gen"]
                                                                        if jd["real"].get(t)]))
    S["Q2"] = q2

    # ---- Q3: tag hierarchy vs functional hierarchy, per town and country
    rows = []
    for R in real:
        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in R["rows"]])
        df = df[df.len > 0]
        main = df.cls.isin([0, 1]).values
        share = df.len[main].sum() / df.len.sum()
        # top-share overlap: links ranked by betweenness; the top q of length, q = main share; share of it tagged main
        o = np.argsort(-df.betweenness.values)
        c = np.cumsum(df.len.values[o]) / df.len.sum()
        top = o[c <= share]
        ov = df.len.values[top][main[top]].sum() / max(df.len.values[top].sum(), 1e-9) if len(top) else np.nan
        o2 = np.argsort(-df.stroke_len.values)
        c2 = np.cumsum(df.len.values[o2]) / df.len.sum()
        top2 = o2[c2 <= share]
        ov2 = df.len.values[top2][main[top2]].sum() / max(df.len.values[top2].sum(), 1e-9) if len(top2) else np.nan
        rows.append({"town": R["town"], "country": T.loc[R["town"], "iso3"], "region": T.loc[R["town"], "region"],
                     "main_share": share, "auc_betweenness": auc(df.betweenness, main), "auc_stroke_len": auc(df.stroke_len, main),
                     "top_betweenness_tagged_main": ov, "top_stroke_tagged_main": ov2, "links": len(df),
                     "main_km": float(df.len[main].sum() / 1000)})
    q3t = pd.DataFrame(rows)
    q3t.to_csv(OUT / "q3_tag_vs_functional.csv", index=False)
    S["Q3"] = {"median_over_towns": {c: float(q3t[c].median()) for c in ("main_share", "auc_betweenness", "auc_stroke_len",
                                                                         "top_betweenness_tagged_main", "top_stroke_tagged_main")},
               "range_over_towns": {c: [float(q3t[c].min()), float(q3t[c].max())] for c in ("main_share", "auc_betweenness",
                                                                                            "top_betweenness_tagged_main")},
               "by_country": q3t.groupby("country")[["main_share", "auc_betweenness", "auc_stroke_len",
                                                      "top_betweenness_tagged_main"]].median().round(3).to_dict("index"),
               "towns_per_country": q3t.country.value_counts().to_dict()}
    from scipy.stats import kruskal
    groups = [g.auc_betweenness.values for _, g in q3t.groupby("country") if len(g) >= 2]
    S["Q3"]["kruskal_auc_betweenness_countries_with_2plus_towns"] = {"k": len(groups), "p": float(kruskal(*groups).pvalue)} if len(groups) >= 2 else None
    groups = [g.main_share.values for _, g in q3t.groupby("country") if len(g) >= 2]
    S["Q3"]["kruskal_main_share_countries_with_2plus_towns"] = {"k": len(groups), "p": float(kruskal(*groups).pvalue)} if len(groups) >= 2 else None

    # ---- Q4 density windows
    try:
        D = load("density")
    except FileNotFoundError:
        D = None
    if D:
        q4 = {"windows": {}}
        for w in WINDOWS:
            per = {d["town"]: d["windows"][w] for d in D if len(d["windows"][w])}
            allv = np.concatenate([np.log1p(v[:, 0]) for v in per.values()])
            within = np.mean([np.var(np.log1p(v[:, 0])) for v in per.values() if len(v) >= 4])
            cvs = [np.std(v[:, 0]) / max(np.mean(v[:, 0]), 1e-9) for v in per.values() if len(v) >= 4]
            zero = np.mean(np.concatenate([v[:, 0] == 0 for v in per.values()]))
            q4["windows"][w] = {"tiles": int(sum(len(v) for v in per.values())), "towns": len(per),
                                "median_tiles_per_town": float(np.median([len(v) for v in per.values()])),
                                "within_town_share_of_var_log": float(within / np.var(allv)),
                                "median_within_town_cv": float(np.median(cvs)), "share_empty_tiles": float(zero),
                                **loto_r2(per)}
        vg = [fit_variogram(d["variogram"]["h"], d["variogram"]["gamma"], d["variogram"]["n"], d["variogram"]["var"]) for d in D]
        q4["variogram_32m"] = {"range_m_median": float(np.nanmedian([v["range_m"] for v in vg])),
                               "range_m_iqr": [float(np.nanpercentile([v["range_m"] for v in vg], 25)),
                                               float(np.nanpercentile([v["range_m"] for v in vg], 75))],
                               "nugget_share_median": float(np.nanmedian([v["nugget_share"] for v in vg])),
                               "per_town": {d["town"]: v for d, v in zip(D, vg)}}
        q4["town_density_km_per_km2"] = {"median": float(np.median([d["town_density"] for d in D])),
                                         "min": float(np.min([d["town_density"] for d in D])),
                                         "max": float(np.max([d["town_density"] for d in D]))}
        S["Q4"] = q4

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 5)
        if isinstance(o, np.integer):
            return int(o)
        return o
    (OUT / "summary.json").write_text(json.dumps(clean(S), indent=1))
    print(json.dumps(clean(S), indent=1)[:6000])


# ---------------------------------------------------------------- figures
def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    real, gen = load("real"), load("gen")
    dfr, dfg = frame(real), frame(gen)
    common = sorted(set(dfg.town))
    dfr = dfr[dfr.town.isin(common)]
    C_REAL, C_GEN = "#2a78d6", "#eb6834"
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    # Figure 1: class make-up and per-class distributions, real vs generated (town medians as dots)
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), dpi=150)
    ax = axs[0, 0]
    names = ["Main roads\n(primary to tertiary)", "Ordinary streets\n(residential)", "Pedestrian-type\n(class 'minor')"]
    sh = {}
    for src, df in (("Real", dfr), ("Generated", dfg)):
        tot = df["len"].sum()
        sh[src] = [df[df.cls.isin([0, 1])]["len"].sum() / tot, df[df.cls == 2]["len"].sum() / tot, df[df.cls == 3]["len"].sum() / tot]
    y = np.arange(3)
    for k, (src, col, off) in enumerate((("Real", C_REAL, -0.19), ("Generated", C_GEN, 0.19))):
        ax.barh(y + off, np.array(sh[src]) * 100, height=0.36, color=col, label=src)
        for yy, v in zip(y + off, sh[src]):
            ax.text(v * 100 + 1.5, yy, f"{v * 100:.1f} %", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("Share of street length (%)")
    ax.set_title("A. What the street length is made of", fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 0.72))
    ax = axs[0, 1]
    jd = defaultdict(lambda: defaultdict(list))
    for src, recs in (("Real", [R for R in real if R["town"] in common]), ("Generated", gen)):
        for R in recs:
            jd[src][R["town"]].append(len(R["junc"]) / R["unit_land_km2"])
    for k, (src, col) in enumerate((("Real", C_REAL), ("Generated", C_GEN))):
        v = np.array([np.mean(x) for x in jd[src].values()])
        jit = (np.random.default_rng(2).random(len(v)) - 0.5) * 0.35
        ax.scatter(k + jit, v, s=16, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([k - 0.3, k + 0.3], [np.median(v)] * 2, color=col, lw=2.5, solid_capstyle="round")
        ax.text(k + 0.33, np.median(v), f"{np.median(v):.0f}", va="center", fontsize=8.5, color=INK)
    ax.set_yscale("log")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Real", "Generated"])
    ax.set_xlim(-0.6, 1.8)
    ax.set_title("B. Junctions per km² of land (log scale;\n dot = town, line = median)", fontsize=10, loc="left")
    panels = [("grade_med", "C. Median grade of a street link (%)", 100, (0, 30)),
              ("len", "D. Length between junctions (m)", 1, (0, 250)),
              ("stroke_len", "E. Continuous street length (m):\n links joined straight through junctions", 1, (0, 3000)),
              ("contour_idx", "F. Fall-line index on land > 10 %\n(0 = along contours, 1 = straight uphill)", 1, (0, 1))]
    groups = [("main", [0, 1], "Main"), ("ordinary", [2], "Ordinary"), ("minor", [3], "Pedestrian-type")]
    for ax, (f, title, mul, lim) in zip(axs.ravel()[2:], panels):
        pos = 0
        ticks, labels = [], []
        for gname, cs, glab in groups:
            for src, df, col in (("Real", dfr, C_REAL), ("Gen.", dfg, C_GEN)):
                d = df[df.cls.isin(cs)]
                if f == "len":
                    d = d[d.interior]
                d = d[np.isfinite(d[f])]
                v = d.groupby(["town"])[f].median().dropna() * mul
                if len(d) >= 20:
                    q = np.nanpercentile(d[f] * mul, [25, 50, 75])
                    ax.add_patch(plt.Rectangle((pos - 0.32, q[0]), 0.64, q[2] - q[0], color=col, alpha=0.22, lw=0))
                    ax.plot([pos - 0.32, pos + 0.32], [q[1], q[1]], color=col, lw=2.5, solid_capstyle="round")
                jit = (np.random.default_rng(1).random(len(v)) - 0.5) * 0.4
                ax.scatter(pos + jit, v.values, s=12, color=col, edgecolor="white", linewidth=0.5, zorder=3)
                ticks.append(pos)
                labels.append(src)
                pos += 0.8
            ax.text(pos - 1.2, lim[1], glab, ha="center", va="top", fontsize=8.5, color=INK2)
            pos += 0.55
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(*lim)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
    for ax in axs.ravel():
        ax.grid(True, axis="y" if ax is not axs[0, 0] else "x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Real hill towns vs the base neural generator, by road class (22 train-H towns)", x=0.01, ha="left",
                 fontsize=12.5, color=INK)
    fig.text(0.01, 0.935, "C-F: shaded bar = middle half of all street links, line = median, dots = one town's median "
             "(generated: 4 seeds per town). Classes are OSM tags for real towns and the generator's own label per step.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig1_classes_real_vs_generated.png")
    plt.close(fig)

    # Figure 2: density by land-slope class (main / ordinary), real vs generated + window analysis
    S = json.loads((OUT / "summary.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(12, 8), dpi=150)
    ax = axs[0]
    x = np.arange(5)
    for src, recs, col, off in (("Real", [R for R in real if R["town"] in common], C_REAL, -0.2), ("Generated", gen, C_GEN, 0.2)):
        for gi, (cs, mk, lab) in enumerate((([0, 1], "o", "main roads"), ([0, 1, 2, 3], "s", "all streets"))):
            per = defaultdict(list)
            for R in recs:
                km, area = np.array(R["density"]["km"]), np.array(R["density"]["land_km2"])
                per[R["town"]].append(np.where(area > 0.05, km[cs].sum(0) / np.maximum(area, 1e-9), np.nan))
            m = np.array([np.nanmean(v, 0) for v in per.values()])
            med = np.nanmedian(m, 0)
            ax.plot(x + off, med, marker=mk, ms=8, lw=2, color=col, ls="-" if gi == 0 else "--",
                    markeredgecolor="white", label=f"{src}: {lab}")
    ax.set_xticks(x)
    ax.set_xticklabels([s + " %" for s in SLOPE_NAMES])
    ax.set_xlabel("Land slope class")
    ax.set_ylabel("Street length per land area (km/km², median over towns, log scale)")
    ax.set_yscale("log")
    ax.set_title("A. How much road, by land slope", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax = axs[1]
    if "Q4" in S:
        W = [int(w) for w in S["Q4"]["windows"]]
        r2 = [S["Q4"]["windows"][str(w)]["r2_within_town"] for w in W]
        cv = [S["Q4"]["windows"][str(w)]["median_within_town_cv"] for w in W]
        ax.plot(W, r2, marker="o", color=C_REAL, lw=2, label="share of within-town density variation\npredictable from terrain + position (held-out towns)")
        ax.plot(W, cv, marker="s", color="#1baf7a", lw=2, ls="--", label="within-town variation of density (CV)")
        ax.axvline(192, color=INK2, lw=1, ls=":")
        ax.text(196, 0.02, "turtle's 192 m view", fontsize=8.5, color=INK2)
        rng_ = S["Q4"]["variogram_32m"]["range_m_median"]
        ax.axvline(rng_, color="#6250d6", lw=1, ls="-.")
        ax.text(rng_ * 1.03, 0.72, f"density correlation range\n(variogram, median {rng_:.0f} m)", fontsize=8.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks(W)
        ax.set_xticklabels([str(w) for w in W], fontsize=8.5)
        ax.set_xlabel("Window side (m)")
        ax.set_ylim(0, 1.3)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_title("B. Real towns: how density varies with window size", loc="left", fontsize=11)
    fig.suptitle("Street density: real train-H towns vs the base neural generator, and the choice of control window",
                 x=0.01, ha="left", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "fig2_density_slope_and_window.png")
    plt.close(fig)
    print("figs written to", OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["real", "gen", "density", "report", "figs"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    T = train_table()
    if a.stage == "real":
        save("real", run_pool(town_real, list(T.index), a.workers))
    elif a.stage == "gen":
        jobs = [(t, s) for t in sorted(p.name for p in LOOK.iterdir() if p.is_dir() and p.name != "sealed")
                for s in (1, 2, 3, 4) if (LOOK / t / "a0" / f"s{s:02d}.json.gz").exists()]
        bad = [t for t, _ in jobs if t not in T.index]
        if bad:
            raise SystemExit(f"refused: {bad}")
        save("gen", run_pool(town_gen, jobs, a.workers))
    elif a.stage == "density":
        save("density", run_pool(town_density, list(T.index), a.workers))
    elif a.stage == "report":
        report()
    else:
        figs()


if __name__ == "__main__":
    main()
