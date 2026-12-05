"""M22 E2: learned main-road routing cost (maximum-margin planning) vs the hand cost, same router, same cap.

Protocol: docs/M22_LOG.md, section "E2 protocol" (committed before any full run). Plan: docs/M22_PLAN.md sec. 6 layer 2,
sec. 7 (E2 row and pre-declared endpoint), sec. 9 rulings 4 and 9. Train data only: M20 train-H, E1 accepted (list read
from a file, E2_E1_LIST, default configs/m22_e2_e1_ids.txt = primary, amendment B walk; the strict-rule sensitivity
variant uses configs/m22_e2_e1_ids_strict.txt with E2_OUT=outputs/m22/e2_strict), M20 train-flat. Every id is refused if it is in the M20
dev / hold / study lists. Nothing else is read.

Stages (m22 runner contract: list / pending / run <id> / done <id> / summarize; one job per call, result written
atomically, a no-op if it exists):
    e2_prep    one job per town (CPU)            -> outputs/m22/e2/prep/<id>.pkl.gz
    e2_train   one job per arm x fold x seed (GPU if available, one CPU thread for Dijkstra)
                                                 -> outputs/m22/e2/models/<job>.pt
    e2_eval    one job per town (CPU)            -> outputs/m22/e2/eval/<id>.json
    summarize (of e2_eval) -> outputs/m22/e2/{e2_summary.csv, e2_folds.csv, e2_towns.csv, e2_summary.json, figures}
    python scripts/m22_e2_maincost.py <stage> list|pending|run <id>|done <id>|summarize

Design (reasons in the protocol):
* Main roads = OSM classes 0-1 (major, mid; the training coding of m22_road_classes) of real['vehicular']['unit_native'].
  Routing problems = links of the main-only subgraph (chains between nodes of degree != 2), >= 300 m, closed loops
  dropped (the M21 X7 rule). Real path = the link polyline.
* Grid: terrain32 (FABDEM 32 m) cubic to 8 m (as m21_structure.grid8), water nearest; 8-connected undirected graph,
  edges with |dz|/len > cap (default 0.12) do not exist. Each problem is routed in a square window = bbox of the real
  path + max(300 m, 0.5 x chord) (same window for every arm). Endpoints snapped to the nearest cell.
* Hand cost (X7 / C-proc): len * (1 + (g / 0.08)^2) * (6 if either cell is water).
* Learned cost: hand * exp(3 tanh(f / 3)), f = head(mean CNN embedding of the two cells, edge features). The head's
  last layer starts at zero, so training starts from the hand cost; the model learns a bounded multiplicative
  correction (x e^-3 .. x e^3). Cell features: slope, dz/dx, dz/dy (aspect as components), curvature (Laplacian of z
  smoothed at 16 m), TPI at 100 m and 300 m, water, GHSL built-up share (100 m, bilinear). Edge features: along-edge
  grade g, g^2, cross slope |grad z . n|. Direction-dependence: costs live on the 4 undirected edge directions; aspect
  relative to the route enters through along / cross slope of each edge. The street network is never an input.
* Loss (Ratliff, Bagnell & Zinkevich 2006, multiplicative loss augmentation): per problem
      [ c(real) - c_aug(P*) ] / len(real),  P* = argmin_P c_aug(P),  c_aug(e) = c(e) (1 - alpha * min(1, d_e / 50 m)),
  d_e = distance of the edge from the real path (cells). Multiplicative so that every augmented cost stays positive
  (Dijkstra stays exact). c(real) is evaluated on the real path's 8-connected cell chain with the uncapped cost (real
  roads may exceed the cap on the DEM; the cap only restricts the planner). Plus lam * mean(f^2) toward the hand cost.
  Towns weigh equally (mean over a town's problems), or by country-capped weights (arm cw, rule C1).
* Endpoint (plan sec. 7): per town, share of real main-road length (problems' real paths, 5 m samples) within 50 m of
  the routed path, unreachable problems count 0 (the cap and window make reachability identical for every arm).
  Learned = mean of 3 seeds of the model whose fold excludes the town. Town-level paired difference learned - hand;
  95 % interval: town bootstrap (B = 10,000, seed 0, percentile); p: sign-flip (B = 10,000, seed 0).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import gzip
import hashlib
import json
import math
import pickle
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
OUT = Path(os.environ.get("E2_OUT", ROOT / "outputs" / "m22" / "e2"))
PREP, MODELS, EVAL = OUT / "prep", OUT / "models", OUT / "eval"
WALK = ROOT / "data" / "processed" / "m20" / "walk"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
E1_LIST = Path(os.environ.get("E2_E1_LIST", ROOT / "configs" / "m22_e2_e1_ids.txt"))
E1_RES = ROOT / "data" / "processed" / "m22" / "walk" / "e1" / "results"
TERRAIN = ROOT / "outputs" / "m22" / "terrain" / "terrain_measures.csv"
EXCLUDE = os.environ.get("E2_EXCLUDE")              # map-completeness rule: file of excluded ids (outputs/m22/e1_lists)
ONLY = os.environ.get("E2_ONLY")                    # smoke tests: comma-separated ids restrict every stage

# ---------------------------------------------------------------- fixed parameters (protocol)
RES, CAP, G0, WATER_X = 8.0, float(os.environ.get("E2_CAP", 0.12)), 0.08, 6.0
MIN_ROUTE, TOL, MARGIN_MIN = 300.0, 50.0, 300.0
N_FOLDS, SEEDS = 5, (0, 1, 2)
FLAT_RATIO = 5                                      # hill : flat = 5 : 1 by town count (PI, 4 Dec)
ALPHA, LAM, LR, EPOCHS = 0.5, 0.01, 1e-3, int(os.environ.get("E2_EPOCHS", 12))
FMAX, EMB, WIDTH = 3.0, 16, 32
LOWPASS_SIGMA = 48.0                                # m, leakage-control arm: CNN inputs from z smoothed at 48 m
COUNTRY_CAP = 0.20
LOCO = ("BRA", "ITA")
NB4 = [(0, 1), (1, 0), (1, 1), (1, -1)]             # undirected edge directions (anchor cell A, B = A + d)


def put_bytes(f: Path, b: bytes):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_bytes(b)
    os.replace(tmp, f)


def put_json(f: Path, obj):
    put_bytes(f, json.dumps(obj, indent=1, default=float).encode())


# ---------------------------------------------------------------- towns (train only)
def sealed_ids() -> set:
    import pandas as pd
    s = set()
    for n in ("dev", "hold", "study"):
        s |= set(pd.read_csv(LISTS / f"{n}.csv.gz", usecols=["id"]).id)
    return s


def h8(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def towns() -> list[dict]:
    """[{id, set (M20H | E1 | M20F), iso3, fold}], frozen to outputs/m22/e2/towns.json at first call."""
    f = OUT / "towns.json"
    e1 = [l.strip() for l in E1_LIST.read_text().splitlines() if l.strip() and not l.startswith("#")]
    if f.exists():
        T = json.loads(f.read_text())
        if sorted(t["id"] for t in T if t["set"] == "E1") != sorted(e1):   # one frozen town set per output dir
            raise SystemExit(f"refused: {f} was frozen from another E1 list than {E1_LIST} (use another E2_OUT)")
    else:
        import pandas as pd
        own = set(pd.read_csv(LISTS / "train.csv.gz", usecols=["id"]).id)
        bad = sealed_ids()
        T = []
        for a in csv.DictReader(open(WALK / "train_accepted.csv")):
            T.append({"id": a["id"], "set": "M20H", "iso3": a["iso3"]})
        for i in e1:
            r = json.loads((E1_RES / f"{i}.json").read_text())
            if r.get("outcome") != "accepted":
                raise SystemExit(f"refused: E1 {i} is not accepted")
            T.append({"id": i, "set": "E1", "iso3": r["iso3"]})
        hill = len(T)
        flat = sorted(csv.DictReader(open(WALK / "train_flat_accepted.csv")), key=lambda a: h8(a["id"]))
        T += [{"id": a["id"], "set": "M20F", "iso3": a["iso3"]} for a in flat[:hill // FLAT_RATIO]]
        ids = [t["id"] for t in T]
        if len(set(ids)) != len(ids):
            raise SystemExit("refused: duplicate ids")
        leak = [t["id"] for t in T if t["id"] in bad or (t["set"] != "E1" and t["id"] not in own)]
        if leak:
            raise SystemExit(f"refused (not train): {leak}")
        for s in ("M20H", "E1", "M20F"):                   # folds: round robin in hash order, within each set
            for k, t in enumerate(sorted((t for t in T if t["set"] == s), key=lambda t: h8(t["id"]))):
                t["fold"] = k % N_FOLDS
        put_json(f, T)
        put_json(OUT / "towns_source.json", {"e1_list": str(E1_LIST), "e1_list_sha256":
                 hashlib.sha256(E1_LIST.read_bytes()).hexdigest(), "n": len(T), "frozen_utc": time.strftime(
                 "%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    if ONLY:
        keep = set(ONLY.split(","))
        T = [t for t in T if t["id"] in keep]
    return T


def load_real(t: dict) -> dict:
    from m20_towns import load_town
    if t["set"] == "E1":
        import m22_e1_walk as E
        r = load_town(t["id"], E.P22())
    else:
        import m20_devlook as DL
        r = load_town(t["id"], DL.paths("train"))
    assert r["id"] == t["id"] and r.get("split") in ("train", "train_flat", None), (t["id"], r.get("split"))
    return r


# ---------------------------------------------------------------- prep (CPU, per town)
def grid8(real):
    from scipy import ndimage
    t32 = real["terrain32"]
    L = float(real["L"])
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    xs = np.arange(0, L, RES) + RES / 2
    ys = L - (np.arange(0, L, RES) + RES / 2)
    RR, CC = np.meshgrid((t32["y1"] - ys) / t32["res"] - 0.5, (xs - t32["x0"]) / t32["res"] - 0.5, indexing="ij")
    z = ndimage.map_coordinates(Z, [RR, CC], order=3, mode="nearest")
    wat = ndimage.map_coordinates(np.asarray(t32["water"], float), [RR, CC], order=0, mode="nearest") > 0.5
    return z, wat, xs, ys


def built_share(real, xs, ys) -> np.ndarray:
    """GHS-BUILT-S E2020 100 m (m2 built per cell / 1e4), bilinear at the 8 m cell centres (Mollweide tiles via
    m20_walk.built_tile, which downloads a missing tile once)."""
    import rasterio
    from pyproj import Transformer
    from scipy import ndimage
    import m20_walk as W
    XX, YY = np.meshgrid(xs + real["origin_utm_sw"][0], ys + real["origin_utm_sw"][1])
    mx, my = Transformer.from_crs(real["crs"], "ESRI:54009", always_xy=True).transform(XX.ravel(), YY.ravel())
    out = np.zeros(mx.size)
    for corner in {(x, y) for x in (mx.min(), mx.max()) for y in (my.min(), my.max())}:
        with rasterio.open(W.built_tile(*corner)) as src:
            b = src.bounds
            m = (mx >= b.left) & (mx < b.right) & (my > b.bottom) & (my <= b.top)
            if not m.any():
                continue
            win = rasterio.windows.from_bounds(max(b.left, mx[m].min() - 300), max(b.bottom, my[m].min() - 300),
                                               min(b.right, mx[m].max() + 300), min(b.top, my[m].max() + 300),
                                               src.transform).round_offsets().round_lengths()
            A = src.read(1, window=win).astype(float)
            A = np.where(A == src.nodata, 0, A) if src.nodata is not None else A
            tr = src.window_transform(win)
            c = (mx[m] - tr.c) / tr.a - 0.5
            r = (my[m] - tr.f) / tr.e - 0.5
            out[m] = ndimage.map_coordinates(A, [r, c], order=1, mode="nearest") / 1e4
    return np.clip(out.reshape(XX.shape), 0, 1)


def cell_feats(z, wat, built, sigma_m: float = 0.0) -> np.ndarray:
    """(8, H, W) float32 cell features; z low-passed at sigma_m first if > 0 (leakage-control arm)."""
    from scipy import ndimage
    if sigma_m > 0:
        z = ndimage.gaussian_filter(z, sigma_m / RES, mode="nearest")
    gy, gx = np.gradient(z, RES)
    gx, gy = gx, -gy                                         # east, north
    slope = np.hypot(gx, gy)
    zs = ndimage.gaussian_filter(z, 16 / RES, mode="nearest")
    curv = ndimage.laplace(zs) / RES ** 2
    tpi1 = z - ndimage.uniform_filter(z, int(100 / RES) | 1, mode="nearest")
    tpi3 = z - ndimage.uniform_filter(z, int(300 / RES) | 1, mode="nearest")
    F = np.stack([slope / 0.2, gx / 0.2, gy / 0.2, np.clip(curv / 0.01, -5, 5), np.clip(tpi1 / 10, -5, 5),
                  np.clip(tpi3 / 25, -5, 5), wat.astype(float), built])
    return F.astype(np.float32)


def links_main(g):
    """Chains of the class 0-1 subgraph between nodes of degree != 2: [(polyline, length)], >= MIN_ROUTE, no loops."""
    nodes, edges, cls = np.asarray(g.nodes, float), np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    E = edges[np.isin(cls, (0, 1))]
    adj = defaultdict(list)
    for k, (a, b) in enumerate(E):
        if a != b:
            adj[a].append((b, k))
            adj[b].append((a, k))
    seen, out = set(), []
    for s in [n for n in adj if len(adj[n]) != 2]:
        for nb, k in adj[s]:
            if k in seen:
                continue
            seen.add(k)
            path, cur = [s], nb
            while True:
                path.append(cur)
                if len(adj[cur]) != 2 or cur == s:
                    break
                nxt, k2 = next(((n, kk) for n, kk in adj[cur] if kk not in seen), (None, None))
                if nxt is None:
                    break
                seen.add(k2)
                cur = nxt
            P = nodes[path]
            Lp = float(np.hypot(*np.diff(P, axis=0).T).sum())
            if path[0] != path[-1] and Lp >= MIN_ROUTE:
                out.append((P, Lp))
    return out


def chain_cells(P, xs, ys, H, W):
    """8-connected cell chain of polyline P (2 m resample, consecutive duplicates removed, gaps filled)."""
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / 2.0)) + 1))
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    c = np.clip(np.round((Q[:, 0] - xs[0]) / RES).astype(int), 0, W - 1)
    r = np.clip(np.round((ys[0] - Q[:, 1]) / RES).astype(int), 0, H - 1)
    out = [(r[0], c[0])]
    for rr, cc in zip(r[1:], c[1:]):
        r0, c0 = out[-1]
        while (rr, cc) != (r0, c0):
            r0 += int(np.sign(rr - r0))
            c0 += int(np.sign(cc - c0))
            out.append((r0, c0))
    return np.array(out, int)


def prep_town(t: dict) -> dict:
    real = load_real(t)
    z, wat, xs, ys = grid8(real)
    H, W = z.shape
    links = links_main(real["vehicular"]["unit_native"])
    probs, boxes = [], []
    for P, Lp in links:
        m = max(MARGIN_MIN, 0.5 * float(np.hypot(*(P[-1] - P[0]))))
        x0, x1 = P[:, 0].min() - m, P[:, 0].max() + m
        y0, y1 = P[:, 1].min() - m, P[:, 1].max() + m
        c0, c1 = max(0, int((x0 - xs[0]) // RES)), min(W, int((x1 - xs[0]) // RES) + 2)
        r0, r1 = max(0, int((ys[0] - y1) // RES)), min(H, int((ys[0] - y0) // RES) + 2)
        boxes.append((r0, r1, c0, c1))
        probs.append({"P": P.astype(np.float64), "len": Lp, "box": [r0, r1, c0, c1]})
    if probs:                                                # crop the town to the union of windows
        R0, R1 = min(b[0] for b in boxes), max(b[1] for b in boxes)
        C0, C1 = min(b[2] for b in boxes), max(b[3] for b in boxes)
    else:
        R0, R1, C0, C1 = 0, 1, 0, 1
    sl = (slice(R0, R1), slice(C0, C1))
    built = built_share(real, xs[C0:C1], ys[R0:R1]) if probs else np.zeros((1, 1))
    zc, wc = z[sl], wat[sl]
    xs_c, ys_c = xs[C0:C1], ys[R0:R1]
    for p in probs:
        r0, r1, c0, c1 = p["box"]
        p["box"] = [r0 - R0, r1 - R0, c0 - C0, c1 - C0]
        p["chain"] = chain_cells(p["P"], xs_c, ys_c, *zc.shape)
    return {"id": t["id"], "set": t["set"], "iso3": t["iso3"], "fold": t["fold"], "z": zc.astype(np.float32),
            "wat": wc, "built": built.astype(np.float32), "xs": xs_c, "ys": ys_c, "probs": probs,
            "main_km_unit": float(sum(Lp for _, Lp in links)) / 1000}


# ---------------------------------------------------------------- graph pieces (shared by both arms)
def edge_geom(z, wat):
    """Per direction k: along grade g (H, W) for edge A=(r, c) -> B=(r+dr, c+dc) (NaN where B is outside), length,
    water flag, cross slope."""
    gy, gx = np.gradient(z, RES)
    gx, gy = gx, -gy
    H, W = z.shape
    G, WT, X = [], [], []
    for dr, dc in NB4:
        L = RES * math.hypot(dr, dc)
        g = np.full((H, W), np.nan)
        w = np.zeros((H, W), bool)
        x = np.zeros((H, W))
        ra, rb = max(0, -dr), H - max(0, dr)
        ca, cb = max(0, -dc), W - max(0, dc)
        A = (slice(ra, rb), slice(ca, cb))
        B = (slice(ra + dr, rb + dr), slice(ca + dc, cb + dc))
        g[A] = np.abs(z[B] - z[A]) / L
        w[A] = wat[A] | wat[B]
        ex, ey = dc / math.hypot(dr, dc), -dr / math.hypot(dr, dc)     # edge direction in (east, north)
        mx, my = (gx[A] + gx[B]) / 2, (gy[A] + gy[B]) / 2
        x[A] = np.abs(-ey * mx + ex * my)                              # |grad z . n|, n = normal of the edge
        G.append(g)
        WT.append(w)
        X.append(x)
    return np.stack(G), np.stack(WT), np.stack(X)


def hand_cost(G, WT):
    lens = np.array([RES * math.hypot(*d) for d in NB4])[:, None, None]
    return lens * (1 + (G / G0) ** 2) * np.where(WT, WATER_X, 1.0)


def csr_window(C, G, box, cap):
    """Undirected CSR graph of window box from per-direction costs C (4, H, W); edges with g > cap or NaN absent."""
    from scipy.sparse import coo_matrix
    r0, r1, c0, c1 = box
    h, w = r1 - r0, c1 - c0
    idx = np.arange(h * w).reshape(h, w)
    I, J, V = [], [], []
    for k, (dr, dc) in enumerate(NB4):
        ra, rb = max(0, -dr), h - max(0, dr)
        ca, cb = max(0, -dc), w - max(0, dc)
        Cw = C[k, r0 + ra:r0 + rb, c0 + ca:c0 + cb]
        Gw = G[k, r0 + ra:r0 + rb, c0 + ca:c0 + cb]
        ok = np.isfinite(Gw) & (Gw <= cap) & np.isfinite(Cw)
        a = idx[ra:rb, ca:cb][ok]
        b = idx[ra + dr:rb + dr, ca + dc:cb + dc][ok]
        I += [a, b]
        J += [b, a]
        V += [Cw[ok], Cw[ok]]
    I, J, V = map(np.concatenate, (I, J, V))
    return coo_matrix((V, (I, J)), shape=(h * w, h * w)).tocsr()


def route(C, G, p, cap):
    """Dijkstra in p's window; returns the cell chain (n, 2) in town-crop coordinates, or None if unreachable."""
    from scipy.sparse.csgraph import dijkstra
    r0, r1, c0, c1 = p["box"]
    w = c1 - c0
    a, b = p["chain"][0], p["chain"][-1]
    s, d = (a[0] - r0) * w + a[1] - c0, (b[0] - r0) * w + b[1] - c0
    D, pr = dijkstra(csr_window(C, G, p["box"], cap), indices=int(s), return_predecessors=True)
    if not np.isfinite(D[d]):
        return None
    out, x = [], int(d)
    while x != s and x >= 0:
        out.append(x)
        x = pr[x]
    out.append(int(s))
    rr, cc = np.divmod(np.array(out[::-1]), w)
    return np.c_[rr + r0, cc + c0]


def chain_edges(ch):
    """(k, r, c) anchor index of every step of an 8-connected chain (consecutive duplicates already removed)."""
    d = np.diff(ch, axis=0)
    ks, rs, cs = [], [], []
    for (dr, dc), (r, c) in zip(d, ch[:-1]):
        if (dr, dc) in NB4:
            k = NB4.index((dr, dc)); ra, ca = r, c
        else:
            k = NB4.index((-dr, -dc)); ra, ca = r + dr, c + dc
        ks.append(k); rs.append(ra); cs.append(ca)
    return np.array(ks, int), np.array(rs, int), np.array(cs, int)


# ---------------------------------------------------------------- model
def build_model():
    import torch
    import torch.nn as nn

    class CostNet(nn.Module):
        """Cell CNN (8 -> 16 embedding, dilations 1-2-4-8-16, receptive field ~ 500 m) + shared edge head."""
        def __init__(self):
            super().__init__()
            L = [nn.Conv2d(8, WIDTH, 3, padding=1), nn.GELU()]
            for d in (2, 4, 8, 16):
                L += [nn.Conv2d(WIDTH, WIDTH, 3, padding=d, dilation=d), nn.GELU()]
            L += [nn.Conv2d(WIDTH, EMB, 1)]
            self.cnn = nn.Sequential(*L)
            self.head = nn.Sequential(nn.Conv2d(EMB + 3, WIDTH, 1), nn.GELU(), nn.Conv2d(WIDTH, 1, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, F, G, X):
            """F (8, H, W), G / X (4, H, W) along / cross slope -> f (4, H, W) log cost multiplier."""
            e = self.cnn(F[None])[0]
            fs = []
            for k, (dr, dc) in enumerate(NB4):
                eb = torch.roll(e, shifts=(-dr, -dc), dims=(1, 2))        # value at B = A + d (wrap is masked by NaN g)
                g = torch.nan_to_num(G[k], nan=0.0)
                inp = torch.cat([(e + eb) / 2, (g / G0)[None], ((g / G0) ** 2 / 10)[None], (X[k] / G0)[None]])
                fs.append(self.head(inp[None])[0, 0])
            f = torch.stack(fs)
            return FMAX * torch.tanh(f / FMAX)

    return CostNet()


def n_params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def load_prep(i: str) -> dict:
    return pickle.loads(gzip.decompress((PREP / f"{i}.pkl.gz").read_bytes()))


def tensors(d: dict, arm: str, dev):
    import torch
    z = d["z"].astype(float)
    G, WT, X = edge_geom(z, d["wat"])
    sigma = LOWPASS_SIGMA if arm == "lowpass" else 0.0
    F = cell_feats(z, d["wat"], d["built"].astype(float), sigma)
    if sigma:
        from scipy import ndimage
        G2, _, X2 = edge_geom(ndimage.gaussian_filter(z, sigma / RES, mode="nearest"), d["wat"])
    else:
        G2, X2 = G, X
    hand = hand_cost(G, WT)
    T = lambda a: torch.as_tensor(np.nan_to_num(a, nan=0.0), dtype=torch.float32, device=dev)
    return {"F": T(F), "Gf": torch.as_tensor(G2, dtype=torch.float32, device=dev), "X": T(X2), "hand": T(hand),
            "G": G, "hand_np": hand}


# ---------------------------------------------------------------- training jobs
def train_jobs() -> list[str]:
    J = [f"main_f{f}_s{s}" for f in range(N_FOLDS) for s in SEEDS]
    J += [f"cw_f{f}_s0" for f in range(N_FOLDS)] + [f"lowpass_f{f}_s0" for f in range(N_FOLDS)]
    J += [f"loco{c}_s0" for c in LOCO]
    return J


def parse_job(j: str):
    arm, *rest = j.split("_")
    seed = int(rest[-1][1:])
    fold = int(rest[0][1:]) if rest[0].startswith("f") else None
    return arm, fold, seed


def train_set(arm: str, fold, T: list[dict]) -> list[dict]:
    if arm.startswith("loco"):
        return [t for t in T if t["iso3"] != arm[4:]]
    return [t for t in T if t["fold"] != fold]


def country_weights(T: list[dict]) -> dict:
    """Rule C1: equal within a country; smallest change from uniform so that no country exceeds COUNTRY_CAP of total
    weight (iterative capping and renormalisation)."""
    n = defaultdict(int)
    for t in T:
        n[t["iso3"]] += 1
    share = {c: k / len(T) for c, k in n.items()}
    for _ in range(100):
        over = {c for c, s in share.items() if s > COUNTRY_CAP + 1e-12}
        if not over:
            break
        free = 1 - COUNTRY_CAP * len(over)
        rest = sum(s for c, s in share.items() if c not in over)
        if rest <= 0 or free <= 0:                            # too few countries to satisfy the cap: leave as is
            break
        share = {c: COUNTRY_CAP if c in over else s * free / rest for c, s in share.items()}
    return {t["id"]: share[t["iso3"]] / n[t["iso3"]] * len(T) for t in T}


def run_train(j: str):
    import torch
    f = MODELS / f"{j}.pt"
    if f.exists():
        return 0
    arm, fold, seed = parse_job(j)
    T = [t for t in train_set(arm, fold, towns()) if (PREP / f"{t['id']}.pkl.gz").exists()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    wts = country_weights(T) if arm == "cw" else {t["id"]: 1.0 for t in T}
    data = []
    for t in T:
        d = load_prep(t["id"])
        if d["probs"]:
            data.append((t["id"], d))
    model = build_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    hist, t0 = [], time.time()
    n_dij = 0
    for ep in range(EPOCHS):
        tot, nb = 0.0, 0
        for ti in rng.permutation(len(data)):
            tid, d = data[ti]
            X = tensors(d, arm, dev)
            fmap = model(X["F"], X["Gf"], X["X"])
            C = X["hand"] * torch.exp(fmap)
            Cn = C.detach().cpu().numpy()
            terms = []
            for p in d["probs"]:
                r0, r1, c0, c1 = p["box"]
                from scipy import ndimage
                m = np.ones((r1 - r0, c1 - c0), bool)
                m[p["chain"][:, 0] - r0, p["chain"][:, 1] - c0] = False
                dist = ndimage.distance_transform_edt(m) * RES
                ell = np.zeros((r1 - r0, c1 - c0))
                ell[:] = np.minimum(1.0, dist / TOL)
                disc = np.ones_like(Cn)
                for k, (dr, dc) in enumerate(NB4):
                    eb = np.roll(ell, (-dr, -dc), axis=(0, 1))
                    disc[k, r0:r1, c0:c1] = 1 - ALPHA * np.maximum(ell, eb)
                ch = route(Cn * disc, X["G"], p, CAP)
                n_dij += 1
                if ch is None:
                    continue
                kr, rr, cr = chain_edges(p["chain"])
                kp, rp, cp = chain_edges(ch)
                dsc = torch.as_tensor(disc[kp, rp, cp], dtype=torch.float32, device=dev)
                l_real = C[kr, rr, cr].sum()
                l_plan = (C[kp, rp, cp] * dsc).sum()
                terms.append((l_real - l_plan) / p["len"])
            if not terms:
                continue
            loss = wts[tid] * (torch.stack(terms).mean() + LAM * (fmap ** 2).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "s": round(time.time() - t0, 1)})
        print(j, hist[-1], flush=True)
    meta = {"job": j, "arm": arm, "fold": fold, "seed": seed, "train_ids": [t for t, _ in data], "n_params":
            n_params(model), "epochs": EPOCHS, "alpha": ALPHA, "lam": LAM, "lr": LR, "cap": CAP, "hist": hist,
            "dijkstra_calls": n_dij, "seconds": round(time.time() - t0, 1), "device": str(dev),
            "host": platform.node(), "torch": torch.__version__,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    MODELS.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    torch.save({"state": model.state_dict(), "meta": meta}, tmp)
    os.replace(tmp, f)
    put_json(MODELS / f"{j}.json", meta)
    return 0


# ---------------------------------------------------------------- evaluation (CPU, per town)
def overlap(A, B, tol=TOL):
    import shapely
    seg = np.hypot(*np.diff(A, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / 5.0)) + 1))
    Q = np.c_[np.interp(t, s, A[:, 0]), np.interp(t, s, A[:, 1])]
    d = shapely.distance(shapely.points(Q), shapely.LineString(B) if len(B) > 1 else shapely.Point(B[0]))
    return float((d <= tol).mean())


def eval_arms(t: dict) -> list[tuple[str, str]]:
    """(arm label, model job) for town t: the models whose training excluded t."""
    A = [(f"main_s{s}", f"main_f{t['fold']}_s{s}") for s in SEEDS]
    A += [("cw", f"cw_f{t['fold']}_s0"), ("lowpass", f"lowpass_f{t['fold']}_s0")]
    A += [(f"loco{t['iso3']}", f"loco{t['iso3']}_s0")] if t["iso3"] in LOCO else []
    return A


def run_eval(i: str):
    import torch
    f = EVAL / f"{i}.json"
    if f.exists():
        return 0
    t = next(t for t in towns() if t["id"] == i)
    d = load_prep(i)
    if not d["probs"]:                    # no problem (1x1 placeholder crop, np.gradient fails): record and stop
        put_json(f, {"id": i, "set": t["set"], "iso3": t["iso3"], "fold": t["fold"], "n_probs": 0, "rows": [],
                     "note": "no main-road problem; dropped by the protocol"})
        return 0
    torch.set_num_threads(1)
    costs = {}
    X = tensors(d, "main", "cpu")
    costs["hand"] = X["hand_np"]
    missing = []
    for lab, job in eval_arms(t):
        mf = MODELS / f"{job}.pt"
        if not mf.exists():
            missing.append(job)
            continue
        m = build_model()
        ck = torch.load(mf, map_location="cpu", weights_only=False)       # our own file
        assert i not in ck["meta"]["train_ids"], (i, job)
        m.load_state_dict(ck["state"])
        Xa = X if lab != "lowpass" else tensors(d, "lowpass", "cpu")
        with torch.no_grad():
            costs[lab] = X["hand_np"] * np.exp(m(Xa["F"], Xa["Gf"], Xa["X"]).numpy())
    if missing:
        raise SystemExit(f"{i}: models missing {missing}")
    rows, paths = [], {}
    xs, ys = d["xs"], d["ys"]
    for n, p in enumerate(d["probs"]):
        row = {"prob": n, "real_m": p["len"]}
        P = p["P"]
        cand = {"straight": np.array([P[0], P[-1]])}
        for lab, C in costs.items():
            ch = route(C, X["G"], p, CAP)
            cand[lab] = None if ch is None else np.vstack([P[:1], np.c_[xs[ch[:, 1]], ys[ch[:, 0]]], P[-1:]])
        for lab, Q in cand.items():
            row[f"{lab}_ok"] = Q is not None
            row[f"{lab}_ov50"] = 0.0 if Q is None else overlap(P, Q)
            row[f"{lab}_ov50_p"] = np.nan if Q is None else overlap(Q, P)
        rows.append(row)
        paths[n] = {k: (None if v is None else v.astype(np.float32)) for k, v in cand.items()
                    if k in ("hand", "main_s0")}
    W = sum(r["real_m"] for r in rows)
    arms = ["straight", "hand", *[a for a, _ in eval_arms(t)]]
    rec = {"id": i, "set": t["set"], "iso3": t["iso3"], "fold": t["fold"], "n_probs": len(rows),
           "real_km": W / 1000, "main_km_unit": d["main_km_unit"],
           "reach_share": (sum(r["hand_ok"] * r["real_m"] for r in rows) / W) if W else None,
           **{f"score_{a}": (sum(r[f"{a}_ov50"] * r["real_m"] for r in rows) / W) if W else None for a in arms},
           **{f"score_reach_{a}": (sum(r[f"{a}_ov50"] * r["real_m"] for r in rows if r["hand_ok"]) /
                                   max(1e-9, sum(r["real_m"] for r in rows if r["hand_ok"]))) if W else None
              for a in arms},
           "rows": rows, "host": platform.node(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if rows:
        rec["score_main"] = float(np.mean([rec[f"score_main_s{s}"] for s in SEEDS]))
        rec["score_reach_main"] = float(np.mean([rec[f"score_reach_main_s{s}"] for s in SEEDS]))
    put_bytes(EVAL / f"{i}.paths.pkl.gz", gzip.compress(pickle.dumps(paths), 3))
    put_json(f, rec)
    return 0


# ---------------------------------------------------------------- summary
def paired(d: np.ndarray, B: int = 10_000, seed: int = 0) -> dict:
    """Town-level paired differences: mean, bootstrap 95 % percentile interval, sign-flip two-sided p."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return {"n": len(d), "mean": float(d.mean()) if len(d) else np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    sf = (d[None] * rng.choice([-1.0, 1.0], (B, len(d)))).mean(1)
    p = (1 + (np.abs(sf) >= abs(d.mean()) - 1e-15).sum()) / (B + 1)
    return {"n": int(len(d)), "mean": float(d.mean()), "median": float(np.median(d)),
            "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "p": float(p),
            "n_pos": int((d > 0).sum()), "n_neg": int((d < 0).sum())}


def verdict(s: dict) -> str:
    if not np.isfinite(s.get("lo", np.nan)) or s["n"] < 10:
        return "descriptive (n < 10)"
    return "success" if s["mean"] > 0 and s["lo"] > 0 else "failure" if s["hi"] < 0 else "inconclusive"


def summarize():
    import pandas as pd
    R = [json.loads(f.read_text()) for f in sorted(EVAL.glob("*.json"))]
    R = [r for r in R if r["n_probs"] > 0]
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "rows"} for r in R])
    if df.empty:
        print("no evaluated towns with problems")
        return 0
    # slope bands: flat = M20F; hill A / B from the walk tables (band column), E1 from the E1 result
    band = {}
    for a in csv.DictReader(open(WALK / "train_accepted.csv")):
        band[a["id"]] = a["band"]
    for i in df.id[df.set == "E1"]:
        band[i] = json.loads((E1_RES / f"{i}.json").read_text()).get("band", "")
    df["band"] = [("flat" if s == "M20F" else band.get(i, "")) for i, s in zip(df.id, df.set)]
    if TERRAIN.exists():
        tm = pd.read_csv(TERRAIN)
        hill = tm[tm.set.isin(["E1", "M20H"])].u1b_grade_med
        q = np.quantile(hill, [1 / 3, 2 / 3])
        g = dict(zip(tm.id, tm.u1b_grade_med))
        df["u1b"] = df.id.map(g)
        df["u1b_t"] = [("na" if not np.isfinite(v) else "T1" if v <= q[0] else "T2" if v <= q[1] else "T3")
                       for v in df.u1b.fillna(np.nan)]
        u1b_cuts = [float(x) for x in q]
    else:
        df["u1b_t"], u1b_cuts = "na", None
    excl = set(Path(EXCLUDE).read_text().split()) if EXCLUDE else set()
    df["excluded_completeness"] = df.id.isin(excl)
    df["d_main"] = df.score_main - df.score_hand
    df["d_reach_main"] = df.score_reach_main - df.score_reach_hand
    df["d_cw"] = df.score_cw - df.score_hand
    df["d_lowpass"] = df.score_lowpass - df.score_hand
    rows = []

    def add(name, sub, col="d_main", note=""):
        s = paired(sub[col].values)
        rows.append({"analysis": name, "measure": col, **s, "verdict": verdict(s), "note": note,
                     "hand_mean": float(sub.score_hand.mean()), "straight_mean": float(sub.score_straight.mean())})

    add("PRIMARY all towns", df)
    add("all towns, reachable problems only", df, "d_reach_main")
    if excl:
        add("without completeness exclusions", df[~df.excluded_completeness])
    elif EXCLUDE:
        rows.append({"analysis": "without completeness exclusions", "note": f"0 towns excluded ({EXCLUDE}): "
                     "identical to the primary row"})
    else:
        rows.append({"analysis": "without completeness exclusions", "note": "hook only: E2_EXCLUDE not set"})
    for b in ("flat", "A", "B"):
        add(f"slope band {b}", df[df.band == b])
    for k in ("T1", "T2", "T3"):
        add(f"U1b tercile {k}", df[df.u1b_t == k], note=f"cuts {u1b_cuts}")
    for s in ("M20H", "E1", "M20F"):
        add(f"set {s}", df[df.set == s])
    add("C1 country-capped weights (cw arm)", df, "d_cw")
    cw = country_weights(df.to_dict("records"))
    s = df.d_main.values
    w = np.array([cw[i] for i in df.id])
    rows.append({"analysis": "C1 primary arm, towns reweighted (country <= 20 %)", "measure": "d_main",
                 "mean": float((s * w).sum() / w.sum()), "note": "weighted mean only"})
    for c in LOCO:
        sub = df[df.iso3 == c]
        if len(sub) and f"score_loco{c}" in sub:
            sub = sub.assign(d_loco=sub[f"score_loco{c}"] - sub.score_hand)
            add(f"C1 leave-one-country-out {c} (trained without {c})", sub, "d_loco")
            add(f"C1 {c} towns, primary arm", sub)
        add(f"C1 without {c} towns (primary arm)", df[df.iso3 != c])
    add("leakage control: low-pass (48 m) CNN inputs", df, "d_lowpass")
    S = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "e2_summary.csv", index=False)
    F = df.groupby("fold").agg(n=("id", "size"), hand=("score_hand", "mean"), learned=("score_main", "mean"),
                               d=("d_main", "mean"), straight=("score_straight", "mean")).reset_index()
    F.to_csv(OUT / "e2_folds.csv", index=False)
    df.to_csv(OUT / "e2_towns.csv", index=False)
    put_json(OUT / "e2_summary.json", {"primary": rows[0], "n_towns": len(df), "u1b_cuts": u1b_cuts, "cap": CAP,
                                       "e1_list": str(E1_LIST), "e1_list_sha256": hashlib.sha256(E1_LIST.read_bytes()).hexdigest(),
                                       "models": sorted(p.stem for p in MODELS.glob("*.pt"))})
    figs(df, R)
    print(S[["analysis", "n", "mean", "lo", "hi", "p", "verdict"]].to_string())
    return 0


def figs(df, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    d = df.sort_values("d_main").reset_index(drop=True)
    s = paired(d.d_main.values)
    fig, ax = plt.subplots(figsize=(12, 8))
    col = {"M20H": "#1f4e9c", "E1": "#7f8c8d", "M20F": "#c0392b"}
    ax.scatter(np.arange(len(d)), d.d_main, s=14, c=[col[x] for x in d.set], zorder=3)
    for k in range(len(d)):                                 # per-town seed spread (min-max over the 3 seeds)
        v = [d.loc[k, f"score_main_s{x}"] - d.loc[k, "score_hand"] for x in SEEDS]
        ax.plot([k, k], [min(v), max(v)], color="#bbb", lw=1, zorder=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.axhspan(s["lo"], s["hi"], color="#1f4e9c", alpha=0.15, label=f"mean {s['mean']:+.3f}, 95 % CI "
               f"[{s['lo']:+.3f}, {s['hi']:+.3f}] (town bootstrap), sign-flip p = {s['p']:.3f}")
    for k, v in col.items():
        ax.scatter([], [], c=v, s=14, label=k)
    ax.set_xlabel("town (sorted by difference)")
    ax.set_ylabel("learned - hand: share of real main-road length within 50 m")
    ax.set_title(f"M22 E2: learned (mean of 3 seeds, held-out fold) vs hand cost, cap {CAP:.0%}, {len(d)} towns")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "e2_paired.png", dpi=130)
    plt.close(fig)
    # six example towns: 2 most improved, 2 median, 2 most worsened (by d_main)
    k = len(d)
    pick = list(dict.fromkeys([k - 1, k - 2, k // 2, k // 2 - 1, 1, 0]))[:6] if k >= 6 else list(range(k))
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    ls_ = LightSource(315, 45)
    for ax, j in zip(axs.ravel(), pick):
        i = d.loc[j, "id"]
        P = load_prep(i)
        paths = pickle.loads(gzip.decompress((EVAL / f"{i}.paths.pkl.gz").read_bytes()))
        xs, ys = P["xs"], P["ys"]
        ext = [xs[0] - RES / 2, xs[-1] + RES / 2, ys[-1] - RES / 2, ys[0] + RES / 2]
        ax.imshow(ls_.hillshade(P["z"].astype(float), dx=RES, dy=RES, vert_exag=2), cmap="gray", extent=ext)
        ax.imshow(np.ma.masked_where(~P["wat"], P["wat"]), cmap="Blues", alpha=0.5, extent=ext, vmin=0, vmax=1.5)
        ax.add_collection(LineCollection([p["P"] for p in P["probs"]], colors="#c0392b", lw=2.4, zorder=3))
        for lab, c_ in (("hand", "#f39c12"), ("main_s0", "#1f4e9c")):
            L = [v[lab] for v in paths.values() if v.get(lab) is not None]
            ax.add_collection(LineCollection(L, colors=c_, lw=1.3, zorder=4))
        ax.set_title(f"{i} ({d.loc[j, 'set']}, band {d.loc[j, 'band']}): hand {d.loc[j, 'score_hand']:.2f}, "
                     f"learned {d.loc[j, 'score_main']:.2f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axs.ravel()[len(pick):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color="#c0392b", lw=2.4, label="real main road (problems)"),
                        Line2D([], [], color="#f39c12", lw=1.3, label="hand cost route"),
                        Line2D([], [], color="#1f4e9c", lw=1.3, label="learned cost route (seed 0)")],
               loc="lower center", ncol=3)
    fig.suptitle(f"M22 E2 examples (held-out fold), grade cap {CAP:.0%}")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(OUT / "e2_examples.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- stage contract
def run_prep(i: str):
    f = PREP / f"{i}.pkl.gz"
    if f.exists():
        return 0
    t = next(t for t in towns() if t["id"] == i)
    t0 = time.time()
    d = prep_town(t)
    d["seconds"] = round(time.time() - t0, 1)
    put_bytes(f, gzip.compress(pickle.dumps(d), 3))
    print(i, f"{len(d['probs'])} problems, crop {d['z'].shape}, {d['seconds']} s", flush=True)
    return 0


STAGES = {
    "e2_prep": (lambda: [t["id"] for t in towns()], lambda i: PREP / f"{i}.pkl.gz", run_prep),
    "e2_train": (train_jobs, lambda j: MODELS / f"{j}.pt", run_train),
    "e2_eval": (lambda: [t["id"] for t in towns()], lambda i: EVAL / f"{i}.json", run_eval),
}


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    st, cmd, *a = sys.argv[1:]
    ls, res, run = STAGES[st]
    if cmd == "list":
        print("\n".join(ls()))
    elif cmd == "pending":
        print("\n".join(j for j in ls() if not res(j).exists()))
    elif cmd == "done":
        return 0 if res(a[0]).exists() else 1
    elif cmd == "run":
        return run(a[0])
    elif cmd == "summarize":
        return summarize() if st == "e2_eval" else 0
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
