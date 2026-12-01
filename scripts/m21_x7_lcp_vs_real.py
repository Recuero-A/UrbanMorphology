"""M21 X7 (exploratory, no claim): do real hill-town main roads follow C-proc's least-cost path?

Method (fixed before any result was read):
  Towns: the 26 train-H towns of data/processed/m20/walk/train_accepted.csv (each checked against
  configs/m20_pool/lists/train.csv.gz and refused if in dev / hold / study). Nothing else is read.
  Ways: every OSM highway way of the town's cached pinned clip (data/processed/m20/towns/<id>/_highways.geojsonseq,
  the real stage's own export; no download), projected into the real.pkl domain frame and clipped to the unit polygon
  (a city's core). Class shares and per-class grades from these ways.
  Main roads: highway in trunk / primary / secondary / tertiary and their _link. Graph = shared vertices of the main
  ways only; routes = chains between nodes of degree != 2 (junctions >= 3 and endpoints, unit boundary cuts are
  endpoints); routes >= 300 m kept; closed loops dropped.
  Router: C-proc's own, imported unchanged from the m21-structure worktree (scripts/m21_structure.py): grid8 (FABDEM
  32 m elevation, cubic to an 8 m grid over the L box, water at 32 m), grid_graph (8 neighbours, edge cost
  len * (1 + (g / 0.08)^2) * (6 if water), edges with g > cap removed), scipy Dijkstra, path_cells. Endpoints snapped to
  the nearest 8 m cell (cell_of). Caps 0.08 / 0.12 (C-proc) / 0.15 / none (no cap, slope penalty kept). Baseline:
  the straight segment between the endpoints. C-proc's reuse discount, ring core x3 and centre / exit choice are NOT
  part of this test (they decide which pairs it connects, not how one pair is routed).
  Metrics per route and path P: overlap = share of real length (5 m samples) within 25 / 50 m of P, and of P's length
  within 25 / 50 m of real; length ratio len(P) / len(real); grades = |dz| / ds (arc length) with z bilinear from the same
  8 m grid, on 8 m arc-length resamples (real, straight) or on the LCP's own grid edges (the edges the cap acts on):
  max and p90 (changed from 10 m chord resamples after the UC_3370 test showed capped LCPs at 0.2+, an artefact of
  chords across grid corners; overlaps and every other definition unchanged). LCP-correct = both overlaps at 50 m >= 0.8
  (also reported at 25 m, and real-side only). Unreachable pairs (cap blocks an endpoint) are counted and reported; aggregates are over reachable
  pairs, with "unreachable = 0" as a variant. Route slope = mean FABDEM 32 m slope of land cells within 150 m of the
  endpoint segment, classes < 8 / 8-15 / 15-25 / >= 25 %. Town slope = wmedian_slope of the walk table, classes
  < 15 / 15-18 / >= 18 %. Bridge / tunnel share per route reported; grades also summarised without such routes.

    python scripts/m21_x7_lcp_vs_real.py run [--workers 3]   -> outputs/m21/x7_lcp_vs_real/{routes.csv,classes.csv,
                                                                  town_*.pkl.gz, summary.json}
    python scripts/m21_x7_lcp_vs_real.py figs
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import hashlib
import importlib.util
import json
import pickle
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / "UrbanismProject_m21"
CPROC = WT / "scripts" / "m21_structure.py"
OUT = ROOT / "outputs" / "m21" / "x7_lcp_vs_real"
WALK = ROOT / "data" / "processed" / "m20" / "walk"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
TOWNS = ROOT / "data" / "processed" / "m20" / "towns"
MAIN = {"trunk", "primary", "secondary", "tertiary", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
REPORT = ["main", "motorway", "residential", "unclassified", "living_street", "service", "track", "footway", "path",
          "steps", "pedestrian", "cycleway", "other"]
CAPS = {"c08": 0.08, "c12": 0.12, "c15": 0.15, "nocap": np.inf}
RES, MIN_ROUTE = 8.0, 300.0
C_REAL, C_GEN = "#c0392b", "#1f4e9c"


def cproc():
    spec = importlib.util.spec_from_file_location("m21_structure", CPROC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sys.path.insert(0, str(ROOT / "src"))                 # main repo src first again (real.pkl unpickling)
    return m


def train_ids():
    import pandas as pd
    t = pd.read_csv(WALK / "train_accepted.csv")
    own = set(pd.read_csv(LISTS / "train.csv.gz", usecols=["id"]).id)
    sealed = set()
    for s in ("dev", "hold", "study"):
        sealed |= set(pd.read_csv(LISTS / f"{s}.csv.gz", usecols=["id"]).id)
    ids = list(t.id)
    bad = [i for i in ids if i not in own or i in sealed]
    if bad:
        raise SystemExit(f"refused: {bad}")
    return t.set_index("id")


def hclass(h: str) -> str:
    if h in MAIN:
        return "main"
    if h in ("motorway", "motorway_link"):
        return "motorway"
    return h if h in REPORT else "other"


def is_struct(p, k):
    v = p.get(k)
    return v is not None and str(v) not in ("no", "0", "false")


def load_ways(sid, crs, origin, poly):
    """[(local-metre LineString inside the unit, highway, struct flag)] from the cached clip export."""
    import shapely
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    out = []
    with open(TOWNS / sid / "_highways.geojsonseq") as f:
        for line in f:
            line = line.strip().lstrip("\x1e")
            if not line:
                continue
            ft = json.loads(line)
            p, g = ft["properties"], ft["geometry"]
            if p.get("@type") != "way" or g["type"] != "LineString" or "highway" not in p:
                continue
            c = np.asarray(g["coordinates"], float)
            x, y = tr.transform(c[:, 0], c[:, 1])
            ls = shapely.LineString(np.c_[np.asarray(x) - origin[0], np.asarray(y) - origin[1]])
            if not poly.intersects(ls):
                continue
            part = ls if poly.contains(ls) else ls.intersection(poly)
            for q in shapely.get_parts(part):
                if q.geom_type == "LineString" and q.length > 0.01:
                    out.append((q, str(p["highway"]), is_struct(p, "bridge") or is_struct(p, "tunnel")))
    return out


def main_routes(ways):
    """Chains of the main-road graph between nodes of degree != 2, >= MIN_ROUTE m. Returns [(coords, cls, struct_share)]."""
    key = lambda p: (round(p[0], 2), round(p[1], 2))
    adj = defaultdict(dict)                               # node -> {nbr: (highway, struct)}
    for ls, h, st in ways:
        if h not in MAIN:
            continue
        C = np.asarray(ls.coords)[:, :2]
        for a, b in zip(C[:-1], C[1:]):
            ka, kb = key(a), key(b)
            if ka != kb:
                adj[ka][kb] = (h, st)
                adj[kb][ka] = (h, st)
    seen, routes = set(), []
    ends = [n for n in adj if len(adj[n]) != 2]
    for s in ends:
        for nb in adj[s]:
            if (s, nb) in seen:
                continue
            path, attrs, prev, cur = [s], [], s, nb
            seen.add((s, nb))
            attrs.append(adj[s][nb])
            while True:
                path.append(cur)
                if len(adj[cur]) != 2 or cur == s:
                    break
                nxt = next(n for n in adj[cur] if n != prev)
                seen.add((cur, nxt))
                attrs.append(adj[cur][nxt])
                prev, cur = cur, nxt
            seen.add((path[-1], path[-2]))
            P = np.array(path, float)
            seg = np.hypot(*np.diff(P, axis=0).T)
            if path[0] == path[-1] or seg.sum() < MIN_ROUTE:
                continue
            w = defaultdict(float)
            for (h, _), l_ in zip(attrs, seg):
                w[h.replace("_link", "")] += l_
            sts = sum(l_ for (_, st), l_ in zip(attrs, seg) if st) / seg.sum()
            routes.append((P, max(w, key=w.get), float(sts)))
    return routes


def resample(P, step):
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] <= 0:
        return P[:1]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]


def zfun(z, xs, ys):
    from scipy import ndimage
    return lambda Q: ndimage.map_coordinates(z, [(ys[0] - Q[:, 1]) / RES, (Q[:, 0] - xs[0]) / RES], order=1,
                                             mode="nearest")


def grades(P, zf, step=8.0):
    """|dz| / ds with ds = arc length: on ``step`` m arc-length resamples (real ways), or, with step=None, on the
    polyline's own vertices (an LCP grid path: its 8 / 11.3 m edges, the edges the cap was applied to)."""
    if step is None:
        Q = P
        ds = np.hypot(*np.diff(Q, axis=0).T)
    else:
        seg = np.hypot(*np.diff(P, axis=0).T)
        s = np.r_[0, np.cumsum(seg)]
        if s[-1] <= 0:
            return np.zeros(0), np.zeros(0)
        t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
        Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
        ds = np.diff(t)
    if len(Q) < 2:
        return np.zeros(0), np.zeros(0)
    ok = ds > 1e-6
    g = np.abs(np.diff(zf(Q)))[ok] / ds[ok]
    return g, ds[ok]


def overlap(A, B, tol):
    """Share of A's length within tol of polyline B."""
    import shapely
    Q = resample(A, 5.0)
    d = shapely.distance(shapely.points(Q), shapely.LineString(B) if len(B) > 1 else shapely.Point(B[0]))
    return float((d <= tol).mean())


def plen(P):
    return float(np.hypot(*np.diff(P, axis=0).T).sum())


def route_slope(t32, a, b):
    s = np.asarray(t32["slope_pct"], float)
    land = np.isfinite(s) & ~np.asarray(t32["water"], bool)
    H, W = s.shape
    X = t32["x0"] + (np.arange(W) + 0.5) * t32["res"]
    Y = t32["y1"] - (np.arange(H) + 0.5) * t32["res"]
    XX, YY = np.meshgrid(X, Y)
    ab = b - a
    t = np.clip(((XX - a[0]) * ab[0] + (YY - a[1]) * ab[1]) / max(ab @ ab, 1e-9), 0, 1)
    d = np.hypot(XX - a[0] - t * ab[0], YY - a[1] - t * ab[1])
    m = (d <= 150) & land
    return float(s[m].mean()) if m.any() else float("nan")


def slope_cls(v, edges, names):
    if not np.isfinite(v):
        return "na"
    return names[int(np.searchsorted(edges, v, side="right"))]


def run_town(args):
    sid, wslope = args
    os.nice(10)
    M = cproc()
    from scipy.sparse.csgraph import dijkstra
    real = pickle.loads((TOWNS / sid / "real.pkl").read_bytes())
    assert real["id"] == sid and real.get("split") in ("train", None), (sid, real.get("split"))
    t32, poly = real["terrain32"], real["polygon"]
    z, wat, xs, ys = M.grid8(real, RES)
    H, W = z.shape
    zf = zfun(z, xs, ys)
    ways = load_ways(sid, real["crs"], real["origin_utm_sw"], poly)
    # class shares and grades
    cls_len, cls_g = defaultdict(float), defaultdict(list)
    for ls, h, st in ways:
        c = hclass(h)
        cls_len[c] += ls.length
        if not st:
            g, ds = grades(np.asarray(ls.coords)[:, :2], zf)
            cls_g[c].append((g, ds))
    cls_rows = []
    for c in REPORT:
        if cls_len[c] <= 0:
            continue
        gs = [x for x in cls_g[c] if len(x[0])]
        g = np.concatenate([x[0] for x in gs]) if gs else np.zeros(0)
        w = np.concatenate([x[1] for x in gs]) if gs else np.zeros(0)
        cls_rows.append({"town": sid, "cls": c, "km": cls_len[c] / 1000, "g_samples": g.astype(np.float32),
                         "g_w": w.astype(np.float32)})
    routes = main_routes(ways)
    main_km = cls_len["main"] / 1000
    rows, paths = [], {}
    if routes:
        cell = lambda p: (lambda rc: rc[0] * W + rc[1])(M.cell_of(p, xs, ys, RES))
        by_src = defaultdict(list)
        for i, (P, *_) in enumerate(routes):
            by_src[cell(P[0])].append(i)
        lcp = {}                                          # (cap, route) -> grid path or None
        for k, cap in CAPS.items():
            G = M.grid_graph(z, wat, RES, cap)
            for s, idx in by_src.items():
                D, pr = dijkstra(G, indices=s, return_predecessors=True)
                for i in idx:
                    d = cell(routes[i][0][-1])
                    cells = M.path_cells(pr, s, d) if np.isfinite(D[d]) else None
                    if cells is None:
                        lcp[k, i] = None
                    else:
                        rr, cc = np.divmod(np.array(cells), W)
                        lcp[k, i] = np.c_[xs[cc], ys[rr]]
            del G
        for i, (P, rc, sts) in enumerate(routes):
            Lr = plen(P)
            gr, _ = grades(P, zf)
            row = {"town": sid, "route": i, "road_cls": rc, "real_m": Lr, "chord_m": float(np.hypot(*(P[-1] - P[0]))),
                   "struct_share": sts, "route_slope": route_slope(t32, P[0], P[-1]), "town_slope": wslope,
                   "real_gmax": float(gr.max()) if len(gr) else np.nan,
                   "real_g90": float(np.percentile(gr, 90)) if len(gr) else np.nan,
                   "real_dz": float(abs(zf(P[-1:])[0] - zf(P[:1])[0]))}
            cand = {"straight": np.array([P[0], P[-1]])}
            for k in CAPS:
                Q = lcp[k, i]
                # attach the exact endpoints (<= 5.7 m snap)
                cand[k] = None if Q is None else np.vstack([P[:1], Q, P[-1:]])
            for k, Q in cand.items():
                row[f"{k}_ok"] = Q is not None
                if Q is None:
                    for f in ("ov25_r", "ov50_r", "ov25_p", "ov50_p", "len_ratio", "gmax", "g90"):
                        row[f"{k}_{f}"] = np.nan
                    continue
                for tol in (25, 50):
                    row[f"{k}_ov{tol}_r"] = overlap(P, Q, tol)
                    row[f"{k}_ov{tol}_p"] = overlap(Q, P, tol)
                g, _ = grades(Q, zf) if k == "straight" else grades(lcp[k, i], zf, None)
                row[f"{k}_len_ratio"] = plen(Q) / Lr
                row[f"{k}_gmax"] = float(g.max()) if len(g) else np.nan
                row[f"{k}_g90"] = float(np.percentile(g, 90)) if len(g) else np.nan
            rows.append(row)
            paths[i] = {"real": P, **{k: v for k, v in cand.items() if k in ("c12", "nocap")}}
    pkg = {"sid": sid, "rows": rows, "cls": cls_rows, "main_km": main_km, "paths": paths, "poly": poly,
           "z": z.astype(np.float32), "xs": xs, "ys": ys,
           "all_main": [np.asarray(ls.coords)[:, :2] for ls, h, _ in ways if h in MAIN]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"town_{sid}.pkl.gz").write_bytes(gzip.compress(pickle.dumps(pkg), 3))
    print(sid, f"main {main_km:.1f} km, routes {len(rows)} ({sum(r['real_m'] for r in rows) / 1000:.1f} km)", flush=True)
    return sid


# ---------------------------------------------------------------- summary
def wmean(v, w):
    v, w = np.asarray(v, float), np.asarray(w, float)
    m = np.isfinite(v)
    return float((v[m] * w[m]).sum() / w[m].sum()) if m.any() and w[m].sum() > 0 else None


def block(df, arms=("c12", "nocap", "straight", "c08", "c15")):
    out = {"routes": int(len(df)), "real_km": round(float(df.real_m.sum()) / 1000, 2),
           "towns": int(df.town.nunique())}
    for k in arms:
        ok = df[f"{k}_ok"].astype(bool)
        d = df[ok]
        a = {"reachable": int(ok.sum())}
        for tol in (25, 50):
            a[f"real_len_within_{tol}m"] = wmean(d[f"{k}_ov{tol}_r"], d.real_m)
            a[f"path_len_within_{tol}m"] = wmean(d[f"{k}_ov{tol}_r".replace("_r", "_p")], d.real_m)
            a[f"real_len_within_{tol}m_unreach0"] = wmean(df[f"{k}_ov{tol}_r"].fillna(0), df.real_m)
            corr = (d[f"{k}_ov{tol}_r"] >= 0.8) & (d[f"{k}_ov{tol}_p"] >= 0.8)
            a[f"correct_{tol}m_share"] = float(corr.sum() / len(df)) if len(df) else None
            a[f"correct_{tol}m_real_only_share"] = float((d[f"{k}_ov{tol}_r"] >= 0.8).sum() / len(df)) if len(df) else None
        a["median_route_overlap_50m"] = float(d[f"{k}_ov50_r"].median()) if len(d) else None
        a["len_ratio_median"] = float(d[f"{k}_len_ratio"].median()) if len(d) else None
        a["gmax_median"] = float(d[f"{k}_gmax"].median()) if len(d) else None
        a["g90_median"] = float(d[f"{k}_g90"].median()) if len(d) else None
        out[k] = a
    out["real"] = {"gmax_median": float(df.real_gmax.median()), "g90_median": float(df.real_g90.median()),
                   "share_routes_gmax_gt_12": float((df.real_gmax > 0.12).mean()),
                   "share_routes_g90_gt_12": float((df.real_g90 > 0.12).mean())}
    return out


def r3(x):
    if isinstance(x, dict):
        return {k: r3(v) for k, v in x.items()}
    if isinstance(x, float):
        return round(x, 4)
    return x


def summarise():
    import pandas as pd
    T = train_ids()
    pk = [pickle.loads(gzip.decompress(f.read_bytes())) for f in sorted(OUT.glob("town_*.pkl.gz"))]
    df = pd.DataFrame([r for p in pk for r in p["rows"]])
    df["route_slope_cls"] = [slope_cls(v, [8, 15, 25], ["<8", "8-15", "15-25", ">=25"]) for v in df.route_slope]
    df["town_slope_cls"] = [slope_cls(v, [15, 18], ["<15", "15-18", ">=18"]) for v in df.town_slope]
    df.to_csv(OUT / "routes.csv", index=False, float_format="%.4f")
    # classes
    crow = []
    for p in pk:
        for c in p["cls"]:
            g, w = c["g_samples"].astype(float), c["g_w"].astype(float)
            crow.append({"town": c["town"], "cls": c["cls"], "km": c["km"], "g": g, "w": w})
    tot = sum(c["km"] for c in crow)
    classes = {}
    for c in REPORT:
        rs = [x for x in crow if x["cls"] == c]
        if not rs:
            continue
        g = np.concatenate([x["g"] for x in rs])
        w = np.concatenate([x["w"] for x in rs])
        o = np.argsort(g)
        cw = np.cumsum(w[o]) / w.sum() if len(w) else np.zeros(0)
        q = lambda f: float(g[o][np.searchsorted(cw, f)]) if len(cw) else None
        km_ = sum(x["km"] for x in rs)
        classes[c] = {"km": round(km_, 1), "share_all": km_ / tot,
                      "share_vehicular_excl_foot": None, "grade_median": q(0.5), "grade_p90": q(0.9),
                      "len_share_gt_12": float(w[g > 0.12].sum() / w.sum()) if len(w) else None,
                      "len_share_gt_15": float(w[g > 0.15].sum() / w.sum()) if len(w) else None}
    veh = [c for c in classes if c not in ("footway", "path", "steps", "cycleway", "pedestrian")]
    vk = sum(classes[c]["km"] for c in veh)
    for c in veh:
        classes[c]["share_vehicular_excl_foot"] = classes[c]["km"] / vk
    pd.DataFrame([{"town": x["town"], "cls": x["cls"], "km": x["km"]} for x in crow]).to_csv(
        OUT / "classes.csv", index=False, float_format="%.3f")
    S = {"what": "M21 X7 exploratory: real train-H main roads vs C-proc least-cost paths between the same endpoints",
         "router": {"file": str(CPROC.relative_to(ROOT.parent)), "sha256": hashlib.sha256(CPROC.read_bytes()).hexdigest(),
                    "commit": subprocess.run(["git", "-C", str(WT), "rev-parse", "HEAD"], capture_output=True,
                                             text=True).stdout.strip(),
                    "grid_m": RES, "neighbours": 8, "search": "scipy Dijkstra",
                    "cost": "len * (1 + (g/0.08)^2) * (6 if water); edges with g > cap removed",
                    "dem": "FABDEM V1-2 averaged to 32 m (real.pkl terrain32), cubic to 8 m (m21_structure.grid8)"},
         "towns": len(pk), "main_km_in_units": round(sum(p["main_km"] for p in pk), 1),
         "route_km": round(float(df.real_m.sum()) / 1000, 1),
         "all": block(df),
         "no_bridge_tunnel": block(df[df.struct_share < 0.05]),
         "by_route_slope": {k: block(g) for k, g in df.groupby("route_slope_cls")},
         "by_town_slope": {k: block(g) for k, g in df.groupby("town_slope_cls")},
         "by_road_class": {k: block(g) for k, g in df.groupby("road_cls")},
         "per_town": {k: {"routes": int(len(g)), "real_km": round(g.real_m.sum() / 1000, 2),
                          "c12_real_len_within_50m": wmean(g.c12_ov50_r, g.real_m),
                          "straight_real_len_within_50m": wmean(g.straight_ov50_r, g.real_m),
                          "town_slope": float(T.loc[k, "wmedian_slope"])} for k, g in df.groupby("town")},
         "classes": classes}
    (OUT / "summary.json").write_text(json.dumps(r3(S), indent=1))
    print(json.dumps(r3({k: S[k] for k in ("towns", "main_km_in_units", "route_km")}), indent=1))
    return S, df


# ---------------------------------------------------------------- figures
def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    df = pd.read_csv(OUT / "routes.csv")
    S = json.loads((OUT / "summary.json").read_text())
    # example towns: per town-slope class the town with most route km, plus the next largest overall (declared rule)
    km = df.groupby("town").real_m.sum().sort_values(ascending=False)
    tcls = df.groupby("town").town_slope_cls.first()
    pick = [next(t for t in km.index if tcls[t] == c) for c in ("<15", "15-18", ">=18")]
    pick.append(next(t for t in km.index if t not in pick))
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), dpi=200)
    for ax, sid in zip(axs.ravel(), pick):
        p = pickle.loads(gzip.decompress((OUT / f"town_{sid}.pkl.gz").read_bytes()))
        z, xs, ys = p["z"].astype(float), p["xs"], p["ys"]
        x0, y0, x1, y1 = p["poly"].bounds
        pad = 150
        x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
        w, h = x1 - x0, y1 - y0
        if w / h > 1.5:                                       # 3:2 window around the unit
            cy, h = (y0 + y1) / 2, w / 1.5
            y0, y1 = cy - h / 2, cy + h / 2
        else:
            cx, w = (x0 + x1) / 2, h * 1.5
            x0, x1 = cx - w / 2, cx + w / 2
        hs = LightSource(azdeg=315, altdeg=45).hillshade(z, vert_exag=2, dx=RES, dy=RES)
        ax.imshow(hs, cmap="gray", extent=[xs[0] - 4, xs[-1] + 4, ys[-1] - 4, ys[0] + 4], vmin=-0.2, vmax=1.3,
                  interpolation="bilinear")
        gen = [v["c12"] for v in p["paths"].values() if v.get("c12") is not None]
        rl = [v["real"] for v in p["paths"].values()]
        ax.add_collection(LineCollection(p["all_main"], colors=C_REAL, linewidths=0.8, alpha=0.45, zorder=3))
        ax.add_collection(LineCollection(rl, colors=C_REAL, linewidths=2.0, zorder=4, capstyle="round"))
        ax.add_collection(LineCollection(gen, colors=C_GEN, linewidths=1.6, zorder=5, capstyle="round"))
        ax.set_xlim(x0, x1), ax.set_ylim(y0, y1), ax.set_aspect("equal"), ax.set_xticks([]), ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        pt = S["per_town"][sid]
        ax.set_title(f"{sid}  (town slope {pt['town_slope']:.0f} %)  ·  {pt['routes']} routes, "
                     f"{100 * pt['c12_real_len_within_50m']:.0f} % of real length within 50 m of LCP",
                     fontsize=9.5, color="#333", loc="left")
        ax.plot([x0 + 0.04 * w, x0 + 0.04 * w + 500], [y0 + 0.05 * h] * 2, color="k", lw=3)
        ax.text(x0 + 0.04 * w + 250, y0 + 0.07 * h, "500 m", ha="center", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=C_REAL, lw=2, label="real OSM main road (route ≥ 300 m)"),
                        Line2D([], [], color=C_GEN, lw=2, label="C-proc least-cost path, same endpoints (12 % cap)")],
               loc="lower center", ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    f1 = OUT / "x7_examples.png"
    fig.savefig(f1, dpi=200)
    plt.close(fig)
    # histogram panel
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), dpi=200, sharey=True)
    bins = np.linspace(0, 1, 21)
    arms = [("c12", "LCP, 12 % cap (C-proc)", C_GEN), ("nocap", "LCP, no cap", "#7f8c8d"),
            ("straight", "straight line", "#e5a50a")]
    for ax, tol in zip(axs, (25, 50)):
        for k, lab, c in arms:
            v = df.loc[df[f"{k}_ok"].astype(bool), f"{k}_ov{tol}_r"]
            ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=2, color=c, label=lab)
        ax.axvline(0.8, color="#333", lw=1, ls="--")
        ax.set_xlabel(f"share of real route length within {tol} m of the path")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#ddd", lw=0.6)
    axs[0].set_ylabel("% of routes")
    axs[1].legend(frameon=False, loc="upper center")
    n12 = int(df.c12_ok.astype(bool).sum())
    fig.suptitle(f"M21 X7: {len(df)} train-H main-road routes ≥ 300 m, 26 towns; 12 % cap curve over the {n12} routes "
                 f"it can reach ({len(df) - n12} blocked by the cap); dashed: 0.8", fontsize=11)
    fig.tight_layout()
    f2 = OUT / "x7_overlap_hist.png"
    fig.savefig(f2, dpi=200)
    plt.close(fig)
    print(f1, f2, pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "summary", "figs"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    if a.stage == "run":
        T = train_ids()
        ids = [i for i in T.index if not a.ids or i in a.ids.split(",")]
        jobs = [(i, float(T.loc[i, "wmedian_slope"])) for i in ids]
        if a.workers <= 1:
            for j in jobs:
                run_town(j)
        else:
            from multiprocessing import Pool
            with Pool(min(3, a.workers), maxtasksperchild=1) as pool:
                for _ in pool.imap_unordered(run_town, jobs):
                    pass
        if not a.ids:
            summarise()
    elif a.stage == "summary":
        summarise()
    else:
        figs()


if __name__ == "__main__":
    main()
