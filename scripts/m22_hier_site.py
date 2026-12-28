"""M22 hierarchical generator on a named site (DEMO ONLY, not evaluation; user request 19 Dec 2026).

The hierarchical generator of scripts/m22_hier.py (hand-cost main roads, learned local streets, guarantee pass,
optional block closure) on a site of configs/sites/ (site_benchmark.Site: GLO-30 on the 4 m grid, water, city limits),
instead of a training-town crop. Machu Picchu is not a training / evaluation town and not a sealed or held-out metro
(M15 reserved Lima and Trujillo for Peru; nothing under sealed/ is read).

Site inputs (declared, docs/M22_LOG.md "Machu Picchu demo with the hierarchical generator"):
  * domain   the site's L x L square (Machu Picchu: 2,048 m, the generator's crop size) + 256 m margin.
  * region   HIER_REGION=ridge (default; ridge_mask, user feedback 19 Dec) or ellipse (site config city limits): local streets, connectors and closures are kept only inside it (16 m slack);
             main-road targets only inside it. The main roads may leave it only on the route to connect_to.
  * built-up planned built-up = max(GHS-BUILT-S 2020 share, 0.5 inside the city limits) (the town is meant to fill
             the limits; GHSL at Machu Picchu is ~0). Used by the main-road targets and cost, the local guide and the
             retrained model's built-up channel.
  * start    the citadel (citadel_lonlat of the site config).
  * connect_to  where the real access road (Hiram Bingham road, OSM vehicular ways) crosses the domain border: the only
             use of the real network as an input (allowed for a demo site; flagged in every record).
  * controls max drive grade 12 %, stairs allowed (paths <= 35 %), drivable guarantee (m22_hier defaults).

Arms: v6 = TNg_s0 (the v6 smoke configuration); tngl = retrained TNgL checkpoint (--ckpt, its epoch is recorded);
the tngl job also records the block-closure arm (post-processing of the same sample).

    python scripts/m22_hier_site.py run ARM SEED [--ckpt PATH] [--tag TAG]
    python scripts/m22_hier_site.py all [--ckpt PATH] [--tag TAG] [--workers 6]     (v6 + tngl, seeds 1-3, nice 19)
    python scripts/m22_hier_site.py figure [--tag TAG]
Results: outputs/m22/hier/<site>/results/<arm>[_<tag>]__s<seed>.json.gz; figures outputs/m22/hier/<site>/.
After the retraining finishes: scripts/m22_hier_site_final.sh (same run with the final best.pt, tag "final").
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import gzip
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

SITE = os.environ.get("HIER_SITE", "machu_picchu")
OUT = ROOT / "outputs" / "m22" / "hier" / {"machu_picchu": "machu"}.get(SITE, SITE)
RES_DIR = OUT / "results"
SEEDS = (1, 2, 3)
GP = 12
PLANNED_BUILT = 0.5
SLACK_M = 16.0
EARLIER = Path(os.environ.get("HIER_EARLIER", ROOT / "data" / "processed" / "sites" / SITE / "earlier_m21"))
EARLIER_LABEL = "earlier plan (M21: NA-SMC improved, seed 2, town crop)"
EARLIER_SEED = 1


CFG = json.loads((ROOT / "configs" / "sites" / f"{SITE}.json").read_text())
PREFIX = {"machu_picchu": "machu"}.get(SITE, SITE)
if "earlier" in CFG:
    EARLIER_LABEL = CFG["earlier"]["label"]
# ridge (Machu default, 19 Dec user feedback) | ellipse (site config city limits) | domain (whole domain minus water)
REGION = os.environ.get("HIER_REGION", CFG.get("region", "ridge"))
PLANNED_BUILT = float(CFG.get("planned_built", PLANNED_BUILT))   # KAIST: 0 (GHSL alone; the region is the whole domain)
START_LAB = CFG.get("start_label", "citadel")
CONNECT_LAB = ("connect_to (real arterials at the border)" if "connect_highways" in CFG
               else "connect_to (real access road at the border)")
MAX_PATH = 0.35
RIDGE = dict(z_min=2300.0, slope_max=0.55, sigma_m=32.0, radius_m=700.0)


def result_file(arm, seed, tag=""):
    rg = "" if REGION == "ellipse" else f"{REGION}_"
    return RES_DIR / f"{rg}{arm}{'_' + tag if tag and arm != 'v6' else ''}__s{seed}.json.gz"


def ridge_mask(big, L, citadel):
    """Ridge limits (demo choice by eye, not an evaluation rule): 4 m cells above 2,300 m, slope < 55 % on the DSM
    low-passed over 32 m, no water, within 700 m of the citadel, connected to the citadel; closed (3), opened (2),
    holes filled. The suggested 35 % slope rule gives only 0.04 km2 on GLO-30 (terraced ridge); this gives ~0.21 km2."""
    from scipy import ndimage
    R = RIDGE
    z = ndimage.gaussian_filter(big["elev"].astype(float), R["sigma_m"] / 4)
    gy, gx = np.gradient(z, 4.0)
    n = z.shape[0]
    X = -256 + (np.arange(n) + 0.5) * 4
    Y = L + 256 - (np.arange(n) + 0.5) * 4
    XX, YY = np.meshgrid(X, Y)
    m = (z > R["z_min"]) & (np.hypot(gx, gy) < R["slope_max"]) & (big["water"] == 0)
    m &= np.hypot(XX - citadel[0], YY - citadel[1]) < R["radius_m"]
    lab, _ = ndimage.label(m)
    r0, c0 = int((L + 256 - citadel[1]) / 4), int((citadel[0] + 256) / 4)
    m = lab == lab[r0, c0]
    m = ndimage.binary_fill_holes(ndimage.binary_opening(ndimage.binary_closing(m, iterations=3), iterations=2))
    return m & (big["water"] == 0)


# ---------------------------------------------------------------- site inputs
def site_inputs():
    from scipy import ndimage
    from site_benchmark import Site
    st = Site(SITE)
    big = st.domain()
    if REGION == "domain":
        X, Y = st.xy_grid()
        mask = (big["water"] == 0) & (X >= 0) & (X <= st.L) & (Y >= 0) & (Y <= st.L)
        assert st.L % 512 == 0, st.L
        return st, big, mask, ndimage
    mask = np.load(st.data / "city_mask.npz")["mask"]
    if REGION == "ridge":
        mask = ridge_mask(big, st.L, start_point(st)[0])
    assert big["elev"].shape == mask.shape and st.L == 2048.0, (big["elev"].shape, st.L)   # Machu sites
    return st, big, mask, ndimage


def mask8(mask4):
    n = (mask4.shape[0] - 128) // 2
    m = mask4[64:-64, 64:-64].astype(float)
    return m.reshape(n, 2, n, 2).mean((1, 3)) > 0.5


def ghsl(st, xs, ys):
    try:
        from m22_e2_maincost import built_share
        return built_share({"origin_utm_sw": [st.x0, st.y0], "crs": st.crs}, xs, ys), "GHS-BUILT-S E2020"
    except Exception as e:                                   # no tile / no network: planned built-up only
        return np.zeros((len(ys), len(xs))), f"GHSL unavailable ({type(e).__name__})"


def planned_built(st, mask4):
    n8 = int(st.L / 8)
    xs8 = (np.arange(n8) + 0.5) * 8.0
    g8, src = ghsl(st, xs8, st.L - xs8)
    d8 = np.maximum(g8, PLANNED_BUILT * mask8(mask4))
    n4 = mask4.shape[0]
    xs4 = -256 + (np.arange(n4) + 0.5) * 4.0
    g4, _ = ghsl(st, xs4, st.L + 256 - (np.arange(n4) + 0.5) * 4.0)
    d4 = np.maximum(g4, PLANNED_BUILT * mask4).astype(np.float32)
    return d8, d4, {"source": src, "ghsl_max": float(g8.max()), "ghsl_mean_in_limits": float(g8[mask8(mask4)].mean()),
                    "planned_inside_limits": PLANNED_BUILT}


def connect_points(st):
    """Points where the real vehicular OSM ways cross the domain border (merged within 100 m). With connect_highways in
    the site config: only those OSM classes (the arterials), merged within 150 m."""
    if "connect_highways" in st.cfg:
        import geopandas as gpd
        import shapely
        g = gpd.read_file(st.data / "osm_highways.geojsonseq").set_crs(4326, allow_override=True).to_crs(st.crs)
        g = g[g.highway.isin(st.cfg["connect_highways"])]
        ring = shapely.box(st.x0, st.y0, st.x0 + st.L, st.y0 + st.L).boundary
        P = []
        for geom in g.geometry.intersection(ring):
            P += [(q.x - st.x0, q.y - st.y0) for q in getattr(geom, "geoms", [geom]) if q.geom_type == "Point"]
        out = []
        for p in sorted(P):
            if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 150 for q in out):
                out.append(np.array(p))
        return np.clip(np.array(out).reshape(-1, 2), 8, st.L - 8)
    g = st.real("vehicular")
    N, E = np.asarray(g.nodes, float), np.asarray(g.edges, int)
    P = [p for p in N[np.unique(E.ravel())] if min(p[0], p[1], st.L - p[0], st.L - p[1]) < 2.0]
    out = []
    for p in P:
        if all(np.hypot(*(p - q)) > 100 for q in out):
            out.append(p)
    return np.clip(np.array(out).reshape(-1, 2), 8, st.L - 8)


def start_point(st):
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, st.crs, always_xy=True).transform(*st.cfg.get("start_lonlat", st.cfg.get("citadel_lonlat")))
    return np.array([[x - st.x0, y - st.y0]])


def limits_poly(mask4, L):
    import shapely
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    tr = from_origin(-256, L + 256, 4.0, 4.0)
    polys = [shapely.geometry.shape(g) for g, v in shapes(mask4.astype(np.uint8), mask=mask4, transform=tr) if v == 1]
    if REGION == "domain":                                 # every land piece >= 0.01 km2 (rivers split the domain)
        return shapely.union_all([p for p in polys if p.area >= 1e4])
    return max(polys, key=lambda p: p.area)


def field(big, mask4, L):
    from scipy import ndimage
    from m22_road_classes import Field
    z = ndimage.gaussian_filter(big["elev"].astype(float), 4.0)
    gy, gx = np.gradient(z, 4.0)
    return Field({"elev": z, "x0": -256.0, "y1": L + 256.0, "res": 4.0, "slope_pct": np.hypot(gx, gy) * 100,
                  "land": big["water"] == 0, "unit": mask4})


def inside(mask4, L, P, slack=SLACK_M):
    from scipy import ndimage
    m = ndimage.binary_dilation(mask4, iterations=int(slack / 4))
    P = np.asarray(P, float).reshape(-1, 2)
    r = np.clip(((L + 256 - P[:, 1]) / 4).astype(int), 0, m.shape[0] - 1)
    c = np.clip(((P[:, 0] + 256) / 4).astype(int), 0, m.shape[1] - 1)
    return m[r, c]


def crop_region(N, E, C, mask4, L, keep_main=True):
    """Local edges (classes 2-3) with an end outside the city limits (+16 m) are removed; mains kept."""
    ok = inside(mask4, L, N)[E].all(1)
    k = ok | (np.isin(C, (0, 1)) if keep_main else False)
    return E[k], C[k], int((~k).sum())


def controls(N, E, C, z8, cap=GP / 100):
    import m22_hier as H
    g = H.edge_grades(N, E, z8)
    drv = C != 3
    L = np.hypot(*(N[E[:, 0]] - N[E[:, 1]]).T)
    return {"drivable_compliance_edges": float(np.mean(g[drv] <= cap)) if drv.any() else 1.0,
            "drivable_compliance_length": float((L[drv] * (g[drv] <= cap)).sum() / max(L[drv].sum(), 1e-9)),
            "all_edges_within_cap_length": float((L * (g <= cap)).sum() / max(L.sum(), 1e-9)),
            "drivable_max_grade": float(g[drv].max()) if drv.any() else 0.0,
            "path_share_length": float(L[~drv].sum() / max(L.sum(), 1e-9)),
            "drivable_pieces": int(H.components(N, E[drv])[1]) if drv.any() else 0,
            "km_total": float(L.sum() / 1000)}


def measures(N, E, C, Cpoly, F, land, z8):
    import m22_e0_diagnosis as E0
    import m22_hier as H
    m = {**E0.measure(N, E, C, Cpoly, F, land), **H.added_measures(N, E, C, Cpoly, land), **controls(N, E, C, z8)}
    return {**m, **walk_extra(N, E, C, z8, m, land)}


def walk_extra(N, E, C, z8, m, land):
    """Pedestrian measures (walking-town setting; computed for every panel by the same rule): path km/km2 inside the
    region, stairs share of path length (grade > H.STAIRS_GRADE on the declared measure), path grade compliance."""
    import m22_hier as H
    N, E, C = np.asarray(N, float).reshape(-1, 2), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
    if not len(E):
        return {"path_km_per_km2": 0.0, "stairs_share_of_paths": 0.0, "path_grade_compliance": 1.0}
    w = H.walk_measures(N, E, C, H.edge_grades(N, E, z8), GP / 100, MAX_PATH)
    return {"path_km_per_km2": float(m.get("km_3", 0.0)) / land if land else np.nan,
            "stairs_share_of_paths": w["stairs_share_of_paths"], "path_grade_compliance": w["path_grade_compliance"]}


def prune_on_foot(N, E, C):
    """Walking mode, after cropping to the limits: pieces no longer reachable on foot from the mains are removed."""
    import m22_hier as H
    lab, _ = H.components(N, E)
    ml = set(lab[E[np.isin(C, (0, 1))].ravel()].tolist())
    off = ~np.isin(lab[E[:, 0]], list(ml))
    return E[~off], C[~off], int(off.sum())


# ---------------------------------------------------------------- one job
def run(arm, seed, ckpt="", tag=""):
    import torch
    import m22_hier as H
    from scipy import ndimage
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.graphs.main_roads import MainParams, grid_from_domain, route_mains, to_road_graph, validate
    f = result_file(arm, seed, tag)
    if f.exists() and H.valid(f):
        print(f.name, "done (cached)")
        return 0
    t0 = time.time()
    st, big, mask4, _ = site_inputs()
    L = st.L
    H.E0CROP = L
    epoch = None
    walking = arm == "walk"                          # walking-town setting (mode="walking"): retrained TNgL locals
    if arm in ("tngl", "walk"):
        if not ckpt:
            raise SystemExit("arm tngl needs --ckpt")
        H.MODEL = ckpt
        epoch = int(torch.load(ROOT / ckpt, map_location="cpu", weights_only=False).get("epoch", -1))
    else:
        H.MODEL = ""
    dom = {"elev": big["elev"], "valid": big["valid"], "water": big["water"]}
    z8, w8 = grid_from_domain(dom["elev"], dom["water"], L)
    lim8 = mask8(mask4)
    d8, d4, binfo = planned_built(st, mask4)
    ct, sp = connect_points(st), start_point(st)
    P = MainParams(max_drive_grade=GP / 100)
    mr = route_mains(z8, w8, dens=d8, region=lim8, start_points=sp, connect_to=ct, params=P)
    anchor = to_road_graph(mr, L)
    mg = validate(anchor.nodes, anchor.edges, z8, None)
    if (mg > P.max_drive_grade).any():
        raise SystemExit(f"validator: {(mg > P.max_drive_grade).sum()} main edges over the cap")
    t1 = time.time()
    dsm = ndimage.gaussian_filter(d8.astype(float), 100 / 8.0, mode="nearest")
    max_path = MAX_PATH
    guide = {"z": z8, "dens": dsm, "cap": max_path if walking else GP / 100}
    if H.MODEL:
        dom["built"] = d4
    sm = H.local_sampler(SITE, seed, dom, anchor, guide)
    cap = int(os.environ["HIER_ROUND_CAP"]) if os.environ.get("HIER_ROUND_CAP") else None   # smoke only
    gs = sm.run(seed, cap) if cap is not None else sm.run(seed)
    t2 = time.time()
    gj = graph_to_json(gs[0])
    N = np.asarray(gj["nodes"], float).reshape(-1, 2)
    Eg = np.asarray(gj["edges"], int).reshape(-1, 2)
    Cg = np.asarray(gj["cls"], int)
    Eg, Cg, cut0 = crop_region(N, Eg, Cg, mask4, L)
    raw = ({"nodes": N.tolist(), "edges": Eg.tolist(), "cls": Cg.tolist()}   # opt-in audit: local plan before the pass
           if os.environ.get("HIER_SAVE_RAW") else None)
    given = np.isin(Cg, (0, 1))
    stairs = True
    if walking:
        N, E2_, C2, _, rep = H.guarantee_walking(N, Eg, Cg, given, GP / 100, max_path, z8, w8, anchor=sp[0])
    else:
        N, E2_, C2, _, rep = H.guarantee(N, Eg, Cg, given, GP / 100, max_path, stairs, True, z8, w8, anchor=sp[0])
    conn = rep.pop("connectors")
    E2_, C2, cut1 = crop_region(N, E2_, C2, mask4, L)
    if walking:
        E2_, C2, rep["removed_unreachable_after_crop"] = prune_on_foot(N, E2_, C2)
    rep["cropped_outside_limits"] = cut0 + cut1
    Cpoly = limits_poly(mask4, L)
    F = field(big, mask4, L)
    land = float(Cpoly.area / 1e6)
    rec = {"site": SITE, "arm": arm, "seed": seed, "tag": tag, "demo_only": True,
           "model": H.MODEL or "checkpoints/m12/TNg_s0/best.pt", "checkpoint_epoch": epoch,
           "max_drive_grade": GP / 100, "max_path_grade": max_path, "stairs_allowed": stairs,
           "mode": "walking" if walking else "car", "stairs_grade": H.STAIRS_GRADE if walking else None,
           "guarantee_drivable": not walking, "guarantee_on_foot": walking,
           "start": sp.tolist(), "start_source": st.cfg.get("start_label", "citadel") + " (site config)",
           "connect_to": ct.tolist(), "connect_to_source": st.cfg.get("connect_note", "real access road (OSM vehicular ways) crossing the domain border"
                                                            " (demo site; real network used as an input)"),
           "built": binfo, "region": REGION, "region_km2": float(mask4.sum() * 16 / 1e6),
           "region_rule": RIDGE if REGION == "ridge" else "site config city_limits ellipse", "region_slack_m": SLACK_M,
           "mains": {**mr.info, "terminals_xy": mr.terminals.tolist(), "kinds": mr.kinds, "reached": mr.reached.tolist()},
           "pass": rep, "connectors": conn, "guide": H.GUIDE,
           "gen": measures(N, E2_, C2, Cpoly, F, land, z8),
           "graph": {"nodes": N.tolist(), "edges": E2_.tolist(), "cls": C2.tolist()}, "closure": None}
    if raw is not None:
        rec["raw_local"] = raw
    if arm in ("tngl", "walk"):
        Nc, Ec, Cc, crep = H.block_closure(N, E2_, C2, max_path if walking else GP / 100, z8, w8, walk=walking)
        Ec, Cc, crep["cropped_outside_limits"] = crop_region(Nc, Ec, Cc, mask4, L)
        if walking:
            Ec, Cc, crep["removed_unreachable_after_crop"] = prune_on_foot(Nc, Ec, Cc)
        rec["closure"] = {"report": crep, "gen": measures(Nc, Ec, Cc, Cpoly, F, land, z8),
                          "graph": {"nodes": Nc.tolist(), "edges": Ec.tolist(), "cls": Cc.tolist()}}
        if H.SHAPE["min_block"]:                     # street-shape control: minimum block size, after closure
            Eb, Cb, brep = H.open_tiny_blocks(Nc, Ec, Cc)
            rec["blocks_opened"] = {"report": brep, "gen": measures(Nc, Eb, Cb, Cpoly, F, land, z8),
                                    "graph": {"nodes": Nc.tolist(), "edges": Eb.tolist(), "cls": Cb.tolist()}}
    rec["shape"] = dict(H.SHAPE)
    rec.update(mains_s=t1 - t0, locals_s=t2 - t1, seconds=time.time() - t0, rounds_used=int(sm._rounds),
               host=platform.node(), utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    H.put_jgz(f, rec)
    gm = rec["gen"]
    print(f.name, f"{rec['seconds']:.0f} s; mains {mr.info['km']:.1f} km ({mr.info['reached']}/{mr.info['terminals']} "
          f"terminals); junctions/km2 {gm['junctions_per_km2']:.0f}, km/km2 {gm['km_per_km2']:.1f}, dead-end "
          f"{gm['dead_end_link_share']:.2f}; pass {rep}", flush=True)
    return 0


# ---------------------------------------------------------------- reference graphs
def real_graph(st):
    gs = [st.real(k) for k in ("vehicular", "paths")]
    N = np.vstack([np.asarray(g.nodes, float) for g in gs])
    off = np.cumsum([0] + [len(g.nodes) for g in gs[:-1]])
    E = np.vstack([np.asarray(g.edges, int) + o for g, o in zip(gs, off)])
    C = np.r_[np.full(len(gs[0].edges), 2), np.full(len(gs[1].edges), 3)]    # real: vehicular = streets, paths = paths
    if "connect_highways" in st.cfg:                       # arterial sites: OSM major / mid classes drawn as main roads
        C[:len(gs[0].edges)] = np.minimum(np.asarray(gs[0].edge_class, int), 2)
    return N, E, C


def earlier_graph():
    """The M21 town plan from its city_r<r>c<c>.json tiles (tile r, c at (512 c, 512 r)); nodes merged at 0.05 m.
    With "earlier" in the site config: that pickled plan (seed EARLIER_SEED), shifted into this domain."""
    if "earlier" in CFG:
        import pickle
        e = CFG["earlier"]
        g = pickle.loads((ROOT / e["pkl"]).read_bytes())["graphs"][(e["key"], EARLIER_SEED)]
        x0 = round(CFG["centre_utm"][0] - CFG["L"] / 2)
        y0 = round(CFG["centre_utm"][1] - CFG["L"] / 2)
        N = np.asarray(g.nodes, float) + [e["origin_utm_sw"][0] - x0, e["origin_utm_sw"][1] - y0]
        return N, np.asarray(g.edges, int), np.minimum(np.asarray(g.edge_class, int), 3)
    CL = {"major": 0, "mid": 1, "local": 2, "minor": 3}
    ids, nodes, edges, cls = {}, [], [], []

    def nid(p):
        k = (round(p[0] * 20), round(p[1] * 20))
        if k not in ids:
            ids[k] = len(nodes)
            nodes.append(p)
        return ids[k]
    for fp in sorted(glob.glob(str(EARLIER / "city_r*c*.json"))):
        r, c = (int(v) for v in Path(fp).stem[6:].split("c"))
        for s in json.loads(Path(fp).read_text())["streets"]:
            P = np.asarray(s["centerline"], float) + [512.0 * c, 512.0 * r]
            for a, b, k in zip(P[:-1], P[1:], s["segment_classes"]):
                i, j = nid(a), nid(b)
                if i != j:
                    edges.append((i, j))
                    cls.append(CL.get(k, 2))
    return np.asarray(nodes, float).reshape(-1, 2), np.asarray(edges, int).reshape(-1, 2), np.asarray(cls, int)


# ---------------------------------------------------------------- figures
COL = {0: "#c0392b", 1: "#c0392b", 2: "#1f4e9c", 3: "#2e8b57"}
WID = {0: 2.2, 1: 2.2, 2: 0.9, 3: 0.7}
ROWS = [("junctions_per_km2", "junctions / km²", "{:.0f}"), ("km_per_km2", "street km / km²", "{:.1f}"),
        ("dead_end_link_share", "dead-end share", "{:.2f}"), ("blocks_per_km2", "blocks / km²", "{:.0f}"),
        ("main_link_share", "main-to-main link share", "{:.2f}"),
        ("drivable_compliance_length", "drive grade ≤ 12 % (drivable length)", "{:.1%}"),
        ("all_edges_within_cap_length", "all edges ≤ 12 % (length)", "{:.1%}"),
        ("path_share_length", "path share (length)", "{:.1%}"), ("drivable_pieces", "drivable pieces", "{:d}")]


def figure(tag=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from urbanmorph.graphs.main_roads import grid_from_domain
    from site_benchmark import MARGIN, contours, hillshade
    st, big, mask4, ndimage = site_inputs()
    L = st.L
    z8, _ = grid_from_domain(big["elev"], big["water"], L)
    Cpoly = limits_poly(mask4, L)
    F = field(big, mask4, L)
    land = float(Cpoly.area / 1e6)
    refs = {"earlier": earlier_graph(), "real": real_graph(st)}
    ref_m = {k: measures(*v, Cpoly, F, land, z8) for k, v in refs.items()}
    hs = hillshade(st, big, mask4)
    x0, y0, x1, y1 = Cpoly.bounds
    pad = 250 if REGION == "ridge" else 120
    view = (x0 - pad, x1 + pad, y0 - pad, y1 + pad)
    if REGION == "domain":
        view = (-40, L + 40, -40, L + 40)
    cstep = int(CFG.get("contour_step", 50))
    lab_xy = []
    if "labels" in CFG:
        from pyproj import Transformer
        tf = Transformer.from_crs(4326, st.crs, always_xy=True).transform
        lab_xy = [(n, *np.subtract(tf(lo, la), (st.x0, st.y0))) for n, lo, la in CFG["labels"]]
    table = []
    global EARLIER_SEED
    for seed in SEEDS:
        if "earlier" in CFG:
            EARLIER_SEED = seed
            refs["earlier"] = earlier_graph()
            import shapely
            eN = refs["earlier"][0]
            eC = shapely.intersection(Cpoly, shapely.box(*eN.min(0), *eN.max(0)))
            ref_m["earlier"] = measures(*refs["earlier"], eC, F, float(eC.area / 1e6), z8)
        rv, rt = (json.loads(gzip.decompress(result_file(a, seed, tag).read_bytes())) for a in ("v6", "tngl"))
        ep = rt["checkpoint_epoch"]
        cklab = f"{'final' if tag == 'final' else 'preliminary'} checkpoint, epoch {ep}"
        panels = [("(a) hierarchical v6 (TNg_s0 locals)", rv["graph"], rv["gen"], rv),
                  (f"(b) retrained TNgL locals ({cklab})", rt["graph"], rt["gen"], rt),
                  (f"(c) (b) + block closure", rt["closure"]["graph"], rt["closure"]["gen"], rt),
                  (EARLIER_LABEL, None, ref_m["earlier"], None), ("real OSM roads and paths", None, ref_m["real"], None)]
        fig, axs = plt.subplots(2, 3, figsize=(24, 16))
        for ax, (title, G, gm, rec) in zip(axs.ravel(), panels):
            ax.imshow(hs, extent=(-MARGIN, L + MARGIN, -MARGIN, L + MARGIN))
            contours(ax, st, big, step=cstep, lw=0.25)
            for n_, lx, ly in lab_xy:
                ax.text(lx, ly, n_, fontsize=12, weight="bold", ha="center", va="center", zorder=6, color="#111",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
            if REGION != "domain":
                ax.plot(*Cpoly.exterior.xy, color="#f5c242", lw=1.4, ls="--")
            if G is not None:
                N, E, C = (np.asarray(G[k]) for k in ("nodes", "edges", "cls"))
                N, E = N.reshape(-1, 2), E.reshape(-1, 2).astype(int)
            else:
                N, E, C = refs["earlier" if title == EARLIER_LABEL else "real"]
            for k in (3, 2, 1, 0):
                m = C == k
                if m.any():
                    ax.add_collection(LineCollection(N[E[m]], colors=COL[k], linewidths=WID[k], capstyle="round"))
            if rec is not None:
                for p, kd in zip(rec["mains"]["terminals_xy"], rec["mains"]["kinds"]):
                    ax.plot(*p, marker={"start": "*", "connect_to": "s"}.get(kd, "o"), ms=12 if kd == "start" else 7,
                            mfc="#f1c40f", mec="k", zorder=5)
            ax.set_xlim(*view[:2])
            ax.set_ylim(*view[2:])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{title}\njunctions/km² {gm['junctions_per_km2']:.0f} · km/km² {gm['km_per_km2']:.1f} · dead-end "
                         f"{gm['dead_end_link_share']:.2f} · blocks/km² {gm['blocks_per_km2']:.0f} · drive ≤12 % "
                         f"{gm['drivable_compliance_length']:.0%}", fontsize=10, loc="left")
        ax = axs[1, 2]
        ax.axis("off")
        cols = ["(a) v6", "(b) TNgL", "(c) +clos.", "M17" if "earlier" in CFG else "M21", "real"]
        vals = [rv["gen"], rt["gen"], rt["closure"]["gen"], ref_m["earlier"], ref_m["real"]]
        cell = [[fmt.format(v.get(k) if fmt != "{:d}" else int(v.get(k, 0))) if v.get(k) is not None
                 and np.isfinite(float(v.get(k))) else "–" for v in vals] for k, _, fmt in ROWS]
        tb = ax.table(cellText=cell, rowLabels=[r[1] for r in ROWS], colLabels=cols, loc="upper right",
                      bbox=[0.42, 0.22, 0.58, 0.66])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9.5)
        ax.legend(handles=[Line2D([], [], color=COL[0], lw=2.2, label="main roads (major / mid)"),
                           Line2D([], [], color=COL[2], lw=0.9, label="local streets (earlier: 'local')"),
                           Line2D([], [], color=COL[3], lw=0.8, label="paths / stairs (earlier: 'minor'; real: footpaths)"),
                           *([] if REGION == "domain" else [Line2D([], [], color="#f5c242", lw=1.4, ls="--", label="city limits")]),
                           Line2D([], [], ls="", marker="*", ms=12, mfc="#f1c40f", mec="k", label=f"start ({START_LAB})"),
                           Line2D([], [], ls="", marker="s", mfc="#f1c40f", mec="k",
                                  label=CONNECT_LAB),
                           Line2D([], [], ls="", marker="o", mfc="#f1c40f", mec="k", label="built-up target")],
                  loc="lower left", fontsize=9.5, frameon=False)
        if REGION == "domain":
            ax.text(0.0, 1.0, f"Measures inside the whole {L:,.0f} m domain minus water ({land:.2f} km²).\n"
                    "Real: OSM vehicular + service ways (trunk / primary / secondary red), footways and paths green.\n"
                    f"Earlier plan: M17 KAIST campus city (1,536 m, real arterials given, no grade cap), seed {seed};\n"
                    "its measures over its own 1,536 m square only. Grade, path share and pieces: whole network.",
                    fontsize=10, va="top", transform=ax.transAxes)
        rlab = (f"ridge limits ({land:.2f} km²: > 2,300 m, slope < 55 %, ≤ 700 m from the citadel; demo choice by eye)"
                if REGION == "ridge" else f"old ellipse city limits ({land:.2f} km²)")
        if REGION != "domain":
          ax.text(0.0, 1.0, f"Measures inside the {rlab}.\nReal Machu Picchu: footpaths only inside;\n"
                "earlier M21 plan: streets of the M21 town crop (no grade cap; 'minor' = class 3).\nGrade, path share and pieces: whole network (generated: after cropping to the limits;\nM21: whole town crop; real: whole 2,048 m domain).",
                fontsize=9, va="top", transform=ax.transAxes)
        if REGION == "domain":
          fig.suptitle(f"{CFG['short']} ({L:,.0f} m square), M22 hierarchical generator, seed {seed} (DEMO, not evaluation).\nMax drive "
                       f"grade 12 %, stairs allowed (≤ 35 %); start = {START_LAB}; connect_to = where the real arterials cross the "
                       f"domain border (real network used as an input)", fontsize=14)
        else:
          fig.suptitle(f"Machu Picchu, {'RIDGE LIMITS' if REGION == 'ridge' else 'old ellipse limits'}, M22 hierarchical generator, seed {seed} (DEMO, not evaluation). Max drive "
                     f"grade 12 %, stairs allowed (≤ 35 %); start = citadel; connect_to = where the real Hiram Bingham road "
                     f"enters the domain", fontsize=13)
        fig.tight_layout()
        out = OUT / f"{PREFIX}_hier_{REGION}_s{seed}{'_' + tag if tag else ''}.png"
        fig.savefig(out, dpi=150 if REGION != "domain" else 200)
        plt.close(fig)
        print(out)
        for lab, v in zip(cols, vals):
            table.append({"seed": seed, "arm": lab, "checkpoint_epoch": ep if "TNgL" in lab or "closure" in lab else None,
                          **{k: v.get(k) for k, _, _ in ROWS}})
    import pandas as pd
    D = pd.DataFrame(table)
    D.to_csv(OUT / f"{PREFIX}_hier_numbers_{REGION}{'_' + tag if tag else ''}.csv", index=False)
    print(D.groupby("arm", sort=False)[[k for k, _, _ in ROWS]].mean().T.to_string())


WROWS = ROWS[:5] + [("drivable_compliance_length", "drive grade ≤ 12 % (drivable length)", "{:.1%}"),
                    ("path_km_per_km2", "path km / km² (in limits)", "{:.1f}"),
                    ("stairs_share_of_paths", "stairs share of paths (> 20 %)", "{:.0%}"),
                    ("path_grade_compliance", "paths ≤ 35 % (length)", "{:.1%}"),
                    ("path_share_length", "path share (length)", "{:.0%}"), ("drivable_pieces", "drivable pieces", "{:d}"),
                    ("on_foot", "pieces reachable on foot", "{:.0%}")]
STAIRS_COL = "#d35400"


def figure_walk(tag="final"):
    """Walking-town figures (3:2): (a) retrained walking, (b) + block closure walking, (c) car mode (b)+closure of the
    same checkpoint, (d) earlier M21 plan, (e) real OSM, (f) numbers. Paths green, stairs (path grade > 20 %) orange."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import m22_hier as H
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from urbanmorph.graphs.main_roads import grid_from_domain
    from site_benchmark import MARGIN, contours, hillshade
    st, big, mask4, _ = site_inputs()
    L = st.L
    z8, _ = grid_from_domain(big["elev"], big["water"], L)
    Cpoly = limits_poly(mask4, L)
    F = field(big, mask4, L)
    land = float(Cpoly.area / 1e6)
    refs = {"earlier": earlier_graph(), "real": real_graph(st)}
    ref_m = {k: measures(*v, Cpoly, F, land, z8) for k, v in refs.items()}
    hs = hillshade(st, big, mask4)
    x0, y0, x1, y1 = Cpoly.bounds
    pad = 250 if REGION == "ridge" else 120
    view = (x0 - pad, x1 + pad, y0 - pad, y1 + pad)
    table = []
    for seed in SEEDS:
        rw = json.loads(gzip.decompress(result_file("walk", seed, tag).read_bytes()))
        rc = json.loads(gzip.decompress(result_file("tngl", seed, tag).read_bytes()))
        ep = rw["checkpoint_epoch"]
        gw = {**rw["gen"], "on_foot": rw["pass"].get("pieces_reachable_on_foot_share")}
        gwc = {**rw["closure"]["gen"], "on_foot": rw["pass"].get("pieces_reachable_on_foot_share")}
        cm = rc["closure"]
        gcar = {**cm["gen"], **walk_extra(np.asarray(cm["graph"]["nodes"]), cm["graph"]["edges"], cm["graph"]["cls"], z8,
                                          cm["gen"], land)}
        panels = [(f"(a) WALKING mode, retrained TNgL (final checkpoint, epoch {ep})", rw["graph"], gw, rw),
                  ("(b) WALKING mode, (a) + block closure (walking-capped)", rw["closure"]["graph"], gwc, rw),
                  ("(c) car mode (earlier final run): retrained + block closure", cm["graph"], gcar, rc),
                  (EARLIER_LABEL, None, ref_m["earlier"], None), ("real OSM roads and paths", None, ref_m["real"], None)]
        fig, axs = plt.subplots(2, 3, figsize=(24, 16))
        for ax, (title, G, gm, rec) in zip(axs.ravel(), panels):
            ax.imshow(hs, extent=(-MARGIN, L + MARGIN, -MARGIN, L + MARGIN))
            contours(ax, st, big, step=50, lw=0.25)
            ax.plot(*Cpoly.exterior.xy, color="#f5c242", lw=1.4, ls="--")
            if G is not None:
                N = np.asarray(G["nodes"], float).reshape(-1, 2)
                E = np.asarray(G["edges"], int).reshape(-1, 2)
                C = np.asarray(G["cls"], int)
            else:
                N, E, C = refs["earlier" if title == EARLIER_LABEL else "real"]
            gr = H.edge_grades(N, E, z8) if len(E) else np.zeros(0)
            for k in (3, 2, 1, 0):
                m = C == k
                if m.any():
                    ax.add_collection(LineCollection(N[E[m]], colors=COL[k], linewidths=WID[k] * (1.6 if k == 3 else 1),
                                                     capstyle="round"))
            m = (C == 3) & (gr > H.STAIRS_GRADE)
            if m.any():
                ax.add_collection(LineCollection(N[E[m]], colors=STAIRS_COL, linewidths=2.0, linestyles=(0, (1.5, 1.0))))
            if rec is not None:
                for p, kd in zip(rec["mains"]["terminals_xy"], rec["mains"]["kinds"]):
                    ax.plot(*p, marker={"start": "*", "connect_to": "s"}.get(kd, "o"), ms=12 if kd == "start" else 7,
                            mfc="#f1c40f", mec="k", zorder=5)
            ax.set_xlim(*view[:2])
            ax.set_ylim(*view[2:])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{title}\njunctions/km² {gm['junctions_per_km2']:.0f} · km/km² {gm['km_per_km2']:.1f} · path km/km² "
                         f"{gm['path_km_per_km2']:.1f} · stairs {gm['stairs_share_of_paths']:.0%} · blocks/km² "
                         f"{gm['blocks_per_km2']:.0f} · drive ≤12 % {gm['drivable_compliance_length']:.0%}",
                         fontsize=10, loc="left")
        ax = axs[1, 2]
        ax.axis("off")
        cols = ["(a) walk", "(b) walk+clos.", "(c) car+clos.", "M21", "real"]
        vals = [gw, gwc, gcar, ref_m["earlier"], ref_m["real"]]

        def _f(v, k, fmt):
            x = v.get(k)
            if x is None or not np.isfinite(float(x)):
                return "–"
            return fmt.format(int(x)) if fmt == "{:d}" else fmt.format(x)
        tb = ax.table(cellText=[[_f(v, k, fmt) for v in vals] for k, _, fmt in WROWS], rowLabels=[r[1] for r in WROWS],
                      colLabels=cols, loc="upper right", bbox=[0.42, 0.27, 0.58, 0.66])
        tb.auto_set_font_size(False)
        tb.set_fontsize(9.5)
        ax.legend(handles=[Line2D([], [], color=COL[0], lw=2.2, label="main roads (cars guaranteed, ≤ 12 %)"),
                           Line2D([], [], color=COL[2], lw=0.9, label="drivable local streets"),
                           Line2D([], [], color=COL[3], lw=1.2, label="paths (≤ 35 %; real: footpaths)"),
                           Line2D([], [], color=STAIRS_COL, lw=2.0, ls=(0, (1.5, 1.0)), label="stairs: path grade > 20 % (same rule on every panel)"),
                           Line2D([], [], color="#f5c242", lw=1.4, ls="--", label="city limits"),
                           Line2D([], [], ls="", marker="*", ms=12, mfc="#f1c40f", mec="k", label="start (citadel)"),
                           Line2D([], [], ls="", marker="s", mfc="#f1c40f", mec="k", label=CONNECT_LAB)],
                  loc="lower left", fontsize=9.5, frameon=False)
        rlab = (f"ridge limits ({land:.2f} km²)" if REGION == "ridge" else f"old ellipse city limits ({land:.2f} km²)")
        ax.text(0.0, 1.0, f"Measures inside the {rlab}. Grade, path share, pieces: whole network.\n"
                "Walking mode: cars guaranteed on the mains only; local streets kept as paths ≤ 35 %;\n"
                "every piece reachable on foot. Real Machu Picchu: footpaths only inside.",
                fontsize=9, va="top", transform=ax.transAxes)
        fig.suptitle(f"Machu Picchu, {'RIDGE LIMITS' if REGION == 'ridge' else 'old ellipse limits'}, M22 hierarchical generator, "
                     f"WALKING-TOWN setting, seed {seed} (DEMO, not evaluation). Max drive grade 12 % (mains), max path grade "
                     f"35 %, stairs > 20 %;\nstart = citadel; connect_to = where the real Hiram Bingham road enters the domain",
                     fontsize=13)
        fig.tight_layout()
        out = OUT / f"{PREFIX}_hier_{REGION}_s{seed}_walking.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(out)
        for lab, v in zip(cols, vals):
            table.append({"seed": seed, "arm": lab, **{k: v.get(k) for k, _, _ in WROWS}})
    import pandas as pd
    D = pd.DataFrame(table)
    D.to_csv(OUT / f"{PREFIX}_hier_numbers_{REGION}_walking.csv", index=False)
    print(D.groupby("arm", sort=False)[[k for k, _, _ in WROWS]].mean().T.to_string())
    return 0


def run_all(ckpt, tag, workers, arms=("v6", "tngl")):
    jobs = [(a, s) for s in SEEDS for a in arms]
    procs, logs = [], OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    while jobs or procs:
        while jobs and len(procs) < workers:
            a, s = jobs.pop(0)
            cmd = ["nice", "-n", "19", sys.executable, __file__, "run", a, str(s), "--tag", tag] + (["--ckpt", ckpt] if ckpt else [])
            lf = open(logs / f"{REGION}_{a}{'_' + tag if tag else ''}__s{s}.log", "w")
            procs.append(subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT))
        time.sleep(10)
        procs = [p for p in procs if p.poll() is None]
    figure_walk(tag) if arms == ("walk",) else figure(tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "all", "figure", "walk", "figure_walk"])
    ap.add_argument("arm", nargs="?")
    ap.add_argument("seed", nargs="?", type=int)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a.arm, a.seed, a.ckpt, a.tag)
    if a.cmd == "all":
        return run_all(a.ckpt, a.tag, min(a.workers, 6))
    if a.cmd == "walk":                     # walking-town setting: retrained arm (+ block closure), seeds 1-3
        return run_all(a.ckpt, a.tag, min(a.workers, 6), arms=("walk",))
    if a.cmd == "figure_walk":
        return figure_walk(a.tag)
    figure(a.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
