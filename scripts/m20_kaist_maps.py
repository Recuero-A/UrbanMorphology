"""Milestone 20, exploratory demo (no claim, no gate, nothing here feeds a decision): what the three D1 backbones
TNg-32, TNg-H and TNg-R generate on the KAIST main campus area (Daejeon), next to the real OSM streets.

    python scripts/m20_kaist_maps.py guard   the sealed-split check (booleans only); run before anything else
    python scripts/m20_kaist_maps.py osm     site config + Overpass at the pinned snapshot (freshness-checked)
    python scripts/m20_kaist_maps.py build   GLO-30 4 m domain + water, FABDEM 32 m, the 16 windows, the model inputs
    python scripts/m20_kaist_maps.py gen     generate (one process, 1 torch thread; cached per backbone x seed)
    python scripts/m20_kaist_maps.py fig     outputs/m20/figures/kaist_tng_models.png and kaist_tng_models_more.png

Area: a 2048 m square (4 x 4 windows of 512 m, 256 m margin) in UTM 52N, SW corner at KAIST (36.370164 N, 127.362599 E,
the M16 KAIST centre) + (-1376 m, -672 m): the whole campus (its OSM boundary spans +-670 m) plus the ridge west of
the campus and the foot of the hills to the north. Chosen on FABDEM 32 m slope only (the square holding the campus
with the most land above 10 %); no street or generated output was looked at. Gyejoksan / Bomunsan are 7-10 km away.

Everything is reused, nothing is re-implemented:
* data: the town build's machinery (m20_towns: overpass at the pinned snapshot with the osm_base freshness check, and
  the maps.mail.ru endpoint added as scripts/m20_flat.py does; osm_tables, fab32, windows, cut, native_graph), with
  a site_benchmark.Site subclass for the domain (GLO-30 4 m + OSM water) exactly as TownSite. The window grid passes
  through the domain's SW corner, so every window lies fully inside the square (cover 1).
* model input: the FABDEM-32 m recipe of scripts/m20_tng_data.py (32 x 32 cells of window + margin, ``upsample``),
  water from the window's 4 m tile; the checkpoint's own norm (one normalisation for all three backbones, D1-impl).
* sampler: exactly the condition-2 job of scripts/m20_tng_cond2.py (gen_job): load_bb, M14 sample_net, NA-SMC
  preset + F1F4, TN potentials, no terrain potentials (asserted), all 16 windows in one call, rules on the 4 m
  GLO-30 window tiles, model on the FABDEM-32 m crops, CPU, 1 thread.
* measure (for the km by slope class only): m20_tng_cond2.sums on m20_towns.hill_field, as condition 2.
Window mode generates each 512 m window from empty, with no border continuity (F8: every backbone builds about
55-65 % of real density in this mode).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

KAIST = (36.370164, 127.362599)            # lat, lon: KAIST main campus (scripts/m16_build_terrain_pack.py SITES)
CRS = "EPSG:32652"
L = 2048
SW_OFFSET = (-1376.0, -672.0)              # SW corner of the square relative to KAIST (m)
OUT = ROOT / "data" / "processed" / "m20" / "kaist"
FIG = ROOT / "outputs" / "m20" / "figures"
LISTS = ROOT / "configs" / "m20_pool" / "lists"
GLO = "data/raw/dem/glo30_src/Copernicus_DSM_COG_10_N36_00_E127_00_DEM.tif"
CLIP = "M20_KAIST"
BACKBONES = {"TNg32_s0": "TNg-32", "TNgH_s0": "TNg-H", "TNgR_s0": "TNg-R"}
JOBS = [("TNg32_s0", 1), ("TNgH_s0", 1), ("TNgR_s0", 1), ("TNg32_s0", 2), ("TNgH_s0", 2), ("TNg32_s0", 3),
        ("TNgH_s0", 3)]


# ---------------------------------------------------------------- guard
def stage_guard(reach_m: float = 6000.0) -> int:
    """Booleans only: is the GHSL settlement containing KAIST -- or any frame settlement whose polygon touches the
    12 km square around it -- in the sealed hold / study lists? Nothing else of those lists is printed."""
    import pandas as pd
    import shapely
    from pyproj import Transformer
    from m20_walk import POOL, polygons
    F = pd.read_csv(POOL / "frame.csv.gz", usecols=["id", "kind", "x", "y"])
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform(KAIST[1], KAIST[0])
    near = F[np.hypot(F.x - x, F.y - y) < 40_000]
    P = polygons(list(near.id))
    sq = shapely.box(x - reach_m, y - reach_m, x + reach_m, y + reach_m)
    hit = [i for i in near.id if shapely.contains_xy(P[i], x, y)]
    touch = [i for i in near.id if P[i].intersects(sq)]
    if len(hit) != 1:
        raise SystemExit(f"{len(hit)} frame polygons contain KAIST")
    sealed = set()
    for s in ("hold", "study"):
        sealed |= set(pd.read_csv(LISTS / f"{s}.csv.gz", usecols=["id"]).id)
    print("KAIST settlement:", hit[0], near.set_index("id").kind[hit[0]])
    print("in hold/study:", hit[0] in sealed)
    print("any settlement within the 12 km square in hold/study:", any(i in sealed for i in touch))
    return 1 if (hit[0] in sealed or any(i in sealed for i in touch)) else 0


# ---------------------------------------------------------------- site
def site_cfg() -> dict:
    from pyproj import Transformer
    from m20_walk import fab_tile
    X, Y = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(KAIST[1], KAIST[0])
    cx, cy = int(round(X + SW_OFFSET[0] + L / 2)), int(round(Y + SW_OFFSET[1] + L / 2))
    fab = fab_tile(36, 127)
    return {"id": CLIP, "name": "KAIST main campus area, Daejeon (M20 exploratory demo)", "short": "KAIST", "crs": CRS,
            "centre_utm": [cx, cy], "L": L, "kaist_utm": [X, Y], "sw_offset_from_kaist_m": list(SW_OFFSET),
            "dem": GLO, "fabdem": [str(fab.relative_to(ROOT))], "osm_clip": CLIP,
            "osm_extract": str((OUT / f"{CLIP}.osm.pbf").relative_to(ROOT)), "dry_wadis": False,
            "outside": {"rgb": [0.7, 0.7, 0.7]}}


def make_site():
    import site_benchmark as sb
    from urbanmorph.terrain import water

    class KaistSite(sb.Site):
        """site_benchmark.Site on the KAIST square: config and data in data/processed/m20/kaist (as TownSite)."""

        def __init__(self):
            self.name = "KAIST"
            self.cfg = json.loads((OUT / "site.json").read_text())
            self.L = float(self.cfg["L"])
            self.crs = self.cfg["crs"]
            cx, cy = self.cfg["centre_utm"]
            self.x0, self.y0 = int(round(cx - self.L / 2)), int(round(cy - self.L / 2))
            self.n = int(self.L / sb.RES + 2 * sb.MARGIN / sb.RES)
            self.data = OUT
            self.out = OUT / "out"
            self.cache = self.out / "cache"

        def clip_osm(self) -> Path:
            f = OUT / f"{CLIP}.osm.pbf"
            if not f.exists():
                raise FileNotFoundError(f"{f}: run the osm stage first")
            return f

    water.CLIPS, water.CACHE = OUT, OUT / "osm_cache"   # city_features reads these module globals at call time
    return KaistSite()


def stage_osm() -> int:
    import m20_towns as MT
    import m20_walk as MW
    import site_benchmark as sb
    if "https://maps.mail.ru/osm/tools/overpass/api/interpreter" not in MW.OVERPASS:   # as scripts/m20_flat.py (F4d)
        MW.OVERPASS[1:1] = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
    MT.require_pinned(MT.Paths(scratch=False))
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = site_cfg()
    (OUT / "site.json").write_text(json.dumps(cfg, indent=1))
    clip, meta_f = OUT / f"{CLIP}.osm.pbf", OUT / f"{CLIP}.json"
    if clip.exists() and meta_f.exists():
        print("osm: cached", json.loads(meta_f.read_text())["osm_base"])
        return 0
    cx, cy = cfg["centre_utm"]
    x0, y0 = cx - L // 2, cy - L // 2
    pad = sb.MARGIN + MT.OSM_PAD
    bounds = MT.ll_bounds(CRS, x0 - pad, y0 - pad, x0 + L + pad, y0 + L + pad)
    t0 = time.time()
    raw, url, base, q = MT.overpass(bounds, MW.SNAPSHOT)
    if base is None or base < MW.SNAPSHOT:
        raise SystemExit(f"osm_base {base} precedes the snapshot {MW.SNAPSHOT}; not saved")
    gz = OUT / f"{CLIP}.osm.gz"
    gz.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    tmp = clip.with_suffix(".tmp.pbf")
    subprocess.run(["osmium", "sort", "-O", "-o", str(tmp), str(gz)], check=True, capture_output=True)
    tmp.rename(clip)
    meta_f.write_text(json.dumps({"snapshot": MW.SNAPSHOT, "endpoint": url, "osm_base": base, "bbox_lonlat": bounds,
                                  "query": q, "xml_sha256": MT.sha_bytes(raw), "seconds": round(time.time() - t0, 1),
                                  "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}, indent=1))
    print(f"osm: {len(raw) / 1e6:.1f} MB from {url}, osm_base {base}, {time.time() - t0:.0f} s")
    return 0


# ---------------------------------------------------------------- build
def stage_build() -> int:
    import shapely
    from pyproj import Transformer
    import m20_towns as MT
    from m20_tng_data import K32, classes32, upsample
    site = make_site()
    big = site.domain()                                   # GLO-30 4 m + OSM water (site_benchmark.Site.domain)
    pc = (0.0, 0.0)                                       # window grid through the square's SW corner
    t32 = MT.fab32(site, big, pc)
    G, ways = MT.osm_tables(site)
    to_utm = Transformer.from_crs("EPSG:4326", site.crs, always_xy=True).transform
    street_set = set(MT.STREET())
    veh, ped = G[G.highway.isin(street_set)], G[G.highway.isin(MT.PED)]
    square = shapely.box(0, 0, L, L)
    wins = MT.windows(site, big, t32, square, pc, veh, ped, ways, to_utm)
    assert len(wins) == 16 and all(w["keep"] for w in wins), [(w["id"], w["keep"]) for w in wins]
    dom = shapely.box(site.x0, site.y0, site.x0 + L, site.y0 + L)
    lines, cls, lev, st = MT.cut(veh, ways, to_utm, site.x0, site.y0, dom)
    native = MT.native_graph(lines, cls, lev, st, L)
    # model input: the FABDEM-32 m recipe of m20_tng_data.stage_towns (window + 256 m margin = 32 x 32 cells)
    Z = np.asarray(t32["elev"], float)
    (OUT / "tng").mkdir(exist_ok=True)
    for w in wins:
        R0, C0 = w["fab_rc"]
        r0, c0 = R0 - 8, C0 - 8
        assert r0 >= 0 and c0 >= 0 and r0 + K32 <= Z.shape[0] and c0 + K32 <= Z.shape[1]
        z32 = Z[r0:r0 + K32, c0:c0 + K32].astype(np.float32)
        gt = np.load(ROOT / w["tile_npz"])
        elev, valid = upsample(z32)
        np.savez_compressed(OUT / "tng" / f"{w['id']}.npz", elev=elev, valid=valid, water=gt["water"],
                            cls32=classes32(z32), z32=z32)
    real = {"id": "KAIST", "crs": site.crs, "origin_utm_sw": [site.x0, site.y0], "L": L, "terrain32": t32,
            "windows": wins, "native": native, "osm": json.loads((OUT / f"{CLIP}.json").read_text()),
            "built_utc": MT.now_utc().strftime("%Y-%m-%dT%H:%M:%SZ")}
    (OUT / "real.pkl").write_bytes(pickle.dumps(real))
    print(f"build: domain {site.n} x {site.n} @ 4 m (GLO valid {big['valid'].mean():.4f}, water cells "
          f"{int((big['water'] > 0).sum())}), FABDEM 32 m {t32['shape']}, elev {np.nanmin(Z):.0f}-{np.nanmax(Z):.0f} m, "
          f"16 windows; real vehicular {MT.km(native):.1f} km in the square, windows "
          f"{sum(MT.km(w['native']) for w in wins):.1f} km")
    return 0


def load_real() -> dict:
    return pickle.loads((OUT / "real.pkl").read_bytes())


# ---------------------------------------------------------------- generation (= m20_tng_cond2.gen_job's recipe)
def gen_file(bb, seed) -> Path:
    return OUT / "gen" / f"{bb}__s{seed}.pkl"


def gen_one(bb: str, seed: int) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(1)
    from m20_tng_cond2 import F1F4, load_bb
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset, sample_net
    from urbanmorph.graphs.tc_potentials import Potentials
    real = load_real()
    wins = real["windows"]
    keys = ("elev", "valid", "water")
    ds, crop = [], []
    for w in wins:
        t = np.load(ROOT / w["tile_npz"])
        ds.append({k: t[k] for k in keys})
        d = np.load(OUT / "tng" / f"{w['id']}.npz")
        crop.append({k: d[k] for k in keys})
    model, names, norm, epoch = load_bb(bb)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method("NA-SMC")
    cfg = net_preset(m.preset, **{**m.overrides, **F1F4})
    assert not cfg.tm_len and not cfg.tm_ci and cfg.tm_steep == 0.0
    t0 = time.time()
    gs, stats, info = sample_net(model, ds, names, norm, pots, cfg, seed=seed, device="cpu", crop_tiles=crop)
    sec = time.time() - t0
    f = gen_file(bb, seed)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps({"backbone": bb, "epoch": epoch, "seed": seed, "windows": [w["id"] for w in wins],
                                "graphs": [graph_to_json(g) for g in gs], "seconds": sec, "info": info,
                                "cfg": repr(cfg)}))
    km = sum(float(np.hypot(*(g.nodes[g.edges[:, 0]] - g.nodes[g.edges[:, 1]]).T).sum()) for g in gs if len(g.edges))
    return {"backbone": bb, "seed": seed, "seconds": round(sec, 1), "km": round(km / 1000, 1)}


def stage_gen() -> int:
    t0 = time.time()
    for bb, s in JOBS:
        if gen_file(bb, s).exists():
            continue
        print(gen_one(bb, s), flush=True)
    print(f"gen: {time.time() - t0:.0f} s wall")
    return 0


# ---------------------------------------------------------------- measure + figures
CLASS_GROUPS = (("0-5 %", (0,)), ("5-10 %", (1,)), ("10-30 %", (2, 3)), ("> 30 %", (4,)))


def window_graphs(bb=None, seed=None) -> list:
    """Graphs in window-local metres, in window order: the real ``native`` ones (bb None) or a generated sample."""
    real = load_real()
    if bb is None:
        return [w["native"] for w in real["windows"]]
    from urbanmorph.experiments.graph_io import graph_from_json
    d = pickle.loads(gen_file(bb, seed).read_bytes())
    assert d["windows"] == [w["id"] for w in real["windows"]]
    return [graph_from_json(g) for g in d["graphs"]]


def measure(gs) -> dict:
    """Geometric km (edge lengths) and, with the condition-2 code (cond2.sums on hill_field, the frozen hilltown
    geometry), on-land km and land km2 per slope class."""
    from m20_tng_cond2 import shifted, sums
    from m20_towns import hill_field
    real = load_real()
    tot = np.zeros((5, 5))
    geo = 0.0
    for w, g in zip(real["windows"], gs):
        if len(g.edges):
            geo += float(np.hypot(*(g.nodes[g.edges[:, 0]] - g.nodes[g.edges[:, 1]]).T).sum()) / 1000
        tot += sums(shifted(g, w["x0"], w["y0"]), hill_field(real, w))
    return {"km": geo, "land": {n: float(tot[list(q), 0].sum()) for n, q in CLASS_GROUPS},
            "km_cls": {n: float(tot[list(q), 1].sum()) for n, q in CLASS_GROUPS}}


def terrain_display():
    """Display terrain on a 4 m grid of the square: FABDEM 32 m (bare earth; what the model and the metrics see),
    bilinear, lightly smoothed. Returns (z, extent) in domain metres."""
    from scipy import ndimage
    t32 = load_real()["terrain32"]
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    H, W = Z.shape
    x0, y1, res = t32["x0"], t32["y1"], t32["res"]
    k = 8
    xs = np.arange(0, L, 4.0) + 2.0
    ys = L - (np.arange(0, L, 4.0) + 2.0)
    C = (xs - x0) / res - 0.5
    R = (y1 - ys) / res - 0.5
    RR, CC = np.meshgrid(R, C, indexing="ij")
    z = ndimage.map_coordinates(Z, [RR, CC], order=1, mode="nearest")
    return ndimage.gaussian_filter(z, k / 2), (0, L, 0, L)


def draw_panel(ax, z, ext, gs, wins, title, sub, real_style=False):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    rgb = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=3.0, blend_mode="soft",
                                     vmin=z.min() - 120, vmax=z.max() + 30)
    ax.imshow(rgb, extent=ext, origin="upper", interpolation="bilinear")
    X, Y = np.meshgrid(np.arange(0, L, 4.0) + 2.0, L - (np.arange(0, L, 4.0) + 2.0))
    lv = np.arange(np.floor(z.min() / 10) * 10, z.max() + 10, 10)
    ax.contour(X, Y, z, levels=[v for v in lv if v % 50], colors="#6b5a3e", linewidths=0.45, alpha=0.7)
    ax.contour(X, Y, z, levels=[v for v in lv if v % 50 == 0], colors="#6b5a3e", linewidths=0.9, alpha=0.85)
    real = load_real()
    wat = None
    segs, wid = [], []
    for w, g in zip(wins, gs):
        if not len(g.edges):
            continue
        P = np.asarray(g.nodes, float) + [w["x0"], w["y0"]]
        a, b = P[g.edges[:, 0]], P[g.edges[:, 1]]
        segs += list(np.stack([a, b], 1))
        try:
            c = np.asarray(g.classes())
        except Exception:
            c = np.full(len(g.edges), 2)
        wid += list(np.where(c <= 1, 1.9, np.where(c == 2, 1.3, 0.9)))
    ax.add_collection(LineCollection(segs, colors="#c0392b" if real_style else "#1f4e9c", linewidths=wid,
                                     capstyle="round", zorder=3))
    for v in (512, 1024, 1536):                               # the 512 m window grid: each generated independently
        ax.axvline(v, color="#333", lw=0.7, ls=(0, (4, 4)), alpha=0.55, zorder=2)
        ax.axhline(v, color="#333", lw=0.7, ls=(0, (4, 4)), alpha=0.55, zorder=2)
    # scale bar 500 m
    ax.plot([90, 590], [90, 90], color="k", lw=3, solid_capstyle="butt", zorder=5)
    ax.plot([90, 590], [90, 90], color="w", lw=1.2, solid_capstyle="butt", zorder=5)
    ax.text(340, 125, "500 m", ha="center", va="bottom", fontsize=9, zorder=5,
            bbox=dict(fc="w", ec="none", alpha=0.75, pad=1.0))
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=20)
    ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=9.2, va="bottom", ha="left", color="#333")


def campus_outline(ax):
    import geopandas as gpd
    f = ROOT / "data" / "raw" / "m16" / "kaist" / "kaist_main_campus_osm.geojson"
    if not f.exists():
        return
    x0, y0 = load_real()["origin_utm_sw"]
    g = gpd.read_file(f).to_crs(CRS)
    for geom in g.geometry:
        for p in getattr(geom, "geoms", [geom]):
            x, y = p.exterior.xy
            ax.plot(np.asarray(x) - x0, np.asarray(y) - y0, color="#e8a33d", lw=1.4, ls="-", alpha=0.95, zorder=4)


SERVICE_KM = float("nan")


def service_km(real) -> float:
    """km of highway=service inside the square (context for the caption only; not a training class)."""
    import geopandas as gpd
    import shapely
    x0, y0 = real["origin_utm_sw"]
    g = gpd.read_file(OUT / "_highways.geojsonseq").set_crs(4326, allow_override=True).to_crs(CRS)
    g = g[(g.highway == "service") & g.geom_type.isin(["LineString", "MultiLineString"])]
    return float(g.geometry.intersection(shapely.box(x0, y0, x0 + L, y0 + L)).length.sum() / 1000)


def sub_line(M) -> str:
    k = M["km_cls"]
    flat, steep = k["0-5 %"] + k["5-10 %"], k["10-30 %"] + k["> 30 %"]
    return f"{M['km']:.1f} km of street  |  on land < 10 % slope: {flat:.1f} km, >= 10 %: {steep:.1f} km"


def stage_fig() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    global SERVICE_KM
    real = load_real()
    wins = real["windows"]
    SERVICE_KM = service_km(real)
    z, ext = terrain_display()
    res = {"real": measure(window_graphs())}
    for bb, s in JOBS:
        res[f"{bb}__s{s}"] = measure(window_graphs(bb, s))
    land = res["real"]["land"]
    (OUT / "measures.json").write_text(json.dumps(res, indent=1))
    zr = f"{z.min():.0f}-{z.max():.0f} m"
    land_line = ("Land in the square by FABDEM-32 m slope class: " +
                 ", ".join(f"{n} {v:.2f} km2" for n, v in land.items()) + f".  Elevation {zr}.")
    legend = [Line2D([], [], color="#c0392b", lw=1.8, label="real OSM streets (vehicular, pinned 27 Nov 2026)"),
              Line2D([], [], color="#1f4e9c", lw=1.8, label="generated streets"),
              Line2D([], [], color="#e8a33d", lw=1.4, label="KAIST main campus (OSM boundary)"),
              Line2D([], [], color="#333", lw=1.0, ls=(0, (4, 4)), alpha=0.6, label="512 m windows (each generated from empty)"),
              Line2D([], [], color="#6b5a3e", lw=0.8, label="contours 10 m (bold 50 m)")]

    def footer(fig, extra, y):
        import textwrap
        paras = [
            "HOW IT WAS MADE.  Each backbone (training seed s0) drew one sample per 512 m window with exactly the M20 "
            "condition-2 sampler (M14 sample_net, NA-SMC + F1/F4, TN potentials, no terrain potentials); the model sees "
            "FABDEM 32 m terrain, the sampler's rules see GLO-30 at 4 m. " + extra,
            "WINDOW MODE.  Every 512 m window is generated from EMPTY, with no continuity across window borders (the "
            "breaks at the dashed lines). On the dev-H hill towns this mode UNDER-builds for every model (F8: all nine "
            "condition-2 backbones built about 55-65 % of real density on every slope class; "
            "outputs/m20/figures/cond2_density_by_slope.png). Here the generated km EXCEED the real km for a different "
            "reason: the real panel counts only the vehicular training classes (+ links), and most KAIST campus and "
            f"Daedeok research-park roads are tagged 'service' ({SERVICE_KM:.0f} km in the square; not a training class, "
            "not drawn), while the ridges are forest. The generators know neither land use nor the campus and fill every "
            "window. Do not read total km as a model property.",
            "MODELS.  TNg-32 = old data only. TNg-H = + 26 hill towns: it met pre-registered condition 1 (lower dev-H NLL "
            "on steep land, F7) but failed condition 2 (sampler realism, 0 of 3 seeds, F8) and was DROPPED by the "
            "pre-registered D1 rule; shown for curiosity only. TNg-R = + flat towns, the data-volume control.",
            "MEASURE.  km by slope class: the frozen D3 code (urbanmorph.metrics.hilltown via m20_tng_cond2.sums; pieces "
            f"on land, FABDEM 32 m slope). {land_line}  KAIST is not in the sealed hold-H / study-H lists (checked).  "
            "Terrain: FABDEM V1-2 (CC BY-NC-SA 4.0), Copernicus GLO-30; streets (c) OpenStreetMap contributors.",
        ]
        txt = "\n".join(textwrap.fill(t, 305) for t in paras)
        fig.text(0.012, y, txt, fontsize=9.6, va="top", ha="left", color="#222", linespacing=1.45)

    # ---- figure 1: real | TNg-32 | TNg-H | TNg-R, inference seed 1
    fig, axs = plt.subplots(1, 4, figsize=(24, 10.3))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.875, bottom=0.235, wspace=0.035)
    panels = [(None, None, "Real OSM streets", "real"), ("TNg32_s0", 1, "TNg-32 (old data only)", "TNg32_s0__s1"),
              ("TNgH_s0", 1, "TNg-H (+26 hill towns; DROPPED, F8)", "TNgH_s0__s1"),
              ("TNgR_s0", 1, "TNg-R (+flat towns; control)", "TNgR_s0__s1")]
    for ax, (bb, s, t, key) in zip(axs, panels):
        draw_panel(ax, z, ext, window_graphs(bb, s), wins, t + ("" if bb is None else "  - seed 1"), sub_line(res[key]),
                   real_style=bb is None)
        campus_outline(ax)
    fig.suptitle("KAIST main campus area, Daejeon: 2 km x 2 km, what the M20 street-network backbones generate "
                 "(window mode, one sample each)", x=0.012, ha="left", fontsize=16, fontweight="bold", y=0.99)
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.012, 0.956), ncol=5, frameon=False, fontsize=10)
    footer(fig, "Inference seed 1 for every panel; seeds 2-3 in kaist_tng_models_more.png.", 0.208)
    FIG.mkdir(parents=True, exist_ok=True)
    f1 = FIG / "kaist_tng_models.png"
    fig.savefig(f1, dpi=110)
    plt.close(fig)

    # ---- figure 2: TNg-32 and TNg-H, inference seeds 2 and 3
    fig, axs = plt.subplots(1, 4, figsize=(24, 10.3))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.875, bottom=0.235, wspace=0.035)
    panels = [("TNg32_s0", 2, "TNg-32  - seed 2"), ("TNg32_s0", 3, "TNg-32  - seed 3"),
              ("TNgH_s0", 2, "TNg-H (dropped)  - seed 2"), ("TNgH_s0", 3, "TNg-H (dropped)  - seed 3")]
    for ax, (bb, s, t) in zip(axs, panels):
        draw_panel(ax, z, ext, window_graphs(bb, s), wins, t, sub_line(res[f"{bb}__s{s}"]))
        campus_outline(ax)
    r = res["real"]
    fig.suptitle("Sampling variability: the same backbones (training seed s0), inference seeds 2 and 3, same area "
                 f"(real: {sub_line(r)})", x=0.012, ha="left", fontsize=15, fontweight="bold", y=0.99)
    fig.legend(handles=legend[1:], loc="upper left", bbox_to_anchor=(0.012, 0.956), ncol=4, frameon=False, fontsize=10)
    footer(fig, "Seed 1 and the real streets are in kaist_tng_models.png.", 0.208)
    f2 = FIG / "kaist_tng_models_more.png"
    fig.savefig(f2, dpi=110)
    plt.close(fig)
    for k, M in res.items():
        print(f"{k:14s} {M['km']:6.1f} km | " + " ".join(f"{n}: {v:5.1f}" for n, v in M["km_cls"].items()))
    print(f1, f2, sep="\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["guard", "osm", "build", "gen", "fig"])
    a = ap.parse_args()
    return {"guard": stage_guard, "osm": stage_osm, "build": stage_build, "gen": stage_gen, "fig": stage_fig}[a.stage]()


if __name__ == "__main__":
    sys.exit(main())
