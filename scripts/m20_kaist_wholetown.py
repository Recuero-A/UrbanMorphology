"""Milestone 20, exploratory demo (no claim, no gate, nothing here feeds a decision): the KAIST main campus area
(Daejeon) generated in WHOLE-TOWN mode with the M20 dev-H look's own pipeline, next to the real OSM streets.

scripts/m20_kaist_maps.py used the condition-2 WINDOW sampler (each 512 m window from empty: streets break at the
window borders). Here the network is one continuous whole-town run, grown window by window and continuing the
existing streets across borders, exactly as scripts/m20_devlook.py runs it on dev-H:

    python scripts/m20_kaist_wholetown.py guard   the sealed-split check (m20_kaist_maps.stage_guard, booleans only)
    python scripts/m20_kaist_wholetown.py osm     site config (domain by m20_towns.domain_geom) + Overpass at the pinned
                                                  snapshot (m20_towns.overpass, freshness-checked)
    python scripts/m20_kaist_wholetown.py build   m20_towns.stage_site + stage_real, unchanged, on the KAIST record
    python scripts/m20_kaist_wholetown.py run     m20_devlook.a0_job (A0 = J, delta none) seeds 1, 2 and
                                                  m20_devlook.hybrid_job (H1, H1 + H2) seed 1; one process, nice,
                                                  torch 1 thread; cached
    python scripts/m20_kaist_wholetown.py fig     outputs/m20/figures/kaist_wholetown.png
    python scripts/m20_kaist_wholetown.py glb     outputs/trialcities/kaist_tropical/kaist_m20_wholetown_s1/
                                                  {scene.glb, viewer.json}: terrain + street ribbons (A0 + H1 + H2, s1)
    python scripts/m20_kaist_wholetown.py shot    one Godot --shot run on that scene (street, oblique, aerial)

The KAIST "town" record (data/processed/m20/kaist/wholetown/) is built as data/processed/m20/towns/<id>/ by the
m20_towns stage functions themselves, through a ``Paths`` whose directories all lie under that root:
* unit = the 2048 m KAIST square of m20_kaist_maps.py (same centre; the old record's unit: its windows were cut with
  it), stored as the config's limits polygon (UTM square -> Mollweide, segmentized 25 m; m20_towns.poly_utm brings
  it back). The pipeline's domain rule (m20_towns.domain_geom, a town: smallest L in 2048 / 4096 / 8192 m with
  L >= bbox side + 2 x 300 m) gives L = 4096 m on the square's centre, i.e. 64 windows and a 1 km margin of
  context around the square; the window grid passes through the centre, so the square is 4 x 4 whole windows.
* the population centroid (window-grid origin, the city-limits centre) = the square's centre.
The old 2048 m record (data/processed/m20/kaist/real.pkl) has no polygon, no unit masks, no city mask and only a
2048 m domain, so it cannot feed a 4096 m whole-town run; it is left untouched.
m20_devlook's job functions run unchanged; its module-level ``paths`` is pointed at the KAIST Paths in this process
only (the file is not modified), and every output goes under data/processed/m20/kaist/wholetown/look/.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

SID = "KAIST"
BASE = ROOT / "data" / "processed" / "m20" / "kaist" / "wholetown"
LOOK = BASE / "look"                                   # m20_devlook Layout base -> LOOK / J_delta-none / KAIST / ...
OLD = ROOT / "data" / "processed" / "m20" / "kaist"
FIG = ROOT / "outputs" / "m20" / "figures" / "kaist_wholetown.png"
OUT3D = ROOT / "outputs" / "trialcities" / "kaist_tropical" / "kaist_m20_wholetown_s1"
GODOT = Path.home() / "Downloads" / "Godot.app" / "Contents" / "MacOS" / "Godot"
SQ = 2048.0                                            # the KAIST square (unit) side
A0_SEEDS, HYB_SEEDS, DELTA, SPLIT = (1, 2), (1,), "none", "kaist"


# ---------------------------------------------------------------- the KAIST Paths (all under BASE)
def kaist_paths():
    import m20_towns as MT
    from urbanmorph.terrain import water

    class KaistPaths(MT.Paths):
        def __init__(self):
            self.scratch = False                       # pinned snapshot rules apply (require_pinned, meta check)
            self.raw, self.cities, self.osm_cache = BASE / "raw", BASE / "cities", BASE / "osm_cache"
            self.sites, self.towns, self.out = BASE / "sites", BASE / "towns", BASE / "out"
            water.CLIPS, water.CACHE = self.cities, self.osm_cache     # city_features reads these at call time
            for d in (self.raw, self.cities, self.osm_cache, self.sites, self.towns / SID):
                d.mkdir(parents=True, exist_ok=True)
    return KaistPaths()


def guard() -> None:
    from m20_kaist_maps import stage_guard
    if stage_guard() != 0:
        raise SystemExit("refused: KAIST touches a sealed (hold-H / study-H) settlement")


# ---------------------------------------------------------------- osm (+ site config)
def square_utm():
    """The KAIST square of m20_kaist_maps.py in UTM (its site.json centre and L)."""
    import shapely
    c = json.loads((OLD / "site.json").read_text())
    cx, cy = c["centre_utm"]
    return shapely.box(cx - SQ / 2, cy - SQ / 2, cx + SQ / 2, cy + SQ / 2), c


def stage_osm() -> int:
    import shapely
    from pyproj import Transformer
    import m20_towns as MT
    import m20_walk as MW
    import site_benchmark as sb
    guard()
    P = kaist_paths()
    MT.require_pinned(P)
    sq, old = square_utm()
    fr = {"id": SID, "kind": "exploratory square", "bbox": sq.bounds}
    L, cx, cy, x0, y0 = MT.domain_geom(fr)                # the pipeline's domain rule (a town)
    to_moll = Transformer.from_crs(old["crs"], "ESRI:54009", always_xy=True).transform
    moll = shapely.transform(shapely.segmentize(sq, 25.0), lambda x, y: to_moll(x, y), interleaved=False)
    cfg = {"id": P.code(SID), "name": "KAIST main campus area, Daejeon (M20 exploratory whole-town demo)", "short": SID,
           "limits_where": "inside the 2048 m KAIST square",
           "outside": {"name": "outside the square", "legend": "grey = outside the square", "rgb": [0.7, 0.7, 0.7],
                       "edge": "#555555"},
           "m20": {"id": SID, "split": "kaist_exploratory", "note": "not a dev-H / train-H / hold-H / study-H town"},
           "crs": old["crs"], "centre_utm": [cx, cy], "centre_note": "centre of the KAIST square (m20_kaist_maps.py)",
           "L": L, "L_rule": f"m20_towns.domain_geom: smallest of {MT.SIZES} m with L >= square side + 2 x "
                             f"{MT.LIMIT_PAD:.0f} m",
           "dem": old["dem"], "dem_note": MT.GLO_NOTE, "glo30_tiles": [old["dem"]], "fabdem": old["fabdem"],
           "fabdem_note": MT.FAB_NOTE, "osm_extract": MT.rel(P.clip(SID)), "osm_clip": P.code(SID),
           "dry_wadis": False,
           "limits": {"type": "exploratory square", "source": "the 2048 m KAIST square of scripts/m20_kaist_maps.py",
                      "crs_source": "ESRI:54009", "wkt_mollweide": moll.wkt,
                      "projection": "UTM square segmentized every 25 m, projected to Mollweide"},
           "city_limits": {"centre": [cx - x0, cy - y0], "note": "the square's centre (domain metres)"},
           "population_centroid_utm": [cx, cy],
           "real": {"vehicular": MT.STREET(), "paths": list(MT.PED)}}
    (P.sites / f"{SID}.json").write_text(json.dumps(cfg, indent=1))
    print(f"site: L {L} m (domain rule), centre {cx}, {cy}, SW {x0}, {y0}")
    meta_f, gz, clip = P.raw / f"{SID}.json", P.raw / f"{SID}.osm.gz", P.clip(SID)
    if meta_f.exists() and clip.exists():
        print("osm: cached", json.loads(meta_f.read_text())["osm_base"])
        return 0
    if "https://maps.mail.ru/osm/tools/overpass/api/interpreter" not in MW.OVERPASS:   # as m20_kaist_maps / m20_flat
        MW.OVERPASS[1:1] = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
    pad = sb.MARGIN + MT.OSM_PAD
    bounds = MT.ll_bounds(cfg["crs"], x0 - pad, y0 - pad, x0 + L + pad, y0 + L + pad)
    t0 = time.time()
    raw, url, base, q = MT.overpass(bounds, MW.SNAPSHOT)
    if base is None or base < MW.SNAPSHOT:
        raise SystemExit(f"osm_base {base} precedes the snapshot {MW.SNAPSHOT}; not saved")
    gz.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    tmp = clip.with_suffix(".tmp.pbf")
    subprocess.run(["osmium", "sort", "-O", "-o", str(tmp), str(gz)], check=True, capture_output=True)
    tmp.rename(clip)
    meta_f.write_text(json.dumps({"id": SID, "snapshot": MW.SNAPSHOT, "pinned": True, "endpoint": url, "osm_base": base,
                                  "fetched_utc": MT.now_utc().strftime("%Y-%m-%dT%H:%M:%SZ"), "bbox_lonlat": bounds,
                                  "bbox_rule": f"generator domain (L {L} m + {sb.MARGIN:.0f} m margin) + {MT.OSM_PAD:.0f} m",
                                  "query": q, "xml_bytes": len(raw), "xml_sha256": MT.sha_bytes(raw),
                                  "xml_gz": MT.rel(gz), "clip": MT.rel(clip), "clip_sha256": MT.sha_file(clip),
                                  "seconds": round(time.time() - t0, 1),
                                  "attribution": "(c) OpenStreetMap contributors, ODbL 1.0"}, indent=1))
    print(f"osm: {len(raw) / 1e6:.1f} MB from {url}, osm_base {base}, {time.time() - t0:.0f} s")
    return 0


def stage_build() -> int:
    import m20_towns as MT
    guard()
    P = kaist_paths()
    rows = [{"id": SID}]
    MT.stage_site(rows, P)                                # GLO-30 4 m domain + water, city mask (unchanged)
    MT.stage_real(rows, P)                                # real.pkl: networks, FABDEM 32 m, unit / land, windows
    return 0


# ---------------------------------------------------------------- run (m20_devlook's jobs, unchanged)
def devlook():
    import m20_devlook as DL
    P = kaist_paths()
    DL.paths = lambda split: P                            # this process only: the KAIST record instead of dev-H
    return DL


def stage_run() -> int:
    guard()
    try:
        os.nice(10)
    except OSError:
        pass
    DL = devlook()
    lay = DL.Layout(SPLIT, DELTA, LOOK)
    log = BASE / "runs.jsonl"
    order = [("a0", 1), ("hybrid", 1), ("a0", 2)] + [("hybrid", s) for s in HYB_SEEDS if s != 1]
    for what, s in order:
        done = lay.a0(SID, s)[0] if what == "a0" else lay.hybrid(SID, s)[0]
        if done.exists():
            print(what, s, "cached", flush=True)
            continue
        t0 = time.time()
        r = DL.a0_job((SPLIT, SID, s, DELTA, LOOK, False)) if what == "a0" else DL.hybrid_job((SPLIT, SID, s, DELTA, LOOK))
        r = {"stage": what, **r, "wall_s": round(time.time() - t0, 1)}
        print(json.dumps(DL.scrub(r), default=DL._default), flush=True)
        with open(log, "a") as fh:
            fh.write(json.dumps(DL.scrub(r), default=DL._default) + "\n")
    return 0


# ---------------------------------------------------------------- figure
def load_all():
    import m20_towns as MT
    DL = devlook()
    lay = DL.Layout(SPLIT, DELTA, LOOK)
    real = MT.load_town(SID, DL.paths(SPLIT))
    a0 = {s: DL.get_jgz(lay.a0(SID, s)[0]) for s in A0_SEEDS if lay.a0(SID, s)[0].exists()}       # runs not yet done are skipped
    hb = {s: DL.get_jgz(lay.hybrid(SID, s)[0]) for s in HYB_SEEDS if lay.hybrid(SID, s)[0].exists()}
    return DL, real, a0, hb


def segs_of(gj, sel=None):
    N = np.array(gj["nodes"], float).reshape(-1, 2)
    E = np.array(gj["edges"], int).reshape(-1, 2)
    if sel is not None:
        E = E[sel]
    return N[E] if len(E) else np.zeros((0, 2, 2))


def gj_of(g) -> dict:
    """graph json of a RoadGraph (the real network) with its classes."""
    return {"nodes": g.nodes.tolist(), "edges": g.edges.tolist(), "cls": np.asarray(g.classes()).tolist()}


def on_any(S, ref, tol=0.5):
    """Per segment of S: does its midpoint lie within ``tol`` m of a segment of ``ref`` (a piece of a street split by
    a junction, as m19_petra_a5_3d.on_a0)."""
    import shapely
    if not len(S) or not len(ref):
        return np.zeros(len(S), bool)
    tree = shapely.STRtree(shapely.linestrings(ref))
    _, d = tree.query_nearest(shapely.points(S.mean(1)), return_distance=True, all_matches=False)
    return d < tol


def hybrid_split(a0g: dict, h1g: dict, h12g: dict) -> dict:
    """Segments of the H1 + H2 graph by origin: A0 streets (also when split by a new junction), H1 connectors
    (vehicular, not on A0), H2 switchbacks (vehicular, on neither A0 nor H1's connectors) and the pedestrian pieces
    H2 made of steep runs (kind 1 stepped ramp, 2 stairs; m20_hybrid.KIND_NAMES)."""
    K = np.array(h12g.get("kind", [0] * len(h12g["edges"])), int)
    S = segs_of(h12g)
    S0, S1 = segs_of(a0g), segs_of(h1g)
    veh = K == 0
    base = on_any(S, S0)
    k1 = np.array(h1g.get("kind", [0] * len(h1g["edges"])), int)
    S1v = S1[k1 == 0]
    h1_new = S1v[~on_any(S1v, S0)]
    is_h1 = veh & ~base & on_any(S, h1_new)
    is_h2 = veh & ~base & ~is_h1
    return {"a0": S[veh & base], "h1": S[is_h1], "h2": S[is_h2], "ramp": S[K == 1], "stairs": S[K == 2]}


def km_of(S, box=None) -> float:
    import shapely
    if not len(S):
        return 0.0
    if box is None:
        return float(np.hypot(*(S[:, 1] - S[:, 0]).T).sum() / 1000)
    L = shapely.linestrings(S)
    return float(shapely.length(shapely.intersection(L, box)).sum() / 1000)


def terrain_display(t32, L):
    """FABDEM 32 m (bare earth) bilinear onto an 8 m grid of the domain, lightly smoothed (as m20_kaist_maps)."""
    from scipy import ndimage
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    r = 8.0
    xs = np.arange(0, L, r) + r / 2
    ys = L - (np.arange(0, L, r) + r / 2)
    C = (xs - t32["x0"]) / t32["res"] - 0.5
    R = (t32["y1"] - ys) / t32["res"] - 0.5
    RR, CC = np.meshgrid(R, C, indexing="ij")
    z = ndimage.map_coordinates(Z, [RR, CC], order=1, mode="nearest")
    return ndimage.gaussian_filter(z, 2.0), xs, ys


def campus_rings(x0, y0):
    import geopandas as gpd
    f = ROOT / "data" / "raw" / "m16" / "kaist" / "kaist_main_campus_osm.geojson"
    if not f.exists():
        return []
    g = gpd.read_file(f).to_crs("EPSG:32652")
    out = []
    for geom in g.geometry:
        for p in getattr(geom, "geoms", [geom]):
            x, y = p.exterior.xy
            out.append((np.asarray(x) - x0, np.asarray(y) - y0))
    return out


def stage_fig() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import textwrap
    import shapely
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    DL, real, a0, hb = load_all()
    L = float(real["L"])
    x0u, y0u = real["origin_utm_sw"]
    sqb = real["polygon"].bounds
    box = shapely.box(*sqb)
    t32 = real["terrain32"]
    z, xs, ys = terrain_display(t32, L)
    X, Y = np.meshgrid(xs, ys)
    shade = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=3.0, blend_mode="soft",
                                       vmin=z.min() - 120, vmax=z.max() + 30)
    lv = np.arange(np.floor(z.min() / 10) * 10, z.max() + 10, 10)
    rings = campus_rings(x0u, y0u)
    ex = real["excluded"]
    svc = [np.asarray(l_) for l_, h in zip(ex["lines"], ex["highway"]) if h == "service"]
    svc_segs = np.concatenate([np.stack([l_[:-1], l_[1:]], 1) for l_ in svc if len(l_) >= 2]) if svc else np.zeros((0, 2, 2))
    real_S = real["vehicular"]["native"].nodes[real["vehicular"]["native"].edges]
    h = hb[1]["arms"]
    sp = hybrid_split(a0[1]["graph"], h["H1"]["graph"], h["H12"]["graph"])
    import matplotlib.patheffects as pe
    C_REAL, C_GEN, C_H1, C_H2, C_PED, C_CAMPUS = "#c0392b", "#1f4e9c", "#ff7a00", "#e0189a", "#0fa57a", "#ffd21f"
    halo = [pe.Stroke(linewidth=4.2, foreground="white"), pe.Normal()]
    dark = [pe.Stroke(linewidth=3.6, foreground="#222"), pe.Normal()]

    def head(rec):
        return (f"{rec['windows_started']} of {rec['windows']} windows started, {rec['rounds_used']:,} of "
                f"{rec['max_rounds']:,} rounds{' (CAP HIT)' if rec['round_cap_hit'] else ''}")

    panels = [
        ("Real OSM streets (vehicular classes + links)", [(real_S, C_REAL, 1.1)],
         f"{km_of(real_S, box):.1f} km in the KAIST square, {km_of(real_S):.1f} km in the 4 km domain",
         "excludes highway=service: " f"{km_of(svc_segs, box):.1f} km in the square"),
        (f"{DL.A0_LABEL}  - seed 1", [(segs_of(a0[1]["graph"]), C_GEN, 0.7)],
         f"{km_of(segs_of(a0[1]['graph']), box):.1f} km in the square, {a0[1]['km_domain']:.1f} km in the domain",
         head(a0[1])),
        (f"{DL.A0_LABEL} + hybrid (H1 + H2)  - seed 1",
         [(sp["a0"], C_GEN, 0.7), (sp["ramp"], C_PED, 2.0), (sp["stairs"], C_PED, 2.0), (sp["h1"], C_H1, 2.4),
          (sp["h2"], C_H2, 2.4)],
         f"{km_of(np.concatenate([sp[k] for k in ('a0', 'h1', 'h2')]), box):.1f} km vehicular in the square "
         f"({km_of(np.concatenate([sp[k] for k in ('a0', 'h1', 'h2')])):.1f} in the domain)",
         f"added in the square: H1 connectors {km_of(sp['h1'], box):.2f} km, H2 switchbacks {km_of(sp['h2'], box):.2f} km, "
         f"stairs / ramps {km_of(np.concatenate([sp['ramp'], sp['stairs']]), box):.2f} km"),
        (f"{DL.A0_LABEL}  - seed 2", [(segs_of(a0[2]["graph"]), C_GEN, 0.7)],
         f"{km_of(segs_of(a0[2]['graph']), box):.1f} km in the square, {a0[2]['km_domain']:.1f} km in the domain",
         head(a0[2])),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(20, 25))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.127, wspace=0.04, hspace=0.1)
    for ax, (title, layers, s1, s2) in zip(axs.ravel(), panels):
        ax.imshow(shade, extent=(0, L, 0, L), origin="upper", interpolation="bilinear")
        ax.contour(X, Y, z, levels=[v for v in lv if v % 50], colors="#6b5a3e", linewidths=0.3, alpha=0.6)
        ax.contour(X, Y, z, levels=[v for v in lv if v % 50 == 0], colors="#6b5a3e", linewidths=0.7, alpha=0.8)
        ax.add_patch(plt.Rectangle((0, 0), L, L, fc="white", alpha=0.0))
        for v in np.arange(512, L, 512):                      # the 512 m window grid of the whole-town sampler
            ax.axvline(v, color="#333", lw=0.45, ls=(0, (3, 5)), alpha=0.35, zorder=2)
            ax.axhline(v, color="#333", lw=0.45, ls=(0, (3, 5)), alpha=0.35, zorder=2)
        for k, (S, c, w) in enumerate(layers):
            if len(S):
                ax.add_collection(LineCollection(S, colors=c, linewidths=w, capstyle="round", zorder=3 + k,
                                                 path_effects=halo if k else None))
        for px, py in rings:
            ax.plot(px, py, color=C_CAMPUS, lw=1.8, zorder=9, path_effects=dark)
        bx0, by0, bx1, by1 = sqb
        ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color="#111", lw=1.2, ls="--", zorder=9)
        ax.plot([150, 650], [150, 150], color="k", lw=4, solid_capstyle="butt", zorder=10)
        ax.plot([150, 650], [150, 150], color="w", lw=1.6, solid_capstyle="butt", zorder=10)
        ax.text(400, 200, "500 m", ha="center", va="bottom", fontsize=11, zorder=10,
                bbox=dict(fc="w", ec="none", alpha=0.8, pad=1.2))
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=15, fontweight="bold", loc="left", pad=42)
        ax.text(0, 1.006, s1 + "\n" + s2, transform=ax.transAxes, fontsize=11, va="bottom", ha="left", color="#333",
                linespacing=1.35)
    legend = [Line2D([], [], color=C_REAL, lw=2, label="real OSM streets (pinned 27 Nov 2026)"),
              Line2D([], [], color=C_GEN, lw=2, label="generated streets (A0)"),
              Line2D([], [], color=C_H1, lw=2.6, label="added by H1: grade-aware connectors"),
              Line2D([], [], color=C_H2, lw=2.6, label="added by H2: switchbacks"),
              Line2D([], [], color=C_PED, lw=2.2, label="H2: steep runs made stairs / stepped ramps"),
              Line2D([], [], color=C_CAMPUS, lw=1.8, label="KAIST main campus (OSM)", path_effects=dark),
              Line2D([], [], color="#111", lw=1.2, ls="--", label="2 km KAIST square (area of kaist_tng_models.png)"),
              Line2D([], [], color="#333", lw=0.8, ls=(0, (3, 5)), alpha=0.5, label="512 m windows"),
              Line2D([], [], color="#6b5a3e", lw=0.8, label="contours 10 m (bold 50 m)")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.015, 0.981), ncol=5, frameon=False, fontsize=11.5)
    zr = f"{np.nanmin(t32['elev']):.0f}-{np.nanmax(t32['elev']):.0f} m"
    fig.suptitle(f"KAIST main campus area, Daejeon: the M20 whole-town generator on a {L / 1000:.1f} km x "
                 f"{L / 1000:.1f} km domain (one continuous street network)", x=0.02, ha="left", fontsize=19,
                 fontweight="bold", y=0.994)
    hl = h["H12"]["log"]
    paras = [
        "WHOLE-TOWN MODE.  One continuous network grown window by window over the whole domain: each new window's streets "
        "continue the existing streets across the window border (m19_arms / tc_global whole-town sampler, as the M20 "
        "dev-H look runs it; scripts/m20_devlook.py a0_job and hybrid_job, unchanged). Contrast kaist_tng_models.png, "
        "where every 512 m window was generated from empty and the streets break at the window borders. Domain by the "
        f"pipeline's rule (m20_towns.domain_geom: the 2 km KAIST square + 2 x 300 m -> L = {L:.0f} m, "
        f"{int(L // 512) ** 2} windows, round cap {a0[1]['max_rounds']:,}); terrain {zr} (FABDEM 32 m).",
        f"MODELS.  {DL.A0_LABEL} = the frozen baseline of the M20 pilot: the frozen joint J on TNg_s0, NA-SMC, no "
        "terrain delta (not M19's cross-fitted A0). The hybrid adds grade-aware connectors (H1: routed on the 4 m grid "
        "to the FABDEM 32 m grade caps, from dead ends) and switchbacks (H2: steep runs re-laid as switchbacks, or made "
        f"stairs / stepped ramps where no switchback fits); seed 1: H2 {hl['H2'].get('runs_switchback', 0)} switchbacks, "
        f"{hl['H2'].get('runs_stairs', 0)} runs to stairs, {hl['H2'].get('runs_kept', 0)} steep runs kept (whole domain).",
        "READ WITH CARE.  The real panel counts only the vehicular training classes (+ links); it EXCLUDES highway=service, "
        f"which tags most KAIST campus and Daedeok research-park roads ({km_of(svc_segs, box):.0f} km in the square, not drawn). "
        "The generator knows no land use, no campus and no forest: it may build on the forested ridges, so total km is "
        "not a model property. Both A0 runs stopped at the round cap with windows still unstarted, so empty areas can be "
        "unfinished growth rather than a choice, and the two seeds started in different windows. Exploratory only: KAIST is not in the sealed hold-H / study-H lists (checked); no metric "
        "here feeds a decision.  Terrain: FABDEM V1-2 (CC BY-NC-SA 4.0), Copernicus GLO-30; streets (c) OpenStreetMap "
        "contributors.",
    ]
    fig.text(0.02, 0.112, "\n".join(textwrap.fill(t, 190) for t in paras), fontsize=11.5, va="top", ha="left",
             color="#222", linespacing=1.45)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=120)
    plt.close(fig)
    print(FIG)
    for (title, layers, s1, s2) in panels:
        print(title, "|", s1, "|", s2)
    return 0


# ---------------------------------------------------------------- 3D (as m19_petra_a5_3d: terrain + street ribbons)
WIDTH, LIFT, STEP, RES3 = 6.0, 0.35, 4.0, 8.0


def stage_glb() -> int:
    from scipy import ndimage
    from m19_petra_a5_3d import glb, normals
    DL, real, a0, hb = load_all()
    L = float(real["L"])
    t32 = real["terrain32"]
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    xs = np.arange(0, L + RES3 / 2, RES3)                     # 0..L, 8 m, FABDEM 32 m cubic (bare earth)
    ys = xs[::-1]

    def surf(x, y):
        return ndimage.map_coordinates(Z, [(t32["y1"] - np.asarray(y)) / t32["res"] - 0.5,
                                           (np.asarray(x) - t32["x0"]) / t32["res"] - 0.5], order=3, mode="nearest")
    XX, YY = np.meshgrid(xs, ys)
    E = surf(XX.ravel(), YY.ravel()).reshape(XX.shape)
    h, w = E.shape
    P = np.c_[XX.ravel(), E.ravel(), -YY.ravel()].astype(np.float32)
    r = np.arange(h - 1)[:, None] * w + np.arange(w - 1)[None, :]
    I = np.c_[r.ravel(), (r + w).ravel(), (r + 1).ravel(), (r + 1).ravel(), (r + w).ravel(), (r + w + 1).ravel()]
    I = I.astype(np.uint32)
    gy, gx = np.gradient(E, RES3)
    slope = (np.hypot(gx, gy).ravel() * 100)[I].mean(1)                    # % per triangle
    N = normals(P, I.ravel())
    meshes = []                                # three slope classes as plain materials (the viewer ignores COLOR_0)
    for name, lo, hi, rgb in (("terrain_flat", -1, 8, [0.47, 0.56, 0.33]), ("terrain_slope", 8, 25, [0.36, 0.47, 0.28]),
                              ("terrain_steep", 25, 1e9, [0.24, 0.35, 0.22])):
        tri = I[(slope > lo) & (slope <= hi)]
        if len(tri):
            u, inv = np.unique(tri.ravel(), return_inverse=True)
            meshes.append((name, P[u], N[u], None, inv.astype(np.uint32), rgb + [1]))

    def ribbons(segs, lift=LIFT):
        Ps, Is = [], []
        for p, q in segs:
            Ls = float(np.hypot(*(q - p)))
            if Ls < 0.5:
                continue
            n = max(2, int(np.ceil(Ls / STEP)) + 1)
            pts = p + (q - p) * np.linspace(0, 1, n)[:, None]
            d = (q - p) / Ls
            off = np.array([-d[1], d[0]]) * WIDTH / 2
            side = np.r_[pts + off, pts - off]
            if (side < 0).any() or (side > L).any():
                continue
            zz = surf(side[:, 0], side[:, 1]) + lift
            o = sum(len(x) for x in Ps)
            Ps.append(np.c_[side[:, 0], zz, -side[:, 1]])
            i = np.arange(n - 1)
            Is.append(np.c_[o + i, o + n + i, o + i + 1, o + i + 1, o + n + i, o + n + i + 1].ravel())
        P_ = np.concatenate(Ps).astype(np.float32)
        I_ = np.concatenate(Is).astype(np.uint32)
        return P_, normals(P_, I_), None, I_

    h_ = hb[1]["arms"]
    sp = hybrid_split(a0[1]["graph"], h_["H1"]["graph"], h_["H12"]["graph"])
    added = np.concatenate([sp["h1"], sp["h2"]])
    ped = np.concatenate([sp["ramp"], sp["stairs"]])
    for name, segs, rgba, lift in (("streets_A0", sp["a0"], [0.18, 0.18, 0.2, 1], LIFT),
                                   ("stairs_ramps_H2", ped, [0.85, 0.80, 0.70, 1], LIFT + 0.1),
                                   ("streets_hybrid_H1_H2", added, [0.95, 0.45, 0.10, 1], LIFT + 0.2)):
        if len(segs):
            Pr, Nr, _, Ir = ribbons(segs, lift)
            meshes.append((name, Pr, Nr, None, Ir, rgba))
    OUT3D.mkdir(parents=True, exist_ok=True)
    glb(meshes, OUT3D / "scene.glb")
    # spawn: on the hybrid-added street nearest the KAIST centre (m16 KAIST point), looking along it
    x0u, y0u = real["origin_utm_sw"]
    k = json.loads((OLD / "site.json").read_text())["kaist_utm"]
    kc = np.array([k[0] - x0u, k[1] - y0u])
    mid = added.mean(1)
    i = int(np.argmin(np.linalg.norm(mid - kc, axis=1)))
    near = mid[np.linalg.norm(mid - mid[i], axis=1) < 80.0]
    far = near[np.argmax(np.linalg.norm(near - added[i][0], axis=1))]
    c = added[i][0]
    d = far - c
    look = c + d / max(float(np.linalg.norm(d)), 1e-6) * 60.0
    z0, zl = float(surf([c[0]], [c[1]])[0]), float(surf([look[0]], [look[1]])[0])
    view = {"spawn": [float(c[0]), z0 + 1.7, float(-c[1])], "look_at": [float(look[0]), zl + 1.7, float(-look[1])],
            "extent": L}
    (OUT3D / "viewer.json").write_text(json.dumps(view))
    print(f"{len(sp['a0'])} A0 segments, {len(added)} hybrid-added vehicular, {len(ped)} stairs / ramps -> "
          f"{OUT3D / 'scene.glb'} ({(OUT3D / 'scene.glb').stat().st_size / 1e6:.0f} MB)")
    return 0


def stage_shot() -> int:
    L = json.loads((OUT3D / "viewer.json").read_text())["extent"]
    cmd = [str(GODOT), "--path", str(ROOT / "godot" / "viewer"), "--", "--glb", str(OUT3D / "scene.glb"),
           "--viewer", str(OUT3D / "viewer.json"), "--light", "sunset", "--shot", str(OUT3D / "shot"),
           "--extent", f"{L:g}"]
    print(" ".join(cmd), flush=True)
    return subprocess.run(["nice", "-n", "10", *cmd]).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["guard", "osm", "build", "run", "fig", "glb", "shot"])
    a = ap.parse_args()
    if a.stage == "guard":
        guard()
        return 0
    return {"osm": stage_osm, "build": stage_build, "run": stage_run, "fig": stage_fig, "glb": stage_glb,
            "shot": stage_shot}[a.stage]()


if __name__ == "__main__":
    sys.exit(main())
