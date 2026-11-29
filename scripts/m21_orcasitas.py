"""Milestone 21, exploratory (no claim, nothing here feeds a decision): every street generator we have on Orcasitas
(barrio 122, Usera district, south Madrid, Spain; OSM relation 9235908, boundary=administrative, admin_level=10),
for the PI to look at. A copy of scripts/m21_petra.py (X5) generalised to an OSM neighbourhood polygon; m21_petra.py is
not modified. Orcasitas is a dense, mostly flat planned district (1950s-70s housing estates) next to Pradolongo park:
an OUT-OF-DISTRIBUTION test for generators trained / tuned on hill towns.

Guard (booleans only, before any download): no GHSL frame settlement whose polygon intersects the generator domain is
in an M20 dev / hold / study / train list, the frozen dev units or a walk accepted list (dev, train, anchor,
train-flat); > 60 km from every M15 held-out metro and every M12 test-split tile (the X5 / Petra rule set).
Sealed-settlement proximity is REPORTED, not refused: Orcasitas lies in the 1-degree block +40-004 (dev-H under the
M20 split hash); dev-list settlements lie 20-40 km and hold / train-list settlements 40-60 km from the domain, none
within 20 km (the M20 split's 10 km buffer is not reached). Nothing is read from any of them. The PI approved running
Orcasitas under the X5 rule set on 30 Nov 2026, in their own message to the operator.

The record (data/processed/m21/orcasitas/wholetown/) is built as X5 built Petra's: m20_towns.stage_site + stage_real,
unchanged, through a ``Paths`` whose directories all lie under that root.
* unit = the Orcasitas admin_level=10 polygon, taken from the repo's Geofabrik extract
  (data/raw/osm_extracts/europe_spain_madrid-latest.osm.pbf, osmium getid -r + export, read only), stored as
  Mollweide WKT; the relation's geometry is compared against the pinned Overpass snapshot (stage osm);
* domain by the pipeline's rule (m20_towns.domain_geom: smallest of 2048 / 4096 / 8192 m with L >= bbox side +
  2 x 300 m), centred on the unit's UTM bbox; "population centroid" = the polygon's centroid (read only by the radial
  style, as for Petra);
* terrain: GLO-30 4 m (tile N40 W004, already in the repo from M16, read only) and FABDEM V1-2 averaged to 32 m
  (tile N40W004, already in the repo's FABDEM cache, read only) -- the M20 convention;
* OSM: Overpass at the pinned snapshot (m20_towns.overpass, mirror list incl. maps.mail.ru), freshness-checked;
* dry_wadis = false (the water layer comes from the OSM clip, as every M20 town).

Generators (seed 1; seed 2 for the cheap ones), as X5:
  a0     M20 A0 (J, delta none), ungated                     m20_devlook.a0_job
  cap    M20 A0 + H3 (kappa 1.25, real train-H rho_c)        m20_devlook.a0_job with the gate
  caph   cap + H1 + H2                                        m20_devlook.hybrid_job
  m21 / m21h  M21 C-proc (CFG, X1's best, unchanged) and + H1/H2   m21_structure.run_one(CFG + "+H")
  rw / grid   M21 C-proc with the random-walk (KAIST fit, X3 rw_params.json) / grid proposer   m21_ablation.make_build

    python scripts/m21_orcasitas.py guard
    python scripts/m21_orcasitas.py osm | build
    python scripts/m21_orcasitas.py run --what {a0,cap,caph,art,m21,rw,grid} --seed N
    python scripts/m21_orcasitas.py measure | fig

Writes only under data/processed/m21/orcasitas/ and outputs/m21/figures/. Each process nice 10, torch 1 thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import math
import subprocess
import sys
import textwrap
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

SID, SPLIT, DELTA = "ORCASITAS", "orcasitas", "none"
SITE = ROOT / "data" / "processed" / "m21" / "orcasitas"
BASE = SITE / "wholetown"                                 # the town record (m20_towns layout)
RUNS = SITE / "m20"                                       # m20_devlook Layout bases: RUNS/ungated, RUNS/cap
M21OUT = SITE / "structure"                               # m21_structure OUT (arterials + runs)
FIGS = ROOT / "outputs" / "m21" / "figures"
FAIL = SITE / "failures.json"
REL_ID = 9235908                                          # OSM relation "Orcasitas", boundary=administrative, level 10
EXTRACT = ROOT / "data" / "raw" / "osm_extracts" / "europe_spain_madrid-latest.osm.pbf"
GLO_TILE = ROOT / "data" / "raw" / "m16" / "glo30" / "Copernicus_DSM_COG_10_N40_00_W004_00_DEM.tif"
RHO = ROOT / "data" / "processed" / "m20" / "h3" / "rho_c_trainh.json"
GATE = {"kappa": 1.25, "rho": str(RHO), "field": "t32"}
CFG = "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1"            # X1's best C-proc configuration, unchanged
M15_HELD = {"Lleida": (41.617, 0.620), "Alicante": (38.345, -0.481), "Daegu": (35.871, 128.601),
            "Lima": (-12.046, -77.043), "Trujillo": (-8.112, -79.029), "Seoul": (37.566, 126.978)}
HELD_KM = 60.0


def _nice():
    try:
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)


def _guard_out(p: Path):
    p = Path(p).resolve()
    if not any(str(p).startswith(str(b.resolve())) for b in (SITE, FIGS)):
        raise SystemExit(f"refused: {p}")


def _hav_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# ---------------------------------------------------------------- the unit (OSM admin_level=10 polygon)
def unit_ll():
    """The Orcasitas relation as a lon/lat (Multi)Polygon, from the repo's Geofabrik extract (osmium, read only)."""
    import shapely
    from shapely.geometry import shape
    d = SITE / "unit"
    gj = d / f"r{REL_ID}.geojson"
    if not gj.exists():
        d.mkdir(parents=True, exist_ok=True)
        pbf = d / f"r{REL_ID}.osm.pbf"
        subprocess.run(["osmium", "getid", "-r", "-O", "-o", str(pbf), str(EXTRACT), f"r{REL_ID}"], check=True,
                       capture_output=True)
        subprocess.run(["osmium", "export", "-O", "-o", str(gj), "--geometry-types=polygon", str(pbf)], check=True,
                       capture_output=True)
    F = [f for f in json.loads(gj.read_text())["features"] if f["properties"].get("name") == "Orcasitas"
         and str(f["properties"].get("admin_level")) == "10"]
    if len(F) != 1:
        raise SystemExit(f"expected one Orcasitas admin_level=10 polygon, found {len(F)}")
    g = shape(F[0]["geometry"])
    return shapely.make_valid(g)


def unit_utm():
    import shapely
    import m20_towns as MT
    from pyproj import Transformer
    g = unit_ll()
    c = g.centroid
    crs = MT.utm_of(c.x, c.y)
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform
    pu = shapely.transform(shapely.segmentize(g, 1e-4), lambda x, y: t(x, y), interleaved=False)
    return pu, crs, (c.y, c.x)


# ---------------------------------------------------------------- guard (booleans only)
def guard(verbose: bool = False) -> dict:
    import pandas as pd
    import shapely
    import m20_towns as MT
    from pyproj import Transformer
    from m20_walk import POOL, WALK, polygons
    lists = ROOT / "configs" / "m20_pool" / "lists"
    pu, crs, ll = unit_utm()
    F = pd.read_csv(POOL / "frame.csv.gz", usecols=["id", "x", "y"])
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform(ll[1], ll[0])
    dist = np.hypot(F.x - x, F.y - y)
    near = F[dist < 100_000]
    P = polygons(list(near.id))
    L, _, _, x0, y0 = MT.domain_geom({"id": SID, "kind": "OSM neighbourhood", "bbox": pu.bounds})
    dom = shapely.box(x0, y0, x0 + L, y0 + L)
    to_utm = lambda g: MT.poly_utm(g, crs)
    ids = {i for i in near.id if to_utm(P[i]).intersects(dom)} | {SID}
    lst = {s: set(pd.read_csv(lists / f"{s}.csv.gz", usecols=["id"]).id) for s in ("dev", "hold", "study", "train")}
    U = json.loads((ROOT / "configs" / "m20_pool" / "dev_units.json").read_text())
    units = set(U["reference"]) | set(U["descriptive"])
    acc = {f: set(pd.read_csv(WALK / f"{f}_accepted.csv", usecols=["id"]).id) for f in ("dev", "train", "anchor", "train_flat")}
    out = {}
    for s in ("dev", "hold", "study", "train"):
        out[f"domain_overlaps_{s}_list"] = bool(ids & lst[s])
    out["domain_overlaps_dev_units"] = bool(ids & units)
    out["domain_overlaps_walk_accepted"] = bool(ids & set().union(*acc.values()))
    # stricter than X5: no sealed (dev-H / hold-H / study-H, dev unit) settlement polygon within 60 km of the domain
    sealed = lst["dev"] | lst["hold"] | lst["study"] | units | acc["dev"] | acc["anchor"]
    cand = [i for i in F[dist < 160_000].id if i in sealed]
    Ps = polygons(cand)
    sealed_near = bool(any(to_utm(Ps[i]).distance(dom) < HELD_KM * 1000 for i in cand))   # reported, not refused (PI, 30 Nov)
    out["m15_held_out_within_60km"] = any(_hav_km(ll, v) < HELD_KM for v in M15_HELD.values())
    m12 = pd.read_csv(ROOT / "data" / "processed" / "m12" / "samples_m12.csv", usecols=["split", "center_lat", "center_lon"])
    t = m12[m12.split == "test"]
    out["m12_test_within_60km"] = bool(min((_hav_km(ll, (a, b)) for a, b in zip(t.center_lat, t.center_lon)),
                                           default=1e9) < HELD_KM)
    if any(out.values()):
        raise SystemExit(f"refused: {out}")
    info = {"settlements_intersecting_domain": len(ids) - 1, "sealed_m20_within_60km_of_domain": sealed_near,
            "train_lists_within_60km_of_domain": bool(any(
                to_utm(q).distance(dom) < HELD_KM * 1000 for q in polygons(
                    [i for i in F[dist < 160_000].id if i in (lst["train"] | acc["train"] | acc["train_flat"])]).values()))}
    if verbose:
        print({**info, **out, "unit_centroid_latlon": [round(v, 5) for v in ll], "L": L})
    return out


# ---------------------------------------------------------------- the Orcasitas Paths (all under BASE)
def site_paths():
    import m20_towns as MT
    from urbanmorph.terrain import water

    class SitePaths(MT.Paths):
        def __init__(self):
            self.scratch = False                          # pinned snapshot rules apply
            self.raw, self.cities, self.osm_cache = BASE / "raw", BASE / "cities", BASE / "osm_cache"
            self.sites, self.towns, self.out = BASE / "sites", BASE / "towns", BASE / "out"
            water.CLIPS, water.CACHE = self.cities, self.osm_cache
            for d in (self.raw, self.cities, self.osm_cache, self.sites, self.towns / SID):
                d.mkdir(parents=True, exist_ok=True)
    return SitePaths()


def stage_osm(a) -> int:
    import shapely
    from pyproj import Transformer
    import m20_towns as MT
    import m20_walk as MW
    import site_benchmark as sb
    guard(True)
    P = site_paths()
    MT.require_pinned(P)
    pu, crs, ll = unit_utm()
    fr = {"id": SID, "kind": "OSM neighbourhood", "bbox": pu.bounds}
    L, cx, cy, x0, y0 = MT.domain_geom(fr)
    to_moll = Transformer.from_crs(crs, "ESRI:54009", always_xy=True).transform
    moll = shapely.transform(shapely.segmentize(pu, 25.0), lambda x, y: to_moll(x, y), interleaved=False)
    PX, PY = pu.centroid.x, pu.centroid.y
    lo0, la0, lo1, la1 = MT.ll_bounds(crs, x0 - sb.MARGIN, y0 - sb.MARGIN, x0 + L + sb.MARGIN, y0 + L + sb.MARGIN)
    fab = [MW.fab_tile(la, lo) for la in range(math.floor(la0), math.floor(la1) + 1)
           for lo in range(math.floor(lo0), math.floor(lo1) + 1)]
    if any(f is None for f in fab):
        raise SystemExit("no FABDEM tile for part of the domain")
    if not (math.floor(la0) == math.floor(la1) == 40 and math.floor(lo0) == math.floor(lo1) == -4):
        raise SystemExit("the domain leaves the single GLO-30 tile N40 W004")
    glo = MT.rel(GLO_TILE)
    cfg = {"id": P.code(SID), "name": "Orcasitas, Usera, Madrid, Spain (M21 exploratory, OSM admin_level=10 barrio)",
           "short": "Orcasitas", "limits_where": "inside the Orcasitas barrio boundary (OSM relation 9235908)",
           "outside": {"name": "outside the barrio", "legend": "grey = outside the Orcasitas boundary",
                       "rgb": [0.7, 0.7, 0.7], "edge": "#555555"},
           "m20": {"id": SID, "split": "orcasitas_exploratory", "note": "OSM neighbourhood; not a dev-H / train-H / "
                   "hold-H / study-H town (m21_orcasitas.guard, X5 rule set; sealed-settlement proximity reported)"},
           "crs": crs, "crs_rule": "UTM zone of the polygon centroid",
           "centre_utm": [cx, cy], "centre_note": "centre of the barrio polygon's UTM bounding box",
           "L": L, "L_rule": f"m20_towns.domain_geom: smallest of {MT.SIZES} m with L >= bbox side + 2 x "
                             f"{MT.LIMIT_PAD:.0f} m",
           "dem": glo, "dem_note": MT.GLO_NOTE, "glo30_tiles": [glo], "fabdem": [MT.rel(f) for f in fab],
           "fabdem_note": MT.FAB_NOTE, "osm_extract": MT.rel(P.clip(SID)), "osm_clip": P.code(SID),
           "osm_note": "Overpass clip at the pinned snapshot (stage osm); the unit polygon is from the Geofabrik extract",
           "dry_wadis": False,
           "limits": {"type": "OSM admin_level=10 polygon", "source": f"OSM relation {REL_ID} (Orcasitas), "
                      f"{MT.rel(EXTRACT)} via osmium getid -r + export (read only)",
                      "crs_source": "ESRI:54009", "wkt_mollweide": moll.wkt,
                      "projection": "UTM polygon segmentized every 25 m, projected to Mollweide"},
           "city_limits": {"centre": [PX - x0, PY - y0], "note": "the barrio polygon's centroid (domain metres), read "
                           "only by the radial style"},
           "population_centroid_utm": [PX, PY],
           "real": {"vehicular": MT.STREET(), "paths": list(MT.PED)}}
    (P.sites / f"{SID}.json").write_text(json.dumps(cfg, indent=1))
    print(f"site: L {L} m, centre {cx}, {cy}, SW {x0}, {y0}; unit {pu.area / 1e6:.2f} km2; FABDEM {cfg['fabdem']}")
    meta_f, gz, clip = P.raw / f"{SID}.json", P.raw / f"{SID}.osm.gz", P.clip(SID)
    if meta_f.exists() and clip.exists():
        print("osm: cached", json.loads(meta_f.read_text())["osm_base"])
        unit_vs_snapshot(P)
        return 0
    if "https://maps.mail.ru/osm/tools/overpass/api/interpreter" not in MW.OVERPASS:   # as m20_kaist_wholetown
        MW.OVERPASS[1:1] = ["https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
    pad = sb.MARGIN + MT.OSM_PAD
    bounds = MT.ll_bounds(crs, x0 - pad, y0 - pad, x0 + L + pad, y0 + L + pad)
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
    unit_vs_snapshot(P)
    return 0


def unit_vs_snapshot(P) -> dict:
    """The relation's geometry at the pinned snapshot (a separate one-relation Overpass query: the street clip carries no
    boundaries) vs the Geofabrik-extract polygon (symmetric difference, share of the extract polygon's area)."""
    import urllib.parse
    import urllib.request
    import shapely
    from shapely.geometry import shape
    import m20_walk as MW
    d = SITE / "unit"
    xml, pbf, gj = d / f"r{REL_ID}_snapshot.osm", d / f"r{REL_ID}_snapshot.osm.pbf", d / f"r{REL_ID}_snapshot.geojson"
    q = f'[out:xml][timeout:120][date:"{MW.SNAPSHOT}"];relation({REL_ID});(._;>;);out meta;'
    out = {"relation": REL_ID, "snapshot": MW.SNAPSHOT, "query": q}
    try:
        if not xml.exists():
            for url in ("https://maps.mail.ru/osm/tools/overpass/api/interpreter", *MW.OVERPASS):
                try:
                    req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(),
                                                 headers={"User-Agent": MW.UA})
                    xml.write_bytes(urllib.request.urlopen(req, timeout=180).read())
                    out["endpoint"] = url
                    break
                except Exception as ex:                   # next mirror
                    out.setdefault("mirror_errors", []).append(f"{url}: {ex}")
        subprocess.run(["osmium", "cat", "-O", "-o", str(pbf), str(xml)], check=True, capture_output=True)
        subprocess.run(["osmium", "export", "-O", "-o", str(gj), "--geometry-types=polygon", str(pbf)], check=True,
                       capture_output=True)
        F = [f for f in json.loads(gj.read_text())["features"] if f["properties"].get("name") == "Orcasitas"]
        if len(F) != 1:
            out["status"] = f"{len(F)} Orcasitas polygons in the snapshot answer"
        else:
            a, b = unit_ll(), shapely.make_valid(shape(F[0]["geometry"]))
            out.update(status="compared", sym_diff_share_of_area=float(a.symmetric_difference(b).area / a.area))
    except Exception as ex:
        out["status"] = f"failed: {type(ex).__name__}: {str(ex)[:200]}"
    (d / "unit_vs_snapshot.json").write_text(json.dumps(out, indent=1))
    print("unit vs snapshot:", out)
    return out


def stage_build(a) -> int:
    import m20_towns as MT
    guard()
    _nice()
    P = site_paths()
    rows = [{"id": SID}]
    MT.stage_site(rows, P)
    MT.stage_real(rows, P)
    return 0


# ---------------------------------------------------------------- runs (as X5)
def devlook():
    import m20_devlook as DL
    P = site_paths()
    DL.paths = lambda split: P                            # this process only
    return DL


def point_m21():
    """m21_structure's module globals pointed at Orcasitas (this process only; the file is not modified)."""
    import m20_towns as MT
    import m21_structure as M
    DL = devlook()
    M.SID, M.SPLIT = SID, SPLIT
    M.OUT = M21OUT
    M.load_real = lambda: MT.load_town(SID, site_paths())
    M.devlook = lambda: DL
    return M, DL


def _fail(key: str, ex: BaseException):
    d = json.loads(FAIL.read_text()) if FAIL.exists() else {}
    d[key] = f"{type(ex).__name__}: {str(ex)[:300]}"
    FAIL.write_text(json.dumps(d, indent=1))


def _clear_fail(key: str):
    if FAIL.exists():
        d = json.loads(FAIL.read_text())
        if d.pop(key, None) is not None:
            FAIL.write_text(json.dumps(d, indent=1))


def stage_run(a) -> int:
    guard()
    _nice()
    key = f"{a.what}_s{a.seed}"
    t0 = time.time()
    try:
        if a.what in ("a0", "cap"):
            DL = devlook()
            base = RUNS / ("ungated" if a.what == "a0" else "cap")
            _guard_out(base)
            if DL.Layout(SPLIT, DELTA, base).a0(SID, a.seed)[0].exists():
                print(key, "cached")
                return 0
            r = DL.a0_job((SPLIT, SID, a.seed, DELTA, base, False) + ((GATE,) if a.what == "cap" else ()))
        elif a.what == "caph":
            DL = devlook()
            base = RUNS / "cap"
            if DL.Layout(SPLIT, DELTA, base).hybrid(SID, a.seed)[0].exists():
                print(key, "cached")
                return 0
            r = DL.hybrid_job((SPLIT, SID, a.seed, DELTA, base))
            r = {k: v for k, v in r.items() if k != "arms"} if isinstance(r, dict) else r
        elif a.what == "art":
            M, _ = point_m21()
            fa = M.OUT / "arterials_proc.pkl.gz"
            M.guard_out(fa)
            _guard_out(fa)
            if fa.exists():
                print("arterials cached")
                return 0
            art = M.arterials_proc(M.load_real())
            art["seconds"] = time.time() - t0
            M.put_pkl(fa, art)
            r = {"edges": len(art["graph"].edges), "seconds": art["seconds"], "centre": list(map(float, art["centre"]))}
        elif a.what == "m21":
            M, DL = point_m21()
            _guard_out(M.OUT)
            cap = {}
            orig = DL.run_compact

            def wrapped(s, T, grad_at, ev, P, snap_every=1, h1=True, h2=True, unit=None):
                res = orig(s, T, grad_at, ev, P, snap_every=snap_every, h1=h1, h2=h2, unit=unit)
                if h1 and h2:                              # an H1-only pass for the figure's connector split
                    t = time.time()
                    r1 = orig(s, T, grad_at, ev, P, snap_every=snap_every, h1=True, h2=False, unit=unit)
                    cap.update(graph=DL.typed_json_of(r1["graph"], r1["kind"]), km=r1["km"], seconds=time.time() - t)
                return res
            DL.run_compact = wrapped
            rec = M.run_one(CFG + "+H", a.seed)
            f = M.OUT / "runs" / f"{CFG}+H__s{a.seed:02d}.h1only.pkl.gz"
            M.guard_out(f)
            M.put_pkl(f, cap)
            r = {"wall_s": rec["wall_s"], "m_clean": rec["m_clean"]}
        elif a.what in ("rw", "grid"):
            M, DL = point_m21()
            _guard_out(M.OUT)
            import m21_ablation as AB
            M.build_sampler = AB.make_build(M, a.what)     # the KAIST-fit random walk (rw_params.json) / grid steps
            rec = M.run_one(CFG, a.seed, 0, f"__{a.what}")
            r = {"wall_s": rec["wall_s"], "m_clean": rec["m_clean"]}
        else:
            raise SystemExit(a.what)
    except Exception as ex:                               # reported as "failed" in the figure, never hidden
        traceback.print_exc()
        _fail(key, ex)
        return 1
    _clear_fail(key)
    print(key, json.dumps(r, default=float), f"{time.time() - t0:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------- loading every model as typed segment sets
def real_of():
    import m20_towns as MT
    return MT.load_town(SID, site_paths())


def models(seed: int = 1) -> dict:
    import m21_steep as ST
    from urbanmorph.experiments.graph_io import graph_to_json
    gsegs, on_any = ST.gsegs, ST.on_any
    M, DL = point_m21()
    real = real_of()
    out = {}
    if seed == 1:
        ex = real["excluded"]
        oth = [np.asarray(l_) for l_, h in zip(ex["lines"], ex["highway"]) if h in ("service", "track") and len(l_) >= 2]
        S_ex = np.concatenate([np.stack([l_[:-1], l_[1:]], 1) for l_ in oth]) if oth else np.zeros((0, 2, 2))
        out["real"] = {"title": "Real OSM streets (vehicular classes + links)",
                       "veh_gj": graph_to_json(real["vehicular"]["native"]),
                       "layers": {"real": gsegs(graph_to_json(real["vehicular"]["native"])), "excl": S_ex},
                       "wall_s": None}
        allS = np.concatenate([out["real"]["layers"]["real"], S_ex]) if len(S_ex) else out["real"]["layers"]["real"]
        nd, E = M.graph_from_segments(allS)
        out["realx"] = {"title": "Real OSM roads incl. service + track",
                        "veh_gj": {"nodes": nd.tolist(), "edges": E.tolist(), "cls": [0] * len(E), "st": [0] * len(E)},
                        "layers": {"real": out["real"]["layers"]["real"], "excl": S_ex}, "wall_s": None}
    lay_u = DL.Layout(SPLIT, DELTA, RUNS / "ungated")
    f = lay_u.a0(SID, seed)[0]
    if f.exists():
        ug = DL.get_jgz(f)
        out["a0"] = {"title": f"M20 A0 (ungated), seed {seed}", "veh_gj": ug["graph"], "layers": {"base": gsegs(ug["graph"])},
                     "wall_s": ug["seconds"], "note": f"round cap hit: {ug['round_cap_hit']}, "
                                                      f"{ug['windows_started']}/{ug['windows']} windows started"}
    lay_c = DL.Layout(SPLIT, DELTA, RUNS / "cap")
    f = lay_c.a0(SID, seed)[0]
    if f.exists():
        gg = DL.get_jgz(f)
        out["cap"] = {"title": f"M20 A0 + density cap (H3, κ = 1.25), seed {seed}", "veh_gj": gg["graph"],
                      "layers": {"base": gsegs(gg["graph"])}, "wall_s": gg["seconds"],
                      "note": f"{gg['windows_started']}/{gg['windows']} windows started, "
                              f"{100 * gg['h3']['gated_share_of_extension_candidates']:.0f} % of extension candidates gated"}
        fh = lay_c.hybrid(SID, seed)[0]
        if fh.exists():
            hb = DL.get_jgz(fh)
            g12, g1 = hb["arms"]["H12"]["graph"], hb["arms"]["H1"]["graph"]
            S12, K12 = gsegs(g12), np.array(g12["kind"], int)
            S1, K1 = gsegs(g1), np.array(g1["kind"], int)
            base = out["cap"]["layers"]["base"]
            veh = S12[K12 == 0]
            isb = on_any(veh, base)
            h1add = S1[(K1 == 0) & ~on_any(S1, base)]
            isc = on_any(veh, h1add)
            vm = K12 == 0
            out["caph"] = {"title": f"M20 A0 + density cap + H1 + H2, seed {seed}",
                           "veh_gj": {**g12, "edges": np.array(g12["edges"]).reshape(-1, 2)[vm].tolist(),
                                      "cls": np.array(g12["cls"])[vm].tolist(), "st": np.array(g12["st"])[vm].tolist(),
                                      "kind": [0] * int(vm.sum())},
                           "layers": {"base": veh[isb], "h1": veh[~isb & isc], "h2": veh[~isb & ~isc], "ped": S12[K12 > 0]},
                           "wall_s": gg["seconds"] + hb["arms"]["H12"]["seconds"],
                           "note": f"hybrid {hb['arms']['H12']['seconds']:.0f} s on top of the cap run"}
    fr = M.OUT / "runs" / f"{CFG}+H__s{seed:02d}.pkl.gz"
    if fr.exists():
        r = M.get_pkl(fr)
        art = gsegs(r["anchor"]) if "anchor" in r else np.zeros((0, 2, 2))
        S = gsegs(r["clean"])
        isa = on_any(S, art)
        con = np.asarray(r.get("connector_segs", []), float).reshape(-1, 2, 2)
        isc = on_any(S, con) & ~isa
        hs = r["hybrid"]["seconds"]
        cap_f = M.OUT / "runs" / f"{CFG}+H__s{seed:02d}.h1only.pkl.gz"
        h1s = M.get_pkl(cap_f).get("seconds", 0.0) if cap_f.exists() else 0.0
        wall_h = r["wall_s"] - h1s
        out["m21"] = {"title": f"M21 C-proc (neural proposer), seed {seed}", "veh_gj": r["clean"],
                      "layers": {"base": S[~isa & ~isc], "art": S[isa], "con": S[isc]},
                      "wall_s": wall_h - hs, "centre": r["centre"], "note": ""}
        hg = r["hybrid"]["graph"]
        K = np.array(hg["kind"], int)
        SH = gsegs(hg)
        vh = SH[K == 0]
        isb = on_any(vh, S)
        h1add = np.zeros((0, 2, 2))
        if cap_f.exists() and M.get_pkl(cap_f).get("graph"):
            c1 = M.get_pkl(cap_f)["graph"]
            S1, K1 = gsegs(c1), np.array(c1["kind"], int)
            h1add = S1[(K1 == 0) & ~on_any(S1, S)]
        isc1 = on_any(vh, h1add)
        B = vh[isb]
        isa2 = on_any(B, art)
        isc2 = on_any(B, con) & ~isa2
        vm = K == 0
        out["m21h"] = {"title": f"M21 C-proc + H1 + H2, seed {seed}",
                       "veh_gj": {**hg, "edges": np.array(hg["edges"]).reshape(-1, 2)[vm].tolist(),
                                  "cls": np.array(hg["cls"])[vm].tolist(), "st": np.array(hg["st"])[vm].tolist(),
                                  "kind": [0] * int(vm.sum())},
                       "layers": {"base": B[~isa2 & ~isc2], "art": B[isa2], "con": B[isc2], "h1": vh[~isb & isc1],
                                  "h2": vh[~isb & ~isc1], "ped": SH[K > 0]},
                       "wall_s": wall_h, "centre": r["centre"], "note": f"hybrid {hs:.0f} s"}
    for arm, title in (("rw", "M21 C-proc, random-walk proposer (KAIST fit)"), ("grid", "M21 C-proc, grid proposer")):
        fr = M.OUT / "runs" / f"{CFG}__{arm}__s{seed:02d}.pkl.gz"
        if fr.exists():
            r = M.get_pkl(fr)
            art = gsegs(r["anchor"]) if "anchor" in r else np.zeros((0, 2, 2))
            S = gsegs(r["clean"])
            isa = on_any(S, art)
            con = np.asarray(r.get("connector_segs", []), float).reshape(-1, 2, 2)
            isc = on_any(S, con) & ~isa
            out[arm] = {"title": f"{title}, seed {seed}", "veh_gj": r["clean"],
                        "layers": {"base": S[~isa & ~isc], "art": S[isa], "con": S[isc]},
                        "wall_s": r["wall_s"], "centre": r["centre"], "note": "no neural network call"}
    return out


# ---------------------------------------------------------------- metrics
ORDER = ("real", "realx", "a0", "cap", "caph", "m21", "m21h", "rw", "grid")
GEN = ("a0", "cap", "caph", "m21", "m21h", "rw", "grid")
SHORT = {"real": "Real OSM (vehicular classes)", "realx": "Real OSM incl. service + track", "a0": "M20 A0",
         "cap": "M20 + cap (H3)", "caph": "M20 + cap + H1/H2", "m21": "M21 C-proc", "m21h": "M21 C-proc + H1/H2",
         "rw": "M21 random walk", "grid": "M21 grid"}
RUN_OF = {"a0": "a0", "cap": "cap", "caph": "caph", "m21": "m21", "m21h": "m21", "rw": "rw", "grid": "grid"}


def stage_measure(a) -> int:
    import shapely
    import m21_steep as ST
    guard()
    _nice()
    real = real_of()
    out = {"site": SID, "slope": ST.slope_stats(real), "config_m21": CFG, "gate": GATE, "models": {},
           "failures": json.loads(FAIL.read_text()) if FAIL.exists() else {}}
    uv = SITE / "unit" / "unit_vs_snapshot.json"
    if uv.exists():
        out["unit_vs_snapshot"] = json.loads(uv.read_text())
    for seed in (1, 2):
        ms = models(seed)
        for k in ORDER:
            if k not in ms:
                continue
            d = ms[k]
            gj = d["veh_gj"]
            if k == "real":
                gj = {**gj, "real_native": real["vehicular"]["unit_native"]}
            ped = d["layers"].get("ped", np.zeros((0, 2, 2)))
            t0 = time.time()
            m = ST.metrics_of(gj, ped, real)
            m["wall_s"] = d.get("wall_s")
            if k in ("real", "realx"):
                P = real["pedestrian"]
                st = [np.asarray(l_) for l_, f in zip(P["unit_lines"], P["unit_steps"]) if f and len(l_) >= 2]
                m["ped_km_unit"] = float(sum(shapely.length(shapely.linestrings(x)) for x in st) / 1000)
                m["ped_note"] = "real OSM highway=steps in the unit"
                ex = ms["real"]["layers"]["excl"]
                m["service_track_km_unit"] = float(shapely.length(shapely.intersection(
                    shapely.linestrings(ex), real["polygon"])).sum() / 1000) if len(ex) else 0.0
            key = k if k in ("real", "realx") else f"{k}_s{seed}"
            out["models"][key] = m
            print(key, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in m.items()},
                  f"({time.time() - t0:.0f} s)", flush=True)
    f = SITE / "metrics.json"
    _guard_out(f)
    f.write_text(json.dumps(out, indent=1, default=float))
    (SITE / "metrics.md").write_text(table_md(out))
    print(table_md(out))
    return 0


def _f(v, fmt):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)


def _pct(v):
    return _f(None if v is None else 100 * v, ".0f")


def table_md(out) -> str:
    s = out["slope"]
    rows = ["# Orcasitas (Usera, Madrid): every street generator (exploratory; out of distribution for the hill-town "
            "models; M21 thresholds tuned on KAIST, unchanged)",
            "", f"Unit (OSM relation {REL_ID}, admin_level=10) land {s['unit_land_km2']:.2f} km2; slope > 15 / 20 / 30 %: "
                f"{100 * s['share_gt15']:.1f} / {100 * s['share_gt20']:.1f} / {100 * s['share_gt30']:.1f} % of unit land; "
                f"median slope {s['median_slope']:.1f} %. Terrain FABDEM V1-2 32 m (N40W004); GLO-30 4 m generator input.",
            "", "| model | seed | km unit | km domain | pieces | largest piece | dead-end share | median block ha | "
                "share > 15 % grade (unit) | same, on > 30 % land | stairs/ramps km unit | wall |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fails = out.get("failures", {})
    for k in ORDER:
        for seed in (1, 2):
            if k in ("real", "realx") and seed == 2:
                continue
            key = k if k in ("real", "realx") else f"{k}_s{seed}"
            if key not in out["models"]:
                fk = f"{RUN_OF.get(k, k)}_s{seed}"
                if k in GEN and fk in fails:
                    rows.append(f"| {SHORT[k]} | {seed} | failed: {fails[fk]} |||||||||| |")
                elif k in GEN:
                    rows.append(f"| {SHORT[k]} | {seed} | not run |||||||||| |")
                continue
            m = out["models"][key]
            w = m.get("wall_s")
            sd = "–" if k in ("real", "realx") else str(seed)
            rows.append(f"| {SHORT[k]} | {sd} | {m['km_unit']:.1f} | {m['km_dom']:.0f} | {m['pieces']} | "
                        f"{100 * m['largest_share']:.0f} % | {100 * m['deadend_share']:.0f} % | "
                        f"{_f(m['block_median_ha'], '.2f')} | {_pct(m['share_gt15_unit'])} % | "
                        f"{_pct(m['share_gt15_30'])} % | {m['ped_km_unit']:.2f}"
                        f"{' (real steps)' if k in ('real', 'realx') else ''} | {'–' if w is None else f'{w / 60:.1f} min'} |")
    real = out["models"].get("real", {})
    rows += ["", "km unit: vehicular km clipped to the unit polygon (first real row: OSM training classes + links, the ρ_c / "
                 "M1 convention; second: + highway=service and track, "
                 f"{real.get('service_track_km_unit', float('nan')):.1f} km of them in the unit); "
                 "pieces / largest piece: connected components of the whole-domain vehicular graph (share of length); "
                 "dead ends and blocks: nodes / face centroids inside the unit; grade: M1/M2 share_gt15 (window grades on "
                 "FABDEM 32 m), length-weighted; '–' on > 30 % land = there is no such land in the unit. Wall = generation on one niced core (torch 1 thread) while the pilot ran.", ""]
    if "unit_vs_snapshot" in out:
        u = out["unit_vs_snapshot"]
        rows += [f"Unit polygon (Geofabrik extract) vs relation {REL_ID} at the pinned snapshot {u.get('snapshot')}: "
                 f"{u.get('status')}" + (f", symmetric difference {100 * u['sym_diff_share_of_area']:.2f} % of the area"
                                          if "sym_diff_share_of_area" in u else ""), ""]
    return "\n".join(rows)


# ---------------------------------------------------------------- figures
C_REAL, C_EXCL, C_GEN, C_ART, C_CON, C_H1, C_H2, C_PED = ("#8b0000", "#f08a80", "#1f4e9c", "#111111", "#00a0b0",
                                                         "#ff7a00", "#e0189a", "#0fa57a")


def stage_fig(a) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import m20_kaist_wholetown as K
    guard()
    _nice()
    real = real_of()
    met = json.loads((SITE / "metrics.json").read_text())
    fails = met.get("failures", {})
    ms = models(1)
    L = float(real["L"])
    t32 = real["terrain32"]
    z, xs, ys = K.terrain_display(t32, L)
    X, Y = np.meshgrid(xs, ys)
    shade = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=4.0, blend_mode="soft",
                                       vmin=z.min() - 60, vmax=z.max() + 15)
    sl = np.asarray(t32["slope_pct"], float)
    H_, W_ = sl.shape
    ext32 = (t32["x0"], t32["x0"] + W_ * t32["res"], t32["y1"] - H_ * t32["res"], t32["y1"])
    in_dom = np.zeros_like(sl, bool)
    cx_ = t32["x0"] + (np.arange(W_) + 0.5) * t32["res"]
    cy_ = t32["y1"] - (np.arange(H_) + 0.5) * t32["res"]
    in_dom[np.ix_((cy_ >= 0) & (cy_ <= L), (cx_ >= 0) & (cx_ <= L))] = True
    steep_any = bool((np.nan_to_num(sl)[in_dom] > 30).any())
    steep = np.ma.masked_where(~(np.nan_to_num(sl) > 30), np.ones_like(sl))
    span = z.max() - z.min()
    step = 5 if span < 60 else 10
    lv = np.arange(np.floor(z.min() / step) * step, z.max() + step, step)
    poly = real["polygon"]
    halo = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]
    dark = [pe.Stroke(linewidth=3.4, foreground="#222"), pe.Normal()]
    s = met["slope"]
    styles = {"excl": (C_EXCL, 0.7), "real": (C_REAL, 1.2), "base": (C_GEN, 0.6), "art": (C_ART, 1.5),
              "con": (C_CON, 1.7), "h1": (C_H1, 2.0), "h2": (C_H2, 2.0), "ped": (C_PED, 2.0)}
    for variant in ("generated_only", "vs_real"):
        keys = list(GEN)
        if variant == "vs_real":
            keys = ["real"] + keys
        ncol, nrow = 4, 2
        fig, axs = plt.subplots(nrow, ncol, figsize=(34, 20.5))
        fig.subplots_adjust(left=0.008, right=0.992, top=0.845, bottom=0.075, wspace=0.03, hspace=0.25)
        for ax in axs.ravel()[len(keys):]:
            ax.axis("off")
        for ax, k in zip(axs.ravel(), keys):
            ax.imshow(shade, extent=(0, L, 0, L), origin="upper", interpolation="bilinear")
            if steep_any:
                ax.imshow(steep, extent=ext32, origin="upper", cmap=ListedColormap(["#d9822b"]), alpha=0.3,
                          interpolation="nearest", zorder=1)
            cs = ax.contour(X, Y, z, levels=lv, colors="#6b5a3e", linewidths=0.7, alpha=0.8, zorder=2)
            ax.set_xlim(0, L)
            ax.set_ylim(0, L)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            for g in getattr(poly, "geoms", [poly]):
                px, py = g.exterior.xy
                ax.plot(px, py, color="#ffd21f", lw=1.8, zorder=20, path_effects=dark)
            ax.plot([150, 1150], [150, 150], color="k", lw=4, zorder=22)
            ax.text(650, 210, "1 km", ha="center", fontsize=11, zorder=22, bbox=dict(fc="w", ec="none", alpha=.8))
            key = k if k == "real" else f"{k}_s1"
            if k not in ms or key not in met["models"]:
                fk = f"{RUN_OF.get(k, k)}_s1"
                ax.set_title(SHORT[k] + ", seed 1", fontsize=15, fontweight="bold", loc="left", pad=8 + 17 * 4)
                ax.text(0.5, 0.5, ("FAILED\n" + textwrap.fill(fails[fk], 50)) if fk in fails else "not run",
                        transform=ax.transAxes, ha="center", va="center", fontsize=16, color="#a00", zorder=30,
                        bbox=dict(fc="w", ec="#a00", alpha=0.9))
                continue
            d = ms[k]
            for j, role in enumerate(("excl", "real", "base", "art", "con", "h1", "h2", "ped")):
                S_ = d["layers"].get(role)
                if S_ is not None and len(S_):
                    c, w = styles[role]
                    ax.add_collection(LineCollection(S_, colors=c, linewidths=w, capstyle="round", zorder=3 + j,
                                                     path_effects=halo if role not in ("real", "base", "excl") else None))
            if d.get("centre") is not None:
                ax.plot(*d["centre"], marker="*", ms=15, color="#ffd21f", mec="#111", mew=1.2, zorder=21)
            m = met["models"][key]
            w = m.get("wall_s")
            sub = [f"{m['km_unit']:.1f} km in the unit, {m['km_dom']:.0f} km in the domain"
                   + ("" if w is None else f";  wall {w / 60:.1f} min"),
                   f"{m['pieces']} piece{'s' if m['pieces'] != 1 else ''} (largest {100 * m['largest_share']:.0f} % of "
                   f"length), dead ends {100 * m['deadend_share']:.0f} %, median block {_f(m['block_median_ha'], '.2f')} ha",
                   f"length on > 15 % grade {_pct(m['share_gt15_unit'])} %, "
                   + (f"real steps {m['ped_km_unit']:.2f} km" if k == "real" else f"stairs/ramps {m['ped_km_unit']:.2f} km")
                   + " in the unit"]
            if k == "real":
                mx = met["models"]["realx"]
                sub.append(f"+ service / track (light red): {mx['km_unit']:.1f} km in the unit, {mx['km_dom']:.0f} km in "
                           f"the domain with them")
            else:
                sub.append(d.get("note") or " ")
            ax.set_title(d["title"], fontsize=15, fontweight="bold", loc="left", pad=8 + 17 * len(sub))
            ax.text(0, 1.006, "\n".join(sub), transform=ax.transAxes, fontsize=11.5, va="bottom", color="#333",
                    linespacing=1.3)
        leg = ([Line2D([], [], color=C_REAL, lw=2, label="real OSM streets (vehicular classes)"),
                Line2D([], [], color=C_EXCL, lw=2, label="real OSM service / track roads")] if variant == "vs_real" else []) + [
               Line2D([], [], color=C_GEN, lw=2, label="generated streets"),
               Line2D([], [], color=C_ART, lw=2.2, label="M21 procedural main roads (terrain only)"),
               Line2D([], [], color=C_CON, lw=2.4, label="M21 E: component connectors"),
               Line2D([], [], color=C_H1, lw=2.6, label="H1: added connectors (vehicular)"),
               Line2D([], [], color=C_H2, lw=2.6, label="H2: switchbacks (vehicular)"),
               Line2D([], [], color=C_PED, lw=2.2, label="H2: stairs / stepped ramps")] + (
               [Patch(fc="#d9822b", alpha=0.4, label="land > 30 % slope")] if steep_any else []) + [
               Line2D([], [], color="#6b5a3e", lw=1, label=f"{step} m contours (FABDEM)"),
               Line2D([], [], color="#ffd21f", lw=1.8, label="Orcasitas barrio boundary (unit)", path_effects=dark),
               Line2D([], [], marker="*", color="#ffd21f", mec="#111", ms=14, lw=0, label="M21 town centre (terrain only)")]
        fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.008, 0.965), ncol=6, frameon=False, fontsize=14)
        ttl = "generated streets only" if variant == "generated_only" else "generated vs real streets"
        fig.suptitle(f"Orcasitas (Usera, Madrid): every street generator, seed 1 — {ttl}; unit "
                     f"{s['unit_land_km2']:.2f} km² of land, {100 * s['share_gt15']:.1f} % > 15 % slope, "
                     f"{100 * s['share_gt30']:.1f} % > 30 %; {L / 1000:.1f} km domain; flat planned district, out of "
                     f"distribution for the hill-town models", x=0.008, ha="left", fontsize=18.5, fontweight="bold", y=0.99)
        notes = ("Exploratory, no claim. Unit = OSM relation 9235908 (admin_level=10). Guard: X5 rule set (no settlement "
                 "touching the domain in any M20 list; > 60 km from M12 test tiles and M15 held-out metros); listed "
                 "settlements 20-60 km away are reported, nothing read from them. M20 = the dev-H look's code (m20_devlook "
                 "a0_job / hybrid_job), δ = none; cap = H3 at κ = 1.25 with the real train-H ρ_c. M21 C-proc = X1's best "
                 f"configuration ({CFG}), thresholds tuned by eye on KAIST, applied unchanged; random-walk / grid = X3's "
                 f"proposers (KAIST-fit parameters). Hillshade (4x vertical exaggeration) + {step} m contours: FABDEM V1-2 "
                 "32 m (bare earth, CC BY-NC-SA 4.0); generators read GLO-30 (4 m) and FABDEM 32 m as every M20 town. "
                 "Grade = M1/M2 share_gt15, unit only. Wall = generation on one niced core while the pilot ran. "
                 "Streets (c) OpenStreetMap contributors (pinned 27 Nov 2026).")
        fig.text(0.008, 0.062, textwrap.fill(notes, 300), fontsize=13, va="top", linespacing=1.5)
        out = FIGS / f"orcasitas_all_models_{variant}.png"
        _guard_out(out)
        fig.savefig(out, dpi=a.dpi or 70)
        plt.close(fig)
        print(out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", nargs="?", default="guard", choices=["guard", "osm", "build", "run", "measure", "fig"])
    ap.add_argument("--what", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dpi", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "guard":
        guard(True)
        return 0
    return {"osm": stage_osm, "build": stage_build, "run": stage_run, "measure": stage_measure, "fig": stage_fig}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
