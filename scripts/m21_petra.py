"""Milestone 21, exploratory (no claim, nothing here feeds a decision): every street generator we have on Petra (Wadi
Musa basin, Jordan), the M18 / M19 terrain-benchmark site. Petra is not study data: the guard checks (booleans only)
that no GHSL settlement touching the site is in the M20 dev / hold / study / train lists, the dev units or the walk's
accepted lists, and that the site lies > 60 km from every M12 test tile and M15 held-out metro.

The Petra "town" record (data/processed/m21/petra/wholetown/) is built as m20_kaist_wholetown.py built KAIST's:
m20_towns.stage_site + stage_real, unchanged, through a ``Paths`` whose directories all lie under that root.
* unit = the M18 / M19 Petra city limits (site_benchmark.Site("petra").city_mask: the noisy ellipse along Wadi Musa
  of configs/sites/petra.json, NOT selected on slope), vectorised from its 4 m mask, stored as Mollweide WKT;
* domain by the pipeline's rule (m20_towns.domain_geom: smallest of 2048 / 4096 / 8192 m with L >= bbox side +
  2 x 300 m), centred on the unit's bbox; the window grid passes through the city-limits centre (the "population
  centroid" of the record);
* terrain: GLO-30 4 m domain (the frozen TNg input, as every M20 town) and FABDEM V1-2 averaged to 32 m (rules,
  router, gate, metrics), tile N30E035 -- the same convention as KAIST and train-H;
* OSM: Overpass at the pinned snapshot (m20_towns.overpass, mirror list incl. maps.mail.ru), freshness-checked;
* dry_wadis = true, as declared for Petra in M18 (the wadis are ephemeral; no water layer).

Generators (seed 1; seed 2 for the cheap ones):
  a0     M20 A0 (J, delta none), ungated                     m20_devlook.a0_job
  cap    M20 A0 + H3 (kappa 1.25, real train-H rho_c)        m20_devlook.a0_job with the gate
  caph   cap + H1 + H2                                        m20_devlook.hybrid_job
  m21 / m21h  M21 C-proc (CFG, X1's best, unchanged) and + H1/H2   m21_structure.run_one(CFG + "+H")
  rw / grid   M21 C-proc with the random-walk (KAIST fit, X3 rw_params.json) / grid proposer   m21_ablation.make_build
  m19    the stored M19 A0 (TNg_s0, seed 3) on its own 2048 m domain, drawn on the same frame (read only)

    python scripts/m21_petra.py guard
    python scripts/m21_petra.py osm | build
    python scripts/m21_petra.py run --what {a0,cap,caph,art,m21,rw,grid} --seed N
    python scripts/m21_petra.py measure | fig | glb --model M | shot --model M

Writes only under data/processed/m21/petra/, outputs/m21/figures/ and outputs/trialcities/petra/. Each process nice
10, torch 1 thread.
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
import zlib
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

SID, SPLIT, DELTA = "PETRA", "petra", "none"
PETRA = ROOT / "data" / "processed" / "m21" / "petra"
BASE = PETRA / "wholetown"                               # the town record (m20_towns layout)
RUNS = PETRA / "m20"                                     # m20_devlook Layout bases: RUNS/ungated, RUNS/cap
M21OUT = PETRA / "structure"                             # m21_structure OUT (arterials + runs)
FIGS = ROOT / "outputs" / "m21" / "figures"
OUT3D = ROOT / "outputs" / "trialcities" / "petra"
FAIL = PETRA / "failures.json"
M19RUN = ROOT / "outputs" / "m19" / "arms" / "runs" / "petra__A0__TNg_s0__s3.pkl.gz"
RHO = ROOT / "data" / "processed" / "m20" / "h3" / "rho_c_trainh.json"
GATE = {"kappa": 1.25, "rho": str(RHO), "field": "t32"}
CFG = "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1"            # X1's best C-proc configuration, unchanged
M15_HELD = {"Lleida": (41.617, 0.620), "Alicante": (38.345, -0.481), "Daegu": (35.871, 128.601),
            "Lima": (-12.046, -77.043), "Trujillo": (-8.112, -79.029), "Seoul": (37.566, 126.978)}
HELD_KM = 60.0
PETRA_LL = (30.3286, 35.4419)                            # the city-limits centre (configs/sites/petra.json)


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
    if not any(str(p).startswith(str(b.resolve())) for b in (PETRA, FIGS, OUT3D)):
        raise SystemExit(f"refused: {p}")


# ---------------------------------------------------------------- guard (booleans only)
def _hav_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def guard(verbose: bool = False) -> dict:
    """Booleans only. (1) No GHSL frame settlement whose polygon intersects the generator domain (the 4096 m box of
    the Petra record, from m20_towns.domain_geom on the M19 city limits), nor the id PETRA, is in an M20 dev / hold /
    study / train list, the frozen dev units (reference or descriptive) or a walk accepted list (dev, train, anchor,
    train-flat). (2) In particular the declared dev-H descriptive anchor Wadi Musa (DUC_27099, next to the site) does
    not intersect the domain. (3) The site lies > 60 km from every M15 held-out metro and M12 test-split tile."""
    import pandas as pd
    import shapely
    import m20_towns as MT
    from pyproj import Transformer
    from m20_walk import POOL, WALK, polygons
    lists = ROOT / "configs" / "m20_pool" / "lists"
    F = pd.read_csv(POOL / "frame.csv.gz", usecols=["id", "x", "y"])
    x, y = Transformer.from_crs("EPSG:4326", "ESRI:54009", always_xy=True).transform(PETRA_LL[1], PETRA_LL[0])
    near = F[np.hypot(F.x - x, F.y - y) < 40_000]
    P = polygons(list(near.id))
    pu = unit_utm()[0]
    L, _, _, x0, y0 = MT.domain_geom({"id": SID, "kind": "benchmark site", "bbox": pu.bounds})
    dom = shapely.box(x0, y0, x0 + L, y0 + L)
    to_utm = lambda g: MT.poly_utm(g, "EPSG:32636")
    ids = {i for i in near.id if to_utm(P[i]).intersects(dom)} | {SID}
    out = {}
    for s in ("dev", "hold", "study", "train"):
        out[f"in_{s}_list"] = bool(ids & set(pd.read_csv(lists / f"{s}.csv.gz", usecols=["id"]).id))
    U = json.loads((ROOT / "configs" / "m20_pool" / "dev_units.json").read_text())
    out["in_dev_units"] = bool(ids & (set(U["reference"]) | set(U["descriptive"])))
    acc = set()
    for f in ("dev_accepted.csv", "train_accepted.csv", "anchor_accepted.csv", "train_flat_accepted.csv"):
        acc |= set(pd.read_csv(WALK / f, usecols=["id"]).id)
    out["in_walk_accepted"] = bool(ids & acc)
    out["wadi_musa_anchor_intersects_domain"] = bool(to_utm(polygons(["DUC_27099"])["DUC_27099"]).intersects(dom))
    out["m15_held_out_within_60km"] = any(_hav_km(PETRA_LL, v) < HELD_KM for v in M15_HELD.values())
    m12 = pd.read_csv(ROOT / "data" / "processed" / "m12" / "samples_m12.csv", usecols=["split", "center_lat", "center_lon"])
    t = m12[m12.split == "test"]
    out["m12_test_within_60km"] = bool(min((_hav_km(PETRA_LL, (a, b)) for a, b in zip(t.center_lat, t.center_lon)),
                                           default=1e9) < HELD_KM)
    if any(out.values()):
        raise SystemExit(f"refused: {out}")
    if verbose:
        print({"settlements_intersecting_domain": len(ids) - 1, **out})
    return out


# ---------------------------------------------------------------- the Petra Paths (all under BASE)
def petra_paths():
    import m20_towns as MT
    from urbanmorph.terrain import water

    class PetraPaths(MT.Paths):
        def __init__(self):
            self.scratch = False                          # pinned snapshot rules apply
            self.raw, self.cities, self.osm_cache = BASE / "raw", BASE / "cities", BASE / "osm_cache"
            self.sites, self.towns, self.out = BASE / "sites", BASE / "towns", BASE / "out"
            water.CLIPS, water.CACHE = self.cities, self.osm_cache
            for d in (self.raw, self.cities, self.osm_cache, self.sites, self.towns / SID):
                d.mkdir(parents=True, exist_ok=True)
    return PetraPaths()


def unit_utm():
    """The M18 / M19 city limits as a UTM polygon (largest part of the 4 m mask, vectorised, 2 m simplification)."""
    from shapely import affinity
    from shapely.geometry import shape
    import site_benchmark as sb
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    s = sb.Site("petra")
    big = s.domain()                                      # cached data/processed/sites/petra/terrain.npz (read only)
    m = s.city_mask(big)
    tr = from_origin(-sb.MARGIN, s.L + sb.MARGIN, sb.RES, sb.RES)
    polys = [shape(g) for g, v in shapes(m.astype(np.uint8), mask=m, transform=tr) if v == 1]
    p = max(polys, key=lambda q: q.area).simplify(2.0)
    return affinity.translate(p, s.x0, s.y0), s, float(m.sum() * sb.RES ** 2 / 1e6)


def stage_osm(a) -> int:
    import shapely
    from pyproj import Transformer
    import m20_towns as MT
    import m20_walk as MW
    import site_benchmark as sb
    guard(True)
    P = petra_paths()
    MT.require_pinned(P)
    pu, old, area = unit_utm()
    fr = {"id": SID, "kind": "benchmark site", "bbox": pu.bounds}
    L, cx, cy, x0, y0 = MT.domain_geom(fr)
    to_moll = Transformer.from_crs(old.crs, "ESRI:54009", always_xy=True).transform
    moll = shapely.transform(shapely.segmentize(pu, 25.0), lambda x, y: to_moll(x, y), interleaved=False)
    ccx, ccy = old.cfg["city_limits"]["centre"]
    PX, PY = old.x0 + ccx, old.y0 + ccy                   # the city-limits centre in UTM
    lo0, la0, lo1, la1 = MT.ll_bounds(old.crs, x0 - sb.MARGIN, y0 - sb.MARGIN, x0 + L + sb.MARGIN, y0 + L + sb.MARGIN)
    fab = [MW.fab_tile(la, lo) for la in range(math.floor(la0), math.floor(la1) + 1)
           for lo in range(math.floor(lo0), math.floor(lo1) + 1)]
    if any(f is None for f in fab):
        raise SystemExit("no FABDEM tile for part of the domain")
    glo = old.cfg["dem"]
    if not (math.floor(la0) == math.floor(la1) == 30 and math.floor(lo0) == math.floor(lo1) == 35):
        raise SystemExit("the domain leaves the single GLO-30 tile N30 E035")
    cfg = {"id": P.code(SID), "name": "Petra, Wadi Musa basin, Jordan (M21 exploratory whole-town benchmark)",
           "short": "Petra", "limits_where": "inside the M18 / M19 Petra city limits",
           "outside": {"name": "outside the city limits", "legend": "grey = outside the city limits",
                       "rgb": [0.7, 0.7, 0.7], "edge": "#555555"},
           "m20": {"id": SID, "split": "petra_benchmark", "note": "M18 / M19 terrain benchmark; not a dev-H / train-H / "
                   "hold-H / study-H town (m21_petra.guard)"},
           "crs": old.crs, "centre_utm": [cx, cy], "centre_note": "centre of the city-limits polygon's UTM bounding box",
           "L": L, "L_rule": f"m20_towns.domain_geom: smallest of {MT.SIZES} m with L >= bbox side + 2 x "
                             f"{MT.LIMIT_PAD:.0f} m",
           "dem": glo, "dem_note": MT.GLO_NOTE, "glo30_tiles": [glo], "fabdem": [MT.rel(f) for f in fab],
           "fabdem_note": MT.FAB_NOTE, "osm_extract": MT.rel(P.clip(SID)), "osm_clip": P.code(SID),
           "dry_wadis": True, "dry_wadis_note": old.cfg.get("dry_wadis_note"),
           "limits": {"type": "benchmark city limits", "source": "configs/sites/petra.json city_limits "
                      "(site_benchmark.Site('petra').city_mask, 4 m), vectorised, simplified 2 m",
                      "mask_km2": area, "crs_source": "ESRI:54009", "wkt_mollweide": moll.wkt,
                      "projection": "UTM polygon segmentized every 25 m, projected to Mollweide"},
           "city_limits": {"centre": [PX - x0, PY - y0], "note": "the M19 city-limits centre (domain metres)"},
           "population_centroid_utm": [PX, PY],
           "m19_domain_sw_utm": [old.x0, old.y0], "m19_L": old.L,
           "real": {"vehicular": MT.STREET(), "paths": list(MT.PED)}}
    (P.sites / f"{SID}.json").write_text(json.dumps(cfg, indent=1))
    print(f"site: L {L} m, centre {cx}, {cy}, SW {x0}, {y0}; unit {pu.area / 1e6:.2f} km2; FABDEM {cfg['fabdem']}")
    meta_f, gz, clip = P.raw / f"{SID}.json", P.raw / f"{SID}.osm.gz", P.clip(SID)
    if meta_f.exists() and clip.exists():
        print("osm: cached", json.loads(meta_f.read_text())["osm_base"])
        return 0
    if "https://maps.mail.ru/osm/tools/overpass/api/interpreter" not in MW.OVERPASS:   # as m20_kaist_wholetown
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


def stage_build(a) -> int:
    import m20_towns as MT
    guard()
    _nice()
    P = petra_paths()
    rows = [{"id": SID}]
    MT.stage_site(rows, P)
    MT.stage_real(rows, P)
    return 0


# ---------------------------------------------------------------- runs
def devlook():
    import m20_devlook as DL
    P = petra_paths()
    DL.paths = lambda split: P                            # this process only
    return DL


def point_m21():
    """m21_structure's module globals pointed at Petra (this process only; the file is not modified)."""
    import m20_towns as MT
    import m21_structure as M
    DL = devlook()
    M.SID, M.SPLIT = SID, SPLIT
    M.OUT = M21OUT
    M.load_real = lambda: MT.load_town(SID, petra_paths())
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
            if fa.exists():
                print("arterials cached")
                return 0
            art = M.arterials_proc(M.load_real())
            art["seconds"] = time.time() - t0
            M.put_pkl(fa, art)
            r = {"edges": len(art["graph"].edges), "seconds": art["seconds"], "centre": list(map(float, art["centre"]))}
        elif a.what == "m21":
            M, DL = point_m21()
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
    return MT.load_town(SID, petra_paths())


def m19_graph(real) -> dict | None:
    """The stored M19 A0 (TNg_s0, seed 3) graph shifted from its 2048 m domain into this record's frame."""
    if not M19RUN.exists():
        return None
    r = pickle.loads(zlib.decompress(M19RUN.read_bytes()))
    g = r["graphs"][0]
    cfg = json.loads((petra_paths().sites / f"{SID}.json").read_text())
    dx = cfg["m19_domain_sw_utm"][0] - real["origin_utm_sw"][0]
    dy = cfg["m19_domain_sw_utm"][1] - real["origin_utm_sw"][1]
    N = (np.asarray(g["nodes"], float).reshape(-1, 2) + [dx, dy]).tolist()
    return {"graph": {**g, "nodes": N}, "seconds": r["seconds"], "box": (dx, dy, dx + cfg["m19_L"], dy + cfg["m19_L"])}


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
        out["realx"] = {"title": "Real OSM roads incl. service + track (M19 Petra convention)",
                        "veh_gj": {"nodes": nd.tolist(), "edges": E.tolist(), "cls": [0] * len(E), "st": [0] * len(E)},
                        "layers": {"real": out["real"]["layers"]["real"], "excl": S_ex}, "wall_s": None}
        m19 = m19_graph(real)
        if m19 is not None:
            out["m19"] = {"title": "M19 A0 (stored; TNg_s0, seed 3)", "veh_gj": m19["graph"],
                          "layers": {"base": gsegs(m19["graph"])}, "wall_s": m19["seconds"], "box": m19["box"],
                          "note": "its own 2048 m domain (dashed box), whole-town M19 code path"}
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
ORDER = ("real", "realx", "a0", "cap", "caph", "m21", "m21h", "rw", "grid", "m19")
SHORT = {"real": "Real OSM (vehicular classes)", "realx": "Real OSM incl. service + track", "a0": "M20 A0", "cap": "M20 + cap (H3)", "caph": "M20 + cap + H1/H2", "m21": "M21 C-proc",
         "m21h": "M21 C-proc + H1/H2", "rw": "M21 random walk", "grid": "M21 grid", "m19": "M19 A0 (stored, s3)"}


def stage_measure(a) -> int:
    import m21_steep as ST
    guard()
    _nice()
    real = real_of()
    out = {"site": SID, "slope": ST.slope_stats(real), "config_m21": CFG, "gate": GATE, "models": {},
           "failures": json.loads(FAIL.read_text()) if FAIL.exists() else {}}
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
                import shapely
                P = real["pedestrian"]
                st = [np.asarray(l_) for l_, f in zip(P["unit_lines"], P["unit_steps"]) if f and len(l_) >= 2]
                m["ped_km_unit"] = float(sum(shapely.length(shapely.linestrings(x)) for x in st) / 1000)
                m["ped_note"] = "real OSM highway=steps in the unit"
                ex = ms["real"]["layers"]["excl"]
                m["service_track_km_unit"] = float(shapely.length(shapely.intersection(
                    shapely.linestrings(ex), real["polygon"])).sum() / 1000) if len(ex) else 0.0
            key = k if k in ("real", "realx", "m19") else f"{k}_s{seed}"
            out["models"][key] = m
            print(key, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in m.items()},
                  f"({time.time() - t0:.0f} s)", flush=True)
    f = PETRA / "metrics.json"
    _guard_out(f)
    f.write_text(json.dumps(out, indent=1))
    (PETRA / "metrics.md").write_text(table_md(out))
    print(table_md(out))
    return 0


def _f(v, fmt):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else format(v, fmt)


def table_md(out) -> str:
    s = out["slope"]
    rows = [f"# Petra (Wadi Musa basin): every street generator (exploratory; M21 thresholds tuned on KAIST, unchanged)",
            "", f"Unit (M18 / M19 city limits) land {s['unit_land_km2']:.2f} km2; slope > 15 / 20 / 30 %: "
                f"{100 * s['share_gt15']:.0f} / {100 * s['share_gt20']:.0f} / {100 * s['share_gt30']:.0f} % of unit land; "
                f"median slope {s['median_slope']:.1f} %. Terrain FABDEM V1-2 32 m (N30E035); GLO-30 4 m generator input.",
            "", "| model | seed | km unit | km domain | pieces | largest piece | dead-end share | median block ha | "
                "share > 15 % grade (unit) | same, on > 30 % land | stairs/ramps km unit | wall |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDER:
        for seed in (1, 2):
            key = k if k in ("real", "realx", "m19") else f"{k}_s{seed}"
            if (k in ("real", "realx", "m19") and seed == 2) or key not in out["models"]:
                if seed == 1 and k not in ("real", "m19") and f"{k}_s1" in out.get("failures", {}):
                    rows.append(f"| {SHORT[k]} | 1 | failed: {out['failures'][f'{k}_s1']} |||||||||| |")
                continue
            m = out["models"][key]
            w = m.get("wall_s")
            sd = "3" if k == "m19" else ("–" if k in ("real", "realx") else str(seed))
            rows.append(f"| {SHORT[k]} | {sd} | {m['km_unit']:.1f} | {m['km_dom']:.0f} | {m['pieces']} | "
                        f"{100 * m['largest_share']:.0f} % | {100 * m['deadend_share']:.0f} % | "
                        f"{_f(m['block_median_ha'], '.2f')} | {_f(m['share_gt15_unit'] and 100 * m['share_gt15_unit'], '.0f')} % | "
                        f"{_f(100 * m['share_gt15_30'], '.0f')} % | {m['ped_km_unit']:.2f}"
                        f"{' (real steps)' if k in ('real', 'realx') else ''} | {'–' if w is None else f'{w / 60:.1f} min'} |")
    real = out["models"].get("real", {})
    rows += ["", "km unit: vehicular km clipped to the unit polygon (first real row: OSM training classes + links, the ρ_c / "
                 f"M1 convention; second: + highway=service and track, the M19 Petra convention, "
                 f"{real.get('service_track_km_unit', float('nan')):.1f} km of them in the unit); "
                 "pieces / largest piece: connected components of the whole-domain vehicular graph; dead ends and blocks: "
                 "nodes / face centroids inside the unit; grade: M1/M2 share_gt15 (window grades on FABDEM 32 m), "
                 "length-weighted over the slope classes. M19 A0 ran on its own 2048 m domain (km domain = that domain); "
                 "its wall time is from M19. Wall = generation on one niced core while 6 pilot processes ran.", ""]
    return "\n".join(rows)


# ---------------------------------------------------------------- figures
C_REAL, C_EXCL, C_GEN, C_ART, C_CON, C_H1, C_H2, C_PED = ("#8b0000", "#e8443a", "#1f4e9c", "#111111", "#00a0b0",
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
    met = json.loads((PETRA / "metrics.json").read_text())
    fails = met.get("failures", {})
    ms = models(1)
    L = float(real["L"])
    t32 = real["terrain32"]
    z, xs, ys = K.terrain_display(t32, L)
    X, Y = np.meshgrid(xs, ys)
    shade = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=1.5, blend_mode="soft",
                                       vmin=z.min() - 120, vmax=z.max() + 30)
    sl = np.asarray(t32["slope_pct"], float)
    H_, W_ = sl.shape
    ext32 = (t32["x0"], t32["x0"] + W_ * t32["res"], t32["y1"] - H_ * t32["res"], t32["y1"])
    steep = np.ma.masked_where(~(np.nan_to_num(sl) > 30), np.ones_like(sl))
    span = z.max() - z.min()
    step = 10 if span < 400 else 20 if span < 800 else 25
    lv = np.arange(np.floor(z.min() / step) * step, z.max() + step, step)
    major = 5 * step
    poly = real["polygon"]
    halo = [pe.Stroke(linewidth=3.6, foreground="white"), pe.Normal()]
    dark = [pe.Stroke(linewidth=3.4, foreground="#222"), pe.Normal()]
    s = met["slope"]
    styles = {"excl": (C_EXCL, 1.0), "real": (C_REAL, 1.3), "base": (C_GEN, 0.6), "art": (C_ART, 1.5),
              "con": (C_CON, 1.7), "h1": (C_H1, 2.0), "h2": (C_H2, 2.0), "ped": (C_PED, 2.0)}
    for variant in ("generated_only", "vs_real"):
        keys = [k for k in ORDER if k not in ("real", "realx")]
        keys = keys[-1:] + keys[:-1]                     # M19 first (oldest), then M20, M21
        if variant == "vs_real":
            keys = ["realx"] + keys
        ncol, nrow = 3, 3
        fig, axs = plt.subplots(nrow, ncol, figsize=(27, 33.5))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.885, bottom=0.06, wspace=0.03, hspace=0.17)
        for ax in axs.ravel()[len(keys):]:
            ax.axis("off")
        for ax, k in zip(axs.ravel(), keys):
            ax.imshow(shade, extent=(0, L, 0, L), origin="upper", interpolation="bilinear")
            ax.imshow(steep, extent=ext32, origin="upper", cmap=ListedColormap(["#d9822b"]), alpha=0.22,
                      interpolation="nearest", zorder=1)
            ax.contour(X, Y, z, levels=[v for v in lv if v % major == 0], colors="#6b5a3e", linewidths=0.55, alpha=0.65)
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
            key = k if k in ("realx", "m19") else f"{k}_s1"
            if k not in ms or key not in met["models"]:
                why = fails.get(f"{k}_s1", "not run")
                ax.set_title(SHORT[k], fontsize=15, fontweight="bold", loc="left", pad=8 + 17 * 4)
                ax.text(0.5, 0.5, "FAILED\n" + textwrap.fill(why, 50) if f"{k}_s1" in fails else "not run",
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
            if d.get("box") is not None:
                bx0, by0, bx1, by1 = d["box"]
                ax.plot([bx0, bx1, bx1, bx0, bx0], [by0, by0, by1, by1, by0], color="#111", lw=1.2, ls="--", zorder=19)
            if d.get("centre") is not None:
                ax.plot(*d["centre"], marker="*", ms=15, color="#ffd21f", mec="#111", mew=1.2, zorder=21)
            m = met["models"][key]
            w = m.get("wall_s")
            sub = [f"{m['km_unit']:.1f} km in the unit, {m['km_dom']:.0f} km in the domain"
                   + ("" if w is None else f";  wall {w / 60:.1f} min"),
                   f"{m['pieces']} piece{'s' if m['pieces'] != 1 else ''} (largest {100 * m['largest_share']:.0f} % of "
                   f"length), dead ends {100 * m['deadend_share']:.0f} %, median block {_f(m['block_median_ha'], '.2f')} ha",
                   f"length on > 15 % grade {_f(m['share_gt15_unit'] and 100 * m['share_gt15_unit'], '.0f')} % "
                   f"(on > 30 % land {_f(100 * m['share_gt15_30'], '.0f')} %), "
                   + (f"real steps {m['ped_km_unit']:.2f} km" if k == "realx" else f"stairs/ramps {m['ped_km_unit']:.2f} km")
                   + " in the unit"]
            if k == "realx":
                mr = met["models"]["real"]
                sub.append(f"of which vehicular classes (dark red; the M20 ρ_c convention): {mr['km_unit']:.1f} km in the "
                           f"unit, {mr['km_dom']:.1f} km in the domain")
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
               Line2D([], [], color=C_PED, lw=2.2, label="H2: stairs / stepped ramps"),
               Patch(fc="#d9822b", alpha=0.35, label="land > 30 % slope"),
               Line2D([], [], color="#ffd21f", lw=1.8, label="M18 / M19 Petra city limits (unit)", path_effects=dark),
               Line2D([], [], marker="*", color="#ffd21f", mec="#111", ms=14, lw=0, label="M21 town centre (terrain only)"),
               Line2D([], [], color="#111", lw=1.2, ls="--", label="M19's 2048 m domain")]
        fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.01, 0.975), ncol=5, frameon=False, fontsize=14)
        ttl = "generated streets only" if variant == "generated_only" else "generated vs real streets"
        fig.suptitle(f"Petra (Wadi Musa basin, Jordan): every street generator, seed 1 — {ttl}; unit "
                     f"{s['unit_land_km2']:.1f} km² of land, {100 * s['share_gt20']:.0f} % > 20 % slope, "
                     f"{100 * s['share_gt30']:.0f} % > 30 %; {L / 1000:.1f} km domain",
                     x=0.01, ha="left", fontsize=18.5, fontweight="bold", y=0.992)
        notes = ("Exploratory benchmark site (M18 / M19), not study data (guard: no settlement on the site in any M20 list; "
                 "> 60 km from M12 test tiles and M15 held-out metros). M20 = the dev-H look's code (m20_devlook a0_job / "
                 "hybrid_job), δ = none; cap = H3 at κ = 1.25 with the real train-H ρ_c. M21 C-proc = X1's best "
                 f"configuration ({CFG}), thresholds tuned by eye on KAIST, applied unchanged; random-walk / grid = X3's "
                 "proposers (KAIST-fit parameters). M19 A0 = the stored M19 whole-town run on its 2048 m domain. "
                 f"Hillshade + {major:.0f} m contours: FABDEM V1-2 32 m (bare earth, CC BY-NC-SA 4.0); generators read "
                 "GLO-30 (4 m) and FABDEM 32 m as every M20 town. Grade = M1/M2 share_gt15, unit only. Wall = generation "
                 "on one niced core while 6 pilot processes ran. Streets (c) OpenStreetMap contributors (pinned 27 Nov 2026).")
        fig.text(0.01, 0.052, textwrap.fill(notes, 245), fontsize=13, va="top", linespacing=1.5)
        out = FIGS / f"petra_all_models_{variant}.png"
        _guard_out(out)
        fig.savefig(out, dpi=a.dpi or 70)
        plt.close(fig)
        print(out)
    return 0


# ---------------------------------------------------------------- 3D: GLB + Godot shot of one model
def stage_glb(a) -> int:
    from scipy import ndimage
    from m19_petra_a5_3d import glb, normals
    guard()
    _nice()
    real = real_of()
    d = models(1)[a.model]
    L = float(real["L"])
    t32 = real["terrain32"]
    Z = np.asarray(t32["elev"], float)
    Z = np.where(np.isfinite(Z), Z, np.nanmean(Z))
    RES3, STEP, LIFT = 8.0, 4.0, 0.35
    xs = np.arange(0, L + RES3 / 2, RES3)
    ys = xs[::-1]

    def surf(x, y):
        return ndimage.map_coordinates(Z, [(t32["y1"] - np.asarray(y)) / t32["res"] - 0.5,
                                           (np.asarray(x) - t32["x0"]) / t32["res"] - 0.5], order=3, mode="nearest")
    XX, YY = np.meshgrid(xs, ys)
    E = surf(XX.ravel(), YY.ravel()).reshape(XX.shape)
    h, w = E.shape
    P = np.c_[XX.ravel(), E.ravel(), -YY.ravel()].astype(np.float32)
    rr = np.arange(h - 1)[:, None] * w + np.arange(w - 1)[None, :]
    I = np.c_[rr.ravel(), (rr + w).ravel(), (rr + 1).ravel(), (rr + 1).ravel(), (rr + w).ravel(), (rr + w + 1).ravel()]
    I = I.astype(np.uint32)
    gy, gx = np.gradient(E, RES3)
    slope = (np.hypot(gx, gy).ravel() * 100)[I].mean(1)
    N = normals(P, I.ravel())
    meshes = []                                       # plain-colour meshes (the Godot viewer ignores vertex colours)
    for name, lo, hi, rgb in (("terrain_flat", -1, 8, [0.80, 0.66, 0.48]), ("terrain_slope", 8, 25, [0.74, 0.56, 0.40]),
                              ("terrain_steep", 25, 1e9, [0.62, 0.44, 0.32])):
        tri = I[(slope > lo) & (slope <= hi)]
        if len(tri):
            u, inv = np.unique(tri.ravel(), return_inverse=True)
            meshes.append((name, P[u], N[u], None, inv.astype(np.uint32), rgb + [1]))

    def ribbons(segs, width, lift):
        Ps, Is = [], []
        for p, q in segs:
            Ls = float(np.hypot(*(q - p)))
            if Ls < 0.5:
                continue
            n = max(2, int(np.ceil(Ls / STEP)) + 1)
            pts = p + (q - p) * np.linspace(0, 1, n)[:, None]
            dd = (q - p) / Ls
            off = np.array([-dd[1], dd[0]]) * width / 2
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
    ly = d["layers"]
    for name, key, rgba, wd, lift in (("streets_local", "base", [0.18, 0.18, 0.2, 1], 6.0, LIFT),
                                      ("streets_main", "art", [0.08, 0.08, 0.09, 1], 10.0, LIFT + 0.05),
                                      ("streets_connectors", "con", [0.0, 0.55, 0.65, 1], 6.0, LIFT + 0.1),
                                      ("streets_H1", "h1", [0.95, 0.45, 0.10, 1], 6.0, LIFT + 0.15),
                                      ("streets_H2_switchbacks", "h2", [0.88, 0.09, 0.60, 1], 6.0, LIFT + 0.15),
                                      ("stairs_ramps_H2", "ped", [0.06, 0.65, 0.48, 1], 3.0, LIFT + 0.2)):
        S_ = ly.get(key, [])
        if len(S_):
            Pr, Nr, _, Ir = ribbons(S_, wd, lift)
            meshes.append((name, Pr, Nr, None, Ir, rgba))
    od = OUT3D / f"petra_m21_{a.model}_s1"
    _guard_out(od)
    od.mkdir(parents=True, exist_ok=True)
    glb(meshes, od / "scene.glb")
    allS = ly["base"]
    c = np.asarray(d.get("centre") or [L / 2, L / 2])
    mid = allS.mean(1)
    ln = np.linalg.norm(allS[:, 1] - allS[:, 0], axis=1)
    dc = np.linalg.norm(mid - c, axis=1)
    dc[(ln < 20) | (dc < 150)] = np.inf
    i = int(np.argmin(dc))
    p0 = mid[i]
    dv = allS[i][1] - allS[i][0]
    look = p0 + dv / max(float(np.linalg.norm(dv)), 1e-6) * 60.0
    z0, zl = float(surf([p0[0]], [p0[1]])[0]), float(surf([look[0]], [look[1]])[0])
    view = {"spawn": [float(p0[0]), z0 + 1.7, float(-p0[1])], "look_at": [float(look[0]), zl + 1.7, float(-look[1])],
            "extent": L, "source": f"Petra {a.model} seed 1"}
    (od / "viewer.json").write_text(json.dumps(view))
    print(od / "scene.glb", f"{(od / 'scene.glb').stat().st_size / 1e6:.0f} MB")
    return 0


def stage_shot(a) -> int:
    from m20_kaist_wholetown import GODOT
    od = OUT3D / f"petra_m21_{a.model}_s1"
    L = json.loads((od / "viewer.json").read_text())["extent"]
    cmd = [str(GODOT), "--path", str(ROOT / "godot" / "viewer"), "--", "--glb", str(od / "scene.glb"),
           "--viewer", str(od / "viewer.json"), "--light", "sunset", "--shot", str(od / "shot"), "--extent", f"{L:g}"]
    print(" ".join(cmd), flush=True)
    return subprocess.run(["nice", "-n", "10", *cmd]).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["guard", "osm", "build", "run", "measure", "fig", "glb", "shot"])
    ap.add_argument("--what", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default="m21h")
    ap.add_argument("--dpi", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "guard":
        guard(True)
        return 0
    return {"osm": stage_osm, "build": stage_build, "run": stage_run, "measure": stage_measure, "fig": stage_fig,
            "glb": stage_glb, "shot": stage_shot}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
