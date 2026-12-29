"""M22 E3: control satisfaction and realism of the hierarchical generator (pre-registered evaluation).

Protocol: docs/M22_LOG.md "Hierarchical generator (E3 prep), design and protocol" (5 Dec 2026), the v2 declared grade
measure ("Hierarchical generator v2 fixes", 19 Dec), the added realism measures ("Local-street retraining ... (protocol)",
19 Dec) and "E3 amendment A" (22 Dec 2026, written before this script was run).

Generator: v2 main roads (main_roads.route_mains) + retrained local model TNgL_s0 (checkpoints/m22/TNgL_s0/best.pt,
final) + v2 guarantee pass; arms reported: "retrained" (pass only) and "closure" (retrained + block closure, primary).

Towns: the 26 M20 train-H towns + the first 24 E1 primary towns in sha256(id) order (protocol); + the 21 M20 train-flat
towns of the frozen E2 set (amendment A: flat band of rule F1, reported separately). Seeds 1, 2. E0's 2,048 m crop.
Training-side towns only (m22_hier.guard_train); nothing sealed or held out.

Generation settings (one control changed at a time from the default; job = town x seed x setting):
    base          max drive grade 12 %, stairs allowed (max path 35 %), guarantee drivable, built-up density (GHSL),
                  default start (densest built cell), connect_to = real main roads crossing the crop border (flagged),
                  region = whole crop. Pass variants on the same local stage: default / stairs_off / path20 / guar_off.
    g8, g16       max drive grade 8 % / 16 %
    dens_half     painted density = 0.5 x built share       dens_double  min(1, 2 x built share)
    dens_split    west half min(1, 2 x share), east half 0.5 x share
    start_moved   start = default start mirrored through the crop centre (clipped to [200, 1848] m), moved to the
                  nearest routable land (non-water) cell
    region_hex    region = regular hexagon, circumradius 850 m, centred on the crop centre; density 0 outside;
                  connect_to projected onto the hexagon border (24 m inside); routers restricted to the hexagon
    connect_mid   connect_to = the four crop-side midpoints (8 m inside the border)
    walking       mode="walking" (docs/M22_LOG.md "Walking-town setting", 22 Dec): guide steep penalty at the path cap
                  (35 %), m22_hier.guarantee_walking, block closure on foot; cars guaranteed on the mains only
    rep           = base, seed 1, ten towns: same-seed identity check

    python scripts/m22_e3.py list | pending | run JOB | done JOB | summarize     (m22 runner contract)
    python scripts/m22_e3.py figures                                            3:2 figures (after summarize)
Result outputs/m22/e3/results/<job>.json.gz (atomic).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

OUT = Path(os.environ.get("E3_OUT", ROOT / "outputs" / "m22" / "e3"))
RES_DIR = OUT / "results"
CKPT = os.environ.get("E3_CKPT", "checkpoints/m22/TNgL_s0/best.pt")
L = 2048.0
SEEDS = (1, 2)
SETTINGS = {
    "base": {}, "g8": {"grade": 8}, "g16": {"grade": 16},
    "dens_half": {"dens": "half"}, "dens_double": {"dens": "double"}, "dens_split": {"dens": "split"},
    "start_moved": {"start": "mirror"}, "region_hex": {"region": "hex"}, "connect_mid": {"connect": "mid"},
    "walking": {"walking": True},
    "rep": {},
    # street-shape controls test (docs/M22_LOG.md "Street-shape controls", 25 Dec 2026): base + the three controls at
    # the frozen settings; run by scripts/m22_shape.py into its own output folder, not part of the E3 job list
    "shape": {"shape": True},
}
SHAPE_FROZEN = json.loads(os.environ.get("E3_SHAPE", "{}"))     # set by scripts/m22_shape.py from the log's frozen values
PASS_VARIANTS = {"default": dict(stairs=True, max_path=0.35, guarantee=True),
                 "stairs_off": dict(stairs=False, max_path=0.35, guarantee=True),
                 "path20": dict(stairs=True, max_path=0.20, guarantee=True),
                 "guar_off": dict(stairs=True, max_path=0.35, guarantee=False)}
HEX_R = 850.0
ON_NET_M = 1.0          # a terminal is on the network if a network edge passes within 1 m of its snapped cell centre
OUT_TOL_M = 1.0         # region: length of edges farther than 1 m outside the polygon must be 0


# ---------------------------------------------------------------- towns
def towns() -> dict:
    """{id: set} in run order: protocol 50 (26 train-H, 24 E1 primary first in sha256 order), then 21 flat."""
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    ids = [l.strip() for l in (ROOT / "configs" / "m22_e2_e1_ids.txt").read_text().splitlines()
           if l.strip() and not l.startswith("#")]
    e1 = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:24]
    out = {t["id"]: "M20H" for t in T if t["set"] == "M20H"}
    out.update({i: "E1" for i in e1})
    out.update({t["id"]: "M20F" for t in T if t["set"] == "M20F"})
    assert len(out) == 71, len(out)
    return out


def rep_towns():
    T = towns()
    return [t for t in T if T[t] == "M20H"][:5] + [t for t in T if T[t] == "E1"][:5]


def jobs():
    T = list(towns())
    J = [f"{t}__s{s}__base" for t in T for s in SEEDS]
    J += [f"{t}__s{s}__{k}" for k in SETTINGS if k not in ("base", "rep", "shape") for t in T for s in SEEDS]
    J += [f"{t}__s1__rep" for t in rep_towns()]
    return J


def parse(job):
    t, s, k = job.split("__")
    return t, int(s[1:]), k


def result_file(job):
    return RES_DIR / f"{job}.json.gz"


def valid(f):
    try:
        json.loads(gzip.decompress(f.read_bytes()))
        return True
    except Exception:
        return False


def md5(p):
    return hashlib.md5((ROOT / p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- helpers
def hexagon():
    import shapely
    a = np.deg2rad(np.arange(6) * 60.0)
    return shapely.Polygon(np.c_[L / 2 + HEX_R * np.cos(a), L / 2 + HEX_R * np.sin(a)])


def grid_xy(n, res, off=0.0):
    """cell-centre x (columns) and y (rows, row 0 north) of an n x n grid over [off, off + n res] in crop metres."""
    x = off + (np.arange(n) + 0.5) * res
    y = off + n * res - (np.arange(n) + 0.5) * res
    return np.meshgrid(x, y)


def paint(d, X, mode):
    if mode == "half":
        return 0.5 * d
    if mode == "double":
        return np.minimum(1.0, 2.0 * d)
    if mode == "split":
        return np.where(X < L / 2, np.minimum(1.0, 2.0 * d), 0.5 * d)
    return d


def pieces(N, E, step):
    """Sub-pieces (<= step m) of every edge: (P, Q) arrays."""
    N, E = np.asarray(N, float).reshape(-1, 2), np.asarray(E, int).reshape(-1, 2)
    if not len(E):
        return np.zeros((0, 2)), np.zeros((0, 2))
    A, B = N[E[:, 0]], N[E[:, 1]]
    n = np.maximum(1, np.ceil(np.hypot(*(B - A).T) / step).astype(int))
    k = np.repeat(np.arange(len(E)), n)
    j = np.concatenate([np.arange(m) for m in n])
    t0, t1 = (j / n[k])[:, None], ((j + 1) / n[k])[:, None]
    return A[k] + t0 * (B[k] - A[k]), A[k] + t1 * (B[k] - A[k])


def grade_dist(N, E, z8, Cpoly, ox, oy) -> dict:
    """Street-grade distribution: 8 m pieces, declared measure, length-weighted, pieces with midpoint in C."""
    import shapely
    from urbanmorph.graphs.main_roads import seg_grades
    P, Q = pieces(N, E, 8.0)
    if not len(P):
        return {"grade_share_over_12": np.nan, "grade_share_over_20": np.nan, "grade_median": np.nan}
    M = (P + Q) / 2 + [ox, oy]
    k = shapely.contains_xy(Cpoly, M[:, 0], M[:, 1])
    P, Q = P[k], Q[k]
    if not len(P):
        return {"grade_share_over_12": np.nan, "grade_share_over_20": np.nan, "grade_median": np.nan}
    g = seg_grades(z8, P, Q)
    w = np.hypot(*(Q - P).T)
    o = np.argsort(g)
    cw = np.cumsum(w[o])
    return {"grade_share_over_12": float(w[g > 0.12].sum() / w.sum()), "grade_share_over_20": float(w[g > 0.20].sum() / w.sum()),
            "grade_median": float(g[o][np.searchsorted(cw, cw[-1] / 2)])}


def cell_km(N, E):
    """Street km per 256 m cell (8 x 8, row 0 north), 4 m pieces binned by midpoint (crop metres)."""
    P, Q = pieces(N, E, 4.0)
    out = np.zeros((8, 8))
    if not len(P):
        return out
    M = (P + Q) / 2
    ok = (M >= 0).all(1) & (M < L).all(1)
    c = (M[ok, 0] // 256).astype(int)
    r = 7 - (M[ok, 1] // 256).astype(int)
    np.add.at(out, (r, c), np.hypot(*(Q - P)[ok].T) / 1000)
    return out


def block_mean(a, k=32):
    n = a.shape[0] // k
    return a.reshape(n, k, n, k).mean((1, 3))


def spearman(a, b):
    from scipy.stats import spearmanr
    if len(a) < 4 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def land_in(F, poly, ox, oy) -> float:
    import shapely
    H_, W_ = F.z.shape
    X = F.x0 + (np.arange(W_) + 0.5) * F.r
    Y = F.y1 - (np.arange(H_) + 0.5) * F.r
    XX, YY = np.meshgrid(X, Y)
    inside = shapely.contains_xy(poly, XX, YY)
    return float((F.unit & F.land & inside).sum() * F.r ** 2 / 1e6)


def dist_to_net(N, E, pts):
    import shapely
    if not len(E) or not len(pts):
        return [float("inf")] * len(pts)
    u = shapely.MultiLineString(list(np.asarray(N)[np.asarray(E)]))
    return [float(shapely.distance(shapely.Point(p), u)) for p in np.atleast_2d(pts)]


def install_region_router(allowed):
    """Region control inside m22_hier.guarantee / block_closure (they build their own main_roads.Router): while installed,
    main_roads.Router defaults to `allowed`; install_region_router(None) restores the original class."""
    import urbanmorph.graphs.main_roads as MR
    base = getattr(MR.Router, "_e3_base", MR.Router)
    if allowed is None:
        MR.Router = base
        return

    class RR(base):
        _e3_base = base

        def __init__(self, z, water, max_grade, factor=None, allowed=None):
            super().__init__(z, water, max_grade, factor, allowed=ALLOWED if allowed is None else allowed)
    ALLOWED = allowed
    MR.Router = RR


# ---------------------------------------------------------------- one job
def arm_record(N, E, C, z8, cap, max_path, given_n, mains_xy_terms, start_xy, ct_xy, ct_reached, hexc, Cpoly, F, land,
               ox, oy, dens_cells, land_cells, keep_graph=True) -> dict:
    """Controls and realism of one graph (crop metres)."""
    import shapely
    import m22_e0_diagnosis as E0
    import m22_hier as H
    N, E, C = np.asarray(N, float).reshape(-1, 2), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
    g = H.edge_grades(N, E, z8) if len(E) else np.zeros(0)
    Ln = np.hypot(*(N[E[:, 0]] - N[E[:, 1]]).T) if len(E) else np.zeros(0)
    drv = C != 3
    main = np.isin(C, (0, 1))
    lab, npc = H.components(N, E[drv]) if drv.any() else (np.zeros(len(N), int), 0)
    if drv.any():
        dl = lab[E[drv, 0]]
        main_labs = set(lab[E[drv & main].ravel()].tolist()) if (drv & main).any() else set()
        no_main = len(set(dl.tolist()) - main_labs)
        no_main_km = float(Ln[drv][~np.isin(dl, list(main_labs))].sum() / 1000)
    else:
        no_main, no_main_km = 0, 0.0
    if len(E):
        lab_all, _ = H.components(N, E)
        la = lab_all[E[:, 0]]
        ml = set(lab_all[E[main].ravel()].tolist()) if main.any() else set()
        foot_no_main, foot_no_main_km = len(set(la.tolist()) - ml), float(Ln[~np.isin(la, list(ml))].sum() / 1000)
    else:
        foot_no_main, foot_no_main_km = 0, 0.0
    ctl = {"pieces_without_main_on_foot": int(foot_no_main), "km_without_main_on_foot": foot_no_main_km,
           "drivable_edges_over_cap": int(((g > cap) & drv).sum()), "drivable_km_over_cap": float(Ln[(g > cap) & drv].sum() / 1000),
           "mains_over_cap": int(((g > cap) & main).sum()), "drivable_max_grade": float(g[drv].max()) if drv.any() else 0.0,
           "path_edges": int((~drv).sum()), "path_km": float(Ln[~drv].sum() / 1000),
           "paths_over_max_path": int(((g > max_path) & ~drv).sum()), "path_max_grade": float(g[~drv].max()) if (~drv).any() else 0.0,
           "drivable_pieces": int(npc), "drivable_components_without_main": int(no_main), "drivable_km_without_main": no_main_km,
           "km_total": float(Ln.sum() / 1000), "drivable_km": float(Ln[drv].sum() / 1000)}
    netE = E
    ctl["start_dist_m"] = dist_to_net(N, netE, start_xy)[0] if start_xy is not None else None
    dct = dist_to_net(N, netE, ct_xy) if len(ct_xy) else []
    ctl["connect_to_n"] = len(ct_xy)
    ctl["connect_to_reached_by_router"] = int(np.sum(ct_reached)) if len(ct_xy) else 0
    ctl["connect_to_on_net"] = int(sum(1 for d, r in zip(dct, ct_reached) if r and d <= ON_NET_M))
    ctl["connect_to_dists_m"] = dct
    if hexc is not None and len(E):
        segs = shapely.linestrings(N[E])
        out = shapely.length(shapely.difference(segs, hexc.buffer(OUT_TOL_M)))
        ctl["outside_region_m"] = float(out.sum())
        ctl["outside_region_edges"] = int((out > 1e-6).sum())
    Nd = N + [ox, oy]
    gen = {**E0.measure(Nd, E, C, Cpoly, F, land), **H.added_measures(Nd, E, C, Cpoly, land),
           **grade_dist(N, E, z8, Cpoly, ox, oy), **H.shape_measures(Nd, E, C, Cpoly, land)}
    km_c = cell_km(N, E)
    gen["density_spearman"] = spearman(dens_cells[land_cells], km_c[land_cells])
    gen["km_west"], gen["km_east"] = float(km_c[:, :4].sum()), float(km_c[:, 4:].sum())
    rec = {"controls": ctl, "gen": gen, "cell_km": km_c.round(4).tolist()}
    if keep_graph:
        rec["graph"] = {"nodes": N.round(3).tolist(), "edges": E.tolist(), "cls": C.tolist()}
    return rec


def run(job):
    import shapely
    import shapely.affinity
    import torch
    from scipy import ndimage
    import m22_e0_diagnosis as E0
    import m22_hier as H
    import urbanmorph.graphs.main_roads as MR
    from m22_road_classes import Field
    from urbanmorph.experiments.graph_io import graph_to_json
    sid, seed, setting = parse(job)
    f = result_file(job)
    if f.exists() and valid(f):
        print(job, "done (cached)")
        return 0
    T = towns()
    assert sid in T, sid
    H.guard_train(sid)
    S = SETTINGS[setting]
    cap = S.get("grade", 12) / 100
    if S.get("shape"):
        assert SHAPE_FROZEN.get("max_bend"), "shape setting needs E3_SHAPE (scripts/m22_shape.py)"
        H.SHAPE.update(SHAPE_FROZEN)
    if S.get("shape_cfg") is not None:                   # all-pairs factorial (scripts/m22_factorial.py)
        H.SHAPE.update(S["shape_cfg"])
    t0 = time.time()
    real, site, dom, (ox, oy) = H.crop_inputs(sid)
    z8, w8 = MR.grid_from_domain(dom["elev"], dom["water"], L)
    n8, n4 = z8.shape[0], dom["elev"].shape[0]
    X8, Y8 = grid_xy(n8, 8.0)
    X4, Y4 = grid_xy(n4, 4.0, -256.0)
    dens0 = H.density_grid(real, ox, oy, n8)
    built0 = H.built_domain(real, ox, oy, n4)
    dens = paint(dens0, X8, S.get("dens"))
    built = paint(built0, X4, S.get("dens")).astype(np.float32)
    hexc, allowed = None, None
    if S.get("region") == "hex":
        hexc = hexagon()
        allowed = shapely.contains_xy(hexc.buffer(-8.0), X8, Y8)
        dens = np.where(shapely.contains_xy(hexc, X8, Y8), dens, 0.0)
        built = np.where(shapely.contains_xy(hexc, X4, Y4), built, 0.0).astype(np.float32)
    ct = H.border_crossings(real, ox, oy)
    ct_source = "real main roads crossing the crop border (flagged; the only use of the real network as an input)"
    if S.get("connect") == "mid":
        ct = np.array([[L / 2, 8.0], [L - 8.0, L / 2], [L / 2, L - 8.0], [8.0, L / 2]])
        ct_source = "the four crop-side midpoints, 8 m inside (E3 amendment A)"
    if hexc is not None and len(ct):
        b = hexc.exterior
        q = []
        for p in ct:
            pp = np.asarray(shapely.line_interpolate_point(b, shapely.line_locate_point(b, shapely.Point(p))).coords[0])
            v = np.array([L / 2, L / 2]) - pp
            pp = pp + 24.0 * v / np.hypot(*v)
            if all(np.hypot(*(pp - r)) > 100 for r in q):
                q.append(pp)
        ct = np.array(q).reshape(-1, 2)
        ct_source += "; projected onto the hexagon border, 24 m inside"
    P = MR.MainParams(max_drive_grade=cap, **S.get("main_params", {}))   # main_params: ours' equal tuning (amendment H)
    start = None
    if S.get("start") == "mirror":
        tg, _ = MR.built_targets(dens, np.ones_like(dens, bool), P)
        d0 = MR._xy(tg[:1], n8)[0] if len(tg) else np.array([L / 2, L / 2])
        start = np.clip(L - d0, 200.0, L - 200.0)
        Rl = MR.Router(z8, w8, cap, allowed=allowed)           # moved start on land: nearest routable non-water cell
        rr, cc = np.nonzero(Rl.routable & ~w8)
        if len(rr):
            xy = MR._xy(np.c_[rr, cc], n8)
            start = xy[int(np.argmin(np.hypot(*(xy - start).T)))]
        del Rl
    mr = MR.route_mains(z8, w8, dens=dens, region=allowed, start_points=None if start is None else start[None],
                        connect_to=ct, params=P, allowed=allowed)
    anchor = MR.to_road_graph(mr, L)
    if anchor is not None:
        mg = MR.validate(anchor.nodes, anchor.edges, z8, None)
        if (mg > cap).any():
            raise SystemExit(f"{job}: validator: {(mg > cap).sum()} main edges over the cap (max {mg.max():.4f})")
    Rs = MR.Router(z8, w8, cap, allowed=allowed)
    snapped = np.array([Rs.cells_xy([Rs.snap(p)])[0] for p in mr.terminals]).reshape(-1, 2)
    kinds = list(mr.kinds)
    i_start = kinds.index("start")
    ict = [i for i, k in enumerate(kinds) if k == "connect_to"]
    del Rs
    t1 = time.time()
    dsm = ndimage.gaussian_filter(dens.astype(float), 100 / 8.0, mode="nearest")
    walking = bool(S.get("walking"))
    guide = {"z": z8, "dens": dsm, "cap": 0.35 if walking else cap}
    H.MODEL = CKPT
    sm = H.local_sampler(sid, seed, {**dom, "built": built}, anchor, guide)
    rc = int(os.environ["E3_ROUND_CAP"]) if os.environ.get("E3_ROUND_CAP") else None   # smoke only
    gs = sm.run(seed, rc) if rc is not None else sm.run(seed)
    t2 = time.time()
    gj = graph_to_json(gs[0])
    N = np.asarray(gj["nodes"], float).reshape(-1, 2)
    Eg = np.asarray(gj["edges"], int).reshape(-1, 2)
    Cg = np.asarray(gj["cls"], int)
    cut0 = 0
    if hexc is not None:                                   # local edges with an end outside the region are removed
        ins = shapely.contains_xy(hexc.buffer(OUT_TOL_M), N[:, 0], N[:, 1])
        k = ins[Eg].all(1) | np.isin(Cg, (0, 1))
        cut0 = int((~k).sum())
        Eg, Cg = Eg[k], Cg[k]
    given = np.isin(Cg, (0, 1))
    install_region_router(allowed)
    F = Field(real["terrain32"])
    C0 = E0.unit_C(real, ox, oy)
    if hexc is not None:
        Cpoly = C0.intersection(shapely.affinity.translate(hexc, ox, oy))
        land = land_in(F, Cpoly, ox, oy)
    else:
        Cpoly, land = C0, E0.land_km2(F, ox, oy)
    dens_cells = block_mean(dens)
    land_cells = block_mean(w8.astype(float)) < 0.5
    if hexc is not None:
        CX, CY = grid_xy(8, 256.0)
        land_cells &= shapely.contains_xy(hexc, CX, CY)
    common = dict(start_xy=snapped[i_start:i_start + 1], ct_xy=snapped[ict], ct_reached=mr.reached[ict], hexc=hexc,
                  Cpoly=Cpoly, F=F, land=land, ox=ox, oy=oy, dens_cells=dens_cells, land_cells=land_cells,
                  mains_xy_terms=None, given_n=int(given.sum()))
    variants = PASS_VARIANTS if setting == "base" else {"default": PASS_VARIANTS["default"]}
    if S.get("variants"):                                # all-pairs factorial: pass-level settings of this generation
        variants = S["variants"]
    if walking:
        variants = {"default": dict(stairs=True, max_path=0.35, guarantee=False, walking=True)}
    out_v = {}
    try:
        for vn, V in variants.items():
            if V.get("walking"):
                Nv, Ev, Cv, _, rep = H.guarantee_walking(N, Eg, Cg, given, cap, V["max_path"], z8, w8,
                                                         anchor=snapped[i_start])
            else:
                Nv, Ev, Cv, _, rep = H.guarantee(N, Eg, Cg, given, cap, V["max_path"], V["stairs"], V["guarantee"], z8, w8,
                                                 anchor=snapped[i_start])
            conn = rep.pop("connectors")
            cut1 = 0
            if hexc is not None:
                ins = shapely.contains_xy(hexc.buffer(OUT_TOL_M), Nv[:, 0], Nv[:, 1])
                k = ins[Ev].all(1) | np.isin(Cv, (0, 1))
                cut1 = int((~k).sum())
                Ev, Cv = Ev[k], Cv[k]
            r_ret = arm_record(Nv, Ev, Cv, z8, cap, V["max_path"], **common)
            r_ret.update(pass_report=rep, connectors=conn, cropped_outside_region=cut0 + cut1)
            if V.get("walking"):
                Nc, Ec, Cc, crep = H.block_closure(Nv, Ev, Cv, V["max_path"], z8, w8, walk=True)
            else:
                Nc, Ec, Cc, crep = H.block_closure(Nv, Ev, Cv, cap, z8, w8)
            cut2 = 0
            if hexc is not None:
                ins = shapely.contains_xy(hexc.buffer(OUT_TOL_M), Nc[:, 0], Nc[:, 1])
                k = ins[Ec].all(1) | np.isin(Cc, (0, 1))
                cut2 = int((~k).sum())
                Ec, Cc = Ec[k], Cc[k]
            brep = None
            if H.SHAPE["min_block"]:                     # street-shape control: minimum block size, after closure
                Ec, Cc, brep = H.open_tiny_blocks(Nc, Ec, Cc)
            r_clo = arm_record(Nc, Ec, Cc, z8, cap, V["max_path"], **common)
            r_clo.update(closure_report=crep, cropped_outside_region=cut0 + cut1 + cut2, blocks_report=brep)
            out_v[vn] = {"settings": V, "retrained": r_ret, "closure": r_clo}
    finally:
        install_region_router(None)
    gr = real["vehicular"]["unit_native"]
    RN, RE, RC = np.asarray(gr.nodes, float), np.asarray(gr.edges, int), np.asarray(gr.edge_class, int)
    rm = {**E0.measure(RN, RE, RC, Cpoly, F, land), **H.added_measures(RN, RE, RC, Cpoly, land),
          **grade_dist(RN - [ox, oy], RE, z8, Cpoly, ox, oy), **H.shape_measures(RN, RE, RC, Cpoly, land)}
    rkm = cell_km(RN - [ox, oy], RE)
    rm["density_spearman"] = spearman(block_mean(dens0)[land_cells], rkm[land_cells])
    rm["km_west"], rm["km_east"] = float(rkm[:, :4].sum()), float(rkm[:, 4:].sum())
    try:
        epoch = int(torch.load(ROOT / CKPT, map_location="cpu", weights_only=False).get("epoch", -1))
    except Exception:
        epoch = None
    rec = {"job": job, "town": sid, "set": T[sid], "seed": seed, "setting": setting, "max_drive_grade": cap,
           "crop_origin": [ox, oy], "model": CKPT, "model_md5": md5(CKPT), "checkpoint_epoch": epoch,
           "code_md5": {p: md5(p) for p in ("scripts/m22_e3.py", "scripts/m22_hier.py", "src/urbanmorph/graphs/main_roads.py")},
           "guide": H.GUIDE, "close": H.CLOSE, "shape": dict(H.SHAPE),
           "start_requested": None if start is None else start.tolist(),
           "start_rule": None if start is None else "default start mirrored through the crop centre, clipped to [200, 1848] m, then the nearest routable land cell", "start_snapped": snapped[i_start].tolist(),
           "connect_to_requested": ct.tolist(), "connect_to_snapped": snapped[ict].tolist(), "connect_to_source": ct_source,
           "region": None if hexc is None else {"kind": "hexagon", "circumradius_m": HEX_R, "centre": [L / 2, L / 2],
                                                "region_land_km2": land},
           "mains": {**mr.info, "terminals_xy": mr.terminals.tolist(), "kinds": kinds, "reached": mr.reached.tolist(),
                     "n_loops": mr.n_loops},
           "dens_cells": dens_cells.round(4).tolist(), "land_cells": land_cells.tolist(), "dens_mode": S.get("dens"),
           "variants": out_v, "real": rm, "real_cell_km": rkm.round(4).tolist(),
           "rounds_used": int(sm._rounds), "round_cap": rc, "mains_s": t1 - t0, "locals_s": t2 - t1, "seconds": time.time() - t0,
           "host": platform.node(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    H.put_jgz(f, rec)
    d = (out_v.get("default") or next(iter(out_v.values())))["closure"]    # factorial jobs name their variants
    print(job, f"{rec['seconds']:.0f} s; mains {mr.info['km']:.1f} km {mr.info['reached']}/{mr.info['terminals']};"
          f" closure junctions/km2 {d['gen'].get('junctions_per_km2', 0):.0f} (real {rm.get('junctions_per_km2', 0):.0f});"
          f" controls {d['controls']}", flush=True)
    return 0


# ---------------------------------------------------------------- summary
def main():
    a = sys.argv[1:]
    if a[0] == "list":
        print("\n".join(jobs()))
    elif a[0] == "pending":
        print("\n".join(j for j in jobs() if not (result_file(j).exists() and valid(result_file(j)))))
    elif a[0] == "done":
        return 0 if valid(result_file(a[1])) else 1
    elif a[0] == "run":
        return run(a[1])
    elif a[0] == "summarize":
        import m22_e3_summary as SM
        return SM.summarize()
    elif a[0] == "figures":
        import m22_e3_summary as SM
        return SM.figures()
    return 0


if __name__ == "__main__":
    sys.exit(main())
