"""M22 hierarchical generator (E3 prep): main roads first, then local streets around them, then the guarantee pass.

Design and the planned E3 evaluation: docs/M22_LOG.md, "Hierarchical generator (E3 prep)" (5 Dec 2026).

    1. mains   src/urbanmorph/graphs/main_roads.py: hand-cost least-cost router under the max drive grade; terminals =
               start points + connect_to + density peaks (GHS-BUILT-S 2020 share); Steiner tree + loops.
    2. locals  the base generator (TNg_s0, M19 A0 sampler: NA-SMC 4 particles, J potentials), with the mains as a given
               graph (GenState.add_given: drawn on the canvas at time -1, growth continues from them) and the class
               head masked to class 2 (classes 0-1 are never generated: mains are given only; class 3 masked, E0).
               No training.
    3. pass    a local edge steeper than max drive grade -> path (class 3) if stairs allowed and <= max path grade,
               else removed; with guarantee drivable, drivable components not touching the mains are removed.

Domain = E0's 2,048 m crop of a training town (scripts/m22_e0_diagnosis.py crop rule). Smoke / development only:
train towns (guarded by m20_trainh_a0.guard for train-H, or the frozen E2 town list); nothing sealed is read.
connect_to (smoke default) = the points where the real town's main roads cross the crop border ("connect to the roads
that enter the area"), the only use of the real network as an input; it is flagged in every record.

    python scripts/m22_hier.py list | run JOB | done JOB | summarize          (m22 runner contract)
    python scripts/m22_hier.py figure TOWN SEED                                 3:2 generated vs real figure
Job id = <town>__s<seed>[__g<max drive grade %>]; result outputs/m22/hier/results/<job>.json.gz (atomic).
Env: HIER_TOWNS (comma list, default the smoke towns), HIER_SEEDS (default 1), HIER_ROUND_CAP (debug cap).
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

OUT = Path(os.environ.get("HIER_OUT", ROOT / "outputs" / "m22" / "hier"))
RES_DIR = OUT / "results"
TOWNS = tuple(os.environ.get("HIER_TOWNS", "UC_3370,UC_1376").split(","))
SEEDS = tuple(int(s) for s in os.environ.get("HIER_SEEDS", "1").split(","))
GRADES = tuple(int(g) for g in os.environ.get("HIER_GRADES", "12").split(","))
LOCAL_MASK = (0, 1, 3)


def jobs():
    return [f"{t}__s{s}__g{g}" for t in TOWNS for s in SEEDS for g in GRADES]


def parse(job):
    t, s, g = job.split("__")
    return t, int(s[1:]), int(g[1:])


def result_file(job):
    return RES_DIR / f"{job}.json.gz"


def valid(f):
    try:
        json.loads(gzip.decompress(f.read_bytes()))
        return True
    except Exception:
        return False


def guard_train(sid):
    """Train-H (m20 guard) or a town of the frozen E2 training set; anything else is refused."""
    from m20_trainh_a0 import guard
    try:
        guard([sid])
        return
    except SystemExit:
        pass
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    if sid not in {t["id"] for t in T}:
        raise SystemExit(f"refused: {sid} is not a training town")
    raise SystemExit(f"{sid}: E1 / flat towns need the E2 loader (not wired in the smoke version)")


# ---------------------------------------------------------------- inputs on the crop
def crop_inputs(sid):
    import m22_e0_diagnosis as E0
    from m20_towns import Paths, TownSite
    from m22_road_classes import load_real
    real = load_real(sid)
    site = TownSite(sid, Paths(scratch=False))
    ox, oy = E0.crop_origin(real)
    dom = E0.crop_domain(site.domain(), site.L, ox, oy)
    return real, site, dom, (ox, oy)


def density_grid(real, ox, oy, n):
    """GHS-BUILT-S share on the 8 m crop grid (row 0 north)."""
    from m22_e2_maincost import built_share
    xs = ox + (np.arange(n) + 0.5) * 8.0
    ys = oy + E0CROP - (np.arange(n) + 0.5) * 8.0
    return built_share(real, xs, ys)


E0CROP = 2048.0


def border_crossings(real, ox, oy):
    """Points (crop metres) where the real main roads (classes 0-1) cross the crop border, merged within 100 m."""
    import shapely
    g = real["vehicular"]["unit_native"]
    N, E, C = np.asarray(g.nodes, float) - [ox, oy], np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    box = shapely.box(0, 0, E0CROP, E0CROP).boundary
    pts = []
    for a, b in E[np.isin(C, (0, 1))]:
        x = shapely.intersection(shapely.linestrings(N[[a, b]]), box)
        if not x.is_empty:
            pts += [np.asarray(q, float) for q in shapely.get_coordinates(x)]
    out = []
    for p in pts:
        if all(np.hypot(*(p - q)) > 100 for q in out):
            out.append(p)
    return np.clip(np.array(out).reshape(-1, 2), 8, E0CROP - 8)


# ---------------------------------------------------------------- the local stage
class MaskClasses:
    """Class head restricted: the classes in LOCAL_MASK get logit -inf at every decoded step."""

    def decode(self, ctx, prev, h, prev_c):
        stop_logit, mix, h, cl, sl = super().decode(ctx, prev, h, prev_c)
        cl = cl.clone()
        cl[..., list(LOCAL_MASK)] = float("-inf")
        return stop_logit, mix, h, cl, sl


def local_sampler(sid, seed, dom, anchor):
    import torch
    torch.set_num_threads(1)
    import m20_devlook as DL
    from m16_kaist_all import AnchoredGlobalNet
    from m16_kaist_campus import AnchoredGlobal  # noqa: F401  (MRO of AnchoredGlobalNet: anchor -> add_given)
    from m19_arms import Arm
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method(DL.METHOD)
    model, names, norm, _ = load_backbone(DL.BB, "cpu")
    over = DL.a0_params("none")
    cfg = net_preset(m.preset, **{**m.overrides, **over})
    S_ = type("S_", (DL.RoundLog, MaskClasses, Arm, AnchoredGlobalNet), {})
    sm = S_(model, {**dom, "site": f"{sid}_{DL.METHOD}_hier"}, E0CROP, names, norm, pots, cfg)
    sm._arm_init("A0", seed)
    sm.anchor = anchor
    sm.voc_log = None
    return sm


# ---------------------------------------------------------------- the guarantee pass
def edge_grades(nodes, edges, dom):
    """Max |dz|/ds over 8 m sub-steps of each edge, bilinear on the router's 8 m terrain (2 x 2 means of the 4 m crop
    terrain over [0, L]): the control is checked on the same terrain the main-road router caps. (On the raw 4 m
    terrain, 42-44 % of the REAL street length of the smoke towns is above 12 %: GLO-30 noise, so not used.)"""
    from scipy import ndimage
    z = dom["z8"] if isinstance(dom, dict) and "z8" in dom else dom
    out = np.zeros(len(edges))
    for k, (a, b) in enumerate(edges):
        P, Q = nodes[a], nodes[b]
        ln = float(np.hypot(*(Q - P)))
        if ln < 1:
            continue
        n = max(1, int(np.ceil(ln / 8)))
        t = np.linspace(0, 1, n + 1)
        X = P[0] + t * (Q[0] - P[0])
        Y = P[1] + t * (Q[1] - P[1])
        r = (E0CROP - Y) / 8 - 0.5
        c = X / 8 - 0.5
        zz = ndimage.map_coordinates(z, [r, c], order=1, mode="nearest")
        out[k] = float(np.max(np.abs(np.diff(zz))) / (ln / n))
    return out


def guarantee(nodes, edges, cls, given_mask, dom, max_drive, max_path, stairs, guarantee_drivable, z8, w8):
    """Steep pass, then grade-capped connectors (drivable streets only), then the connectivity guarantee.
    Returns (nodes, edges, cls, grades, report). given_mask: edges of the main network (never changed)."""
    from urbanmorph.graphs.main_roads import connect_components
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = edge_grades(nodes, edges, dom)
    cls = cls.copy()
    keep = np.ones(len(edges), bool)
    steep = (~given_mask) & (g > max_drive + 1e-9)
    to_path = steep & stairs & (g <= max_path + 1e-9)
    cls[to_path] = 3
    keep[steep & ~to_path] = False
    rep = {"local_edges": int((~given_mask).sum()), "steep_local": int(steep.sum()), "to_path": int(to_path.sum()),
           "removed_steep": int((steep & ~to_path).sum())}
    edges, cls, g, given_mask = edges[keep], cls[keep], g[keep], given_mask[keep]
    drv0 = cls != 3
    n0 = len(nodes)
    nodes, Ed, Cd, conn = connect_components(nodes, edges[drv0], cls[drv0], z8, w8, max_drive)
    k = len(Ed) - int(drv0.sum())
    if k:
        Enew = Ed[-k:]
        edges = np.vstack([edges, Enew])
        cls = np.r_[cls, np.full(k, 2)]
        given_mask = np.r_[given_mask, np.zeros(k, bool)]
        dom_g = edge_grades(nodes, Enew, dom)
        g = np.r_[g, dom_g]
    rep["connectors"] = conn
    keep = np.ones(len(edges), bool)
    if guarantee_drivable:
        drv = keep & (cls != 3)
        E = edges[drv]
        n = len(nodes)
        A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
        _, lab = connected_components(A, directed=False)
        main_lab = set(lab[edges[given_mask].ravel()].tolist())
        off = drv & ~np.isin(lab[edges[:, 0]], list(main_lab))
        keep[off] = False
        rep["removed_disconnected"] = int(off.sum())
    rep["mains_steeper_than_cap_on_8m"] = int((given_mask & (g > max_drive + 1e-9)).sum())
    rep["connectors_steeper_than_cap_on_8m"] = int((g[len(g) - k:] > max_drive + 1e-9).sum()) if k else 0
    return nodes, edges[keep], cls[keep], g[keep], rep


# ---------------------------------------------------------------- one job
def put_jgz(f, obj):
    import m20_devlook as DL
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.part")
    tmp.write_bytes(gzip.compress(json.dumps(obj, default=DL._default).encode(), mtime=0))
    os.replace(tmp, f)


def run(job):
    import m22_e0_diagnosis as E0
    from m22_road_classes import Field
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.graphs.main_roads import MainParams, grid_from_domain, route_mains, to_road_graph
    sid, seed, gp = parse(job)
    f = result_file(job)
    if valid(f) if f.exists() else False:
        print(job, "done (cached)")
        return 0
    guard_train(sid)
    t0 = time.time()
    real, site, dom, (ox, oy) = crop_inputs(sid)
    z8, w8 = grid_from_domain(dom["elev"], dom["water"], E0CROP)
    dens = density_grid(real, ox, oy, z8.shape[0])
    ct = border_crossings(real, ox, oy)
    P = MainParams(max_drive_grade=gp / 100)
    mr = route_mains(z8, w8, dens=dens, connect_to=ct, params=P)
    anchor = to_road_graph(mr, E0CROP)
    t1 = time.time()
    sm = local_sampler(sid, seed, dom, anchor)
    cap = int(os.environ["HIER_ROUND_CAP"]) if os.environ.get("HIER_ROUND_CAP") else None
    gs = sm.run(seed, cap) if cap is not None else sm.run(seed)
    t2 = time.time()
    gj = graph_to_json(gs[0])
    N = np.asarray(gj["nodes"], float).reshape(-1, 2)
    Eg = np.asarray(gj["edges"], int).reshape(-1, 2)
    Cg = np.asarray(gj["cls"], int)
    given = np.isin(Cg, (0, 1))          # classes 0-1 are masked in the local stage: every such edge is a given main
    stairs, max_path = True, 0.35
    N, E2_, C2, g2, rep = guarantee(N, Eg, Cg, given, z8, gp / 100, max_path, stairs, True, z8, w8)
    conn = rep.pop("connectors")
    F = Field(real["terrain32"])
    C, land = E0.unit_C(real, ox, oy), E0.land_km2(F, ox, oy)
    Nd = N + [ox, oy]
    gen = E0.measure(Nd, E2_, C2, C, F, land)
    rm = E0.real_measures(real, ox, oy)
    drv = C2 != 3
    rec = {"job": job, "town": sid, "seed": seed, "max_drive_grade": gp / 100, "max_path_grade": max_path,
           "stairs_allowed": stairs, "guarantee_drivable": True, "crop_origin": [ox, oy],
           "connect_to": ct.tolist(), "connect_to_source": "real main roads crossing the crop border (smoke default)",
           "mains": {**mr.info, "terminals_xy": mr.terminals.tolist(), "kinds": mr.kinds, "reached": mr.reached.tolist(),
                     "lines": [l.tolist() for l in mr.lines], "classes": mr.classes},
           "local_mask": list(LOCAL_MASK), "pass": rep, "connectors": conn,
           "controls": {"drivable_edges_over_cap": int(((g2 > gp / 100 + 1e-9) & drv & ~np.isin(C2, (0, 1))).sum()),
                        "mains_over_cap_on_8m": rep["mains_steeper_than_cap_on_8m"],
                        "paths_over_max_path": int(((g2 > max_path + 1e-9) & ~drv).sum())},
           "gen": gen, "real": rm,
           "graph": {"nodes": N.tolist(), "edges": E2_.tolist(), "cls": C2.tolist()},
           "grade_share_over_12": float(np.mean(g2 > 0.12)) if len(g2) else None,
           "rounds_used": int(sm._rounds), "round_cap": cap, "mains_s": t1 - t0, "locals_s": t2 - t1,
           "seconds": time.time() - t0, "host": platform.node(),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    gr = real["vehicular"]["unit_native"]
    RN = np.asarray(gr.nodes, float) - [ox, oy]
    RE = np.asarray(gr.edges, int)
    inb = ((RN[RE] >= 0) & (RN[RE] <= E0CROP)).all((1, 2))
    rg = edge_grades(RN, RE[inb], z8)
    rl = np.hypot(*(RN[RE[inb, 0]] - RN[RE[inb, 1]]).T)
    rec["real_length_share_over_cap_same_measure"] = float((rl * (rg > gp / 100)).sum() / rl.sum()) if rl.sum() else None
    put_jgz(f, rec)
    print(job, f"{rec['seconds']:.0f} s; mains {mr.info['km']:.1f} km, terminals {mr.info['reached']}/{mr.info['terminals']},"
          f" loops {mr.n_loops}; connectors {conn}; gen junctions/km2 {gen.get('junctions_per_km2', 0):.0f} (real {rm['junctions_per_km2']:.0f}),"
          f" km/km2 {gen.get('km_per_km2', 0):.1f} (real {rm['km_per_km2']:.1f}), dead-end share"
          f" {gen.get('dead_end_link_share', float('nan')):.2f} (real {rm['dead_end_link_share']:.2f}); pass {rep}", flush=True)
    return 0


def summarize():
    import pandas as pd
    rows = []
    for f in sorted(RES_DIR.glob("*.json.gz")):
        r = json.loads(gzip.decompress(f.read_bytes()))
        row = {"job": r["job"], "town": r["town"], "seed": r["seed"], "max_drive_grade": r["max_drive_grade"],
               "mains_km": r["mains"]["km"], "terminals": r["mains"]["terminals"], "unreachable": r["mains"]["unreachable"],
               "loops": r["mains"]["loops"], **{f"ctl_{k}": v for k, v in r["controls"].items()},
               **{f"pass_{k}": v for k, v in r["pass"].items()}, "round_cap": r["round_cap"], "seconds": r["seconds"]}
        for k in ("junctions_per_km2", "dead_end_link_share", "km_per_km2", "share_0", "share_1", "share_2", "share_3"):
            row[f"gen_{k}"], row[f"real_{k}"] = r["gen"].get(k), r["real"].get(k)
        rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "hier_runs.csv", index=False)
    print(D.T.to_string())
    return 0


# ---------------------------------------------------------------- figure
def figure(job, out=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.collections import LineCollection
    r = json.loads(gzip.decompress(result_file(job).read_bytes()))
    sid = r["town"]
    real, site, dom, (ox, oy) = crop_inputs(sid)
    z = np.asarray(dom["elev"], float)[64:576, 64:576]
    hs = LightSource(315, 40).hillshade(z, vert_exag=2, dx=4, dy=4)
    fig, ax = plt.subplots(1, 2, figsize=(12, 8))
    ext = (0, E0CROP, 0, E0CROP)
    N = np.asarray(r["graph"]["nodes"]).reshape(-1, 2)
    E = np.asarray(r["graph"]["edges"], int).reshape(-1, 2)
    Cc = np.asarray(r["graph"]["cls"], int)
    g = real["vehicular"]["unit_native"]
    RN, RE, RC = np.asarray(g.nodes) - [ox, oy], np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    col = {0: "#c0392b", 1: "#c0392b", 2: "#1f4e9c", 3: "#2e8b57"}
    wid = {0: 2.4, 1: 2.4, 2: 0.9, 3: 0.7}
    for a, (n, e, c, title) in zip(ax, ((N, E, Cc, f"Generated (main roads routed, local streets learned), max drive grade "
                                           f"{int(r['max_drive_grade'] * 100)} %"),
                                          (RN, RE, RC, "Real OSM (vehicular classes)"))):
        a.imshow(hs, cmap="gray", extent=ext, origin="upper", alpha=0.9)
        for k in (2, 3, 1, 0):
            m = c == k
            if m.any():
                a.add_collection(LineCollection(n[e[m]], colors=col[k], linewidths=wid[k]))
        a.set_xlim(0, E0CROP)
        a.set_ylim(0, E0CROP)
        a.set_title(title, fontsize=10)
        a.set_xticks([])
        a.set_yticks([])
    T = np.asarray(r["mains"]["terminals_xy"])
    for p, k, ok in zip(T, r["mains"]["kinds"], r["mains"]["reached"]):
        ax[0].plot(*p, marker={"start": "*", "connect_to": "s", "peak": "o"}[k], ms=9 if k == "start" else 6,
                   mfc="#f1c40f" if ok else "white", mec="k")
    from matplotlib.lines import Line2D
    ax[0].legend(handles=[Line2D([], [], color="#c0392b", lw=2.4, label="main roads (major / mid)"),
                          Line2D([], [], color="#1f4e9c", lw=0.9, label="local streets"),
                          Line2D([], [], color="#2e8b57", lw=0.7, label="paths / stairs (over drive grade)"),
                          Line2D([], [], ls="", marker="*", mfc="#f1c40f", mec="k", label="start point"),
                          Line2D([], [], ls="", marker="s", mfc="#f1c40f", mec="k", label="connect_to"),
                          Line2D([], [], ls="", marker="o", mfc="#f1c40f", mec="k", label="density peak")],
                 loc="lower left", fontsize=7, framealpha=0.85)
    gm, rm = r["gen"], r["real"]
    fig.suptitle(f"{sid}, seed {r['seed']}, 2,048 m crop. Junctions/km²: generated {gm['junctions_per_km2']:.0f}, real "
                 f"{rm['junctions_per_km2']:.0f}; street km/km²: {gm['km_per_km2']:.1f} vs {rm['km_per_km2']:.1f}"
                 + (f" (debug round cap {r['round_cap']})" if r.get("round_cap") else ""), fontsize=10)
    fig.tight_layout()
    out = out or OUT / f"hier_{job}.png"
    fig.savefig(out, dpi=150)
    print(out)


def main():
    a = sys.argv[1:]
    if a[0] == "list":
        print("\n".join(jobs()))
    elif a[0] == "done":
        return 0 if valid(result_file(a[1])) else 1
    elif a[0] == "run":
        return run(a[1])
    elif a[0] == "summarize":
        return summarize()
    elif a[0] == "figure":
        figure(a[1])
    return 0


if __name__ == "__main__":
    sys.exit(main())
