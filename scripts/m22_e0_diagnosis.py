"""M22 E0: sampler diagnosis of the pedestrian-type ("minor", class 3) collapse (docs/M22_PLAN.md §2.3, §7, ruling 2).

Development work on train-H only, descriptive, fixed arm list (no arm is selected by a realism score for a claim):

    full        A0 = m20_devlook.a0_sampler's whole-town sampler: TNg_s0, NA-SMC (4 particles), J (delta none)
    no_terrain  A0 with every terrain moment weight off: tm_len = tm_ci = tm_ci_centre = (), tm_steep = 0
    no_deadend  A0 with lam_dead = 0 (lam_island is already 0 in J)
    no_reuse    A0 with junction_reuse_m = 0 (M17 F1 off; degree_prior kept)
    no_smc      the plain anchored sampler: the same network + terrain + J potentials, ONE chain (m14 preset
                na_myopic: method energy, particles 1) instead of NA-SMC's 4 particles; "plain" = no SMC only
    both_fixes  no_deadend and mask_minor together (added 3 Dec after E0, PI's go; follow-up, not in the fixed list)
    mask_minor  A0 with the class head's logit for class 3 set to -inf at every decoded step (a pass-through
                subclass of the sampler's ``decode``; nothing else changes)
Towns UC_1376, UC_3370, DUC_18136, UC_4729 (train-H, guarded as m20_trainh_a0.guard); seeds 1-2 -> 48 jobs.

2,048 m core crop (no domain crop existed in M20 / M21 code; the rule is declared here): a 2048 m square centred on the
unit polygon's centroid (real.pkl ``polygon``: the settlement polygon, or a city's D4d core), snapped to the 4 m grid and
shifted to lie inside the town's [0, L] box; the sampler runs on that square as its whole domain (the town's GLO-30
4 m domain arrays sliced with their 256 m margin, L = 2048, 16 windows, so the D4d round cap is 6000). The measured
unit C = unit polygon ∩ the square, the same for generated and real.

Endpoint per run (pre-declared, §7): pedestrian-type (class 3) length share and three- and four-way junctions per km² of
unit land (FABDEM 32 m cells: unit, land, centre inside the square), on C for both generated and real. Also: km and
km / km² on C, class shares of all 4 classes, dead-end nodes and dead-end link share, the median link length, rounds
used / cap / cap hit, windows started, seconds, peak memory and the graph (crop-local metres; add ``crop.origin`` for
town-domain metres). Definitions as m22_road_classes: lengths = exact edge ∩ C; topology = edges whose midpoint lies
in C, a node whose degree the cut reduced (or within 1 m of C's boundary) is a cut end (never a junction or dead end);
junctions = m22_road_classes.analyse (degree 3-4 by links).

    python scripts/m22_e0_diagnosis.py list | run JOB | done JOB | summarize
Job id = <arm>__<town>__s<seed>; result outputs/m22/e0/results/<job>.json.gz (written last, atomically: the checkpoint;
a killed run leaves nothing and restarts from scratch). One thread (env set before numpy / torch are imported).
``DEBUG_ROUND_CAP=<n>`` (smoke tests only) caps the round loop and writes to outputs/m22/e0/debug/ instead, never a
result. Summary: outputs/m22/e0/e0_runs.csv (per run), e0_summary.csv (per arm: median / IQR over the 8 town x seed
runs; the real towns' values), e0_classes.png (3:2).

Never read: hold-H, study-H, dev-H, the M12 test split, M15 / M17 held-out metros, any ``sealed/`` directory (the
train-H look's sealed/ is not touched; only real.pkl, the site configs and terrain.npz of the four towns are read).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

OUT = ROOT / "outputs" / "m22" / "e0"
RES_DIR, DBG_DIR = OUT / "results", OUT / "debug"
ARMS = ("full", "no_terrain", "no_deadend", "no_reuse", "no_smc", "mask_minor", "both_fixes")
ARM_LABEL = {"full": "Full A0", "no_terrain": "No terrain weights", "no_deadend": "No dead-end penalty",
             "no_reuse": "No junction reuse", "no_smc": "No SMC (one chain)", "mask_minor": "Pedestrian class masked",
             "both_fixes": "No dead-end + class masked"}
ARM_OVER = {"full": {}, "no_terrain": {"tm_len": (), "tm_ci": (), "tm_ci_centre": (), "tm_steep": 0.0},
            "no_deadend": {"lam_dead": 0.0}, "no_reuse": {"junction_reuse_m": 0.0}, "no_smc": {}, "mask_minor": {}, "both_fixes": {"lam_dead": 0.0}}
TOWNS = ("UC_1376", "UC_3370", "DUC_18136", "UC_4729")
SEEDS = (1, 2)
CROP, MARGIN, RES = 2048.0, 256.0, 4.0
MINOR = 3


def jobs() -> list:
    return [f"{a}__{t}__s{s}" for a in ARMS for t in TOWNS for s in SEEDS]


def parse(job: str):
    a, t, s = job.split("__")
    if a not in ARMS or t not in TOWNS or not s.startswith("s") or int(s[1:]) not in SEEDS:
        raise SystemExit(f"unknown job {job}")
    return a, t, int(s[1:])


def debug_cap():
    v = os.environ.get("DEBUG_ROUND_CAP", "")
    return int(v) if v else None


def result_file(job: str, debug: bool = False) -> Path:
    return (DBG_DIR if debug else RES_DIR) / f"{job}.json.gz"


def valid(f: Path) -> bool:
    try:
        r = json.loads(gzip.decompress(f.read_bytes()))
        return bool(r.get("graph_sha256")) and not r.get("debug")
    except Exception:
        return False


def put_jgz(f: Path, obj):
    import m20_devlook as DL
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.part")
    tmp.write_bytes(gzip.compress(json.dumps(obj, default=DL._default).encode(), compresslevel=6, mtime=0))
    os.replace(tmp, f)


# ---------------------------------------------------------------- the crop
def crop_origin(real: dict) -> tuple:
    """SW corner (domain metres) of the 2048 m square on the unit centroid, 4 m grid, inside [0, L]."""
    L, h = float(real["L"]), CROP / 2
    cx, cy = real["polygon"].centroid.coords[0]
    snap = lambda v: RES * round(min(max(v, h), L - h) / RES)
    return snap(cx) - h, snap(cy) - h


def crop_domain(big: dict, L: float, ox: float, oy: float) -> dict:
    """The town's 4 m arrays (row 0 = north, [-256, L + 256]) sliced to [ox - 256, ox + 2048 + 256] x [oy - 256, ...]."""
    r0, c0, n = int((L - oy - CROP) / RES), int(ox / RES), int((CROP + 2 * MARGIN) / RES)
    out = {k: v[r0:r0 + n, c0:c0 + n] for k, v in big.items()}
    assert all(v.shape == (n, n) for v in out.values()), {k: v.shape for k, v in out.items()}
    return out


# ---------------------------------------------------------------- the sampler of one arm
class MaskMinor:
    """mask_minor: class 3's logit -> -inf at every decoded step (the proposal never draws it); pass-through else."""

    def decode(self, ctx, prev, h, prev_c):
        stop_logit, mix, h, cl, sl = super().decode(ctx, prev, h, prev_c)
        assert cl.shape[-1] == 4, cl.shape
        cl = cl.clone()
        cl[..., MINOR] = float("-inf")
        return stop_logit, mix, h, cl, sl


def arm_sampler(arm: str, sid: str, seed: int, real: dict):
    """m20_devlook.a0_sampler on the 2048 m crop, with the arm's configuration (no file is modified)."""
    import torch
    torch.set_num_threads(1)
    import m20_devlook as DL
    from m16_kaist_all import AnchoredGlobalNet
    from m19_arms import Arm
    from m20_towns import Paths, TownSite
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method(DL.METHOD)
    model, names, norm, _ = load_backbone(DL.BB, "cpu")
    over = {**DL.a0_params("none"), **ARM_OVER[arm]}
    cfg = net_preset("na_myopic" if arm == "no_smc" else m.preset, **{**m.overrides, **over})
    site = TownSite(sid, Paths(scratch=False))
    ox, oy = crop_origin(real)
    dom = crop_domain(site.domain(), site.L, ox, oy)
    bases = (DL.RoundLog,) + ((MaskMinor,) if arm in ("mask_minor", "both_fixes") else ()) + (Arm, AnchoredGlobalNet)
    S_ = type("S_", bases, {})
    sm = S_(model, {**dom, "site": f"{site.cfg['id']}_{DL.METHOD}"}, CROP, names, norm, pots, cfg)
    sm.anchor = None
    sm._arm_init("A0", seed)
    sm.voc_log = None
    return sm, over, (ox, oy)


# ---------------------------------------------------------------- measures on C (generated and real alike)
def unit_C(real: dict, ox: float, oy: float):
    import shapely
    return real["polygon"].intersection(shapely.box(ox, oy, ox + CROP, oy + CROP))


def land_km2(F, ox, oy) -> float:
    import numpy as np
    H, W = F.z.shape
    X = F.x0 + (np.arange(W) + 0.5) * F.r
    Y = F.y1 - (np.arange(H) + 0.5) * F.r
    inside = ((Y >= oy) & (Y <= oy + CROP))[:, None] & ((X >= ox) & (X <= ox + CROP))[None, :]
    return float((F.unit & F.land & inside).sum() * F.r ** 2 / 1e6)


def measure(nodes, edges, cls, C, F, land) -> dict:
    import numpy as np
    import shapely
    from m22_road_classes import analyse
    nodes, edges, cls = np.asarray(nodes, float).reshape(-1, 2), np.asarray(edges, int).reshape(-1, 2), np.asarray(cls, int)
    out = {"land_km2": land}
    if not len(edges):
        return out | {"km": 0.0, "km_per_km2": 0.0, **{f"share_{k}": np.nan for k in range(4)}, "junctions": 0,
                      "junctions_per_km2": 0.0, "dead_end_nodes": 0, "dead_end_link_share": np.nan, "links": 0}
    seg = shapely.linestrings(nodes[edges])
    ln = shapely.length(shapely.intersection(seg, C))
    kc = np.bincount(cls, weights=ln, minlength=4)[:4] / 1000
    mid = nodes[edges].mean(1)
    keep = shapely.contains_xy(C, mid[:, 0], mid[:, 1])
    E = edges[keep]
    deg0 = np.bincount(edges.ravel(), minlength=len(nodes))
    deg1 = np.bincount(E.ravel(), minlength=len(nodes))
    used = np.flatnonzero(deg1 > 0)
    near = used[shapely.distance(shapely.points(nodes[used]), C.boundary) < 1.0] if len(used) else used
    cut = set(np.flatnonzero((deg1 > 0) & (deg1 < deg0)).tolist()) | set(near.tolist())
    rows, junc = analyse(nodes, E, cls[keep], cut, F, functional=False)
    dead = int(sum(1 for v in used if deg1[v] == 1 and v not in cut))
    km = float(kc.sum())
    lens = lambda c: [r["len"] for r in rows if c is None or r["cls"] == c]
    out.update(km=km, km_per_km2=km / land if land else np.nan, junctions=len(junc),
               junctions_per_km2=len(junc) / land if land else np.nan, dead_end_nodes=dead,
               dead_end_link_share=float(np.mean([r["dead_end"] for r in rows])) if rows else np.nan, links=len(rows),
               link_med_m=float(np.median(lens(None))) if rows else np.nan,
               link_med_m_minor=float(np.median(lens(MINOR))) if lens(MINOR) else np.nan)
    out.update({f"km_{k}": float(kc[k]) for k in range(4)})
    out.update({f"share_{k}": float(kc[k] / km) if km > 0 else np.nan for k in range(4)})
    return out


def real_measures(real, ox, oy) -> dict:
    from m22_road_classes import Field
    F = Field(real["terrain32"])
    g = real["vehicular"]["unit_native"]
    return measure(g.nodes, g.edges, g.edge_class, unit_C(real, ox, oy), F, land_km2(F, ox, oy))


# ---------------------------------------------------------------- one job
def run(job: str) -> int:
    import numpy as np
    arm, sid, seed = parse(job)
    cap = debug_cap()
    f = result_file(job, debug=cap is not None)
    if cap is None and valid(f):
        print(job, "done (cached)")
        return 0
    import m20_devlook as DL
    from m20_trainh_a0 import guard
    from m22_road_classes import Field, load_real
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.graphs.tc_global import round_cap
    guard([sid])
    t0, c0 = time.time(), time.process_time()
    real = load_real(sid)
    sm, over, (ox, oy) = arm_sampler(arm, sid, seed, real)
    t1 = time.time()
    gs = sm.run(seed, cap) if cap is not None else sm.run(seed)
    t_run = time.time() - t1
    gj = graph_to_json(gs[0])
    S = sm.states[0]
    nodes = np.asarray(gj["nodes"], float).reshape(-1, 2) + [ox, oy]          # crop -> town-domain metres
    F = Field(real["terrain32"])
    C, land = unit_C(real, ox, oy), land_km2(F, ox, oy)
    cfg = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(sm.cfg).items()}
    rec = {"job": job, "arm": arm, "arm_label": ARM_LABEL[arm], "town": sid, "seed": seed, "backbone": DL.BB,
           "method": "na_myopic (one chain)" if arm == "no_smc" else DL.METHOD,
           "overrides": {k: (list(v) if isinstance(v, tuple) else v) for k, v in over.items()}, "cfg": cfg,
           "class_mask": [MINOR] if arm in ("mask_minor", "both_fixes") else [],
           "crop": {"origin": [ox, oy], "side_m": CROP, "town_L": real["L"],
                    "rule": "2048 m square on the unit polygon centroid, 4 m grid, inside [0, L]"},
           "unit_C_km2": C.area / 1e6, "gen": measure(nodes, gj["edges"], gj["cls"], C, F, land),
           "real": real_measures(real, ox, oy),
           "minor_edges_generated": int(sum(c == MINOR for c in gj["cls"])),
           "graph": gj, "graph_sha256": DL.sha_json(gj), "graph_frame": "crop-local metres (+ crop.origin = domain)",
           "max_rounds": cap if cap is not None else round_cap(len(sm.windows)), "rounds_used": int(sm._rounds),
           "round_cap_hit": bool(not all(x.done for x in S)), "windows": len(sm.windows),
           "particles": len(S), "nodes": len(gj["nodes"]), "edges": len(gj["edges"]),
           "km_domain": float(np.hypot(*(gs[0].nodes[gs[0].edges[:, 0]] - gs[0].nodes[gs[0].edges[:, 1]]).T).sum() / 1000)
           if len(gs[0].edges) else 0.0,
           "forward_passes": int(sm.n_fwd), "stats": [DL._num(dict(x)) for x in sm.stats], "mech": dict(sm.mech),
           "seconds": time.time() - t0, "run_s": t_run, "setup_s": t1 - t0, "cpu_s": time.process_time() - c0,
           "maxrss_mb": DL.maxrss_mb(), "torch_threads": 1, "host": platform.node(), "debug": cap is not None,
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["windows_started"] = int(max(((s.win_ncomp > 0).sum() for s in S), default=0))
    put_jgz(f, rec)
    g, r = rec["gen"], rec["real"]
    print(job, f"{rec['seconds']:.0f} s, rounds {rec['rounds_used']}/{rec['max_rounds']}, gen km {g.get('km', 0):.1f} "
          f"minor {g.get('share_3', float('nan')):.3f} (real {r.get('share_3', float('nan')):.3f}), junctions/km2 "
          f"{g.get('junctions_per_km2', float('nan')):.0f} (real {r.get('junctions_per_km2', float('nan')):.0f}), "
          f"{rec['maxrss_mb']:.0f} MB{' [DEBUG]' if cap is not None else ''}", flush=True)
    return 0


# ---------------------------------------------------------------- summary
KEYS = ("share_3", "junctions_per_km2", "km_per_km2", "share_0", "share_1", "share_2", "dead_end_link_share",
        "link_med_m")


def summarize() -> int:
    import numpy as np
    import pandas as pd
    rows = []
    for j in jobs():
        f = result_file(j)
        if not valid(f):
            continue
        r = json.loads(gzip.decompress(f.read_bytes()))
        rows.append({"arm": r["arm"], "town": r["town"], "seed": r["seed"], "seconds": r["seconds"],
                     "rounds_used": r["rounds_used"], "max_rounds": r["max_rounds"], "round_cap_hit": r["round_cap_hit"],
                     "maxrss_mb": r["maxrss_mb"], "gen_km": r["gen"].get("km"),
                     "gen_dead_end_nodes": r["gen"].get("dead_end_nodes"), "land_km2": r["gen"]["land_km2"],
                     **{f"gen_{k}": r["gen"].get(k) for k in KEYS}, **{f"real_{k}": r["real"].get(k) for k in KEYS}})
    if not rows:
        print("no results")
        return 1
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "e0_runs.csv", index=False)
    R = D.drop_duplicates("town").set_index("town")                         # real: one value per town
    out = []
    for a in ARMS:
        x = D[D.arm == a]
        rec = {"arm": a, "label": ARM_LABEL[a], "runs": len(x), "cap_hits": int(x.round_cap_hit.sum()) if len(x) else 0,
               "seconds_median": x.seconds.median(), "maxrss_mb_max": x.maxrss_mb.max()}
        for k in KEYS:
            q = np.nanpercentile(x[f"gen_{k}"].astype(float), [25, 50, 75]) if len(x) else [np.nan] * 3
            rec.update({f"{k}_median": q[1], f"{k}_q25": q[0], f"{k}_q75": q[2]})
        out.append(rec)
    real = {"arm": "real", "label": "Real (4 towns, same crop)", "runs": len(R)}
    for k in KEYS:
        q = np.nanpercentile(R[f"real_{k}"].astype(float), [25, 50, 75])
        real.update({f"{k}_median": q[1], f"{k}_q25": q[0], f"{k}_q75": q[2]})
    S = pd.DataFrame(out + [real])
    S.to_csv(OUT / "e0_summary.csv", index=False)
    print(S[["arm", "runs", "cap_hits", "share_3_median", "junctions_per_km2_median", "km_per_km2_median",
             "seconds_median"]].to_string(index=False))
    figure(D, real)
    return 0


def figure(D, real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    ink, mark, ref = "#1d1d1f", "#3a6ea5", "#b8502a"
    fig, axs = plt.subplots(1, 2, figsize=(12, 8), dpi=150)
    panels = (("share_3", 100, "Pedestrian-type share of street length (%)", False),
              ("junctions_per_km2", 1, "3- and 4-way junctions per km² of unit land", True))
    rng = np.random.default_rng(0)
    for ax, (k, mul, title, logy) in zip(axs, panels):
        for i, a in enumerate(ARMS):
            v = D.loc[D.arm == a, f"gen_{k}"].astype(float).to_numpy() * mul
            if not len(v):
                continue
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=28, color=mark, alpha=0.55, lw=0, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [np.nanmedian(v)] * 2, color=ink, lw=2.2, solid_capstyle="round", zorder=4)
        rv = real[f"{k}_median"] * mul
        ax.axhline(rv, color=ref, lw=1.5, ls="--", zorder=2)
        ax.text(len(ARMS) - 0.5, rv, f"real median {rv:.1f}", color=ref, ha="right", va="bottom", fontsize=9)
        if logy:
            ax.set_yscale("log")
        ax.set_xticks(range(len(ARMS)), [ARM_LABEL[a] for a in ARMS], rotation=30, ha="right", fontsize=9)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
        ax.grid(axis="y", color="#e4e4e4", lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("E0: which sampler part drives the pedestrian-type collapse? (train-H, 4 towns × 2 seeds, 2,048 m crops;"
                 " dots = runs, bar = median)", fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "e0_classes.png")
    plt.close(fig)
    print("->", (OUT / "e0_classes.png").relative_to(ROOT))


def main() -> int:
    a = sys.argv[1:]
    if not a or a[0] not in ("list", "run", "done", "summarize") or (a[0] in ("run", "done") and len(a) != 2):
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        print("usage: m22_e0_diagnosis.py list | run JOB | done JOB | summarize", file=sys.stderr)
        return 2
    if a[0] == "list":
        print("\n".join(jobs()))
        return 0
    if a[0] == "done":
        parse(a[1])
        return 0 if valid(result_file(a[1])) else 1
    if a[0] == "summarize":
        return summarize()
    return run(a[1])


if __name__ == "__main__":
    sys.exit(main())
