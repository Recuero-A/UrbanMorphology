"""Milestone 20, D5 ruling 3: the H3 density gate's driver and acceptance tests a-d (docs/M20_LOG.md D5).

Every output goes under data/processed/m20/h3/ (never the look's directories); one process, nice 10, torch 1 thread.

    python scripts/m20_h3.py kaist   --tag T [--seed 1] [--kappa inf] [--rho FILE] [--shadow] [--rounds N]
        A0 (J, delta = 0) on the KAIST whole-town record through m20_devlook.a0_job (its module-level ``paths``
        pointed at the KAIST Paths in this process, as scripts/m20_kaist_wholetown.py does), with the gate
        {kappa, rho, shadow, field t32}; Layout base data/processed/m20/h3/<T>. --rounds: a reduced round cap
        (determinism smoke only; then the record is not written and only the graph sha and the gate log are).
    python scripts/m20_h3.py compare-kaist --tag T [--seed 1]
        test a(i): the record and graph against the stored data/processed/m20/kaist/wholetown/look/.../a0/sNN.json.gz,
        every key except the timing keys (TIMING)
    python scripts/m20_h3.py petra   [--seed 3] [--shadow]
        test a(ii): m19_arms.job's site branch (A0 + A5) for petra / TNg_s0 rebuilt in this process, with the gate mixin
        (kappa = inf; --shadow computes every gate quantity, field = the GLO-30 32 m fallback) and compared with the
        stored outputs/m19/arms/runs/petra__A0__TNg_s0__sNN.pkl.gz except "seconds"; nothing is written under m19
    python scripts/m20_h3.py difftest [--n 10000] [--states F1,F2,...]
        test b: gate decisions (fast path) against brute-force full scans on random extension steps from stored states
    python scripts/m20_h3.py same    --a T1 --b T2 [--seed 1]
        test d: two gated runs give the same graph (and the same gate log)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import math
import pickle
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

OUT = ROOT / "data" / "processed" / "m20" / "h3"
KAIST_LOOK = ROOT / "data" / "processed" / "m20" / "kaist" / "wholetown" / "look"
SID, SPLIT, DELTA = "KAIST", "kaist", "none"
TIMING = ("seconds", "run_s", "setup_s", "cpu_s", "maxrss_mb")          # excluded from the bit-identity comparisons
PLACEHOLDER_RHO = {"_label": "PLACEHOLDER rho_c for tests and the exploratory demo only (not train-H; loosely after "
                             "M18 F27/F28 real Petra / Machu Picchu densities); never a result",
                   "rho": {"0-5": 15.0, "5-10": 13.0, "10-20": 10.0, "20-30": 7.0, "30-inf": 4.0}}


def _guard_out(p: Path):
    p = Path(p).resolve()
    if not str(p).startswith(str(OUT.resolve())):
        raise SystemExit(f"refused: {p} is outside {OUT}")


def _nice():
    try:
        os.nice(10)
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)


def devlook():
    import m20_devlook as DL
    from m20_kaist_wholetown import guard, kaist_paths
    guard()
    P = kaist_paths()
    DL.paths = lambda split: P                            # this process only
    return DL


def gate_spec(a) -> dict | None:
    if a.kappa == "none":
        return None
    rho = a.rho
    if rho is None:
        rho = OUT / "placeholder_rho.json"
        if not rho.exists():
            rho.write_text(json.dumps(PLACEHOLDER_RHO, indent=1))
    return {"kappa": float(a.kappa), "rho": str(rho), "shadow": bool(a.shadow), "field": "t32"}


# ---------------------------------------------------------------- KAIST runs
def stage_kaist(a) -> int:
    _nice()
    DL = devlook()
    base = OUT / a.tag
    _guard_out(base)
    gate = gate_spec(a)
    t0 = time.time()
    if a.rounds:
        from urbanmorph.experiments.graph_io import graph_to_json
        sm, site, _ = DL.a0_sampler(SID, DL.paths(SPLIT), DELTA, a.seed, gate)
        gs = sm.run(a.seed, max_rounds=a.rounds)
        gj = graph_to_json(gs[0])
        st = sm.states[0]
        out = {"tag": a.tag, "seed": a.seed, "rounds_cap": a.rounds, "rounds_used": int(sm._rounds),
               "graph_sha256": DL.sha_json(gj), "edges": len(gj["edges"]),
               "windows_started": int(max((x.win_ncomp > 0).sum() for x in st)),
               "stats_sha256": DL.sha_json([DL._num(dict(x)) for x in sm.stats]),
               "h3": sm.h3.summary() if getattr(sm, "h3", None) is not None else None, "wall_s": time.time() - t0}
        base.mkdir(parents=True, exist_ok=True)
        DL.put_json(base / f"s{a.seed:02d}.short.json", out)
        print(json.dumps(out, default=DL._default), flush=True)
        return 0
    r = DL.a0_job((SPLIT, SID, a.seed, DELTA, base, False) + ((gate,) if gate is not None else ()))
    r["wall_s"] = time.time() - t0
    print(json.dumps(DL.scrub(r), default=DL._default), flush=True)
    return 0


def diff_keys(x, y, path="", skip=TIMING) -> list:
    """Paths at which x and y differ (dicts recursively; keys in ``skip`` ignored at every level)."""
    if isinstance(x, dict) and isinstance(y, dict):
        out = []
        for k in sorted(set(x) | set(y), key=str):
            if k in skip:
                continue
            if k not in x or k not in y:
                out.append(f"{path}/{k} (missing in {'new' if k not in x else 'stored'})")
            else:
                out += diff_keys(x[k], y[k], f"{path}/{k}", skip)
        return out
    return [] if x == y else [path or "/"]


def stage_compare_kaist(a) -> int:
    import m20_devlook as DL
    stored_f = KAIST_LOOK / f"J_delta-{DELTA}" / SID / "a0" / f"s{a.seed:02d}.json.gz"
    new_f = OUT / a.tag / f"J_delta-{DELTA}" / SID / "a0" / f"s{a.seed:02d}.json.gz"
    S, N = DL.get_jgz(stored_f), DL.get_jgz(new_f)
    d = diff_keys(N, S)
    side = new_f.with_name(new_f.name.replace(".json.gz", ".h3.json"))
    res = {"stored": str(stored_f.relative_to(ROOT)), "new": str(new_f.relative_to(ROOT)),
           "excluded_keys": list(TIMING), "keys_compared": sorted(k for k in S if k not in TIMING),
           "graph_identical": N["graph"] == S["graph"], "graph_sha256_stored": S["graph_sha256"],
           "graph_sha256_new": DL.sha_json(N["graph"]), "differences": d, "identical": not d,
           "timing": {k: (S.get(k), N.get(k)) for k in TIMING},
           "h3_sidecar": json.loads(side.read_text()) if side.exists() else None}
    _guard_out(OUT / a.tag)
    (OUT / a.tag / f"compare_s{a.seed:02d}.json").write_text(json.dumps(res, indent=1, default=DL._default))
    print(json.dumps({k: v for k, v in res.items() if k != "h3_sidecar"}, indent=1, default=DL._default))
    print("h3 sidecar counts:", res["h3_sidecar"] and res["h3_sidecar"]["counts"])
    return 0 if res["identical"] else 1


# ---------------------------------------------------------------- Petra (M19 A0 + A5)
def stage_petra(a) -> int:
    _nice()
    import torch
    import site_benchmark as sb
    from m16_kaist_all import AnchoredGlobalNet
    from m18_joint_round import cross_over
    from m19_arms import Arm, posthoc, run_file
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.density_gate import DensityGate, Gate, GateField, load_rho
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    unit, arm, bb, seed = "petra", "A0", "TNg_s0", a.seed
    torch.set_num_threads(1)                                     # m19_arms.job: 1 thread on sites
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method("NA-SMC")
    model, names, norm, _ = load_backbone(bb, "cpu")
    over = dict(cross_over(unit)[0])
    cfg = net_preset(m.preset, **{**m.overrides, **over})
    t0 = time.time()
    site = sb.Site(unit)
    big = site.domain()

    class S_(DensityGate, Arm, AnchoredGlobalNet):               # m19_arms.job's S_ with the gate mixin first
        pass
    sm = S_(model, {**big, "site": f"{site.cfg['id']}_NA-SMC"}, site.L, names, norm, pots, cfg)
    sm.anchor = None
    sm.h3 = Gate(math.inf, load_rho(PLACEHOLDER_RHO) if a.shadow else None,
                 GateField.from_domain(big, site.L) if a.shadow else None, shadow=a.shadow)
    sm._arm_init(arm, seed)
    sm.voc_log = None
    gs = sm.run(seed)
    secs = time.time() - t0
    res = {"unit": unit, "arm": arm, "backbone": bb, "seed": seed, "ids": [unit], "graphs": [graph_to_json(g) for g in gs],
           "seconds": secs, "forward_passes": sm.n_fwd, "mech": dict(sm.mech),
           "stats": [{k: float(v) for k, v in st.items() if isinstance(v, (int, float, np.integer, np.floating))}
                     for st in sm.stats]}
    chosen = []
    for i, g in enumerate(gs):
        S = sm.states[i]
        chosen.append(next((k for k, x in enumerate(S) if np.array_equal(x.graph(with_class=True).nodes, g.nodes)
                            and np.array_equal(x.graph(with_class=True).edges, g.edges)), 0))
    res["src_edges"] = [list(sm.states[i][p].__dict__.get("_src_edges", [])) for i, p in enumerate(chosen)]
    t1 = time.time()
    n_a0 = dict(sm.h3.log)
    snaps, logs = [], []
    for i, g in enumerate(gs):
        sn, lg = posthoc(sm, i, sm.states[i][chosen[i]], 10)
        snaps.append(sn)
        logs.append(lg)
    res["A5"] = {"snapshots": snaps, "log": logs, "seconds": time.time() - t1}
    stored = pickle.loads(zlib.decompress(run_file(unit, arm, bb, seed).read_bytes()))
    d = diff_keys(res, stored, skip=("seconds",))
    out = {"stored": str(run_file(unit, arm, bb, seed).relative_to(ROOT)), "excluded_keys": ["seconds", "A5/seconds"],
           "keys_compared": sorted(k for k in stored if k != "seconds"), "graphs_identical": res["graphs"] == stored["graphs"],
           "a5_identical": res["A5"]["snapshots"] == stored["A5"]["snapshots"], "differences": d, "identical": not d,
           "seconds": {"stored": stored["seconds"], "new": secs, "A5_stored": stored["A5"]["seconds"],
                       "A5_new": res["A5"]["seconds"]},
           "h3_a0": n_a0, "h3_a0_plus_a5": dict(sm.h3.log), "shadow": a.shadow, "field": "glo (GLO-30 -> 32 m)"}
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"petra_replay_s{seed}{'_shadow' if a.shadow else ''}.json"
    f.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return 0 if out["identical"] else 1


# ---------------------------------------------------------------- test b: differential
def stage_difftest(a) -> int:
    import m20_devlook as DL
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from urbanmorph.graphs import density_gate as dg
    DLk = devlook()
    from m20_towns import load_town
    real = load_town(SID, DLk.paths(SPLIT))
    F = dg.GateField.from_t32(real["terrain32"], float(real["L"]))
    rho = dg.load_rho(PLACEHOLDER_RHO)
    files = [Path(x) for x in a.states.split(",")] if a.states else \
        [KAIST_LOOK / f"J_delta-{DELTA}" / SID / "a0" / f"s{k:02d}.state.pkl.gz" for k in (1, 2)]
    rng = np.random.default_rng(20261129)
    rows, t0 = [], time.time()
    per = int(math.ceil(a.n / len(files)))
    for f in files:
        s = DL.get_pkl(f)["state"]
        E = np.array([x[:2] for x in s.edges if x[0] >= 0], int)
        lab = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(s.n, s.n)), directed=False)[1]
        k = 0
        tries = 0
        while k < per and tries < 50 * per:
            tries += 1
            if rng.uniform() < 0.3:                        # aim at another component's node (exercises the exemption)
                v = int(rng.integers(s.n))
                dv = np.hypot(*(s.nodes[:s.n] - s.nodes[v]).T)
                cand = np.flatnonzero((dv < 100) & (lab != lab[v]))
                if not len(cand):
                    continue
                u = int(rng.choice(cand))
                d = s.nodes[v] + rng.normal(0, 15, 2) - s.nodes[u]
            else:
                u = int(rng.integers(s.n))
                ang, L = rng.uniform(0, 2 * np.pi), rng.uniform(8, 80)
                d = L * np.array([math.cos(ang), math.sin(ang)])
            o = s.resolve_step(u, d)
            if o["kind"] != "new_node":
                continue
            kappa = float(np.exp(rng.uniform(np.log(0.25), np.log(8.0))))
            g = dg.Gate(kappa, rho, F)
            fast, bq = g.decide(s, u, o["q"]), dg.brute_quantities(g, s, u, o["q"])
            fq = g.quantities(s, u, o["q"])
            brute = dg.brute_decide(g, s, u, o["q"])
            rows.append({"state": f.name, "fast": fast, "brute": brute, "cls_eq": fq["cls"] == bq["cls"],
                         "land_eq": fq["land_km2"] == bq["land_km2"], "dlen": abs(fq["len_m"] - bq["len_m"]),
                         "rel_margin": abs(bq["density"] / bq["thr"] - 1) if bq["land_km2"] > 0 else None,
                         "over": bool(bq["land_km2"] > 0 and bq["density"] > bq["thr"]),
                         "join": dg.brute_joins_other(g, s, u, o["q"]), "fast_join": g.joins_other(s, u, o["q"])})
            k += 1
        print(f.name, k, "steps", f"{time.time() - t0:.0f} s", flush=True)
    n = len(rows)
    agree = sum(r["fast"] == r["brute"] for r in rows)
    res = {"n": n, "agree": agree, "disagree": n - agree, "states": [str(f) for f in files],
           "gated": sum(r["brute"] for r in rows), "over_threshold": sum(r["over"] for r in rows),
           "exempt_join": sum(r["over"] and r["join"] for r in rows),
           "join_test_agree": sum(r["join"] == r["fast_join"] for r in rows),
           "class_agree": sum(r["cls_eq"] for r in rows), "land_agree": sum(r["land_eq"] for r in rows),
           "max_abs_len_diff_m": max(r["dlen"] for r in rows),
           "min_rel_margin": min(r["rel_margin"] for r in rows if r["rel_margin"] is not None),
           "rho": "PLACEHOLDER", "kappa": "log-uniform [0.25, 8] per step", "seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "difftest.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0 if res["disagree"] == 0 and res["join_test_agree"] == n else 1


def stage_same(a) -> int:
    import m20_devlook as DL
    f = lambda t: OUT / t / f"J_delta-{DELTA}" / SID / "a0" / f"s{a.seed:02d}.json.gz"
    A, B = DL.get_jgz(f(a.a)), DL.get_jgz(f(a.b))
    d = diff_keys(A, B)
    res = {"a": str(f(a.a).relative_to(ROOT)), "b": str(f(a.b).relative_to(ROOT)), "excluded_keys": list(TIMING),
           "graph_sha256": [A["graph_sha256"], B["graph_sha256"]], "graph_identical": A["graph"] == B["graph"],
           "differences": d, "identical": not d}
    (OUT / f"same_{a.a}_{a.b}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if res["identical"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["kaist", "compare-kaist", "petra", "difftest", "same"])
    ap.add_argument("--tag", default="kaist_inf")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--kappa", default="inf", help="a number, inf, or none (no gate at all: the job as before)")
    ap.add_argument("--rho", default=None, help="rho_c JSON (default: the labelled placeholder)")
    ap.add_argument("--shadow", action="store_true")
    ap.add_argument("--rounds", type=int, default=0)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--states", default="")
    ap.add_argument("--a", default="")
    ap.add_argument("--b", default="")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = 3 if a.stage == "petra" else 1
    return {"kaist": stage_kaist, "compare-kaist": stage_compare_kaist, "petra": stage_petra,
            "difftest": stage_difftest, "same": stage_same}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
