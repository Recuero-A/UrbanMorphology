"""Head-to-head Task A arms declared after the first five were frozen (docs/M22_HEAD2HEAD_PROTOCOL.md §2; amendment
draft "remaining Task A arms"): main roads first + rule infill, the Emilien-style hierarchy and NTG-style.

Registered into scripts/m22_h2h.py only when one of them is requested (m22_h2h.main imports this module lazily), so
the frozen arms' code paths are untouched. Each arm has the frozen arms' interface: arm(inp, seed, knob, cfg, **params)
-> (nodes, edges, classes, info) in crop metres, m22 classes (0-1 main, 2 local, 3 non-drivable minor).
Grids: configs/m22_h2h_grids2.json (C1 = the arm's published / upstream default; later configurations list only what
differs from C1).

  rule_infill   our main roads exactly as ours builds them (main_roads.route_mains on the knob-scaled built-up paint,
                connect_to none, 12 % cap) + the M21 X3 rule local stage (scripts/m22_h2h_m21port.py: growth from the
                network, spacing / face / junction rules, straightening, density gate, clean-up; rule proposer, the
                model never called). Knob: built-up paint x knob (as ours: same main roads as ours at every setting)
                and density-gate threshold x knob.
  emilien       M21 C-proc procedural hierarchy on the crop: grade-capped least-cost arterials from the start point
                (radials to exits, sub-centres, ring, collector lattice) + the same rule local stage. Knob: density-gate
                threshold x knob. No built-up input (terrain-only, as M21; disclosed like Galin P).
  ntg           NTG-style: TerrainGraphTurtle without terrain channels (the M12 N0 architecture = the M6 GraphTurtle
                lineage + structure head), pretrained = checkpoints/m12/N0_s0 (same corpus and recipe as TNg_s0),
                fine-tuned on folds 1-4 (scripts/m22_ntg_train.py, not yet run). Whole-town sampler as A0, terrain-blind:
                no terrain potentials, no start, no built-up. Knob: stop-logit bias -ln(knob), as A0.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
GRIDS2 = ROOT / "configs" / "m22_h2h_grids2.json"
NTG_CKPT = os.environ.get("NTG_CKPT", "checkpoints/m22/NTG_s0/best.pt")
NEW = {"rule_infill": True, "emilien": True, "ntg": True}           # native classes
L, CAP = 2048.0, 0.12


def _md5(p):
    return hashlib.md5((ROOT / p).read_bytes()).hexdigest()


def _code():
    return {p: _md5(p) for p in ("scripts/m22_h2h_arms2.py", "scripts/m22_h2h_m21port.py", "configs/m22_h2h_grids2.json",
                                 "configs/m22_h2h_rw_params.json", "configs/m22_h2h_rho_c.json") if (ROOT / p).exists()}


def _rules(rules):
    import m22_h2h_m21port as P
    c = dict(P.M21_BEST)
    for k, v in (rules or {}).items():
        if k not in c:
            raise ValueError(f"unknown M21 rule {k}")
        c[k] = v
    return c


def _graph_out(g):
    N = np.asarray(g.nodes, float).reshape(-1, 2)
    E = np.asarray(g.edges, int).reshape(-1, 2)
    C = np.asarray(g.classes(), int)
    return N, E, C


# ---------------------------------------------------------------- main roads first + rule infill
def arm_rule_infill(inp, seed, knob, cfg="C1", proposer="grid", step_m=None, sigma_c=None, sigma_b=None,
                    stop_scale=None, rules=None, **prm):
    import urbanmorph.graphs.main_roads as MR
    import m22_h2h_m21port as P
    if prm:
        raise ValueError(f"rule_infill: unknown configuration keys {sorted(prm)}")
    z8, w8 = inp["z8"], inp["w8"]
    dens = np.minimum(1.0, float(knob) * inp["dens0"])               # ours' density paint (m22_h2h.run_ours)
    mr = MR.route_mains(z8, w8, dens=dens, region=None, start_points=None, connect_to=np.zeros((0, 2)),
                        params=MR.MainParams(max_drive_grade=CAP), allowed=None)
    anchor = MR.to_road_graph(mr, L)
    if anchor is not None:
        mg = MR.validate(anchor.nodes, anchor.edges, z8, None)
        if (mg > CAP).any():
            raise SystemExit(f"rule_infill: validator: {(mg > CAP).sum()} main edges over the cap")
    c = _rules(rules)
    rw = P.rw_params(proposer, step_m, sigma_c, sigma_b, stop_scale=stop_scale)
    g, rep = P.grow(c, seed, inp["dom"], z8, inp["start"], anchor, rw, P.RHO, c["kappa"] * float(knob))
    N, E, C = _graph_out(g)
    assert not sum(rep["model_calls"].values()), rep["model_calls"]
    return N, E, C, {"mains_km": mr.info.get("km"), "mains_terminals": [mr.info.get("reached"), mr.info.get("terminals")],
                     "proposer": proposer, "rw": rw, "rules": c, "kappa": c["kappa"] * float(knob), "grow": rep,
                     "code": _code()}


# ---------------------------------------------------------------- Emilien-style hierarchy
def arm_emilien(inp, seed, knob, cfg="C1", proposer="grid", step_m=None, sigma_c=None, sigma_b=None, stop_scale=None,
                rules=None, n_subs=5, sub_flat=8.0, lattice=True, **prm):
    import m22_h2h_m21port as P
    if prm:
        raise ValueError(f"emilien: unknown configuration keys {sorted(prm)}")
    F32 = P.GateField.from_domain(inp["dom"], L)
    art = P.arterials_proc_crop(inp["z8"], inp["w8"], F32, inp["start"], L, seed=0, cap=CAP, n_subs=int(n_subs),
                                sub_flat=float(sub_flat), lattice=bool(lattice))
    anchor = art.pop("graph")
    c = _rules(rules)
    rw = P.rw_params(proposer, step_m, sigma_c, sigma_b, stop_scale=stop_scale)
    g, rep = P.grow(c, seed, inp["dom"], inp["z8"], inp["start"], anchor, rw, P.RHO, c["kappa"] * float(knob))
    N, E, C = _graph_out(g)
    assert not sum(rep["model_calls"].values()), rep["model_calls"]
    km = float(np.hypot(*(anchor.nodes[anchor.edges[:, 0]] - anchor.nodes[anchor.edges[:, 1]]).T).sum() / 1000) \
        if anchor is not None and len(anchor.edges) else 0.0
    return N, E, C, {"arterials": {**art, "km": km}, "proposer": proposer, "rw": rw, "rules": c,
                     "kappa": c["kappa"] * float(knob), "grow": rep, "code": _code()}


# ---------------------------------------------------------------- NTG-style
def ntg_model(ckpt):
    import torch
    from urbanmorph.graphs.terrain_sequence import channel_list
    from urbanmorph.models.terrain_graph_turtle import TerrainGraphTurtle
    ck = torch.load(ROOT / ckpt, map_location="cpu", weights_only=False)
    c = ck["config"]
    terr = c["terrain"] if isinstance(c["terrain"], (list, tuple)) else channel_list(c["terrain"])
    assert not len(terr), f"NTG-style is terrain-blind; {ckpt} has terrain channels {terr}"
    m = TerrainGraphTurtle(c["model"]["hidden"], c["model"]["n_mix"], c["model"]["n_classes"], n_terrain=0)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, [], ck["norm"], ck.get("epoch")


def arm_ntg(inp, seed, knob, cfg="C1", preset="standard", temperature=1.0, network=False, junction_reuse_m=0.0,
            structures=True, **prm):
    """NTG-style sampling over the crop with the whole-town sampler (as A0: tc_global windows, learned start head),
    terrain-blind: no terrain potentials (tm_* off, lam_ratio 0), hard terrain rules off, no start point, no built-up
    (D1: inputs it cannot use reach it only through the shared pass). preset: standard (K = 1, ancestral: NTG's own
    sampling), topk, fulltemp, or energy / smc with network potentials only (network = True)."""
    import torch
    torch.set_num_threads(1)
    import m20_devlook as DL
    from m16_kaist_all import AnchoredGlobalNet
    from m19_arms import Arm
    from urbanmorph.experiments.graph_io import graph_to_json
    from urbanmorph.experiments.methods import lam
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    if prm:
        raise ValueError(f"ntg: unknown configuration keys {sorted(prm)}")
    ckpt = NTG_CKPT
    if not (ROOT / ckpt).exists():
        raise SystemExit(f"ntg: {ckpt} does not exist (fine-tune first: scripts/m22_ntg_train.py)")
    model, names, norm, ep = ntg_model(ckpt)
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    over = {"temperature": float(temperature), "stop_bias": -math.log(knob), "junction_reuse_m": float(junction_reuse_m),
            "structures": bool(structures), "hard": False, "lam_ratio": 0.0, "lam_infra": 0.0, "lam_geom": 0.0}
    if preset in ("energy", "smc"):
        base = {"energy": dict(method="energy", K=8), "smc": dict(method="smc", K=8, particles=4)}[preset]
        over.update(base, soft=True, **(lam() if network else {"lam_dead": 0.0, "lam_island": 0.0}))
        scfg = net_preset("na_myopic", **over)
    else:
        scfg = net_preset(preset, **over)
    S_ = type("S_", (DL.RoundLog, Arm, AnchoredGlobalNet), {})
    sm = S_(model, {**inp["dom"], "site": f"{inp['sid']}_ntg"}, L, names, norm, pots, scfg)
    sm.anchor = None
    sm._arm_init("A0", seed)
    sm.voc_log = None
    gs = sm.run(seed)
    gj = graph_to_json(gs[0])
    N = np.asarray(gj["nodes"], float).reshape(-1, 2)
    return N, np.asarray(gj["edges"], int).reshape(-1, 2), np.asarray(gj["cls"], int), {
        "checkpoint": ckpt, "checkpoint_md5": _md5(ckpt), "checkpoint_epoch": ep, "preset": preset,
        "temperature": float(temperature), "stop_bias": -math.log(knob), "network_potentials": bool(network),
        "junction_reuse_m": float(junction_reuse_m), "structures": bool(structures), "rounds": int(sm._rounds),
        "plumbing_only": "m12/N0_s0" in ckpt, "code": _code()}


ARMS2 = {"rule_infill": arm_rule_infill, "emilien": arm_emilien, "ntg": arm_ntg}


def register(H):
    """Add the arms to scripts/m22_h2h.py's registries; configurations of these arms come from GRIDS2."""
    H.ARMS.update(ARMS2)
    H.NATIVE_CLASSES.update(NEW)
    H.DEFAULT_KNOB.update({a: 1.0 for a in ARMS2})
    base = H.grid_params

    def grid_params(arm, cfg):
        if arm not in ARMS2:
            return base(arm, cfg)
        G = json.loads(GRIDS2.read_text()) if GRIDS2.exists() else {}
        if cfg == "C1" and cfg not in G.get(arm, {}):
            return {}
        return dict(G[arm][cfg])
    H.grid_params = grid_params


# ---------------------------------------------------------------- density-gate thresholds from folds 1-4 only
def rho_town(sid):
    """Real vehicular km and land km2 per slope class (D3 classes on the 32 m block means of the 4 m crop domain, as
    the gate sees them) inside the town's settlement unit within the crop (M21's rho_c definition: pooled over units)."""
    import shapely
    import m22_hier as H
    import m22_e0_diagnosis as E0
    import m22_h2h_m21port as P
    H.guard_train(sid)
    real, site, dom, (ox, oy) = H.crop_inputs(sid)
    F = P.GateField.from_domain(dom, L)
    C = E0.unit_C(real, ox, oy)
    X, Y = np.meshgrid(F.xc + ox, F.yc + oy)
    inu = shapely.contains_xy(C, X, Y) & F.land
    land = np.bincount(F.cls[inu].ravel(), minlength=5) * F.res ** 2 / 1e6
    gr = real["vehicular"]["unit_native"]
    RN, RE = np.asarray(gr.nodes, float), np.asarray(gr.edges, int).reshape(-1, 2)
    M = 0.5 * (RN[RE[:, 0]] + RN[RE[:, 1]])
    ln = np.hypot(*(RN[RE[:, 0]] - RN[RE[:, 1]]).T)
    ok = shapely.contains_xy(C, M[:, 0], M[:, 1])
    cls = np.array([F.class_at(m - [ox, oy]) for m in M[ok]], int)
    # a street on a pixel that is not land in the field (water / invalid) is counted in its class (as M21's pooling)
    km = np.bincount(cls, weights=ln[ok], minlength=5) / 1000.0
    return {"town": sid, "km": km.tolist(), "land_km2": land.tolist()}


def stage_rho(workers=6):
    import json as _j
    from multiprocessing import Pool
    T = _j.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    ids = sorted(t["id"] for t in T if int(t["fold"]) != 0)
    assert len(ids) == 111, len(ids)
    with Pool(workers) as p:
        rows = p.map(rho_town, ids, chunksize=1)
    km = np.sum([r["km"] for r in rows], 0)
    land = np.sum([r["land_km2"] for r in rows], 0)
    import m22_h2h_m21port as P
    rho = {k: float(a / b) if b > 0 else 0.0 for k, a, b in zip(P.KEYS, km, land)}
    out = {"_label": "rho_c for the rule-infill / Emilien-style density gate: pooled real vehicular km / pooled land km2 "
                     "per D3 slope class (32 m block means of the 4 m GLO-30 crop domain) inside the settlement unit "
                     "within the 2,048 m crop, over the 111 E2 folds 1-4 towns (fold 0 and every sealed set excluded). "
                     "M21 used the 26 train-H units with FABDEM 32 m (data/processed/m20/h3/rho_c_trainh.json), 6 of "
                     "which are fold-0 towns.",
           "rho": rho, "km": dict(zip(P.KEYS, km.tolist())), "land_km2": dict(zip(P.KEYS, land.tolist())),
           "towns": len(rows), "m21_trainh_rho": _j.loads((ROOT / "data" / "processed" / "m20" / "h3" /
                                                          "rho_c_trainh.json").read_text())["rho"]
           if (ROOT / "data" / "processed" / "m20" / "h3" / "rho_c_trainh.json").exists() else None,
           "per_town": rows}
    (ROOT / "configs" / "m22_h2h_rho_c.json").write_text(_j.dumps(out, indent=1))
    print(_j.dumps({k: out[k] for k in ("rho", "towns", "m21_trainh_rho")}, indent=1))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "rho":
        sys.exit(stage_rho(int(a[1]) if len(a) > 1 else 6))
    sys.exit(1)
