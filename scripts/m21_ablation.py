"""Milestone 21, exploratory ablation (no claim, nothing here feeds a decision): inside the M21 C-proc generator, does
the neural turtle contribute, or do the rules and the procedural main roads do the work?

Every arm runs m21_structure.run_one with X1's best configuration CFG (procedural grade-capped main roads, growth from
the network, spacing / face / junction-spacing / straightening / clean-up / slope / density rules, J/NA-SMC with K = 8
candidates and 4 particles, the H3 gate). Same skeleton, rules, seeds and gate; ONLY the local step proposer changes:

  neural  the M20 turtle TNg_s0 (X1 / X2 unchanged).
  rw      random walk: the model is never called. Each decision at node u (effective degree d = edges at u now):
          p(STOP) = p_d (d = 0 .. 3, d >= 4 uses p_3); a continuation (d <= 1) turns by N(0, sigma_c) from the incoming
          heading, a branch (d >= 2) by +-90 deg + N(0, sigma_b) (side 50/50); step length drawn from the deciles of the
          neural arm's accepted extension steps on KAIST; class and structure drawn iid from the neural arm's accepted
          marginals on KAIST. Implemented as a fixed mixture of narrow Gaussians (angle grid x length deciles, 2 m
          component sd) fed to the SAME propose / SMC / potentials code, so candidate log-probs are the proposer's own.
          Fitting (KAIST, neural seeds 1-3, pooled): p_d = mean neural proposed p_stop at degree d; sigma_c, sigma_b
          from the neural accepted mean |turn| (sigma = mean|x| sqrt(pi / 2)); then ONE correction from a KAIST rw
          pilot (seed 1): sigma x (neural / rw accepted mean |turn|), logit p_d + (logit neural - logit rw realised STOP
          rate) for d = 1, 2, 3.
  grid    Parish & Mueller-style geometry with the same stop / branch probabilities, classes and structures as rw:
          straight continuation (sigma_c = 1 deg), exact right-angle branches (sigma_b = 1 deg), fixed 25 m steps. The
          "fixed spacing" of side streets is what the shared rules impose (60 m branch gap, 30 m parallel spacing,
          40 m junction spacing); there is no extra lattice rule.

    python scripts/m21_ablation.py run --site S --arm A --seed N
    python scripts/m21_ablation.py fit [--pilot]        rw parameters from the KAIST neural logs (+ the pilot correction)
    python scripts/m21_ablation.py measure --site S     every run + real -> data/processed/m21/ablation/<S>/metrics.json
    python scripts/m21_ablation.py table                data/processed/m21/ablation/ablation.{md,json}
    python scripts/m21_ablation.py fig                  outputs/m21/figures/ablation_neural_vs_random.png

Sites: KAIST and the steep train-H towns UC_1376, UC_5077 (m21_steep.guard). Writes only under
data/processed/m21/ablation/ and outputs/m21/figures/. One process, nice 10, torch 1 thread.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import shutil
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

ABL = ROOT / "data" / "processed" / "m21" / "ablation"
FIGS = ROOT / "outputs" / "m21" / "figures"
CFG = "CprocF+j40+dp8+tc+tl0.5+bt3+dt4+bc1"            # X1's best C-proc configuration, unchanged
SITES = ("KAIST", "UC_1376", "UC_5077")
LABEL = {"KAIST": "KAIST (Daejeon)", "UC_1376": "UC_1376 (Nova Friburgo)", "UC_5077": "UC_5077 (Yemen)"}
ARMS = ("neural", "rw", "rwlocal", "grid")
ART_SRC = {"KAIST": ROOT / "data" / "processed" / "m21" / "structure" / "arterials_proc.pkl.gz",
           "UC_1376": ROOT / "data" / "processed" / "m21" / "steep" / "UC_1376" / "structure" / "arterials_proc.pkl.gz",
           "UC_5077": ROOT / "data" / "processed" / "m21" / "steep" / "UC_5077" / "structure" / "arterials_proc.pkl.gz"}
PARAMS = ABL / "rw_params.json"


def params_path(site: str) -> Path:
    """KAIST's fit (arms rw, grid everywhere) or a steep town's own fit (arm rwlocal)."""
    return PARAMS if site == "KAIST" else ABL / site / "rw_params.json"
CLASSES = ("0-5", "5-10", "10-20", "20-30", "30-inf")
STEPLOG: list = []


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
    if not any(str(p).startswith(str(b.resolve())) for b in (ABL, FIGS)):
        raise SystemExit(f"refused: {p}")


# ---------------------------------------------------------------- the site: m21_structure pointed at it (this process)
def point(site: str):
    import m21_structure as M
    if site != "KAIST":
        import m21_steep as ST
        ST.guard(site)                                   # train-H only; never dev / hold / study / M12 test / M15
        M = ST.point_m21(site)
    M.OUT = ABL / site
    f = M.OUT / "arterials_proc.pkl.gz"
    _guard_out(f)
    if not f.exists():                                    # the same procedural main roads as X1 / X2 (a copy)
        f.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ART_SRC[site], f)
    return M


# ---------------------------------------------------------------- mixins
class StepLog:
    """Pass-through: records every main-loop decision (effective degree, proposed p_stop, the K proposals in the
    heading frame, the choice and the committed step). Changes nothing the sampler does."""

    def candidates(self, i, s, u, hd, prop, b):
        out = super().candidates(i, s, u, hd, prop, b)
        if not prop.get("_rollout") and not s.__dict__.get("_m14_extra_open"):
            try:
                out._m21log = (len(s.adj[u]), hd, s.nodes[u].copy(), float(prop["p_stop"][b]),
                               np.asarray(prop["d"][b], np.float32).copy())
            except AttributeError:
                pass
        return out

    def select(self, cands, p_stop, gen):
        j, logZ = super().select(cands, p_stop, gen)
        m = getattr(cands, "_m21log", None)
        if m is not None:
            from urbanmorph.graphs.sequence import rotate
            deg, hd, a, ps, D = m
            r = {"deg": deg, "p_stop": ps, "j": int(j), "prop": D}
            if j >= 0:
                c = cands[j]
                r.update(kind=c["o"]["kind"], q=rotate(np.asarray(c["o"]["q"], float) - a, -hd), cls=int(c["cls"]),
                         st=int(c["st"]))
            STEPLOG.append(r)
        return j, logZ


class RWProposer:
    """The model is never called: contexts carry only the effective degree, decode returns a fixed mixture."""
    rw: dict = None

    def contexts(self, items):
        self.n_fwd += 1
        return {"deg": np.array([len(s.adj[u]) for _, s, u, _, _ in items], int)}

    def _mix_tables(self):
        import torch
        if getattr(self, "_tab", None) is not None:
            return self._tab
        p = self.rw
        T = float(self.cfg.temperature)
        tab = {}
        for typ, centres, sig in (("cont", (0.0,), p["sigma_c"]), ("branch", (90.0, -90.0), p["sigma_b"])):
            step = min(3.0, sig / 2)
            th, w = [], []
            for c0 in centres:
                g = np.arange(-4 * sig, 4 * sig + 1e-9, step)
                th += list(c0 + g)
                w += list(np.exp(-0.5 * (g / sig) ** 2) / len(centres))
            th, w = np.radians(np.array(th)), np.array(w)
            Ls = np.asarray(p["lengths"], float)
            TH, LL = np.meshgrid(th, Ls, indexing="ij")
            W = (w[:, None] * np.ones(len(Ls))[None]).ravel()
            mu = np.c_[(LL * np.cos(TH)).ravel(), (LL * np.sin(TH)).ravel()] / 30.0
            ls = np.full((len(W), 2), math.log(p["comp_sd_m"] / 30.0) - math.log(T))
            tab[typ] = (torch.tensor(np.log(W / W.sum()), dtype=torch.float32), torch.tensor(mu, dtype=torch.float32),
                        torch.tensor(ls, dtype=torch.float32), torch.zeros(len(W)))
        C = max(len(v[0]) for v in tab.values())
        for typ, (lp, mu, ls, rho) in tab.items():     # pad to a common C (padding components get -inf weight)
            n = C - len(lp)
            if n:
                tab[typ] = (torch.cat([lp, torch.full((n,), -1e9)]), torch.cat([mu, torch.zeros(n, 2)]),
                            torch.cat([ls, torch.zeros(n, 2)]), torch.zeros(C))
        tab["cls"] = torch.log(torch.tensor(p["cls_p"], dtype=torch.float32) + 1e-9)
        tab["st"] = torch.log(torch.tensor(p["st_p"], dtype=torch.float32) + 1e-9)
        tab["stop"] = torch.tensor([math.log(x / (1 - x)) for x in p["p_stop"]], dtype=torch.float32)
        self._tab = tab
        return tab

    def decode(self, ctx, prev, h, prev_c):
        import torch
        self.n_fwd += 1
        tab = self._mix_tables()
        k = 0 if h is None else int(h)
        d = np.minimum(ctx["deg"] + k, 3)
        B = len(d)
        br = torch.as_tensor(d >= 2)
        sel = lambda j: torch.where(br.view(-1, *([1] * tab["cont"][j].dim())), tab["branch"][j][None], tab["cont"][j][None])
        mix = tuple(sel(j) for j in range(4))
        stop = tab["stop"][torch.as_tensor(d)]
        cl = tab["cls"][None].expand(B, -1)
        sl = tab["st"][None].expand(B, -1)
        return stop, mix, k + 1, cl, sl


def make_build(M, arm: str):
    """m21_structure.build_sampler with the StepLog (every arm) and RWProposer (rw, grid) mixins."""
    def build_sampler(c, seed, real, centre, anchor):
        import torch
        from dataclasses import replace
        DL = M.devlook()
        from m16_kaist_all import AnchoredGlobalNet
        from m19_arms import Arm
        from m20_towns import TownSite
        from urbanmorph.experiments.backbones import load_backbone
        from urbanmorph.experiments.methods import method
        from urbanmorph.graphs.density_gate import DensityGate
        from urbanmorph.graphs.m14_sampler import net_preset
        from urbanmorph.graphs.tc_potentials import Potentials
        torch.set_num_threads(1)
        P = DL.paths(M.SPLIT)
        pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
        m = method(DL.METHOD)
        model, names, norm, _ = load_backbone(DL.BB, "cpu")
        over = DL.a0_params(M.DELTA)
        cfg = net_preset(m.preset, **{**m.overrides, **over})
        cfg = replace(cfg, temperature=float(c["temp"]), junction_min_m=float(c["jmin"]))
        site = TownSite(M.SID, P)
        big = site.domain()
        if arm == "neural":
            class S_(DL.RoundLog, StepLog, M.Structure, DensityGate, Arm, AnchoredGlobalNet):
                pass
        else:
            class S_(DL.RoundLog, StepLog, RWProposer, M.Structure, DensityGate, Arm, AnchoredGlobalNet):
                pass
        sm = S_(model, {**big, "site": f"{site.cfg['id']}_{DL.METHOD}"}, site.L, names, norm, pots, cfg)
        if arm != "neural":
            p = json.loads((params_path(M.SID) if arm == "rwlocal" else PARAMS).read_text())["final"]
            if arm == "grid":
                p = {**p, "sigma_c": 1.0, "sigma_b": 1.0, "lengths": [25.0], "comp_sd_m": 0.5}
            sm.rw = p
        sm.anchor = anchor
        sm._arm_init("A0", seed)
        sm.voc_log = None
        sm.m21 = c
        sm.centre = np.asarray(centre, float)
        if c["gate"]:
            sm.h3 = DL.make_gate({"kappa": c["kappa"], "rho": str(M.RHO), "field": "t32"}, M.SID, P, site, big)
            if c["falloff"]:
                M.radial_gate(sm.h3, sm.centre, c["fall_r0"], c["fall_r1"], c["fall_min"])
        return sm, site
    return build_sampler


# ---------------------------------------------------------------- run
def steplog_summary(log) -> dict:
    """Decision statistics: proposed / realised STOP by degree, accepted turns and lengths, class / structure."""
    out = {"decisions": len(log)}
    deg = np.array([min(r["deg"], 3) for r in log])
    ps = np.array([r["p_stop"] for r in log])
    stop = np.array([r["j"] < 0 for r in log])
    for d in range(4):
        m = deg == d
        out[f"n@{d}"] = int(m.sum())
        out[f"p_stop_prop@{d}"] = float(ps[m].mean()) if m.any() else None
        out[f"stop_real@{d}"] = float(stop[m].mean()) if m.any() else None
    acc = [r for r in log if r["j"] >= 0]
    ext = [r for r in acc if r["kind"] in ("new_node", "struct_new")]
    th = lambda rs: np.degrees(np.array([math.atan2(r["q"][1], r["q"][0]) for r in rs])) if rs else np.zeros(0)
    cont = [r for r in acc if r["deg"] <= 1]
    bran = [r for r in acc if r["deg"] >= 2]
    tc, tb = th(cont), th(bran)
    out["turn_cont_all_mean_abs"] = float(np.abs(tc).mean()) if len(tc) else None
    out["turn_branch_all_dev90_mean_abs"] = float(np.abs(np.abs(tb) - 90).mean()) if len(tb) else None
    xi = {id(r) for r in ext}
    tc, tb = th([r for r in cont if id(r) in xi]), th([r for r in bran if id(r) in xi])   # extensions only (no snaps / merges)
    out["turn_cont_mean_abs"] = float(np.abs(tc).mean()) if len(tc) else None
    out["turn_cont_median_abs"] = float(np.median(np.abs(tc))) if len(tc) else None
    out["turn_branch_dev90_mean_abs"] = float(np.abs(np.abs(tb) - 90).mean()) if len(tb) else None
    out["turn_branch_dev90_median_abs"] = float(np.median(np.abs(np.abs(tb) - 90))) if len(tb) else None
    Lx = np.array([math.hypot(*r["q"]) for r in ext])
    out["len_ext_deciles"] = np.percentile(Lx, np.arange(5, 100, 10)).tolist() if len(Lx) else None
    out["len_ext_mean"] = float(Lx.mean()) if len(Lx) else None
    cls = np.bincount([r["cls"] for r in acc], minlength=4)
    st = np.bincount([r["st"] for r in acc], minlength=3)
    out["cls_counts"], out["st_counts"] = cls.tolist(), st.tolist()
    kinds = {}
    for r in acc:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    out["kinds"] = kinds
    P = [r["prop"] for r in log if r["deg"] <= 1]
    if P:
        D = np.concatenate(P)
        out["prop_cont_turn_mean_abs"] = float(np.abs(np.degrees(np.arctan2(D[:, 1], D[:, 0]))).mean())
        out["prop_cont_len_mean"] = float(np.hypot(*D.T).mean() * 30)
    return out


def stage_run(a) -> int:
    _nice()
    M = point(a.site)
    M.build_sampler = make_build(M, a.arm)
    tag = f"__{a.arm}{a.tag}"
    STEPLOG.clear()
    rec = M.run_one(CFG, a.seed, 0, tag)
    s = steplog_summary(STEPLOG)
    s.update(wall_s=rec["wall_s"], run_s=rec["run_s"], rounds=rec["rounds_used"], mech=rec["mech"])
    f = ABL / a.site / "steps" / f"{a.arm}{a.tag}_s{a.seed:02d}.json"
    _guard_out(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    acc = [r for r in STEPLOG if r["j"] >= 0]                 # the raw accepted steps, compact
    np.savez_compressed(f.with_suffix(".npz"), deg=np.array([r["deg"] for r in STEPLOG], np.int8),
                        stop=np.array([r["j"] < 0 for r in STEPLOG]), p_stop=np.array([r["p_stop"] for r in STEPLOG], np.float32),
                        acc_deg=np.array([r["deg"] for r in acc], np.int8), acc_kind=np.array([r["kind"] for r in acc]),
                        acc_q=np.array([r["q"] for r in acc], np.float32).reshape(-1, 2),
                        acc_cls=np.array([r["cls"] for r in acc], np.int8))
    f.write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: v for k, v in s.items() if k != "mech"}, default=float), flush=True)
    return 0


# ---------------------------------------------------------------- fit the random walk on KAIST
def stage_fit(a) -> int:
    logs = [json.loads((ABL / a.site / "steps" / f"neural_s{s:02d}.json").read_text()) for s in (1, 2, 3)]
    PP = params_path(a.site)
    pilot_arm = "rw" if a.site == "KAIST" else "rwlocal"
    def pooled(k, d):
        xs = [(x[f"{k}@{d}"], x[f"n@{d}"]) for x in logs if x[f"n@{d}"]]
        return float(np.average([v for v, _ in xs], weights=[w for _, w in xs])) if xs else 0.5
    tgt = {"p_stop_prop": [pooled("p_stop_prop", d) for d in range(4)],
           "stop_real": [pooled("stop_real", d) for d in range(4)],
           "turn_cont": float(np.mean([x["turn_cont_mean_abs"] for x in logs])),
           "turn_branch": float(np.mean([x["turn_branch_dev90_mean_abs"] for x in logs]))}
    cls = np.sum([x["cls_counts"] for x in logs], 0).astype(float)
    st = np.sum([x["st_counts"] for x in logs], 0).astype(float)
    lengths = np.mean([x["len_ext_deciles"] for x in logs], 0).tolist()
    k = math.sqrt(math.pi / 2)
    init = {"p_stop": [min(max(p, 0.01), 0.99) for p in tgt["p_stop_prop"]], "sigma_c": tgt["turn_cont"] * k,
            "sigma_b": tgt["turn_branch"] * k, "lengths": lengths, "comp_sd_m": 2.0,
            "cls_p": (cls / cls.sum()).tolist(), "st_p": (st / st.sum()).tolist()}
    out = {"site": a.site, "target_neural_kaist_s1-3": tgt, "init": init}
    if a.pilot:
        pl = json.loads((ABL / a.site / "steps" / f"{pilot_arm}_pilot_s01.json").read_text())
        prev = json.loads(PP.read_text())
        init = prev["init"]
        lg = lambda p: math.log(min(max(p, 1e-3), 1 - 1e-3) / (1 - min(max(p, 1e-3), 1 - 1e-3)))
        ex = lambda z: 1 / (1 + math.exp(-z))
        ps = list(init["p_stop"])
        for d in (1, 2, 3):
            if pl.get(f"stop_real@{d}") is not None:
                ps[d] = ex(lg(ps[d]) + lg(tgt["stop_real"][d]) - lg(pl[f"stop_real@{d}"]))
        fin = {**init, "p_stop": ps,
               "sigma_c": init["sigma_c"] * tgt["turn_cont"] / max(pl["turn_cont_mean_abs"], 1e-6),
               "sigma_b": init["sigma_b"] * tgt["turn_branch"] / max(pl["turn_branch_dev90_mean_abs"], 1e-6)}
        out = {**prev, "pilot_rw_kaist_s1": {k_: pl.get(k_) for k_ in ("stop_real@0", "stop_real@1", "stop_real@2",
                                                                         "stop_real@3", "turn_cont_mean_abs",
                                                                         "turn_branch_dev90_mean_abs", "len_ext_mean")},
               "final": fin}
    else:
        out["final"] = init                               # the pilot runs with the initial fit
    _guard_out(PP)
    PP.parent.mkdir(parents=True, exist_ok=True)
    PP.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


# ---------------------------------------------------------------- measure
def metrics_full(gj, real, access: bool) -> dict:
    """m21_steep.metrics_of's convention (km, pieces, dead ends, junctions, blocks, M1 density by class, M2
    share_gt15) with ONE hilltown.unit_metrics call, plus: share of unit length on > 30 % land, the M2 grade_p90 and
    contour index, M7 tortuosity, M5 phi_med, M4 dead ends per km, length-weighted over the slope classes; and M6 /
    G1 (unit level) when ``access``."""
    import shapely
    import m20_towns as MT
    import m21_structure as M
    from m20_h3_fit import gen_unit_graph
    from urbanmorph.metrics import hilltown as H
    poly = real["polygon"]
    shapely.prepare(poly)
    L = float(real["L"])
    N = np.array(gj["nodes"], float).reshape(-1, 2)
    E = np.array(gj["edges"], int).reshape(-1, 2)
    S = N[E]
    o = {}
    lines = shapely.linestrings(S)
    o["km_dom"] = float(shapely.length(lines).sum() / 1000)
    o["km_unit"] = float(shapely.length(shapely.intersection(lines, poly)).sum() / 1000)
    nodes, E2 = M.graph_from_segments(S)
    Ls = np.hypot(*(nodes[E2[:, 0]] - nodes[E2[:, 1]]).T)
    _, lab = M.components(nodes, E2)
    clen = np.bincount(lab[E2[:, 0]], weights=Ls)
    nz = clen[clen > 0]
    o["pieces"] = int(len(nz))
    o["largest_share"] = float(nz.max() / nz.sum())
    deg = np.bincount(E2.ravel(), minlength=len(nodes))
    ins = shapely.contains_xy(poly, nodes[:, 0], nodes[:, 1])
    d1, d3 = int(((deg == 1) & ins).sum()), int(((deg >= 3) & ins).sum())
    o["deadend_share"] = d1 / max(d1 + d3, 1)
    o["junctions_unit"] = d3
    polys = shapely.get_parts(shapely.polygonize(shapely.linestrings(nodes[E2])))
    ar = shapely.area(polys)[shapely.contains_xy(poly, *shapely.get_coordinates(shapely.centroid(polys)).T)] \
        if len(polys) else np.zeros(0)
    o["blocks_unit"] = int(len(ar))
    o["block_median_ha"] = float(np.median(ar) / 1e4) if len(ar) else None
    F = MT.hill_field(real)
    g = gj["real_native"] if "real_native" in gj else gen_unit_graph(
        {**gj, "cls": gj.get("cls", [0] * len(E)), "st": gj.get("st", [0] * len(E))}, poly, L)
    t0 = time.time()
    m = H.unit_metrics(g, F, access=access)
    o["unit_metrics_s"] = time.time() - t0
    wsum = lambda key, mn=0: (lambda pairs: sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None)(
        [(m[f"{key}@{c}"], m[f"street_km@{c}"]) for q, c in enumerate(CLASSES)
         if q >= mn and m.get(f"street_km@{c}", 0) > 0 and np.isfinite(m.get(f"{key}@{c}", np.nan))])
    for c in CLASSES:
        o[f"density@{c}"] = float(m.get(f"density@{c}", np.nan))
        o[f"land_km2@{c}"] = float(m.get(f"land_km2@{c}", np.nan))
        o[f"street_km@{c}"] = float(m.get(f"street_km@{c}", 0.0))
    tot = sum(o[f"street_km@{c}"] for c in CLASSES)
    o["share_len_on_gt30_land"] = o["street_km@30-inf"] / tot if tot else None
    o["share_gt15_unit"] = wsum("share_gt15")
    o["share_gt15_30"] = float(m.get("share_gt15@30-inf", np.nan))
    o["grade_p90"] = wsum("grade_p90")
    o["contour_index"] = wsum("contour_index", 1)
    o["tortuosity"] = wsum("tortuosity")
    o["phi_med"] = wsum("phi_med")
    o["deadend_per_km"] = wsum("deadend_per_km")
    o["share_3way"] = wsum("share_3way")
    for k in ("m6_15@unit", "m6_12@unit", "g1_15@unit", "g1_12@unit", "pairs@unit"):
        if k in m:
            o[k.split("@")[0]] = float(m[k])
    return o


def stage_measure(a) -> int:
    _nice()
    M = point(a.site)
    real = M.load_real()
    from urbanmorph.experiments.graph_io import graph_to_json
    out = {"site": a.site, "config": CFG, "access": a.access, "real": None, "runs": {}}
    gj = {**graph_to_json(real["vehicular"]["native"]), "real_native": real["vehicular"]["unit_native"]}
    out["real"] = metrics_full(gj, real, a.access)
    print("real", out["real"], flush=True)
    for f in sorted((M.OUT / "runs").glob(f"{CFG}__*__s*.pkl.gz")):
        arm = f.name.split("__")[1]
        if arm not in ARMS:
            continue
        r = M.get_pkl(f)
        m = metrics_full(r["clean"], real, a.access)
        m["wall_s"], m["seed"] = r["wall_s"], r["seed"]
        out["runs"][f"{arm}_s{r['seed']:02d}"] = m
        print(arm, r["seed"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
    f = ABL / a.site / "metrics.json"
    _guard_out(f)
    f.write_text(json.dumps(out, indent=1, default=float))
    return 0


# ---------------------------------------------------------------- table
ROWS = [("km_unit", "km in unit", ".1f"), ("km_dom", "km in domain", ".0f"), ("pieces", "pieces", ".0f"),
        ("largest_share", "largest piece share", ".2f"), ("deadend_share", "dead-end share", ".2f"),
        ("block_median_ha", "median block ha", ".2f"), ("junctions_unit", "junctions in unit", ".0f"),
        ("share_gt15_unit", "share length > 15 % grade (M2)", ".3f"),
        ("share_len_on_gt30_land", "share length on > 30 % land", ".3f"),
        ("grade_p90", "grade p90 % (M2)", ".1f"), ("contour_index", "contour index (M2)", ".2f"),
        ("tortuosity", "tortuosity (M7)", ".3f"), ("phi_med", "block phi median (M5)", ".2f"),
        ("deadend_per_km", "dead ends per km (M4)", ".2f"), ("share_3way", "share 3-way junctions (M4)", ".2f"),
        ("m1_logerr", "M1 mean abs log density ratio vs real", ".2f"),
        ("m6_15", "M6 share of pairs <= 15 %", ".2f"), ("g1_15", "G1 share of pairs <= 15 %", ".2f"),
        ("wall_s", "wall s", ".0f")]
# metrics compared with the real town in the verdict (closer = smaller |gen - real|, or |log ratio| for scales)
VERDICT = ("km_unit", "deadend_share", "block_median_ha", "junctions_unit", "share_gt15_unit", "share_len_on_gt30_land",
           "grade_p90", "contour_index", "tortuosity", "phi_med", "deadend_per_km", "share_3way", "m1_logerr", "m6_15",
           "g1_15")
LOGSCALE = {"km_unit", "block_median_ha", "junctions_unit", "deadend_per_km"}


def m1_logerr(m, real) -> float | None:
    """Mean over slope classes (real land >= 0.05 km2 and real density > 0) of |log(gen density / real density)|;
    a class with no generated street counts as log(0.1) (floor)."""
    v = []
    for c in CLASSES:
        rd, la = real.get(f"density@{c}"), real.get(f"land_km2@{c}", 0)
        if la is None or not la >= 0.05 or not rd or not np.isfinite(rd) or rd <= 0:
            continue
        gd = m.get(f"density@{c}")
        gd = gd if gd is not None and np.isfinite(gd) else 0.0
        v.append(abs(math.log(max(gd, 0.1 * rd) / rd)))
    return float(np.mean(v)) if v else None


def summarise(site_rec) -> dict:
    real = site_rec["real"]
    real["m1_logerr"] = 0.0
    out = {"real": real, "arms": {}}
    for arm in ARMS:
        runs = [m for k, m in site_rec["runs"].items() if k.startswith(arm + "_")]
        if not runs:
            continue
        for m in runs:
            m["m1_logerr"] = m1_logerr(m, real)
        d = {"n": len(runs), "seeds": sorted(m["seed"] for m in runs)}
        for k, _, _ in ROWS:
            x = [m.get(k) for m in runs if m.get(k) is not None and np.isfinite(m.get(k))]
            d[k] = (float(np.mean(x)), float(np.min(x)), float(np.max(x))) if x else None
        out["arms"][arm] = d
    return out


def dist(k, x, r):
    if x is None or r is None:
        return None
    if k in LOGSCALE:
        return abs(math.log(max(x, 1e-6) / max(r, 1e-6)))
    return abs(x - r)


def stage_table(a) -> int:
    res = {}
    for site in SITES:
        f = ABL / site / "metrics.json"
        if f.exists():
            res[site] = summarise(json.loads(f.read_text()))
    md = ["# M21 ablation: neural vs random-walk vs grid local proposer inside C-proc (exploratory)", "",
          f"Configuration {CFG} (X1 best), identical for every arm; only the local step proposer changes. "
          "Means over seeds with [min–max]; real = the real OSM vehicular network. Metric conventions as "
          "m21_steep.metrics_of (unit polygon); M2 / M4 / M5 / M7 values are length-weighted over the five slope "
          "classes of hilltown.unit_metrics; M1 error = mean over classes of |log(generated / real density)|.", ""]
    wins = {}
    for site, r in res.items():
        arms = [x for x in ARMS if x in r["arms"]]
        md += [f"## {LABEL[site]}", "", "| metric | real | " + " | ".join(f"{x} (n={r['arms'][x]['n']})" for x in arms) + " |",
               "|---|---|" + "---|" * len(arms)]
        for k, lab, fmt in ROWS:
            rv = r["real"].get(k)
            cells = []
            for x in arms:
                v = r["arms"][x].get(k)
                cells.append("–" if v is None else f"{v[0]:{fmt}} [{v[1]:{fmt}}–{v[2]:{fmt}}]")
            rs = "–" if rv is None or k == "wall_s" or (isinstance(rv, float) and not np.isfinite(rv)) else f"{rv:{fmt}}"
            md.append(f"| {lab} | {rs} | " + " | ".join(cells) + " |")
        md.append("")
        w = {}
        for other in ("rw", "rwlocal", "grid"):
            if other not in r["arms"] or "neural" not in r["arms"]:
                continue
            ww = {}
            for k in VERDICT:
                rv = r["real"].get(k)
                vn, vo = r["arms"]["neural"].get(k), r["arms"][other].get(k)
                if vn is None or vo is None or rv is None or (isinstance(rv, float) and not np.isfinite(rv)):
                    continue
                dn, do = dist(k, vn[0], rv), dist(k, vo[0], rv)
                sep = vn[2] < vo[1] or vo[2] < vn[1]        # the seed ranges do not overlap
                win = "neural" if dn < do - 1e-9 else other if do < dn - 1e-9 else "tie"
                ww[k] = {"d_neural": dn, f"d_{other}": do, "closer": win, "ranges_disjoint": bool(sep)}
            w[other] = ww
            nn = [k for k, v in ww.items() if v["closer"] == "neural"]
            no = [k for k, v in ww.items() if v["closer"] == other]
            nns = [k for k in nn if ww[k]["ranges_disjoint"]]
            nos = [k for k in no if ww[k]["ranges_disjoint"]]
            md += [f"Closer to real (seed means), neural vs {other}: neural on {len(nn)}, {other} on {len(no)} of "
                   f"{len(ww)} metrics. With disjoint seed ranges: neural closer on {len(nns)} "
                   f"({', '.join(nns) or 'none'}); {other} closer on {len(nos)} ({', '.join(nos) or 'none'}).", ""]
        wins[site] = w
    p = json.loads(PARAMS.read_text()) if PARAMS.exists() else None
    if p:
        md += ["## Random-walk parameters (fitted on KAIST neural seeds 1–3, one pilot correction)", "",
               "```", json.dumps({"target": p.get("target_neural_kaist_s1-3"), "pilot": p.get("pilot_rw_kaist_s1"),
                                  "final": p.get("final")}, indent=1), "```", ""]
    steps = {}
    for site in SITES:
        for f in sorted((ABL / site / "steps").glob("*.json")):
            s = json.loads(f.read_text())
            steps[f"{site}/{f.stem}"] = {k: s.get(k) for k in ("stop_real@1", "stop_real@2", "stop_real@3",
                                                                "turn_cont_mean_abs", "turn_branch_dev90_mean_abs",
                                                                "len_ext_mean", "decisions", "run_s")}
    md += ["## Realised decision statistics per run", "", "| run | STOP at d=1 | d=2 | d=3 | mean abs turn, continuation "
           "| mean abs (abs turn − 90), branch | mean extension m | decisions | run s |", "|---|---|---|---|---|---|---|---|---|"]
    fm = lambda v, f: "–" if v is None else format(v, f)
    for k, s in steps.items():
        md.append(f"| {k} | {fm(s['stop_real@1'], '.3f')} | {fm(s['stop_real@2'], '.3f')} | {fm(s['stop_real@3'], '.3f')} | "
                  f"{fm(s['turn_cont_mean_abs'], '.1f')} | {fm(s['turn_branch_dev90_mean_abs'], '.1f')} | "
                  f"{fm(s['len_ext_mean'], '.1f')} | {s['decisions']} | {fm(s['run_s'], '.0f')} |")
    f = ABL / "ablation.md"
    _guard_out(f)
    f.write_text("\n".join(md) + "\n")
    (ABL / "ablation.json").write_text(json.dumps({"sites": res, "closer": wins, "rw_params": p, "steps": steps},
                                                  indent=1, default=float))
    print("\n".join(md))
    return 0


# ---------------------------------------------------------------- figure
C_REAL, C_GEN, C_ART, C_CON = "#c0392b", "#1f4e9c", "#111111", "#00a0b0"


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
    import m21_steep as ST
    _nice()
    tab = json.loads((ABL / "ablation.json").read_text())["sites"]
    cols = ("real", "neural", "rw", "rwlocal", "grid")
    title = {"real": "Real OSM streets", "neural": "Neural turtle (M21 C-proc)", "rw": "Random walk (KAIST fit)",
             "rwlocal": "Random walk (fit on this town)", "grid": "Grid (Parish & Müller-style)"}
    fig, axs = plt.subplots(len(SITES), len(cols), figsize=(7.0 * len(cols), 8.9 * len(SITES)))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.895, bottom=0.05, wspace=0.03, hspace=0.27)
    halo = [pe.Stroke(linewidth=3.0, foreground="white"), pe.Normal()]
    dark = [pe.Stroke(linewidth=3.0, foreground="#222"), pe.Normal()]
    for row, site in enumerate(SITES):
        M = point(site)
        real = M.load_real()
        L = float(real["L"])
        t32 = real["terrain32"]
        z, xs, ys = K.terrain_display(t32, L)
        X, Y = np.meshgrid(xs, ys)
        shade = LightSource(315, 40).shade(z, cmap=plt.cm.Greys_r, vert_exag=2.0, blend_mode="soft",
                                           vmin=z.min() - 120, vmax=z.max() + 30)
        sl = np.asarray(t32["slope_pct"], float)
        H_, W_ = sl.shape
        ext32 = (t32["x0"], t32["x0"] + W_ * t32["res"], t32["y1"] - H_ * t32["res"], t32["y1"])
        steep = np.ma.masked_where(~(np.nan_to_num(sl) > 30), np.ones_like(sl))
        span = z.max() - z.min()
        step = 10 if span < 400 else 20 if span < 800 else 25
        major = 5 * step
        lv = [v for v in np.arange(np.floor(z.min() / step) * step, z.max() + step, step) if v % major == 0]
        poly = real["polygon"]
        r = tab[site]
        for col, k in enumerate(cols):
            ax = axs[row, col]
            ax.imshow(shade, extent=(0, L, 0, L), origin="upper", interpolation="bilinear")
            ax.imshow(steep, extent=ext32, origin="upper", cmap=ListedColormap(["#d9822b"]), alpha=0.22,
                      interpolation="nearest", zorder=1)
            ax.contour(X, Y, z, levels=lv, colors="#6b5a3e", linewidths=0.5, alpha=0.6)
            if k == "real":
                from urbanmorph.experiments.graph_io import graph_to_json
                ax.add_collection(LineCollection(ST.gsegs(graph_to_json(real["vehicular"]["native"])), colors=C_REAL,
                                                 linewidths=0.8, zorder=3))
                m = r["real"]
                sub = [f"{m['km_unit']:.1f} km in unit, {m['km_dom']:.0f} km in domain",
                       f"{m['pieces']} pieces (largest {100 * m['largest_share']:.0f} %), dead ends "
                       f"{100 * m['deadend_share']:.0f} %, block {ST._f(m['block_median_ha'], '.2f')} ha",
                       f"> 15 % grade {100 * (m['share_gt15_unit'] or 0):.0f} %, on > 30 % land "
                       f"{100 * (m['share_len_on_gt30_land'] or 0):.0f} %, tortuosity {ST._f(m['tortuosity'], '.3f')}",
                       " "]
            else:
                f = M.OUT / "runs" / f"{CFG}__{k}__s01.pkl.gz"
                if not f.exists() or k not in r["arms"]:
                    ax.text(0.5, 0.5, "= random walk (KAIST fit)" if site == "KAIST" and k == "rwlocal" else "not run",
                            transform=ax.transAxes, ha="center", fontsize=16, bbox=dict(fc="w", ec="none", alpha=.85))
                    sub = [" "] * 4
                else:
                    rec = M.get_pkl(f)
                    art = ST.gsegs(rec["anchor"]) if "anchor" in rec else np.zeros((0, 2, 2))
                    S = ST.gsegs(rec["clean"])
                    isa = ST.on_any(S, art)
                    con = np.asarray(rec.get("connector_segs", []), float).reshape(-1, 2, 2)
                    isc = ST.on_any(S, con) & ~isa
                    ax.add_collection(LineCollection(S[~isa & ~isc], colors=C_GEN, linewidths=0.6, zorder=3))
                    ax.add_collection(LineCollection(S[isa], colors=C_ART, linewidths=1.4, zorder=4, path_effects=halo))
                    ax.add_collection(LineCollection(S[isc], colors=C_CON, linewidths=1.6, zorder=5, path_effects=halo))
                    d = r["arms"][k]
                    mm = lambda key, fmt, sc=1: ("–" if d.get(key) is None else
                                                 f"{sc * d[key][0]:{fmt}} [{sc * d[key][1]:{fmt}}–{sc * d[key][2]:{fmt}}]")
                    sub = [f"km in unit {mm('km_unit', '.1f')}; pieces {mm('pieces', '.0f')}",
                           f"dead ends {mm('deadend_share', '.0f', 100)} %; block {mm('block_median_ha', '.2f')} ha",
                           f"> 15 % grade {mm('share_gt15_unit', '.0f', 100)} %; tortuosity {mm('tortuosity', '.3f')}",
                           f"M1 density error {mm('m1_logerr', '.2f')}; on > 30 % land {mm('share_len_on_gt30_land', '.0f', 100)} %"]
            for g in getattr(poly, "geoms", [poly]):
                px, py = g.exterior.xy
                ax.plot(px, py, color="#ffd21f", lw=1.5, zorder=20, path_effects=dark)
            ax.plot([150, 1150], [150, 150], color="k", lw=4, zorder=22)
            ax.text(650, 220, "1 km", ha="center", fontsize=10, zorder=22, bbox=dict(fc="w", ec="none", alpha=.8))
            ax.set_xlim(0, L)
            ax.set_ylim(0, L)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            head = f"{LABEL[site]} — {title[k]}" if col == 0 else title[k] + ("" if k == "real" else ", seed 1 shown")
            ax.set_title(head, fontsize=15, fontweight="bold", loc="left", pad=8 + 17.5 * len(sub))
            ax.text(0, 1.006, "\n".join(sub), transform=ax.transAxes, fontsize=12, va="bottom", color="#333",
                    linespacing=1.3)
    leg = [Line2D([], [], color=C_REAL, lw=2, label="real OSM streets (vehicular)"),
           Line2D([], [], color=C_GEN, lw=2, label="generated local streets"),
           Line2D([], [], color=C_ART, lw=2.2, label="procedural main roads (identical in every arm)"),
           Line2D([], [], color=C_CON, lw=2.4, label="E: component connectors"),
           Patch(fc="#d9822b", alpha=0.35, label="land > 30 % slope"),
           Line2D([], [], color="#ffd21f", lw=1.8, label="unit outline", path_effects=dark)]
    fig.legend(handles=leg, loc="upper left", bbox_to_anchor=(0.01, 0.975), ncol=6, frameon=False, fontsize=13)
    fig.suptitle("M21 ablation: the same rules and main roads, only the local step proposer changes "
                 "(captions: mean [min–max] over seeds 1–3)", x=0.01, ha="left", fontsize=21, fontweight="bold", y=0.995)
    notes = (f"Exploratory. Configuration {CFG} (X1's best C-proc) for every arm. Random walk: Gaussian turns, decile "
             "step lengths, degree-wise STOP probabilities, class / structure marginals, all fitted to the neural arm on "
             "KAIST (one pilot correction; 'fit on this town': the same fit to the neural arm's runs on that town), fed to the same SMC, potentials and density gate. Grid: straight 25 m steps "
             "and right-angle branches with the random walk's STOP probabilities. M1 density error = mean over slope "
             "classes of |log(generated / real density)|. Steep towns are train-H.")
    fig.text(0.01, 0.04, textwrap.fill(notes, 260), fontsize=12, va="top", linespacing=1.4)
    out = FIGS / "ablation_neural_vs_random.png"
    _guard_out(out)
    fig.savefig(out, dpi=a.dpi)
    print(out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "fit", "measure", "table", "fig"])
    ap.add_argument("--site", default="KAIST", choices=SITES)
    ap.add_argument("--arm", default="neural", choices=ARMS)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--access", action="store_true")
    ap.add_argument("--dpi", type=int, default=70)
    a = ap.parse_args()
    return {"run": stage_run, "fit": stage_fit, "measure": stage_measure, "table": stage_table, "fig": stage_fig}[a.stage](a)


if __name__ == "__main__":
    sys.exit(main())
