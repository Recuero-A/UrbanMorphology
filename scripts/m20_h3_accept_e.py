"""Milestone 20, D5 ruling 3 acceptance e (docs/M20_LOG.md D5, D4b): at the selected kappa (1.25, F11), on Petra,
Machu Picchu and KAIST (none of them study data), M18's geo_connected (not in the D3 suite) is at most 0.05 below
A0 (J, delta = 0).

Declared in D4b before any run of this script:
* Arms: A0 (J, delta = 0) ungated, and A0 + H3 (kappa 1.25, rho_c = data/processed/m20/h3/rho_c_trainh.json).
* Seeds 1-3 (M18's site seeds) at every site; the comparison is on seed means, as M18 D13's site margins.
* Petra / Machu Picchu: the M18/M19 site domain (site_benchmark.Site, 2048 m); the generator is m19_arms.job's site
  branch (as scripts/m20_h3.py petra) with ``m20_devlook.a0_params("none")``; the gate field is the GLO-30 4 m domain
  averaged to 32 m (``field`` "glo"; F9 note 4: these sites have no FABDEM 32 m record).
* KAIST: the M20 whole-town record (4096 m), through ``m20_devlook.a0_job`` exactly as F9 / F12 (field "t32"). Seeds
  1-2 of both arms are the stored runs (look/ and kaist_fit_k1.25/); seed 3 of both arms is run here.
* geo_connected exactly as m18_joint_round.stage_whole_report: SiteField(site, big, mask) (GLO-30 bare proxy, land =
  the city mask, dry and valid), geo_points(name, F, n = round(60 x land km2 / 0.262144)), the graph cropped by
  site_benchmark.crop to the city mask, geo_access(..., closed=False), geo_stats. KAIST's city mask is its 2048 m
  square (towns/KAIST/city_mask.npz). largest_piece_share (site_benchmark.city_stats) is reported, descriptive only.
* Pass: at every site, mean(gated) >= mean(ungated) - 0.05. All or nothing (D5 ruling 3); a failure means H3 = the
  identity (the declared fallback).

    python scripts/m20_h3_accept_e.py site --name petra|machu_picchu --seed S --arm ungated|gated
    python scripts/m20_h3_accept_e.py kaist --seed 3 --arm ungated|gated
    python scripts/m20_h3_accept_e.py report
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

H3 = ROOT / "data" / "processed" / "m20" / "h3"
OUT = H3 / "accept_e"
RHO = H3 / "rho_c_trainh.json"
KAPPA = 1.25
SEEDS = (1, 2, 3)
SITES = ("petra", "machu_picchu", "KAIST")
MARGIN = 0.05
KAIST_DIRS = {"ungated": ROOT / "data" / "processed" / "m20" / "kaist" / "wholetown" / "look",
              "gated": H3 / "kaist_fit_k1.25"}


def _nice():
    try:
        if os.nice(0) < 10:
            os.nice(10 - os.nice(0))
    except OSError:
        pass
    import torch
    torch.set_num_threads(1)


def gfile(name, seed, arm) -> Path:
    return OUT / "graphs" / f"{name}__{arm}__s{seed}.pkl"


# ---------------------------------------------------------------- Petra / Machu Picchu
def stage_site(a) -> int:
    _nice()
    import site_benchmark as sb
    from m16_kaist_all import AnchoredGlobalNet
    from m19_arms import Arm
    from m20_devlook import a0_params
    from urbanmorph.experiments.backbones import load_backbone
    from urbanmorph.experiments.methods import method
    from urbanmorph.graphs.density_gate import DensityGate, Gate, GateField, load_rho
    from urbanmorph.graphs.m14_sampler import net_preset
    from urbanmorph.graphs.tc_potentials import Potentials
    f = gfile(a.name, a.seed, a.arm)
    if f.exists():
        return 0
    pots = Potentials.load(ROOT / "configs" / "m13_potentials" / "TN.json")
    m = method("NA-SMC")
    model, names, norm, _ = load_backbone("TNg_s0", "cpu")
    over = a0_params("none")
    cfg = net_preset(m.preset, **{**m.overrides, **over})
    t0, c0 = time.time(), time.process_time()
    site = sb.Site(a.name)
    big = site.domain()
    if a.arm == "gated":
        class S_(DensityGate, Arm, AnchoredGlobalNet):
            pass
    else:
        class S_(Arm, AnchoredGlobalNet):
            pass
    sm = S_(model, {**big, "site": f"{site.cfg['id']}_NA-SMC"}, site.L, names, norm, pots, cfg)
    sm.anchor = None
    if a.arm == "gated":
        sm.h3 = Gate(KAPPA, load_rho(json.loads(RHO.read_text())), GateField.from_domain(big, site.L))
    sm._arm_init("A0", a.seed)
    sm.voc_log = None
    gs = sm.run(a.seed)
    rec = {"name": a.name, "seed": a.seed, "arm": a.arm, "params": {k: (list(v) if isinstance(v, tuple) else v)
                                                                    for k, v in over.items()},
           "graph": gs[0], "seconds": time.time() - t0, "cpu_s": time.process_time() - c0,
           "h3": sm.h3.summary() if a.arm == "gated" else None}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".tmp").write_bytes(pickle.dumps(rec))
    f.with_suffix(".tmp").rename(f)
    print(json.dumps({k: v for k, v in rec.items() if k != "graph"}, default=str), flush=True)
    return 0


# ---------------------------------------------------------------- KAIST seed 3
def stage_kaist(a) -> int:
    _nice()
    import m20_devlook as DL
    from m20_kaist_wholetown import guard, kaist_paths
    guard()
    P = kaist_paths()
    DL.paths = lambda split: P
    gate = {"kappa": KAPPA, "rho": str(RHO), "shadow": False, "field": "t32"} if a.arm == "gated" else None
    base = OUT / "kaist" / a.arm
    t0 = time.time()
    r = DL.a0_job(("kaist", "KAIST", a.seed, "none", base, False) + ((gate,) if gate else ()))
    print(json.dumps({**DL.scrub(r), "wall_s": time.time() - t0}, default=DL._default), flush=True)
    return 0


def kaist_graph(seed, arm):
    import m20_devlook as DL
    from urbanmorph.experiments.graph_io import graph_from_json
    d = KAIST_DIRS[arm] if seed in (1, 2) else OUT / "kaist" / arm
    return DL.get_jgz(d / "J_delta-none" / "KAIST" / "a0" / f"s{seed:02d}.json.gz"), graph_from_json


# ---------------------------------------------------------------- report
def stage_report(a) -> int:
    import site_benchmark as sb
    from m18_terrain_potentials import GEO_N, SiteField, geo_access, geo_points, geo_stats
    res = {"rule": "acceptance e (D5 ruling 3): mean over seeds 1-3 of geo_connected, gated (kappa 1.25) >= ungated "
                   "A0 (J, delta = 0) - 0.05, at every site", "kappa": KAPPA, "sites": {}}
    for name in SITES:
        if name == "KAIST":
            import m20_devlook as DL
            from m20_kaist_wholetown import guard, kaist_paths
            from m20_towns import TownSite
            guard()
            P = kaist_paths()
            site = TownSite("KAIST", P)
            big = site.domain()
            mask = np.load(P.towns / "KAIST" / "city_mask.npz")["mask"]
        else:
            site = sb.Site(name)
            big = site.domain()
            mask = np.load(site.data / "city_mask.npz")["mask"]
        sb.G.update(site=site, mask=mask)                 # city_stats reads these (as after site_benchmark.init)
        F = SiteField(site, big, mask)
        land_km2 = float(F.land.sum() * 16 / 1e6)
        pts = geo_points(name, F, n=int(round(GEO_N * land_km2 / 0.262144)))
        rows = []
        for arm in ("ungated", "gated"):
            for s in SEEDS:
                if name == "KAIST":
                    rec, gfj = kaist_graph(s, arm)
                    g = gfj(rec["graph"])
                    src = "stored" if s in (1, 2) else "run here"
                else:
                    f = gfile(name, s, arm)
                    if not f.exists():
                        rows.append({"arm": arm, "seed": s, "missing": True})
                        continue
                    g = pickle.loads(f.read_bytes())["graph"]
                    src = "run here"
                gc = sb.crop(g, mask, site)
                cs = sb.city_stats(gc)
                rows.append({"arm": arm, "seed": s, "source": src, **geo_stats([geo_access(gc, *pts, closed=False)]),
                             "largest_piece_share": cs["largest_piece_share"],
                             "km_per_km2": cs["street_km_per_km2"]})
                print(name, arm, s, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
        ok = [r for r in rows if not r.get("missing")]
        mean = {arm: {k: float(np.nanmean([r[k] for r in ok if r["arm"] == arm]))
                      for k in ("geo_connected", "largest_piece_share", "km_per_km2", "access_60")}
                for arm in ("ungated", "gated")}
        n = {arm: sum(r["arm"] == arm for r in ok) for arm in ("ungated", "gated")}
        passed = (n["ungated"] == 3 and n["gated"] == 3
                  and mean["gated"]["geo_connected"] >= mean["ungated"]["geo_connected"] - MARGIN)
        res["sites"][name] = {"land_km2": land_km2, "geo_points": len(pts[0]), "rows": rows, "mean": mean, "n": n,
                              "difference": mean["gated"]["geo_connected"] - mean["ungated"]["geo_connected"],
                              "pass": bool(passed)}
    res["pass"] = all(v["pass"] for v in res["sites"].values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: {"mean": v["mean"], "diff": v["difference"], "pass": v["pass"]}
                      for k, v in res["sites"].items()}, indent=1), "\nPASS" if res["pass"] else "\nFAIL", flush=True)
    return 0 if res["pass"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["site", "kaist", "report"])
    ap.add_argument("--name", default="petra", choices=["petra", "machu_picchu"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arm", default="ungated", choices=["ungated", "gated"])
    a = ap.parse_args()
    return {"site": stage_site, "kaist": stage_kaist, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    raise SystemExit(main())
