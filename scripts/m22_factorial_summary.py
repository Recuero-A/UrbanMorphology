"""All-pairs controls study: analysis (fixed in docs/M22_LOG.md "All-pairs controls study: implementation" and
"... analysis details", 28 Dec 2026, written before any result was read).

Per run (town x generation x pass variant; closure arm) the responses below; per response a linear model with town
fixed effects, the 10 main effects and the 45 two-control interactions (+-1 coding). The design is orthogonal within
every complete town, so the least-squares coefficients are the within-town contrasts mean(y * x) averaged over towns.
Interaction size = 2 |beta_ij| (half the change of one control's effect between the two levels of the other; log
scale). 95 % CIs: town-clustered bootstrap, 2,000 resamples (percentile); p: centred bootstrap (share of
|beta* - beta| >= |beta|); Holm over the 45 pairs per response. Threshold: twice the median over the 71 E3 towns of
|y(seed 1) - y(seed 2)| in the E3 base setting (closure arm, default variant, post-hoc fixed base), same transform.
Coupled = Holm p < 0.05 and size > threshold. Hard controls: share satisfied in each of the 4 cells of every pair (where
the control applies); coupled if any cell < 100 %.
    python scripts/m22_factorial_summary.py [--min-towns 1] [--out DIR]     -> outputs/m22/factorial/summary/
    (results are read from $E3_OUT/results, default outputs/m22/factorial/results)
"""
from __future__ import annotations

import gzip
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import m22_factorial as FX  # noqa: E402

OUT = FX.OUT / "summary"
E3_BASE = ROOT / "outputs" / "m22" / "e3_fix" / "results"
B_BOOT = 2000
# soft responses: name -> (function of gen dict, floor); log(value + floor). Composite = median over the six §5
# measures of |log((gen + f) / (real + f))| (no log transform on top).
COMPOSITE = {"dead_end_link_share": 0.01, "main_link_share": 0.01, "link_med_m": 1.0, "blocks_per_junction": 0.01,
             "sharp_bends_per_km": 0.5, "blocks_ge_min_share": 0.01}
SOFT = {"junctions_per_km2": 1.0, "sharp_bends_per_km": 0.5, "blocks_ge_min_share": 0.01,
        "dead_end_link_share": 0.01, "main_link_share": 0.01, "link_med_m": 1.0, "blocks_per_junction": 0.01,
        "km_per_km2": 0.1, "blocks_per_km2": 1.0, "grade_share_over_12": 0.01}


def load(f):
    with gzip.open(f) as fh:
        return json.load(fh)


def measures(g: dict) -> dict:
    out = {k: g.get(k) for k in SOFT if k != "blocks_per_junction"}
    j, b = g.get("junctions") or 0, g.get("blocks") or 0
    out["blocks_per_junction"] = b / j if j else 0.0
    return {k: (np.nan if v is None else float(v)) for k, v in out.items()}


def composite(gen: dict, real: dict) -> float:
    v = [abs(np.log((gen[k] + f) / (real[k] + f))) for k, f in COMPOSITE.items()
         if np.isfinite(gen.get(k, np.nan)) and np.isfinite(real.get(k, np.nan))]
    return float(np.median(v)) if v else np.nan


def rows():
    import pandas as pd
    out = []
    for t in FX._T:
        for gi, g in FX.GENS.items():
            f = FX.E3.result_file(f"{t}__s{FX.SEED}__fx{gi:02d}")
            if not f.exists():
                continue
            r = load(f)
            real = measures(r["real"])
            for vn, (gv, hv) in g["variants"].items():
                d = r["variants"][vn]["closure"]
                c = d["controls"]
                gen = measures(d["gen"])
                lv = {**g["levels"], "G": gv, "H": hv, "J": g["J"], "K": g["K"]}
                ok = {"hard_grade": c["drivable_edges_over_cap"] == 0,
                      "hard_path_grade": c["paths_over_max_path"] == 0 if hv > 0 else np.nan,
                      "hard_no_stairs": c["path_edges"] == 0 if hv < 0 else np.nan,
                      "hard_connected": c["drivable_components_without_main"] == 0 if g["J"] > 0 else np.nan,
                      "one_piece": c["drivable_pieces"] <= 1 if g["J"] > 0 else np.nan,
                      "hard_start": c["start_dist_m"] <= FX.E3.ON_NET_M,
                      "hard_connect_to": (c["connect_to_on_net"] == c["connect_to_reached_by_router"]
                                          if c.get("connect_to_n", 0) > 0 else np.nan),
                      "hard_region": c.get("outside_region_m", 0.0) <= 1e-6 if lv["D"] > 0 else np.nan}
                out.append({"town": t, "set": FX._T[t], "gen": gi, "variant": vn, **lv, **ok,
                            "drivable_km": c["drivable_km"], "mains_km": r["mains"]["km"],
                            **{f"y_{k}": np.log(gen[k] + SOFT[k]) for k in SOFT},
                            "y_composite": composite(gen, real)})
    return pd.DataFrame(out)


def thresholds():
    """2 x median over E3 towns of |y(s1) - y(s2)| (E3 base, closure arm, default variant)."""
    th = {}
    vals = {k: [] for k in list(SOFT) + ["composite"]}
    files = sorted(E3_BASE.glob("*__s1__base.json.gz"))
    for f1 in files:
        f2 = Path(str(f1).replace("__s1__", "__s2__"))
        if not f2.exists():
            continue
        ys = []
        for f in (f1, f2):
            r = load(f)
            d = r["variants"]["default"]["closure"]
            gen, real = measures(d["gen"]), measures(r["real"])
            ys.append({**{k: np.log(gen[k] + SOFT[k]) for k in SOFT}, "composite": composite(gen, real)})
        for k in vals:
            vals[k].append(abs(ys[0][k] - ys[1][k]))
    for k, v in vals.items():
        v = np.asarray(v, float)
        th[k] = float(2 * np.nanmedian(v)) if np.isfinite(v).any() else np.nan
    th["_towns"] = len(files)
    return th


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def effects(df, ycol, rng):
    """beta for 10 mains + 45 pairs (town fixed effects; complete towns only), bootstrap CIs and p."""
    F = FX.FACTORS
    pairs = list(itertools.combinations(range(10), 2))
    towns = sorted(df.town.unique())
    per_town = []
    for t in towns:
        d = df[df.town == t]
        y = d[ycol].to_numpy(float)
        X = d[F].to_numpy(float)
        ok = np.isfinite(y)
        y, X = y[ok] - y[ok].mean(), X[ok]
        cols = [X[:, i] for i in range(10)] + [X[:, i] * X[:, j] for i, j in pairs]
        M = np.stack(cols, 1)
        b, *_ = np.linalg.lstsq(M, y, rcond=None)                 # = mean(y * x) when the town is complete
        per_town.append(b)
    B = np.array(per_town)
    est = B.mean(0)
    idx = rng.integers(0, len(towns), size=(B_BOOT, len(towns)))
    boot = B[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    p = np.clip(((np.abs(boot - est) >= np.abs(est)).sum(0) + 1) / (B_BOOT + 1), 0, 1)
    names = F + [f"{F[i]}x{F[j]}" for i, j in pairs]
    return names, est, lo, hi, p


def main():
    import pandas as pd
    a = sys.argv[1:]
    min_towns = int(a[a.index("--min-towns") + 1]) if "--min-towns" in a else 30
    global OUT
    if "--out" in a:                       # post-hoc analyses write elsewhere (the pre-registered summary is kept)
        OUT = Path(a[a.index("--out") + 1])
    df = rows()
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "factorial_runs.csv", index=False)
    n_runs = df.groupby("town").size()
    complete = n_runs[n_runs == 128].index
    df = df[df.town.isin(complete)]
    print(f"{len(complete)} complete towns of {len(FX._T)}; {len(df)} runs")
    if len(complete) < min_towns:
        print("not enough complete towns for the analysis (--min-towns)")
        return 1
    th = thresholds()
    rng = np.random.default_rng(20261228)
    res, maps = [], {}
    for ycol in [c for c in df.columns if c.startswith("y_")]:
        k = ycol[2:]
        names, est, lo, hi, p = effects(df, ycol, rng)
        pp = holm(p[10:])
        for n_, e, l_, h_, p_, i in zip(names, est, lo, hi, p, range(len(names))):
            is_pair = i >= 10
            size = 2 * abs(e) if is_pair else 2 * e          # main effect: change high vs low (log scale)
            res.append({"response": k, "term": n_, "beta": e, "ci_lo": l_, "ci_hi": h_, "p_boot": p_,
                        "p_holm": pp[i - 10] if is_pair else np.nan, "size": size, "threshold": th.get(k, np.nan),
                        "coupled": bool(is_pair and pp[i - 10] < 0.05 and size > th.get(k, np.inf))})
    R = pd.DataFrame(res)
    R.to_csv(OUT / "factorial_effects.csv", index=False)
    # hard controls: share satisfied in each cell of every pair
    hard = []
    for h in [c for c in df.columns if c.startswith("hard_") or c == "one_piece"]:
        d = df[df[h].notna()]
        for i, j in itertools.combinations(FX.FACTORS, 2):
            cells = d.groupby([i, j])[h].agg(lambda s: float(np.mean(s.astype(bool))))
            hard.append({"control": h, "pair": f"{i}x{j}", "min_cell_share": float(cells.min()) if len(cells) else np.nan,
                         "cells": json.dumps({f"{a_},{b_}": v for (a_, b_), v in cells.items()}),
                         "overall": float(d[h].astype(bool).mean()) if len(d) else np.nan})
    Hh = pd.DataFrame(hard)
    Hh.to_csv(OUT / "factorial_hard.csv", index=False)
    summ = {"complete_towns": int(len(complete)), "runs": int(len(df)), "thresholds": th,
            "coupled_pairs": {r: R[(R.response == r) & R.coupled].term.tolist() for r in R.response.unique()},
            "hard_overall": {h: float(g.overall.iloc[0]) for h, g in Hh.groupby("control")},
            "hard_pairs_below_100": {h: g[g.min_cell_share < 1].pair.tolist() for h, g in Hh.groupby("control")}}
    (OUT / "factorial_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
