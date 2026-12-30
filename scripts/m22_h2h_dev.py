"""M22 head-to-head, Task A on the 30 development towns (E2 fold 0; protocol §3, §6, D8), after every Task A arm was
settled (9 frozen, Gu 2024 failing §4.6; configs/m22_h2h_frozen_taskA.json).

    python scripts/m22_h2h_dev.py jobs > outputs/m22/h2h/dev/jobs_dev.txt     # every arm's frozen setting, 5 knobs
    H2H_TUNE_OUT=outputs/m22/h2h/dev python scripts/m22_h2h_tune.py pool outputs/m22/h2h/dev/jobs_dev.txt
    python scripts/m22_h2h_dev.py analyse        -> outputs/m22/h2h/dev/analysis.json (registered analysis, below)

Registered analysis (protocol §5, §6, D4b, D6; fixed in docs/M22_LOG.md before any result was read):
* per arm setting and town, the "+ shared pass" composite and each measure's |log ratio| at the town's real
  junctions/km2, by linear interpolation between the two bracketing knob settings (nearest setting when not bracketed,
  flagged); a failed run (failure record, or a pass output with no drivable edge) is left out of the sweep, which is the
  D6 "nearest successful knob" rule; a town where every knob failed is dropped from that arm (reported);
* C1 contrasts: delta = composite(baseline) - composite(ours tuned) per town; mean delta, 95 % paired bootstrap CI
  (10,000 resamples of towns, seed 0), two-sided p = 2 min(P*(mean <= 0), P*(mean >= 0)); Holm at 0.05 over the
  11-contrast family of amendment B2, contrasts not (yet) available counted as p = 1 (conservative; Gu 2024 failed
  §4.6, the 2 Task B contrasts are not run yet);
* registered secondary: per town, the number of the six measures on which ours is closer to real; a town counts for ours
  above 3, against below 3, ties dropped; two-sided sign test;
* the secondary arm "ours (frozen 28 Dec + E)" gets the same contrasts, reported without a claim;
* amendment I (protocol §19, fixed before any result was read): three extra secondary scores, each per run on the
  "+ shared pass" graph and interpolated like the composite: S1 the mean and S2 the largest of the six |log ratios|,
  S3 the |log ratio| of main_link_share after main pieces shorter than 400 m are demoted to local streets (generated
  and real alike). Ours tuned vs each of the 8 baselines: mean delta, paired bootstrap CI (seeds 1-3), Holm within
  each score. Secondary results, reported however they come out.

Arms: ours (tuned, amendment H: C4, widened knobs), ours frozen 28 Dec + E (secondary: C1, knobs x0.5-x2) and the 8
baselines at their frozen configuration and knob settings; seed 1. Slow arms first, so the pool ends evenly.
Results are development results (§3). Records go to outputs/m22/h2h/dev/<arm>/ as scripts/m22_h2h.py writes them.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "configs" / "m22_h2h_frozen_taskA.json"
ORDER = ["learned_A0", "ntg", "ours", "tracer", "lcp", "rule_infill", "emilien", "galin_P", "citygen"]


def dev_towns():
    T = json.loads((ROOT / "outputs" / "m22" / "e2" / "towns.json").read_text())
    out = sorted(t["id"] for t in T if t["fold"] == 0)
    assert len(out) == 30, len(out)
    return out


def settings():
    d = json.loads(FROZEN.read_text())
    s = {a: (v["cfg"], v["knobs"]) for a, v in d["arms"].items()}
    s.update({a: (v["cfg"], v["knobs"]) for a, v in d["arms_F"].items() if isinstance(v, dict) and "cfg" in v})
    assert "gu" not in s and d["gu"]["status"].startswith("failed")
    ours = [("ours", d["ours_tuned"]["cfg"], d["ours_tuned"]["knobs"]), ("ours", "C1", d["ours"]["knobs"])]
    return s, ours


def jobs():
    s, ours = settings()
    assert set(s) | {"ours"} == set(ORDER), sorted(s)
    out = []
    for arm in ORDER:
        rows = ours if arm == "ours" else [(arm, *s[arm])]
        for a, cfg, knobs in rows:
            out += [f"{a}|{t}|1|{k:g}|{cfg}" for t in dev_towns() for k in knobs]
    return out


OUT = Path(os.environ.get("H2H_TUNE_OUT", ROOT / "outputs" / "m22" / "h2h" / "dev"))
FAMILY = ["galin_P", "tracer", "lcp", "citygen", "learned_A0", "rule_infill", "emilien", "ntg", "gu",
          "taskB_rule_infill", "taskB_ntg"]                                   # amendment B2: 11 contrasts
PRIMARY, SECONDARY = ("ours", "C4"), ("ours", "C1")
MIN_MAIN_M = 400.0                  # amendment I, S3: a connected main piece shorter than this is a fragment
EXTRA = {"S1_mean": 1, "S2_worst": 2, "S3_main_link_corrected": 3}           # score -> bootstrap seed


def demote_fragments(N, E, C, min_m=MIN_MAIN_M):
    """Class 0-1 edges in connected main pieces (joined at shared nodes) shorter than min_m become class 2."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    N, E, C = np.asarray(N, float).reshape(-1, 2), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int).copy()
    M = np.flatnonzero(np.isin(C, (0, 1)))
    if not len(M):
        return C
    A = coo_matrix((np.ones(len(M)), (E[M, 0], E[M, 1])), shape=(len(N), len(N)))
    _, lab = connected_components(A, directed=False)
    Le = np.hypot(*(N[E[M, 0]] - N[E[M, 1]]).T)
    tot = np.bincount(lab[E[M, 0]], weights=Le, minlength=lab.max() + 1)
    C[M[tot[lab[E[M, 0]]] < min_m]] = 2
    return C


_TOWN = {}


def town_ctx(sid):
    """Region polygon, crop origin and the real graph's corrected main-link share (S3), once per town and process."""
    if sid not in _TOWN:
        import m22_e0_diagnosis as E0
        import m22_hier as H
        real, site, dom, (ox, oy) = H.crop_inputs(sid)
        Cpoly = E0.unit_C(real, ox, oy)
        g = real["vehicular"]["unit_native"]
        RN, RE, RC = np.asarray(g.nodes, float), np.asarray(g.edges, int), np.asarray(g.edge_class, int)
        _TOWN[sid] = {"Cpoly": Cpoly, "ox": ox, "oy": oy, "real_raw": H.added_measures(RN, RE, RC, Cpoly, 1.0)[
            "main_link_share"], "real_s3": H.added_measures(RN, RE, demote_fragments(RN, RE, RC), Cpoly, 1.0)[
            "main_link_share"]}
    return _TOWN[sid]


def corrected_link(r, sid, check=False):
    import m22_hier as H
    c = town_ctx(sid)
    assert np.allclose(r["crop_origin"], [c["ox"], c["oy"]])
    g = r["shared"]["graph"]
    N = np.asarray(g["nodes"], float).reshape(-1, 2) + [c["ox"], c["oy"]]
    E, C = np.asarray(g["edges"], int).reshape(-1, 2), np.asarray(g["cls"], int)
    land = r["shared"]["gen"]["land_km2"]
    if check:                       # plumbing: the unchanged measure reproduces the stored value (not printed);
        a, b = H.added_measures(N, E, C, c["Cpoly"], land)["main_link_share"], r["shared"]["gen"]["main_link_share"]
        assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-4, (sid, r["arm"], r["knob"])   # graphs kept to 1 mm
    return H.added_measures(N, E, demote_fragments(N, E, C), c["Cpoly"], land)["main_link_share"]


def load(arm, sid, knob, cfg):
    f = OUT / arm / f"{sid}__s1__k{knob:g}__{cfg}.json.gz"
    if not f.exists():
        return None if not (OUT / "failures" / arm / f"{sid}__s1__k{knob:g}__{cfg}.json").exists() else "failed"
    r = json.load(gzip.open(f))
    if r["shared"]["gen"].get("km", 0.0) <= 0 or r["shared"]["controls"].get("drivable_pieces", 1) == 0:
        return "failed"
    return r


def matched(arm, cfg, knobs, sid):
    """Composite and per-measure |log ratio| at the real junctions/km2 (D4b); None if every knob failed."""
    from m22_factorial_summary import COMPOSITE, measures
    from m22_h2h_tune import interp
    recs = [load(arm, sid, k, cfg) for k in knobs]
    if any(r is None for r in recs):
        raise SystemExit(f"incomplete: {arm} {cfg} {sid}")
    ok = [(k, r) for k, r in zip(knobs, recs) if r != "failed"]
    if not ok:
        return None
    real = ok[0][1]["real"]
    rm = measures(real)
    x = [r["shared"]["gen"].get("junctions_per_km2", 0.0) for _, r in ok]
    target = real["junctions_per_km2"]
    comp, bracketed = interp(list(zip(x, [r["shared"]["composite"] for _, r in ok])), target)
    per = {}
    for m, f in COMPOSITE.items():
        v = [abs(np.log((measures(r["shared"]["gen"])[m] + f) / (rm[m] + f))) for _, r in ok]
        if all(np.isfinite(v)) and np.isfinite(rm[m]):
            per[m] = interp(list(zip(x, v)), target)[0]
    # amendment I: S1 / S2 per run, then interpolated like the composite
    extra, lr = {}, []
    for _, r in ok:
        g = measures(r["shared"]["gen"])
        lr.append([abs(np.log((g[m] + f) / (rm[m] + f))) for m, f in COMPOSITE.items()
                   if np.isfinite(g.get(m, np.nan)) and np.isfinite(rm.get(m, np.nan))])
    extra["S1_mean"] = interp(list(zip(x, [float(np.mean(v)) for v in lr])), target)[0]
    extra["S2_worst"] = interp(list(zip(x, [float(np.max(v)) for v in lr])), target)[0]
    c = town_ctx(sid)
    assert real["main_link_share"] == c["real_raw"] or (np.isnan(real["main_link_share"]) and np.isnan(c["real_raw"]))
    g3 = [(xx, corrected_link(r, sid, check=(i == 0))) for i, (xx, (_, r)) in enumerate(zip(x, ok))]
    g3 = [(xx, v) for xx, v in g3 if np.isfinite(v)]
    s3 = None
    if g3 and np.isfinite(c["real_s3"]):
        s3 = interp([(xx, abs(np.log((v + 0.01) / (c["real_s3"] + 0.01)))) for xx, v in g3], target)[0]
        extra["S3_raw_gen"] = interp(g3, target)[0]
    extra["S3_main_link_corrected"] = s3
    extra["S3_raw_real"] = c["real_s3"]
    return {"composite": comp, "bracketed": bracketed, "per_measure": per, "failed_knobs": len(knobs) - len(ok),
            "real_junctions_per_km2": target, "extra": extra}


def _matched(job):
    return job, matched(*job)


def holm(p: dict, alpha=0.05):
    order = sorted(p, key=lambda k: p[k])
    m, out, stop = len(order), {}, False
    for i, k in enumerate(order):
        stop = stop or p[k] > alpha / (m - i)
        out[k] = not stop
    return out


def analyse():
    from scipy.stats import binomtest
    s, ours = settings()
    T = dev_towns()
    from multiprocessing import Pool
    ours_set = {cfg: (cfg, knobs) for _, cfg, knobs in ours}
    labs = {a: (a, c, k) for a, (c, k) in s.items()}
    labs.update({lab: (a, c, ours_set[c][1]) for lab, (a, c) in (("ours", PRIMARY), ("ours_frozen28", SECONDARY))})
    jobs_ = [(a, c, tuple(k), t) for a, c, k in labs.values() for t in T]
    with Pool(int(os.environ.get("DEV_WORKERS", "8"))) as pool:
        got = dict(pool.map(_matched, jobs_, chunksize=1))
    res = {lab: {t: got[(a, c, tuple(k), t)] for t in T} for lab, (a, c, k) in labs.items()}
    rng = np.random.default_rng(0)
    out = {"towns": T, "arms": {}, "contrasts": {}, "secondary_contrasts": {}}
    for a, per in res.items():
        ok = {t: v for t, v in per.items() if v is not None}
        out["arms"][a] = {"towns_scored": len(ok), "dropped": sorted(set(T) - set(ok)),
                          "median_composite": float(np.median([v["composite"] for v in ok.values()])),
                          "not_bracketed": sorted(t for t, v in ok.items() if not v["bracketed"]),
                          "per_town": per}
    for lab, key in (("ours", "contrasts"), ("ours_frozen28", "secondary_contrasts")):
        for a in s:
            both = [t for t in T if res[a][t] is not None and res[lab][t] is not None]
            d = np.array([res[a][t]["composite"] - res[lab][t]["composite"] for t in both])
            Bb = rng.integers(0, len(both), size=(10000, len(both)))
            bm = d[Bb].mean(1)
            p = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
            wins = []
            for t in both:
                pa, po = res[a][t]["per_measure"], res[lab][t]["per_measure"]
                wins.append(sum(po[m] < pa[m] for m in po if m in pa))
            w = np.array(wins)
            n_for, n_against = int((w > 3).sum()), int((w < 3).sum())
            sign_p = float(binomtest(n_for, n_for + n_against).pvalue) if n_for + n_against else 1.0
            out[key][a] = {"towns": len(both), "mean_delta": float(d.mean()), "median_delta": float(np.median(d)),
                           "ci95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))], "p": p,
                           "measures_closer_per_town": wins, "towns_for_ours": n_for, "towns_against": n_against,
                           "sign_test_p": sign_p}
    pf = {c: out["contrasts"][c]["p"] if c in out["contrasts"] else 1.0 for c in FAMILY}
    rej = holm(pf)
    for c, v in out["contrasts"].items():
        v["holm_reject"] = rej[c]
        v["reading"] = ("ours better" if v["mean_delta"] > 0 else "ours worse") if rej[c] else "no difference"
    out["holm_family"] = {"p": pf, "reject": rej, "note": "11 contrasts (B2); gu (failed §4.6) and the 2 Task B "
                                                          "contrasts counted as p = 1 until available"}
    out["extra_secondary"] = {}                                       # amendment I (protocol §19)
    for sc, seed in EXTRA.items():
        r2, ps, rows = np.random.default_rng(seed), {}, {}
        for a in s:
            both = [t for t in T if res[a][t] is not None and res["ours"][t] is not None
                    and res[a][t]["extra"][sc] is not None and res["ours"][t]["extra"][sc] is not None]
            d = np.array([res[a][t]["extra"][sc] - res["ours"][t]["extra"][sc] for t in both])
            bm = d[r2.integers(0, len(both), size=(10000, len(both)))].mean(1)
            ps[a] = float(min(1.0, 2 * min((bm <= 0).mean(), (bm >= 0).mean())))
            rows[a] = {"towns": len(both), "dropped": sorted(set(T) - set(both)), "mean_delta": float(d.mean()),
                       "median_delta": float(np.median(d)), "ci95": [float(np.percentile(bm, 2.5)),
                                                                     float(np.percentile(bm, 97.5))], "p": ps[a]}
        rj = holm(ps)
        for a in rows:
            rows[a]["holm_reject"] = rj[a]
            rows[a]["reading"] = ("ours better" if rows[a]["mean_delta"] > 0 else "ours worse") if rj[a] else \
                "no difference"
        med = {lab: float(np.median([v["extra"][sc] for v in res[lab].values()
                                      if v is not None and v["extra"][sc] is not None])) for lab in res}
        out["extra_secondary"][sc] = {"contrasts": rows, "median_per_arm": med}
    out["extra_secondary"]["S3_raw_share_median"] = {
        lab: float(np.median([v["extra"]["S3_raw_gen"] for v in res[lab].values()
                              if v is not None and "S3_raw_gen" in v["extra"]])) for lab in res}
    out["extra_secondary"]["S3_raw_share_median"]["real"] = float(np.median(
        [v["extra"]["S3_raw_real"] for v in res["ours"].values() if v is not None]))
    out["label"] = "development results (protocol §3): no 'better' claim from this set"
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1))
    for c, v in out["contrasts"].items():
        print(f"{c:12s} n {v['towns']:2d}  mean delta {v['mean_delta']:+.3f}  CI [{v['ci95'][0]:+.3f}, "
              f"{v['ci95'][1]:+.3f}]  p {v['p']:.4f}  Holm {v['holm_reject']}  {v['reading']}; measures: "
              f"{v['towns_for_ours']} towns for ours / {v['towns_against']} against (sign p {v['sign_test_p']:.3f})")
    for sc in EXTRA:
        for c, v in out["extra_secondary"][sc]["contrasts"].items():
            print(f"{sc:24s} {c:12s} n {v['towns']:2d}  mean delta {v['mean_delta']:+.3f}  CI [{v['ci95'][0]:+.3f}, "
                  f"{v['ci95'][1]:+.3f}]  p {v['p']:.4f}  Holm {v['holm_reject']}  {v['reading']}")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    if sys.argv[1] == "jobs":
        J = jobs()
        print("\n".join(J))
        print(len(J), "jobs", file=sys.stderr)
    elif sys.argv[1] == "analyse":
        sys.exit(analyse())
