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
* the secondary arm "ours (frozen 28 Dec + E)" gets the same contrasts, reported without a claim.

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
    return {"composite": comp, "bracketed": bracketed, "per_measure": per, "failed_knobs": len(knobs) - len(ok),
            "real_junctions_per_km2": target}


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
    res = {a: {t: matched(a, c, k, t) for t in T} for a, (c, k) in s.items()}
    ours_set = {cfg: (cfg, knobs) for _, cfg, knobs in ours}
    for lab, (a, c) in (("ours", PRIMARY), ("ours_frozen28", SECONDARY)):
        res[lab] = {t: matched(a, c, ours_set[c][1], t) for t in T}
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
    out["label"] = "development results (protocol §3): no 'better' claim from this set"
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1))
    for c, v in out["contrasts"].items():
        print(f"{c:12s} n {v['towns']:2d}  mean delta {v['mean_delta']:+.3f}  CI [{v['ci95'][0]:+.3f}, "
              f"{v['ci95'][1]:+.3f}]  p {v['p']:.4f}  Holm {v['holm_reject']}  {v['reading']}; measures: "
              f"{v['towns_for_ours']} towns for ours / {v['towns_against']} against (sign p {v['sign_test_p']:.3f})")
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    if sys.argv[1] == "jobs":
        J = jobs()
        print("\n".join(J))
        print(len(J), "jobs", file=sys.stderr)
    elif sys.argv[1] == "analyse":
        sys.exit(analyse())
