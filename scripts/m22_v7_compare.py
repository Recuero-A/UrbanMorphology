"""M22 smoke v7: v6 vs retrained (TNgL_s0) vs retrained + block closure on the 30 validation towns.

Reading fixed in docs/M22_LOG.md "Local-street retraining on fixed main roads (protocol)": per town the mean over seeds;
relative error |gen - real| / max(real, floor) (floors: junctions/km2 5, main-to-main link share 0.05; others 1e-9);
better = median relative error on junctions/km2 AND on link share both lower; worse = both higher; else mixed.
    python scripts/m22_v7_compare.py      -> outputs/m22/hier/smoke_v7/{v7_towns.csv, v7_summary.json}
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "m22" / "hier" / "smoke_v7"
KS = ("junctions_per_km2", "main_link_share", "blocks_per_km2", "dead_end_link_share", "km_per_km2")
FLOOR = {"junctions_per_km2": 5.0, "main_link_share": 0.05}


def main():
    v6 = pd.read_csv(OUT / "v6" / "hier_runs.csv")
    rt = pd.read_csv(OUT / "retrained" / "hier_runs.csv")
    arms = {"v6": (v6, "gen_"), "retrained": (rt, "gen_"), "retrained_closure": (rt, "closure_gen_")}
    real = rt.groupby("town")[[f"real_{k}" for k in KS]].mean()
    rows, summ = [], {}
    for a, (D, p) in arms.items():
        g = D.groupby("town")[[p + k for k in KS]].mean()
        g.columns = list(KS)
        ctl = D.groupby("town")[["pass_drivable_compliance_edges"]].min()
        for t in real.index:
            r = {"arm": a, "town": t, "n_seeds": int((D.town == t).sum())}
            for k in KS:
                gv, rv = g.loc[t, k] if t in g.index else np.nan, real.loc[t, f"real_{k}"]
                r[k], r[f"real_{k}"] = gv, rv
                r[f"relerr_{k}"] = abs(gv - rv) / max(rv, FLOOR.get(k, 1e-9))
            rows.append(r)
        A = pd.DataFrame([r for r in rows if r["arm"] == a])
        summ[a] = {"towns": int(A[KS[0]].notna().sum()), "drive_grade_compliance_min": float(ctl.values.min()),
                   **{f"median_relerr_{k}": float(A[f"relerr_{k}"].median()) for k in KS},
                   **{f"median_{k}": float(A[k].median()) for k in KS}}
    summ["real"] = {f"median_{k}": float(real[f"real_{k}"].median()) for k in KS}

    def reading(b, a):
        d = [summ[b][f"median_relerr_{k}"] < summ[a][f"median_relerr_{k}"] for k in ("junctions_per_km2", "main_link_share")]
        return "better" if all(d) else "worse" if not any(d) else "mixed"
    summ["reading_retrained_vs_v6"] = reading("retrained", "v6")
    summ["reading_closure_vs_retrained"] = reading("retrained_closure", "retrained")
    pd.DataFrame(rows).to_csv(OUT / "v7_towns.csv", index=False)
    (OUT / "v7_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
