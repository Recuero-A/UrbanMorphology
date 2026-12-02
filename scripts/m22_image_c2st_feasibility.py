"""M22 Q7 feasibility (exploratory): how easy is the survey-1 real-vs-generated task for a trivial image statistic?

Reads only the 44 survey-1 images (outputs/m21/survey/img, train-H towns) and their key.  Statistic per image: the
share of "ink" pixels (street lines: every RGB channel < 70) among non-water pixels (water drawn as light blue).
Two rules, no tuning on the answer beyond what is stated:
  pair rule: within each pair, the image with more ink is called "generated";
  single-image rule: threshold on ink share, chosen on the other 21 pairs (leave-one-pair-out), applied to the held-out
  pair's two images.
If a one-number statistic already reaches the human's 22/22, then an automatic realism test must be run at matched
density, or it only measures density.

    python scripts/m22_image_c2st_feasibility.py   -> outputs/m22/image_c2st_feasibility.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SURV = ROOT / "outputs" / "m21" / "survey"
OUT = ROOT / "outputs" / "m22"


def ink_share(f):
    a = np.asarray(Image.open(f).convert("RGB")).astype(int)
    ink = (a < 70).all(-1)
    water = (np.abs(a - [168, 198, 222]).sum(-1) < 40)
    return float(ink.sum() / max((~water).sum(), 1))


def main():
    key = json.loads((SURV / "key.json").read_text())["rows"]
    rows = []
    for r in key:
        rows.append({"pair": r["pair"], "town": r["town"], "generator": r["generator"],
                     "ink_real": ink_share(SURV / "img" / f"{r['pair']}_r.jpg"),
                     "ink_gen": ink_share(SURV / "img" / f"{r['pair']}_g.jpg")})
    pair_ok = [x["ink_gen"] > x["ink_real"] for x in rows]
    loo = 0
    for i, x in enumerate(rows):
        tr = [y for j, y in enumerate(rows) if j != i]
        vals = np.array([y["ink_real"] for y in tr] + [y["ink_gen"] for y in tr])
        lab = np.array([0] * len(tr) + [1] * len(tr))
        cands = np.unique(vals)
        acc = [((vals > c) == lab).mean() for c in cands]
        c = cands[int(np.argmax(acc))]
        loo += int(x["ink_real"] <= c) + int(x["ink_gen"] > c)
    out = {"what": "Q7 feasibility: a one-number image statistic (ink share) on the 22 survey-1 pairs",
           "pairs": len(rows), "pair_rule_correct": int(sum(pair_ok)),
           "single_image_loo_correct": loo, "single_image_n": 2 * len(rows),
           "ink_ratio_gen_over_real_median": float(np.median([x["ink_gen"] / max(x["ink_real"], 1e-9) for x in rows])),
           "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "image_c2st_feasibility.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
