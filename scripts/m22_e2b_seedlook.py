"""M22 E2b look: the six held-out towns of e2_seeds.jpg with hand, E2 learned (seed 0) and nohand (3 seeds) routes.

Reads stored routes (outputs/m22/e2/eval/*.paths.pkl.gz, outputs/m22/e2b/eval/*.paths.pkl.gz); writes
outputs/m22/e2b/e2b_seeds.jpg and e2b_seed_agreement.json.
    E2_OUT=outputs/m22/e2 E2B_OUT=outputs/m22/e2b python scripts/m22_e2b_seedlook.py
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m22_e2_maincost as E  # noqa: E402
import m22_e2b_nohand as B  # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    R = [json.loads(f.read_text()) for f in sorted((E.OUT / "eval").glob("*.json"))]
    R = [r for r in R if r["n_probs"] >= 6 and r["set"] != "M20F"]          # same pick as e2_seeds.jpg
    R.sort(key=lambda r: r["score_hand"])
    k = len(R)
    pick = [R[int(q * (k - 1))]["id"] for q in (0.1, 0.3, 0.45, 0.6, 0.75, 0.9)]
    col = {"hand": ("#f39c12", 2.4), "main_s0": ("#1f4e9c", 1.2), "nohand_s0": ("#e91e63", 1.4),
           "nohand_s1": ("#00bcd4", 1.2), "nohand_s2": ("#8bc34a", 1.2)}
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    agree = []
    for ax, i in zip(axs.ravel(), pick):
        d = E.load_prep(i)
        p2 = pickle.loads(gzip.decompress((E.OUT / "eval" / f"{i}.paths.pkl.gz").read_bytes()))
        pb = pickle.loads(gzip.decompress((B.EVAL / f"{i}.paths.pkl.gz").read_bytes()))
        out = {lab: [{**p2[n], **pb[n]}[lab] for n in range(len(d["probs"]))] for lab in col}
        xs, ys = d["xs"], d["ys"]
        ext = [xs[0] - E.RES / 2, xs[-1] + E.RES / 2, ys[-1] - E.RES / 2, ys[0] + E.RES / 2]
        ax.imshow(LightSource(315, 45).hillshade(d["z"].astype(float), dx=E.RES, dy=E.RES, vert_exag=2),
                  cmap="gray", extent=ext)
        ax.add_collection(LineCollection([p["P"] for p in d["probs"]], colors="#c0392b", lw=4, alpha=0.6, zorder=3))
        for lab, (c, w) in col.items():
            ax.add_collection(LineCollection([q for q in out[lab] if q is not None], colors=c, lw=w, zorder=4))
        miss = [p["P"] for p, q in zip(d["probs"], out["hand"]) if q is None]
        ax.add_collection(LineCollection(miss, colors="yellow", lw=1, linestyles="dashed", zorder=5))
        for a, b in (("hand", "nohand_s0"), ("main_s0", "nohand_s0"), ("nohand_s0", "nohand_s1"),
                     ("nohand_s0", "nohand_s2"), ("nohand_s1", "nohand_s2")):
            v = [E.overlap(p, q) for p, q in zip(out[a], out[b]) if p is not None and q is not None]
            if v:
                agree.append({"id": i, "pair": f"{a}-{b}", "overlap50": float(np.mean(v))})
        r = next(r for r in R if r["id"] == i)
        rb = json.loads((B.EVAL / f"{i}.json").read_text())
        ax.set_title(f"{i} ({r['iso3']}): straight {r['score_straight']:.2f}, hand {r['score_hand']:.2f}, "
                     f"learned s0 {r['score_main_s0']:.2f}\nno-hand s0/s1/s2 {rb['score_nohand_s0']:.2f}/"
                     f"{rb['score_nohand_s1']:.2f}/{rb['score_nohand_s2']:.2f}; reachable under 12 % cap: "
                     f"{r['reach_share']:.0%}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    lab = {"hand": "hand-made cost", "main_s0": "E2 learned (hand x correction), seed 0",
           "nohand_s0": "learned without hand rule, seed 0", "nohand_s1": "without hand rule, seed 1",
           "nohand_s2": "without hand rule, seed 2"}
    fig.legend(handles=[Line2D([], [], color="#c0392b", lw=4, alpha=0.6, label="real main road"),
                        *[Line2D([], [], color=c, lw=w, label=lab[k]) for k, (c, w) in col.items()],
                        Line2D([], [], color="yellow", ls="--", label="steeper than 12 % cap (no route)")],
               loc="lower center", ncol=4, fontsize=10)
    fig.suptitle("M22 E2b held-out towns: real vs hand-made vs learned routes, with and without the hand rule")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(B.OUT / "e2b_seeds.jpg", dpi=100)
    (B.OUT / "e2b_seed_agreement.json").write_text(json.dumps(agree, indent=1))
    g = defaultdict(list)
    for a in agree:
        g[a["pair"]].append(a["overlap50"])
    print({k: round(float(np.mean(v)), 3) for k, v in g.items()})


if __name__ == "__main__":
    main()
