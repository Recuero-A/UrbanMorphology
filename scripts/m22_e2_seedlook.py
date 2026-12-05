"""M22 E2 look: real main roads vs hand-cost route vs learned-cost routes from the 3 training seeds, on held-out towns.

Diagnostic figure only (E2 verdict is already fixed by e2_summary.json). Also measures how much the 3 learned seeds
disagree with each other (seed-to-seed overlap at 50 m) - the routing itself is deterministic for a given cost map.
    E2_OUT=outputs/m22/e2 python scripts/m22_e2_seedlook.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m22_e2_maincost as E  # noqa: E402


def routes(i: str):
    import torch
    t = next(t for t in E.towns() if t["id"] == i)
    d = E.load_prep(i)
    X = E.tensors(d, "main", "cpu")
    costs = {"hand": X["hand_np"]}
    for s in E.SEEDS:
        m = E.build_model()
        ck = torch.load(E.MODELS / f"main_f{t['fold']}_s{s}.pt", map_location="cpu", weights_only=False)
        assert i not in ck["meta"]["train_ids"]
        m.load_state_dict(ck["state"])
        with torch.no_grad():
            costs[f"s{s}"] = X["hand_np"] * np.exp(m(X["F"], X["Gf"], X["X"]).numpy())
    out = {k: [] for k in costs}
    xs, ys = d["xs"], d["ys"]
    for p in d["probs"]:
        for k, C in costs.items():
            ch = E.route(C, X["G"], p, E.CAP)
            out[k].append(None if ch is None else np.vstack([p["P"][:1], np.c_[xs[ch[:, 1]], ys[ch[:, 0]]], p["P"][-1:]]))
    return d, out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    R = [json.loads(f.read_text()) for f in sorted((E.OUT / "eval").glob("*.json"))]
    R = [r for r in R if r["n_probs"] >= 6 and r["set"] != "M20F"]
    R.sort(key=lambda r: r["score_hand"])
    k = len(R)
    pick = [R[int(q * (k - 1))]["id"] for q in (0.1, 0.3, 0.45, 0.6, 0.75, 0.9)]
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    agree = []
    col = {"hand": ("#f39c12", 2.2), "s0": ("#1f4e9c", 1.3), "s1": ("#16a085", 1.3), "s2": ("#8e44ad", 1.3)}
    for ax, i in zip(axs.ravel(), pick):
        d, out = routes(i)
        xs, ys = d["xs"], d["ys"]
        ext = [xs[0] - E.RES / 2, xs[-1] + E.RES / 2, ys[-1] - E.RES / 2, ys[0] + E.RES / 2]
        ax.imshow(LightSource(315, 45).hillshade(d["z"].astype(float), dx=E.RES, dy=E.RES, vert_exag=2),
                  cmap="gray", extent=ext)
        ax.add_collection(LineCollection([p["P"] for p in d["probs"]], colors="#c0392b", lw=4, alpha=0.6, zorder=3))
        for lab, (c, w) in col.items():
            ax.add_collection(LineCollection([q for q in out[lab] if q is not None], colors=c, lw=w, zorder=4))
        miss = [p["P"] for p, q in zip(d["probs"], out["hand"]) if q is None]
        ax.add_collection(LineCollection(miss, colors="yellow", lw=1, linestyles="dashed", zorder=5))
        for a, b in (("s0", "s1"), ("s0", "s2"), ("s1", "s2"), ("hand", "s0")):
            v = [E.overlap(p, q) for p, q in zip(out[a], out[b]) if p is not None and q is not None]
            if v:
                agree.append({"id": i, "pair": f"{a}-{b}", "overlap50": float(np.mean(v))})
        r = next(r for r in R if r["id"] == i)
        ax.set_title(f"{i} ({r['iso3']}): straight {r['score_straight']:.2f}, hand {r['score_hand']:.2f}, "
                     f"learned s0/s1/s2 {r['score_main_s0']:.2f}/{r['score_main_s1']:.2f}/{r['score_main_s2']:.2f}"
                     f"\nreachable under 12 % cap: {r['reach_share']:.0%} of real length", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.legend(handles=[Line2D([], [], color="#c0392b", lw=4, alpha=0.6, label="real main road"),
                        Line2D([], [], color="#f39c12", lw=2.2, label="hand-made cost route"),
                        *[Line2D([], [], color=col[f"s{s}"][0], lw=1.3, label=f"learned cost, training seed {s}")
                          for s in E.SEEDS],
                        Line2D([], [], color="yellow", ls="--", label="real road steeper than 12 % cap (no route)")],
               loc="lower center", ncol=6, fontsize=10)
    fig.suptitle("M22 E2 held-out towns: real vs hand-made vs learned main-road routes (3 training seeds)")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(E.OUT / "e2_seeds.jpg", dpi=100)
    (E.OUT / "e2_seed_agreement.json").write_text(json.dumps(agree, indent=1))
    import collections
    g = collections.defaultdict(list)
    for a in agree:
        g[a["pair"]].append(a["overlap50"])
    print({k: round(float(np.mean(v)), 3) for k, v in g.items()})


if __name__ == "__main__":
    main()
