"""M22 head-to-head, NTG-style arm: the §4.6 sanity check of amendment F4 (protocol §14), run before any tuning.

    python scripts/m22_ntg_sanity.py nll        -> outputs/m22/h2h/ntg_sanity/nll.json
    python scripts/m22_ntg_sanity.py sample     -> outputs/m22/h2h/ntg_sanity/runs/ntg/*.json.gz (3 towns in parallel)
    python scripts/m22_ntg_sanity.py figure     -> outputs/m22/h2h/ntg_sanity/ntg_sanity.png

Towns: the 3 folds 1-4 towns of the Gu check (DUC_10663, UC_1478, DUC_1207), fixed before any NTG sample was drawn.
(1) Converged: read from the training history (checkpoints/m22/NTG_s0, outputs/m22/h2h/ntg_train/NTG_s0).
(2) NLL per tile on these towns' windows (their TNgL windows, folds 1-4), NTG_s0 best.pt vs N0_s0 best.pt, with the
    trainer's own fixed evaluation (symmetries 0 and 4, generator seed 999, terrain-blind). Passes if NTG <= N0.
(3) Samples: the Task A crop, C1 (K = 1 ancestral sampling, temperature 1.0), knob x1, seed 1, through the unchanged
    runner (scripts/m22_h2h.py run ntg) into a separate output folder; drawn as generated next to the real streets.
"""
from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np

TOWNS = ["DUC_10663", "UC_1478", "DUC_1207"]
OUT = ROOT / "outputs" / "m22" / "h2h" / "ntg_sanity"
NTG = "checkpoints/m22/NTG_s0/best.pt"
N0 = "checkpoints/m12/N0_s0/best.pt"
HIST = ROOT / "outputs" / "m22" / "h2h" / "ntg_train" / "NTG_s0" / "history.json"


def stage_nll():
    import torch
    import m12_train as T
    import m22_ntg_train as NT
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    items = pickle.loads((NT.DATA / "items.pkl").read_bytes())
    vf = NT.NC["val_fold"]
    rows = [(w, t, f, g) for w, t, f, g, _ in items if t in TOWNS]
    assert {t for _, t, _, _ in rows} == set(TOWNS), sorted({t for _, t, _, _ in rows})
    assert all(f != vf for _, _, f, _ in rows), "sanity towns must be folds 1-4"
    terr = {}
    for w, *_ in rows:
        d = np.load(NT.DATA / "tiles" / f"{w}.npz")
        terr[w] = {"struct_label": d["struct_label"], "elev": d["elev"], "valid": d["valid"], "water": d["water"]}
    out = {"towns": TOWNS, "symmetries": list(T.VAL_SYM), "rng": 999, "per_town": {}, "all": {}}
    models = {}
    for tag, ck in (("NTG_s0", NTG), ("N0_s0", N0)):
        c = torch.load(ROOT / ck, map_location="cpu", weights_only=False)
        assert not c["config"]["terrain"], c["config"]["terrain"]
        mc = c["config"]["model"]
        m = T.TerrainGraphTurtle(mc["hidden"], mc["n_mix"], mc["n_classes"], n_terrain=0)
        m.load_state_dict(c["model"])
        models[tag] = (m, c["norm"], c.get("epoch"))
        out[f"{tag}_epoch"] = c.get("epoch")
    groups = {t: [(w, g) for w, tt, _, g in rows if tt == t] for t in TOWNS}
    groups["all"] = [(w, g) for w, _, _, g in rows]
    for name, val in groups.items():
        val_items = [x for x in val for _ in T.VAL_SYM]
        res = {"windows": len(val)}
        for tag, (m, norm, _) in models.items():
            vs = T.samples_for(val_items, terr, np.random.default_rng(999), [], norm, [k for _ in val for k in T.VAL_SYM])
            res[tag] = T.evaluate(m, vs, "cpu", len(val_items))
        res["ntg_no_worse"] = bool(res["NTG_s0"]["nll_per_tile"] <= res["N0_s0"]["nll_per_tile"])
        (out["all"] if name == "all" else out["per_town"]).update(res if name == "all" else {name: res})
        print(name, res["windows"], "windows; NLL/tile NTG", round(res["NTG_s0"]["nll_per_tile"], 2), "N0",
              round(res["N0_s0"]["nll_per_tile"], 2), flush=True)
    h = json.loads(HIST.read_text())
    out["history"] = [{k: r[k] for k in ("epoch", "train_pop_nll_per_node", "val_nll_per_tile")} for r in h]
    out["pass_nll"] = all(v["ntg_no_worse"] for v in out["per_town"].values()) and out["all"]["ntg_no_worse"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nll.json").write_text(json.dumps(out, indent=1))
    print("pass (NLL no worse than N0_s0 on every town):", out["pass_nll"])
    return 0


def stage_sample():
    env = {**os.environ, "H2H_OUT": str(OUT / "runs"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    ps = [subprocess.Popen([sys.executable, "-I", str(ROOT / "scripts" / "m22_h2h.py"), "run", "ntg", t, "1", "1",
                            "C1"], stdout=open(OUT / f"sample_{t}.log", "a"), stderr=subprocess.STDOUT, env=env,
                           cwd=ROOT) for t in TOWNS]
    return max(p.wait() for p in ps)


def stage_figure():
    import gzip
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import m22_h2h as HH
    import m22_h2h_gallery as G
    nll = json.loads((OUT / "nll.json").read_text())
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.06, wspace=0.04, hspace=0.2)
    summ = {}
    for j, t in enumerate(TOWNS):
        inp = HH.inputs(t)
        gr = inp["real"]["vehicular"]["unit_native"]
        RN = np.asarray(gr.nodes, float) - [inp["ox"], inp["oy"]]
        rec = json.loads(gzip.open(OUT / "runs" / "ntg" / f"{t}__s1__k1__C1.json.gz").read())
        nat, sh = rec["native"], rec["shared"]
        G.base(axs[0, j], inp["z8"], inp["w8"])
        G.draw_graph(axs[0, j], RN, gr.edges, gr.edge_class)
        axs[0, j].set_title(f"{t}: real streets\n{inp['rm']['junctions_per_km2']:.0f} junctions/km²", fontsize=10)
        g = nat["graph"]
        G.base(axs[1, j], inp["z8"], inp["w8"])
        G.draw_graph(axs[1, j], g["nodes"], g["edges"], g["cls"])
        p = nll["per_town"][t]
        axs[1, j].set_title(f"NTG-style as generated (C1, ×1, seed 1)\n"
                            f"{nat['gen'].get('junctions_per_km2', 0):.0f} junctions/km²; NLL/tile "
                            f"{p['NTG_s0']['nll_per_tile']:.1f} (pretrained {p['N0_s0']['nll_per_tile']:.1f})",
                            fontsize=10)
        summ[t] = {"native_composite": nat["composite"], "shared_composite": sh["composite"],
                   "native_junctions_per_km2": nat["gen"].get("junctions_per_km2"),
                   "shared_junctions_per_km2": sh["gen"].get("junctions_per_km2"),
                   "real_junctions_per_km2": inp["rm"]["junctions_per_km2"], "seconds": rec["seconds"],
                   "rounds": rec["info"]["rounds"], "checkpoint_md5": rec["info"]["checkpoint_md5"]}
    h = nll["history"]
    best = min(h, key=lambda r: r["val_nll_per_tile"])
    fig.suptitle("NTG-style sanity check (protocol §14, F4): fine-tuned without terrain on folds 1–4; 3 training towns\n"
                 f"Validation NLL per tile (fold 0) {h[0]['val_nll_per_tile']:.1f} (epoch 1) → {best['val_nll_per_tile']:.1f}"
                 f" (epoch {best['epoch']}), stopped by patience at epoch {h[-1]['epoch']}. "
                 f"NLL on the 3 towns: NTG {nll['all']['NTG_s0']['nll_per_tile']:.1f} vs pretrained "
                 f"{nll['all']['N0_s0']['nll_per_tile']:.1f} per tile", fontsize=11.5)
    G._legend(fig, y=0.015)
    fig.savefig(OUT / "ntg_sanity.png", dpi=110)
    (OUT / "samples.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    st = sys.argv[1]
    sys.exit({"nll": stage_nll, "sample": stage_sample, "figure": stage_figure}[st]())
