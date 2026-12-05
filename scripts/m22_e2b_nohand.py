"""M22 E2b (exploratory, post hoc, user request 5 Dec 2026): learned main-road cost WITHOUT the hand rule.

docs/M22_LOG.md, section "E2b". Arm nohand: cost = step length * exp(3 tanh(h / 3)), h from the E2 CNN (same cell
features) and an edge head on raw edge features (g / 0.1, (g / 0.1)^2 / 10, cross / 0.1, water flag). Head output
starts at 0: training starts from plain shortest distance under the 12 % cap, not from the hand cost. Same towns /
folds (outputs/m22/e2/towns.json, read only), same E2 prep files (read only), same loss, seeds, endpoint.

    E2_OUT=outputs/m22/e2 E2B_OUT=outputs/m22/e2b python scripts/m22_e2b_nohand.py e2b_train|e2b_eval list|pending|run <id>|done <id>|summarize
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gzip
import json
import math
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m22_e2_maincost as E  # noqa: E402  (E.OUT = outputs/m22/e2: towns.json, prep, eval are read only)

OUT = Path(os.environ.get("E2B_OUT", E.ROOT / "outputs" / "m22" / "e2b"))
MODELS, EVAL = OUT / "models", OUT / "eval"
GS = 0.1                                            # plain normalisation of grades (not the hand G0)
GBINS = np.arange(0, 0.2501, 0.01)                  # along-grade bins for the implied penalty curve
LENS = np.array([E.RES * math.hypot(*d) for d in E.NB4])[:, None, None]


def put_json(f: Path, obj):
    E.put_json(f, obj)


def build_model():
    import torch
    import torch.nn as nn

    class NoHandNet(nn.Module):
        def __init__(self):
            super().__init__()
            L = [nn.Conv2d(8, E.WIDTH, 3, padding=1), nn.GELU()]
            for d in (2, 4, 8, 16):
                L += [nn.Conv2d(E.WIDTH, E.WIDTH, 3, padding=d, dilation=d), nn.GELU()]
            L += [nn.Conv2d(E.WIDTH, E.EMB, 1)]
            self.cnn = nn.Sequential(*L)
            self.head = nn.Sequential(nn.Conv2d(E.EMB + 4, E.WIDTH, 1), nn.GELU(), nn.Conv2d(E.WIDTH, 1, 1))
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

        def forward(self, F, G, X, WT):
            e = self.cnn(F[None])[0]
            fs = []
            for k, (dr, dc) in enumerate(E.NB4):
                eb = torch.roll(e, shifts=(-dr, -dc), dims=(1, 2))
                g = torch.nan_to_num(G[k], nan=0.0)
                inp = torch.cat([(e + eb) / 2, (g / GS)[None], ((g / GS) ** 2 / 10)[None], (X[k] / GS)[None],
                                 WT[k][None]])
                fs.append(self.head(inp[None])[0, 0])
            return E.FMAX * torch.tanh(torch.stack(fs) / E.FMAX)

    return NoHandNet()


def tensors(d, dev):
    import torch
    z = d["z"].astype(float)
    G, WT, X = E.edge_geom(z, d["wat"])
    F = E.cell_feats(z, d["wat"], d["built"].astype(float))
    T = lambda a: torch.as_tensor(np.nan_to_num(np.asarray(a, float), nan=0.0), dtype=torch.float32, device=dev)
    return {"F": T(F), "Gf": torch.as_tensor(G, dtype=torch.float32, device=dev), "X": T(X), "WT": T(WT),
            "lens": T(np.broadcast_to(LENS, G.shape)), "G": G, "WT_np": WT, "hand_np": E.hand_cost(G, WT)}


def train_jobs():
    return [f"nohand_f{f}_s{s}" for f in range(E.N_FOLDS) for s in E.SEEDS]


def run_train(j: str):
    import torch
    from scipy import ndimage
    f = MODELS / f"{j}.pt"
    if f.exists():
        return 0
    _, fold, seed = E.parse_job(j)
    T = [t for t in E.towns() if t["fold"] != fold and (E.PREP / f"{t['id']}.pkl.gz").exists()]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    data = [(t["id"], d) for t in T if (d := E.load_prep(t["id"]))["probs"]]
    model = build_model().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=E.LR)
    hist, t0, n_dij = [], time.time(), 0
    for ep in range(E.EPOCHS):
        tot, nb = 0.0, 0
        for ti in rng.permutation(len(data)):
            tid, d = data[ti]
            X = tensors(d, dev)
            fmap = model(X["F"], X["Gf"], X["X"], X["WT"])
            C = X["lens"] * torch.exp(fmap)
            Cn = C.detach().cpu().numpy()
            terms = []
            for p in d["probs"]:
                r0, r1, c0, c1 = p["box"]
                m = np.ones((r1 - r0, c1 - c0), bool)
                m[p["chain"][:, 0] - r0, p["chain"][:, 1] - c0] = False
                ell = np.minimum(1.0, ndimage.distance_transform_edt(m) * E.RES / E.TOL)
                disc = np.ones_like(Cn)
                for k, (dr, dc) in enumerate(E.NB4):
                    eb = np.roll(ell, (-dr, -dc), axis=(0, 1))
                    disc[k, r0:r1, c0:c1] = 1 - E.ALPHA * np.maximum(ell, eb)
                ch = E.route(Cn * disc, X["G"], p, E.CAP)
                n_dij += 1
                if ch is None:
                    continue
                kr, rr, cr = E.chain_edges(p["chain"])
                kp, rp, cp = E.chain_edges(ch)
                dsc = torch.as_tensor(disc[kp, rp, cp], dtype=torch.float32, device=dev)
                terms.append((C[kr, rr, cr].sum() - (C[kp, rp, cp] * dsc).sum()) / p["len"])
            if not terms:
                continue
            loss = torch.stack(terms).mean() + E.LAM * (fmap ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        hist.append({"epoch": ep, "loss": tot / max(nb, 1), "s": round(time.time() - t0, 1)})
        print(j, hist[-1], flush=True)
    meta = {"job": j, "arm": "nohand", "fold": fold, "seed": seed, "train_ids": [t for t, _ in data],
            "epochs": E.EPOCHS, "alpha": E.ALPHA, "lam": E.LAM, "lr": E.LR, "cap": E.CAP, "hist": hist,
            "n_params": E.n_params(model), "dijkstra_calls": n_dij, "seconds": round(time.time() - t0, 1),
            "device": str(dev), "host": platform.node(), "torch": torch.__version__,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    MODELS.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    torch.save({"state": model.state_dict(), "meta": meta}, tmp)
    os.replace(tmp, f)
    put_json(MODELS / f"{j}.json", meta)
    return 0


def load_nohand(t, s):
    import torch
    m = build_model()
    ck = torch.load(MODELS / f"nohand_f{t['fold']}_s{s}.pt", map_location="cpu", weights_only=False)
    assert t["id"] not in ck["meta"]["train_ids"], (t["id"], s)
    m.load_state_dict(ck["state"])
    return m


def run_eval(i: str):
    import torch
    f = EVAL / f"{i}.json"
    if f.exists():
        return 0
    t = next(t for t in E.towns() if t["id"] == i)
    d = E.load_prep(i)
    if not d["probs"]:
        put_json(f, {"id": i, "set": t["set"], "iso3": t["iso3"], "fold": t["fold"], "n_probs": 0, "rows": []})
        return 0
    torch.set_num_threads(1)
    X = tensors(d, "cpu")
    costs, curve = {"hand": X["hand_np"]}, {}
    # edges inside the union of problem windows, dry, finite grade: for the implied grade penalty
    inwin = np.zeros(d["z"].shape, bool)
    for p in d["probs"]:
        r0, r1, c0, c1 = p["box"]
        inwin[r0:r1, c0:c1] = True
    ok = np.isfinite(X["G"]) & ~X["WT_np"] & inwin[None]
    gb = np.digitize(X["G"][ok], GBINS) - 1
    for s in E.SEEDS:
        with torch.no_grad():
            fm = load_nohand(t, s)(X["F"], X["Gf"], X["X"], X["WT"]).numpy().astype(float)
        costs[f"nohand_s{s}"] = LENS * np.exp(fm)
        v = fm[ok]
        curve[f"s{s}"] = {"sum": np.bincount(gb, v, len(GBINS)).tolist(), "n": np.bincount(gb, None, len(GBINS)).tolist(),
                          "water_mean_f": float(fm[np.isfinite(X["G"]) & X["WT_np"] & inwin[None]].mean())
                          if (X["WT_np"] & inwin[None]).any() else None}
    rows, paths = [], {}
    xs, ys = d["xs"], d["ys"]
    for n, p in enumerate(d["probs"]):
        row = {"prob": n, "real_m": p["len"]}
        P = p["P"]
        cand = {"straight": np.array([P[0], P[-1]])}
        for lab, C in costs.items():
            ch = E.route(C, X["G"], p, E.CAP)
            cand[lab] = None if ch is None else np.vstack([P[:1], np.c_[xs[ch[:, 1]], ys[ch[:, 0]]], P[-1:]])
        for lab, Q in cand.items():
            row[f"{lab}_ok"] = Q is not None
            row[f"{lab}_ov50"] = 0.0 if Q is None else E.overlap(P, Q)
        if cand["hand"] is not None and cand["nohand_s0"] is not None:
            row["hand_vs_nohand_s0"] = E.overlap(cand["hand"], cand["nohand_s0"])
        rows.append(row)
        paths[n] = {k: (None if v is None else v.astype(np.float32)) for k, v in cand.items() if k.startswith("nohand")}
    W = sum(r["real_m"] for r in rows)
    arms = ["straight", "hand", *[f"nohand_s{s}" for s in E.SEEDS]]
    rec = {"id": i, "set": t["set"], "iso3": t["iso3"], "fold": t["fold"], "n_probs": len(rows), "real_km": W / 1000,
           **{f"score_{a}": sum(r[f"{a}_ov50"] * r["real_m"] for r in rows) / W for a in arms},
           **{f"score_reach_{a}": sum(r[f"{a}_ov50"] * r["real_m"] for r in rows if r["hand_ok"]) /
              max(1e-9, sum(r["real_m"] for r in rows if r["hand_ok"])) for a in arms},
           "curve": curve, "rows": rows, "host": platform.node(),
           "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["score_nohand"] = float(np.mean([rec[f"score_nohand_s{s}"] for s in E.SEEDS]))
    rec["score_reach_nohand"] = float(np.mean([rec[f"score_reach_nohand_s{s}"] for s in E.SEEDS]))
    E.put_bytes(EVAL / f"{i}.paths.pkl.gz", gzip.compress(pickle.dumps(paths), 3))
    put_json(f, rec)
    return 0


def summarize():
    import pandas as pd
    R = [json.loads(f.read_text()) for f in sorted(EVAL.glob("*.json"))]
    R = [r for r in R if r["n_probs"] > 0]
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("rows", "curve")} for r in R])
    e2 = pd.read_csv(E.OUT / "e2_towns.csv")[["id", "score_hand", "score_straight", "score_main", "score_reach_main",
                                              "band"]]
    df = df.merge(e2.rename(columns={"score_hand": "e2_hand", "score_straight": "e2_straight"}), on="id", how="left")
    chk = {"max_abs_hand_vs_e2": float((df.score_hand - df.e2_hand).abs().max()),
           "max_abs_straight_vs_e2": float((df.score_straight - df.e2_straight).abs().max()),
           "n_without_e2": int(df.e2_hand.isna().sum())}
    rows = []

    def add(name, a, b, sub=None, reach=False):
        sub = df if sub is None else sub
        pa, pb = ("score_reach_" if reach else "score_") + a, ("score_reach_" if reach else "score_") + b
        s = E.paired((sub[pa] - sub[pb]).values)
        rows.append({"analysis": name, **s, "verdict_style": E.verdict(s), f"mean_a": float(sub[pa].mean()),
                     "mean_b": float(sub[pb].mean())})

    add("nohand - hand", "nohand", "hand")
    add("nohand - straight", "nohand", "straight")
    add("hand - straight", "hand", "straight")
    add("nohand - E2 learned (main)", "nohand", "main", df[df.score_main.notna()])
    add("nohand - hand, reachable problems", "nohand", "hand", reach=True)
    add("nohand - straight, reachable problems", "nohand", "straight", reach=True)
    for b in ("flat", "A", "B"):
        add(f"nohand - hand, band {b}", "nohand", "hand", df[df.band == b])
        add(f"nohand - straight, band {b}", "nohand", "straight", df[df.band == b])
    for s in E.SEEDS:
        add(f"nohand seed {s} - hand", f"nohand_s{s}", "hand")
    S = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    S.to_csv(OUT / "e2b_summary.csv", index=False)
    df.to_csv(OUT / "e2b_towns.csv", index=False)
    # implied grade penalty: geometric-mean multiplier by along-grade bin (dry edges, held-out towns), / first bin
    cur = {}
    for s in E.SEEDS:
        sm = np.sum([r["curve"][f"s{s}"]["sum"] for r in R], 0)
        n = np.sum([r["curve"][f"s{s}"]["n"] for r in R], 0)
        lf = sm / np.maximum(n, 1)
        cur[f"s{s}"] = {"mult": np.exp(lf - lf[0]).tolist(), "n": n.tolist(),
                        "water_mult_vs_flat": float(np.exp(np.nanmean([r["curve"][f"s{s}"]["water_mean_f"] for r in R
                                                                         if r["curve"][f"s{s}"]["water_mean_f"] is not None]) - lf[0]))}
    gc = GBINS + 0.005
    cur["grade_bin_centre"] = gc.tolist()
    cur["hand_mult"] = (1 + (gc / E.G0) ** 2).tolist()
    ov = [r.get("hand_vs_nohand_s0") for x in R for r in x["rows"] if r.get("hand_vs_nohand_s0") is not None]
    put_json(OUT / "e2b_summary.json", {"rows": rows, "check_vs_e2": chk, "n_towns": len(df), "curve": cur,
                                        "route_overlap_hand_vs_nohand_s0_mean": float(np.mean(ov)),
                                        "models": sorted(p.stem for p in MODELS.glob("*.pt"))})
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(gc * 100, cur["hand_mult"], "k-", lw=2, label="hand: 1 + (g / 0.08)²")
    for s, c in zip(E.SEEDS, ("#1f4e9c", "#16a085", "#8e44ad")):
        ax.plot(gc[:13] * 100, cur[f"s{s}"]["mult"][:13], "o-", color=c, ms=3, label=f"nohand seed {s} (geo. mean)")
    ax.axvline(E.CAP * 100, color="#c0392b", ls="--", lw=1, label="12 % cap (edges above removed)")
    ax.set_xlim(0, 13)
    ax.set_xlabel("along-edge grade (%)")
    ax.set_ylabel("cost multiplier per metre, relative to 0-1 % grade")
    ax.set_title("E2b: implied grade penalty, learned without the hand rule")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e2b_grade_curve.png", dpi=130)
    plt.close(fig)
    print(json.dumps(chk))
    print(S[["analysis", "n", "mean", "lo", "hi", "p", "verdict_style", "mean_a", "mean_b"]].to_string())
    return 0


STAGES = {
    "e2b_train": (train_jobs, lambda j: MODELS / f"{j}.pt", run_train),
    "e2b_eval": (lambda: [t["id"] for t in E.towns()], lambda i: EVAL / f"{i}.json", run_eval),
}


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    st, cmd, *a = sys.argv[1:]
    ls, res, run = STAGES[st]
    if cmd == "list":
        print("\n".join(ls()))
    elif cmd == "pending":
        print("\n".join(j for j in ls() if not res(j).exists()))
    elif cmd == "done":
        return 0 if res(a[0]).exists() else 1
    elif cmd == "run":
        return run(a[0])
    elif cmd == "summarize":
        return summarize() if st == "e2b_eval" else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
