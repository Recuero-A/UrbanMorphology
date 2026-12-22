"""M22 E3 summary, readings and figures (scripts/m22_e3.py results). Readings as fixed in docs/M22_LOG.md
"Hierarchical generator (E3 prep), design and protocol" (5 Dec 2026) and "E3 amendment A" (22 Dec 2026).

    python scripts/m22_e3.py summarize    -> outputs/m22/e3/{e3_runs.csv, e3_controls.csv, e3_realism.csv,
                                             e3_density.csv, e3_robustness.csv, e3_summary.json}
    python scripts/m22_e3.py figures      -> outputs/m22/e3/e3_*.png (3:2)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

import m22_e3 as E3

ROOT = E3.ROOT
OUT = E3.OUT
KS = ("junctions_per_km2", "km_per_km2", "dead_end_link_share", "blocks_per_km2", "main_link_share",
      "grade_share_over_12", "grade_share_over_20")
FLOOR = {"junctions_per_km2": 5.0, "main_link_share": 0.05}
# E0 references (committed outputs/m22/e0/e0_runs.csv at 5274e6d; per town mean over seeds, 4 towns): median
# |gen - real| junctions/km2. Fixed in E3 amendment A before E3 ran.
E0_MASK_MEDABS, E0_FULL_MEDABS = 142.4708351380122, 156.1382133618885
D1_CUTS = (8.61564304627468, 11.912667679537448)


def load():
    R = []
    for f in sorted((OUT / "results").glob("*.json.gz")):
        R.append(json.loads(gzip.decompress(f.read_bytes())))
    return R


def rows(R):
    out = []
    for r in R:
        for vn, V in r["variants"].items():
            for arm in ("retrained", "closure"):
                a = V[arm]
                c = {k: v for k, v in a["controls"].items() if k != "connect_to_dists_m"}
                row = {"job": r["job"], "town": r["town"], "set": r["set"], "seed": r["seed"], "setting": r["setting"],
                       "variant": vn, "arm": arm, "max_drive_grade": r["max_drive_grade"],
                       "max_path_grade": V["settings"]["max_path"], "stairs": V["settings"]["stairs"],
                       "guarantee": V["settings"]["guarantee"], "walking": bool(V["settings"].get("walking")),
                       "mains_km": r["mains"]["km"],
                       "terminals": r["mains"]["terminals"], "unreachable_terminals": r["mains"]["unreachable"],
                       "seconds": r["seconds"], **{f"ctl_{k}": v for k, v in c.items()}}
                for k in KS + ("km", "share_0", "share_1", "share_2", "share_3", "density_spearman", "km_west", "km_east",
                               "land_km2", "grade_median"):
                    row[f"gen_{k}"] = a["gen"].get(k)
                    row[f"real_{k}"] = r["real"].get(k)
                out.append(row)
    return pd.DataFrame(out)


def meta():
    et = pd.read_csv(ROOT / "outputs" / "m22" / "e2" / "e2_towns.csv").set_index("id")
    od = pd.read_csv(ROOT / "outputs" / "m22" / "e1_lists" / "outline_density.csv").set_index("id")
    T = E3.towns()
    m = pd.DataFrame({"town": list(T), "set": list(T.values())}).set_index("town")
    m["band"] = et.loc[m.index, "band"]
    m["iso3"] = et.loc[m.index, "iso3"]
    m["fold"] = et.loc[m.index, "fold"]
    v = od.loc[m.index, "outline_density"]
    m["dens_t"] = np.where(v < D1_CUTS[0], "low", np.where(v < D1_CUTS[1], "mid", "high"))
    m["protocol50"] = m.set != "M20F"
    return m


def c1_weights(iso):
    """Rule C1: equal within a country; smallest change to uniform so every country holds <= 20 % (iterative cap)."""
    iso = pd.Series(iso)
    n = iso.value_counts()
    share = n / n.sum()
    capped = set()
    for _ in range(50):
        over = share[share > 0.2 + 1e-12]
        if over.empty:
            break
        capped |= set(over.index)
        free = [c for c in share.index if c not in capped]
        share[list(capped)] = 0.2
        rest = 1 - 0.2 * len(capped)
        share[free] = n[free] / n[free].sum() * rest
    return iso.map(share / n).values


def wmedian(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float)
    k = np.isfinite(x)
    x, w = x[k], w[k]
    if not len(x):
        return np.nan
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def per_town(D, setting="base", variant="default", arm="closure"):
    d = D[(D.setting == setting) & (D.variant == variant) & (D.arm == arm)]
    cols = [f"gen_{k}" for k in KS] + [f"real_{k}" for k in KS]
    return d.groupby("town")[cols].mean()


def realism(P, w=None) -> dict:
    out = {"towns": int(len(P))}
    for k in KS:
        g, r = P[f"gen_{k}"], P[f"real_{k}"]
        rel = (g - r).abs() / np.maximum(r, FLOOR.get(k, 1e-9))
        med = (lambda x: wmedian(x, w)) if w is not None else (lambda x: float(np.nanmedian(x)) if len(x) else np.nan)
        out.update({f"gen_median_{k}": med(g), f"real_median_{k}": med(r), f"real_q25_{k}": float(np.nanpercentile(r, 25)),
                    f"real_q75_{k}": float(np.nanpercentile(r, 75)), f"median_relerr_{k}": med(rel)})
    out["median_abs_err_junctions"] = (wmedian((P.gen_junctions_per_km2 - P.real_junctions_per_km2).abs(), w) if w is not None
                                       else float(np.nanmedian((P.gen_junctions_per_km2 - P.real_junctions_per_km2).abs())))
    return out


def satisfaction(D) -> list:
    """Per control and setting: share of runs (and of length where it applies) satisfying it."""
    rows_ = []

    def add(control, setting, d, ok, length_ok=None, hard=True, note=""):
        n = len(d)
        bad = d[~ok]
        rows_.append({"control": control, "setting": setting, "hard": hard, "runs": n, "runs_ok": int(ok.sum()),
                      "share_runs_ok": float(ok.mean()) if n else np.nan,
                      "share_length_ok": float(length_ok) if length_ok is not None else np.nan,
                      "failures_examples": "; ".join(f"{j}/{v}/{a}" for j, v, a in bad[["job", "variant", "arm"]].values[:5]),
                      "note": note})
    for s, d in D.groupby("setting"):
        ok = d.ctl_drivable_edges_over_cap == 0
        lo = 1 - d.ctl_drivable_km_over_cap.sum() / max(d.ctl_drivable_km.sum(), 1e-9)
        add("drivable edges <= max drive grade", s, d, ok, lo)
    for v, d in D[D.stairs].groupby("variant"):
        add("paths <= max path grade", f"base/{v}" if v != "default" else "all settings/default", d,
            d.ctl_paths_over_max_path == 0)
    d = D[D.variant == "stairs_off"]
    add("no stairs / paths when stairs not allowed", "base/stairs_off", d, d.ctl_path_edges == 0)
    d = D[D.guarantee]
    add("every drivable edge connected to the mains (guarantee on)", "all settings", d,
        d.ctl_drivable_components_without_main == 0,
        1 - d.ctl_drivable_km_without_main.sum() / max(d.ctl_drivable_km.sum(), 1e-9))
    add("one drivable piece (guarantee on)", "all settings", d, d.ctl_drivable_pieces <= 1, hard=False,
        note="descriptive: the guarantee is stated as connection to the mains")
    d = D[D.walking]
    if len(d):
        add("walking: every piece reachable on foot from the mains", "walking", d, d.ctl_pieces_without_main_on_foot == 0,
            1 - d.ctl_km_without_main_on_foot.sum() / max(d.ctl_km_total.sum(), 1e-9))
        add("walking: drivable streets connected to the mains", "walking", d, d.ctl_drivable_components_without_main == 0)
    d = D[D.variant == "guar_off"]
    add("guarantee off: more than one drivable piece (control has an effect)", "base/guar_off", d,
        d.ctl_drivable_pieces > 1, hard=False, note="descriptive")
    for s, d in D.groupby("setting"):
        add("start point on the network", s, d, d.ctl_start_dist_m <= E3.ON_NET_M)
        dd = d[d.ctl_connect_to_n > 0]
        if len(dd):
            add("every reachable connect_to on the network", s, dd,
                dd.ctl_connect_to_on_net == dd.ctl_connect_to_reached_by_router)
            add("connect_to reachable under the cap (all reached)", s, dd,
                dd.ctl_connect_to_reached_by_router == dd.ctl_connect_to_n, hard=False,
                note="unreachable terminals are reported, not hidden (protocol)")
    d = D[D.setting == "region_hex"]
    if len(d):
        add("nothing outside the region polygon", "region_hex", d, d.ctl_outside_region_m <= 1e-6)
    return rows_


def density_table(D) -> list:
    out = []
    key = ["town", "seed", "arm"]
    b = D[(D.setting == "base") & (D.variant == "default")].set_index(key)
    for s, want in (("dens_half", "lower"), ("dens_double", "higher"), ("dens_split", "west/east up")):
        d = D[(D.setting == s) & (D.variant == "default")].set_index(key)
        j = d.join(b, rsuffix="_b", how="inner")
        for arm in ("retrained", "closure"):
            x = j[j.index.get_level_values("arm") == arm]
            if not len(x):
                continue
            if s == "dens_split":
                rg = np.log((x.gen_km_west + 0.01) / (x.gen_km_east + 0.01)) - np.log((x.gen_km_west_b + 0.01) / (x.gen_km_east_b + 0.01))
                okd = rg > 0
            else:
                rg = np.log((x.gen_km + 0.01) / (x.gen_km_b + 0.01))
                okd = rg < 0 if want == "lower" else rg > 0
            share = float(okd.mean()) if len(x) else np.nan
            out.append({"setting": s, "arm": arm, "commanded": want, "pairs": int(len(x)), "share_commanded_direction": share,
                        "median_ratio": float(np.exp(np.median(rg))) if len(x) else np.nan,
                        "reading": ("follows" if share >= 0.8 else "partial" if share >= 0.5 else "does not follow"),
                        "spearman_median": float(np.nanmedian(x.gen_density_spearman)),
                        "spearman_base_median": float(np.nanmedian(x.gen_density_spearman_b))})
    for arm in ("retrained", "closure"):
        d = D[(D.variant == "default") & (D.arm == arm)]
        out.append({"setting": "all", "arm": arm, "commanded": "Spearman(painted density, street km per 256 m cell)",
                    "pairs": int(len(d)), "spearman_median": float(np.nanmedian(d.gen_density_spearman)),
                    "share_commanded_direction": float((d.gen_density_spearman > 0).mean()),
                    "spearman_real_median": float(np.nanmedian(d.drop_duplicates("town").real_density_spearman))})
    return out


def seed_checks(R) -> dict:
    by = {(r["town"], r["seed"], r["setting"]): r for r in R}
    same, diff, dj = [], [], []
    for (t, s, k), r in by.items():
        if k == "rep" and (t, 1, "base") in by:
            b = by[(t, 1, "base")]
            same.append(all(r["variants"]["default"][a]["graph"] == b["variants"]["default"][a]["graph"]
                            for a in ("retrained", "closure")))
        if s == 1 and k != "rep" and (t, 2, k) in by:
            o = by[(t, 2, k)]
            g1, g2 = r["variants"]["default"]["closure"], o["variants"]["default"]["closure"]
            diff.append(g1["graph"] != g2["graph"])
            dj.append(abs(g1["gen"].get("junctions_per_km2", 0) - g2["gen"].get("junctions_per_km2", 0)))
    return {"same_seed_pairs": len(same), "same_seed_identical": int(sum(same)),
            "different_seed_pairs": len(diff), "different_seed_graphs_differ": int(sum(diff)),
            "different_seed_median_abs_diff_junctions": float(np.median(dj)) if dj else None}


def summarize():
    R = load()
    D = rows(R)
    D.to_csv(OUT / "e3_runs.csv", index=False)
    M = meta()
    expected = len(E3.jobs())
    S = {"results": len(R), "expected_jobs": expected, "model": R[0]["model"] if R else None,
         "model_md5": R[0]["model_md5"] if R else None, "checkpoint_epoch": R[0].get("checkpoint_epoch") if R else None}
    sat = pd.DataFrame(satisfaction(D))
    sat.to_csv(OUT / "e3_controls.csv", index=False)
    S["seed"] = seed_checks(R)
    dens = pd.DataFrame(density_table(D))
    dens.to_csv(OUT / "e3_density.csv", index=False)
    # realism per setting / variant / arm (protocol 50 towns; flat separately)
    rl = []
    for (s, v, a), _ in D.groupby(["setting", "variant", "arm"]):
        P = per_town(D, s, v, a)
        for grp, idx in (("protocol50", M.index[M.protocol50]), ("flat21", M.index[~M.protocol50])):
            Pg = P[P.index.isin(idx)]
            if len(Pg):
                rl.append({"setting": s, "variant": v, "arm": a, "towns_group": grp, **realism(Pg)})
    RL = pd.DataFrame(rl)
    RL.to_csv(OUT / "e3_realism.csv", index=False)
    # pre-registered reading: base / default / closure (primary) and retrained, protocol 50 towns
    hard = sat[sat.hard]
    all_hard_100 = bool((hard.share_runs_ok == 1.0).all())
    S["hard_controls_all_100"] = all_hard_100
    S["hard_controls_failing"] = hard[hard.share_runs_ok < 1.0][["control", "setting", "runs", "runs_ok", "failures_examples"]].to_dict("records")
    grade_conn = hard[hard.control.str.startswith(("drivable edges", "every drivable", "start point", "every reachable"))]
    for arm in ("closure", "retrained"):
        P = per_town(D, "base", "default", arm)
        P = P[P.index.isin(M.index[M.protocol50])]
        r = realism(P)
        ok_sat = bool((grade_conn.share_runs_ok == 1.0).all())
        jin = r["real_q25_junctions_per_km2"] <= r["gen_median_junctions_per_km2"] <= r["real_q75_junctions_per_km2"]
        din = r["real_q25_dead_end_link_share"] <= r["gen_median_dead_end_link_share"] <= r["real_q75_dead_end_link_share"]
        beat = r["median_abs_err_junctions"] < E0_MASK_MEDABS
        fail = (not ok_sat) or r["median_abs_err_junctions"] > E0_FULL_MEDABS
        reading = "failure" if fail else ("success" if (ok_sat and jin and din and beat) else "inconclusive")
        S[f"reading_{arm}"] = {"reading": reading, "drive_grade_and_connectivity_100": ok_sat,
                               "junctions_median_in_real_iqr": bool(jin), "dead_end_median_in_real_iqr": bool(din),
                               "median_abs_err_junctions": r["median_abs_err_junctions"],
                               "e0_class_masked_median_abs_err": E0_MASK_MEDABS, "e0_full_a0_median_abs_err": E0_FULL_MEDABS,
                               "beats_e0_class_masked": bool(beat), **r}
    # robustness splits (base / default / closure)
    rb = []
    P = per_town(D, "base", "default", "closure").join(M)
    Pr = per_town(D, "base", "default", "retrained").join(M)

    def addg(name, idx, w=None, note=""):
        for arm, PP in (("closure", P), ("retrained", Pr)):
            Q = PP[PP.index.isin(idx)]
            if not len(Q):
                continue
            ww = None if w is None else w[PP.index.isin(idx)]
            dd = D[D.town.isin(idx) & (D.arm == arm)]
            g_ok = float((dd.ctl_drivable_edges_over_cap == 0).mean())
            c_ok = float((dd[dd.guarantee].ctl_drivable_components_without_main == 0).mean())
            r = realism(Q, ww)
            rb.append({"split": name, "arm": arm, "n_towns": len(Q), "claim_ok_n_ge_15": len(Q) >= 15,
                       "drive_grade_ok_runs": g_ok, "connected_to_mains_ok_runs": c_ok, "note": note, **r})
    p50 = M.index[M.protocol50]
    addg("protocol 50 (pooled)", p50)
    addg("all 71 (with flat)", M.index)
    for s in ("M20H", "E1", "M20F"):
        addg(f"set {s}", M.index[M.set == s])
    for b in ("flat", "A", "B"):
        addg(f"slope band {b}", M.index[M.band == b])
    for c in ("BRA", "ITA"):
        addg(f"protocol 50 without {c}", p50[M.loc[p50, "iso3"] != c],
             note="leave-one-country-out of the evaluation towns (TNgL itself was not retrained without the country)")
    Pw = P[P.index.isin(p50)]
    rb.append({"split": "protocol 50, C1 country-capped weighted medians (<= 20 % per country)", "arm": "closure",
               "n_towns": len(Pw), "claim_ok_n_ge_15": True, **realism(Pw, c1_weights(Pw.iso3.values))})
    for t in ("low", "mid", "high"):
        addg(f"D1 density tercile {t}", M.index[M.dens_t == t])
    for t in ("low", "mid", "high"):
        for b in ("flat", "A", "B"):
            idx = M.index[(M.dens_t == t) & (M.band == b)]
            if len(idx):
                addg(f"D1 cell {t}-{b}", idx, note="cell-level claim only if n >= 15 (rule D1)")
    addg("fold 0 (TNgL validation towns, not seen in training)", M.index[M.fold == 0])
    addg("folds 1-4 (TNgL training towns)", M.index[M.fold != 0])
    RB = pd.DataFrame(rb)
    RB.to_csv(OUT / "e3_robustness.csv", index=False)
    S["density"] = dens.to_dict("records")
    S["controls"] = sat.to_dict("records")
    S["d1_cells_protocol50"] = pd.crosstab(M.loc[p50, "dens_t"], M.loc[p50, "band"]).to_dict()
    (OUT / "e3_summary.json").write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps({k: v for k, v in S.items() if k not in ("controls", "density")}, indent=1, default=float))
    print(sat[["control", "setting", "runs", "share_runs_ok", "share_length_ok"]].to_string())
    print(dens.to_string())
    return 0


# ---------------------------------------------------------------- figures (3:2)
SET_LABEL = {"base": "default (12 %)", "g8": "max drive 8 %", "g16": "max drive 16 %", "dens_half": "density x0.5",
             "dens_double": "density x2", "dens_split": "density split W x2 / E x0.5", "start_moved": "start moved",
             "region_hex": "region hexagon", "connect_mid": "connect_to side midpoints", "walking": "walking mode",
             "rep": "same-seed repeat"}


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = pd.read_csv(OUT / "e3_runs.csv")
    sat = pd.read_csv(OUT / "e3_controls.csv")
    RL = pd.read_csv(OUT / "e3_realism.csv")
    dens = pd.read_csv(OUT / "e3_density.csv")
    S = json.loads((OUT / "e3_summary.json").read_text())
    # 1. satisfaction bar chart (hard controls aggregated over settings)
    fig, ax = plt.subplots(figsize=(12, 8))
    agg = sat.groupby(["control", "hard"]).agg(runs=("runs", "sum"), ok=("runs_ok", "sum")).reset_index()
    sd = S["seed"]
    agg = pd.concat([agg, pd.DataFrame([{"control": "same seed -> identical graph", "hard": True, "runs": sd["same_seed_pairs"],
                                         "ok": sd["same_seed_identical"]},
                                        {"control": "different seeds -> different graph", "hard": False,
                                         "runs": sd["different_seed_pairs"], "ok": sd["different_seed_graphs_differ"]}])])
    agg = agg.sort_values(["hard", "control"], ascending=[True, False])
    y = np.arange(len(agg))
    v = 100 * agg.ok / agg.runs.clip(lower=1)
    ax.barh(y, v, color=np.where(agg.hard, np.where(v >= 100, "#2b6cb0", "#c0392b"), "#9aa5b1"))
    for i, (vv, n, ok) in enumerate(zip(v, agg.runs, agg.ok)):
        ax.text(min(vv, 100) + 0.5, i, f"{vv:.1f} %  ({ok}/{n})", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([("" if h else "[descriptive] ") + c for c, h in zip(agg.control, agg.hard)], fontsize=8)
    ax.set_xlim(0, 118)
    ax.set_xlabel("share of runs satisfying the control (%)")
    ax.set_title("E3 control satisfaction (all settings, both arms; blue = hard control at 100 %, red = hard control below 100 %,"
                 " grey = descriptive)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "e3_satisfaction.png", dpi=150)
    plt.close(fig)
    # 2. realism cost by setting (closure, protocol 50)
    fig, axs = plt.subplots(1, 2, figsize=(12, 8))
    R0 = RL[(RL.variant == "default") & (RL.arm == "closure") & (RL.towns_group == "protocol50") & (RL.setting != "rep")]
    R0 = R0.set_index("setting").loc[[s for s in SET_LABEL if s in set(R0.setting) and s != "rep"]]
    xs = np.arange(len(R0))
    for k, mk in zip(("junctions_per_km2", "km_per_km2", "dead_end_link_share", "blocks_per_km2", "main_link_share"), "osD^v"):
        axs[0].plot(xs, R0[f"median_relerr_{k}"], marker=mk, label=k.replace("_", " "))
    axs[0].set_xticks(xs)
    axs[0].set_xticklabels([SET_LABEL[s] for s in R0.index], rotation=40, ha="right", fontsize=8)
    axs[0].set_ylabel("median relative error vs real (per town, mean of seeds)")
    axs[0].set_title("Realism cost per control setting (retrained + block closure, 50 towns)", fontsize=10)
    axs[0].legend(fontsize=8)
    w = 0.38
    axs[1].bar(xs - w / 2, 100 * R0["gen_median_grade_share_over_12"], w, label="generated, share of length > 12 %")
    axs[1].bar(xs + w / 2, 100 * R0["real_median_grade_share_over_12"], w, label="real (same crop / region)")
    axs[1].plot(xs, 100 * R0["gen_median_grade_share_over_20"], "k^", label="generated > 20 %")
    axs[1].set_xticks(xs)
    axs[1].set_xticklabels([SET_LABEL[s] for s in R0.index], rotation=40, ha="right", fontsize=8)
    axs[1].set_ylabel("median share of street length (%)")
    axs[1].set_title("Street-grade distribution (8 m pieces, declared measure)", fontsize=10)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e3_realism.png", dpi=150)
    plt.close(fig)
    # 3. density control
    fig, axs = plt.subplots(1, 2, figsize=(12, 8))
    dd = dens[(dens.arm == "closure") & (dens.setting != "all")]
    axs[0].bar(np.arange(len(dd)), 100 * dd.share_commanded_direction, color="#2b6cb0")
    for i, (s, r) in enumerate(zip(dd.share_commanded_direction, dd.median_ratio)):
        axs[0].text(i, 100 * s + 1, f"{100 * s:.0f} %\nmedian ratio {r:.2f}", ha="center", fontsize=8)
    axs[0].axhline(80, ls="--", c="k", lw=0.8)
    axs[0].set_xticks(np.arange(len(dd)))
    axs[0].set_xticklabels([SET_LABEL[s] for s in dd.setting], fontsize=8)
    axs[0].set_ylim(0, 115)
    axs[0].set_ylabel("paired runs moving in the commanded direction (%)")
    axs[0].set_title("Density control vs the default run (same town and seed; dashed: 'follows' at 80 %)", fontsize=10)
    d = D[(D.variant == "default") & (D.arm == "closure") & (D.setting != "rep")]
    order = [s for s in SET_LABEL if s in set(d.setting)]
    axs[1].boxplot([d[d.setting == s].gen_density_spearman.dropna() for s in order], tick_labels=[SET_LABEL[s] for s in order],
                   vert=True)
    axs[1].axhline(np.nanmedian(d.drop_duplicates("town").real_density_spearman), c="#c0392b", ls="--",
                   label="real towns (GHSL built-up vs real street km)")
    axs[1].tick_params(axis="x", rotation=40, labelsize=8)
    axs[1].set_ylabel("Spearman: painted density vs generated street km per 256 m cell")
    axs[1].set_title("Density following per run", fontsize=10)
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "e3_density.png", dpi=150)
    plt.close(fig)
    for t in example_towns(D):
        examples(t)
    return 0


def example_towns(D):
    """Two example towns, fixed rule: the protocol-50 town of train-H and of E1 whose base closure junctions/km2 error is
    the median of its set (seed 1)."""
    out = []
    d = D[(D.setting == "base") & (D.variant == "default") & (D.arm == "closure") & (D.seed == 1)]
    for s in ("M20H", "E1"):
        x = d[d.set == s].copy()
        x["e"] = (x.gen_junctions_per_km2 - x.real_junctions_per_km2).abs()
        x = x.sort_values("e")
        if len(x):
            out.append(x.town.values[len(x) // 2])
    return out


def examples(town, seed=1):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.collections import LineCollection
    import m22_hier as H
    real, site, dom, (ox, oy) = H.crop_inputs(town)
    z = np.asarray(dom["elev"], float)[64:576, 64:576]
    hs = LightSource(315, 40).hillshade(z, vert_exag=2, dx=4, dy=4)
    g = real["vehicular"]["unit_native"]
    RN, RE, RC = np.asarray(g.nodes) - [ox, oy], np.asarray(g.edges, int), np.asarray(g.edge_class, int)
    col = {0: "#c0392b", 1: "#c0392b", 2: "#1f4e9c", 3: "#2e8b57"}
    wid = {0: 2.0, 1: 2.0, 2: 0.8, 3: 0.8}

    def res(setting, variant="default"):
        f = E3.result_file(f"{town}__s{seed}__{setting}")
        return json.loads(gzip.decompress(f.read_bytes())) if f.exists() else None

    def draw(ax, N, E, C, title, r=None):
        ax.imshow(hs, cmap="gray", extent=(0, E3.L, 0, E3.L), origin="upper", alpha=0.9)
        N, E, C = np.asarray(N).reshape(-1, 2), np.asarray(E, int).reshape(-1, 2), np.asarray(C, int)
        for k in (2, 3, 1, 0):
            m = C == k
            if m.any():
                ax.add_collection(LineCollection(N[E[m]], colors=col[k], linewidths=wid[k]))
        if r is not None:
            if r.get("region"):
                hx = np.asarray(E3.hexagon().exterior.coords)
                ax.plot(hx[:, 0], hx[:, 1], c="#f5c242", lw=1.4, ls="--")
            ax.plot(*r["start_snapped"], marker="*", ms=12, mfc="#f1c40f", mec="k")
            for p in r["connect_to_snapped"]:
                ax.plot(*p, marker="s", ms=6, mfc="#f1c40f", mec="k")
        ax.set_xlim(0, E3.L)
        ax.set_ylim(0, E3.L)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=8)

    def gen_panel(ax, setting, variant="default", label=None):
        r = res(setting)
        if r is None or variant not in r["variants"]:
            ax.set_axis_off()
            return
        a = r["variants"][variant]["closure"]
        G, gm, c = a["graph"], a["gen"], a["controls"]
        draw(ax, G["nodes"], G["edges"], G["cls"],
             f"{label or SET_LABEL[setting]}\njunctions/km² {gm.get('junctions_per_km2', 0):.0f}, km/km² {gm.get('km_per_km2', 0):.1f},"
             f" blocks/km² {gm.get('blocks_per_km2', 0):.0f}\ndrive max grade {100 * c['drivable_max_grade']:.1f} %,"
             f" path km {c['path_km']:.2f}, pieces {c['drivable_pieces']}", r)

    def real_panel(ax):
        r = res("base")
        rm = r["real"] if r else {}
        draw(ax, RN, RE, RC, f"Real OSM (vehicular)\njunctions/km² {rm.get('junctions_per_km2', 0):.0f}, km/km² "
                             f"{rm.get('km_per_km2', 0):.1f}, blocks/km² {rm.get('blocks_per_km2', 0):.0f}")
    panels = {
        "grade": [("real",), ("g8",), ("base",), ("g16",), ("base", "stairs_off", "stairs not allowed (12 %)"),
                  ("base", "path20", "max path grade 20 % (12 %)"), ("base", "guar_off", "guarantee off (12 %)"),
                  ("dens_map",)],
        "density": [("dens_map", "base"), ("base",), ("dens_half",), ("dens_double",), ("dens_map", "dens_split"),
                    ("dens_split",), ("real",), None],
        "place": [("real",), ("base",), ("start_moved",), ("region_hex",), ("connect_mid",), ("walking",), None, None],
    }
    for name, pl in panels.items():
        fig, axs = plt.subplots(2, 4, figsize=(18, 12))
        for ax, p in zip(axs.ravel(), pl):
            if p is None:
                ax.set_axis_off()
            elif p[0] == "real":
                real_panel(ax)
            elif p[0] == "dens_map":
                s = p[1] if len(p) > 1 else "base"
                r = res(s)
                if r is None:
                    ax.set_axis_off()
                    continue
                ax.imshow(np.asarray(r["dens_cells"]), cmap="magma", extent=(0, E3.L, 0, E3.L), origin="upper", vmin=0, vmax=1)
                ax.set_title(f"painted density, mean per 256 m cell ({SET_LABEL[s]})", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                gen_panel(ax, p[0], *(p[1:2] or ["default"]), *(p[2:3] or []))
        fig.suptitle(f"E3 examples, {town} seed {seed}, 2,048 m crop: retrained + block closure under each control setting "
                     f"(red mains, blue local, green paths; star start, squares connect_to)", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"e3_ex_{name}_{town}.png", dpi=110)
        plt.close(fig)
