"""Pictures of the frozen Task A arms on the head-to-head tuning towns (E2 folds 1-4; never development or sealed towns).

  gallery [SID ...]  -> outputs/m22/h2h/gallery/gallery_<SID>.png : terrain, real streets, ours and the five frozen
                        baselines ("+ shared pass" output), each at its knob setting whose junctions / km2 is nearest
                        the real town's
  summary            -> outputs/m22/h2h/gallery/tuning_summary.png : per arm, the matched-density composite on the 6
                        tuning towns (D4b interpolation, as in selection) and the density range of the sweep against
                        the folds 1-4 P10-P90 band

Descriptive only: the baselines were tuned on these towns and ours was not, so this is not a test result.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
TUN = ROOT / "outputs" / "m22" / "h2h" / "tuning"
OUT = ROOT / "outputs" / "m22" / "h2h" / "gallery"
FROZEN = json.loads((ROOT / "configs" / "m22_h2h_frozen_taskA.json").read_text())
ARMS = ["ours", "galin_P", "tracer", "lcp", "citygen", "learned_A0"]
LABEL = {"ours": "Ours (frozen)", "galin_P": "Galin et al. paths (P)", "tracer": "Field tracer",
         "lcp": "Least-cost paths", "citygen": "citygen (L-system style)", "learned_A0": "Learned A0 (flagged: default)"}
MAIN, LOCAL, PATH = "#b4410f", "#1f2430", "#5b6472"


def arm_cfg(arm):
    if arm == "ours":
        return "C1", FROZEN["ours"]["knobs"]
    a = FROZEN["arms"][arm]
    return a["cfg"], a["knobs"]


def load(arm, sid, knob):
    cfg, _ = arm_cfg(arm)
    f = TUN / arm / f"{sid}__s1__k{knob:g}__{cfg}.json.gz"
    if not f.exists():
        return None
    r = json.load(gzip.open(f, "rt"))
    if r["shared"]["gen"].get("km", 0.0) <= 0 or r["shared"]["controls"].get("drivable_pieces", 1) == 0:
        return None
    return r


def sweep(arm, sid):
    _, knobs = arm_cfg(arm)
    return [(k, r) for k in knobs if (r := load(arm, sid, k)) is not None]


def matched(arm, sid):
    """D4b: composite at the real junctions / km2 by linear interpolation between the bracketing settings, else the
    nearest setting (flagged False)."""
    from m22_h2h_tune import interp
    sw = sweep(arm, sid)
    if not sw:
        return None, False
    real = sw[0][1]["real"]["junctions_per_km2"]
    return interp([(r["shared"]["gen"].get("junctions_per_km2", 0.0), r["shared"]["composite"]) for _, r in sw], real)


def draw_graph(ax, N, E, C, lw=0.6):
    from matplotlib.collections import LineCollection
    N, E, C = np.asarray(N, float), np.asarray(E, int), np.asarray(C, int)
    if len(E) == 0:
        return
    for cls, col, w, ls in (((2,), LOCAL, lw, "-"), ((3,), PATH, lw * 0.8, (0, (2, 1.5))), ((0, 1), MAIN, lw * 2.2, "-")):
        m = np.isin(C, cls)
        if m.any():
            ax.add_collection(LineCollection(N[E[m]], colors=col, linewidths=w, linestyles=ls, capstyle="round"))


def base(ax, z8, w8):
    from matplotlib.colors import LightSource
    hs = LightSource(azdeg=315, altdeg=40).hillshade(z8, vert_exag=2.0, dx=8.0, dy=8.0)
    ax.imshow(0.55 + 0.4 * hs, cmap="gray", vmin=0, vmax=1, extent=[0, 2048, 0, 2048], origin="upper",
              interpolation="bilinear")
    if w8.any():
        ax.imshow(np.ma.masked_where(~w8.astype(bool), np.ones_like(z8)), cmap="Blues", vmin=0, vmax=2.2,
                  extent=[0, 2048, 0, 2048], origin="upper", alpha=0.8)
    ax.set_xlim(0, 2048); ax.set_ylim(0, 2048); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#c9cdd3")


def gallery(sid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import m22_h2h as HH
    inp = HH.inputs(sid)
    z8, w8, ox, oy = inp["z8"], inp["w8"], inp["ox"], inp["oy"]
    gr = inp["real"]["vehicular"]["unit_native"]
    RN = np.asarray(gr.nodes, float) - [ox, oy]
    real = inp["rm"]
    gy, gx = np.gradient(z8, 8.0)
    slope = np.hypot(gx, gy)
    fig, axs = plt.subplots(2, 4, figsize=(15, 10))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.08, wspace=0.04, hspace=0.16)
    ax = axs[0, 0]
    base(ax, z8, w8)
    im = ax.imshow(np.ma.masked_where(slope < 0.12, slope), cmap="Oranges", vmin=0.05, vmax=0.45,
                   extent=[0, 2048, 0, 2048], origin="upper", alpha=0.75)
    ax.set_title(f"Terrain: relief {z8.max() - z8.min():.0f} m; orange = steeper than 12 %\n"
                 f"{100 * (slope > 0.12).mean():.0f} % of the crop", fontsize=9.5)
    ax.plot(*inp["start"], marker="*", ms=12, color="#ffffff", mec="#111", mew=0.8)
    ax = axs[0, 1]
    base(ax, z8, w8)
    draw_graph(ax, RN, gr.edges, gr.edge_class)
    ax.set_title(f"Real streets (OpenStreetMap)\n{real['junctions_per_km2']:.0f} junctions/km²", fontsize=9.5)
    for k, arm in enumerate(ARMS):
        ax = axs.flat[2 + k]
        base(ax, z8, w8)
        sw = sweep(arm, sid)
        if not sw:
            ax.set_title(f"{LABEL[arm]}\nno successful run", fontsize=9.5)
            continue
        kb, r = min(sw, key=lambda t: abs(np.log((t[1]["shared"]["gen"].get("junctions_per_km2", 0) + 1) /
                                                  (real["junctions_per_km2"] + 1))))
        g = r["shared"]["graph"]
        draw_graph(ax, g["nodes"], g["edges"], g["cls"])
        ax.plot(*inp["start"], marker="*", ms=10, color="#ffffff", mec="#111", mew=0.8)
        c, br = matched(arm, sid)
        ax.set_title(f"{LABEL[arm]}  (×{kb:g})\n{r['shared']['gen'].get('junctions_per_km2', 0):.0f} junctions/km²; "
                     f"distance to real {c:.2f}{'' if br else ' †'}", fontsize=9.5,
                     fontweight="bold" if arm == "ours" else "normal")
    fig.suptitle(f"Town built from scratch on terrain: tuning town {sid} (2 km × 2 km, 12 % drive-grade cap)",
                 fontsize=13, y=0.982)
    fig.text(0.5, 0.928, "Each method shown at its density setting closest to the real town, after the shared "
             "guarantee pass.\nDistance to real = median over 6 street measures of |log ratio| at matched density "
             "(lower is closer; † = its settings do not reach the real density).", ha="center", fontsize=9, color="#444",
             va="center", linespacing=1.4)
    fig.legend(handles=[Line2D([], [], color=MAIN, lw=2.2, label="main road"),
                        Line2D([], [], color=LOCAL, lw=1, label="local street"),
                        Line2D([], [], color=PATH, lw=1, ls=(0, (2, 1.5)), label="footpath / stairs"),
                        Line2D([], [], marker="*", color="w", mec="#111", ms=11, lw=0, label="start point")],
               loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.99, 0.005, "Training town (folds 1-4). Baselines were tuned on this town; ours was not.", ha="right",
             fontsize=8, color="#666")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"gallery_{sid}.png"
    fig.savefig(f, dpi=130)
    print(f)


def summary():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from m22_h2h_tune import towns
    br = json.loads((TUN / "bracketing.json").read_text())
    T = towns()
    rows = []
    for arm in ARMS:
        vals = {t: matched(arm, t) for t in T}
        rows.append((arm, vals))
    order = sorted(rows, key=lambda r: np.median([v[0] for v in r[1].values() if v[0] is not None]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 10), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=0.17, right=0.98, top=0.86, bottom=0.12, wspace=0.08)
    y = np.arange(len(order))[::-1]
    for yi, (arm, vals) in zip(y, order):
        v = np.array([x[0] for x in vals.values() if x[0] is not None])
        b = np.array([x[1] for x in vals.values() if x[0] is not None])
        col = MAIN if arm == "ours" else "#3b5b92"
        a1.scatter(v[b], np.full(b.sum(), yi) + np.linspace(-0.12, 0.12, len(v))[b], s=40, color=col, alpha=0.8,
                   zorder=3, edgecolor="white", linewidth=0.8)
        a1.scatter(v[~b], np.full((~b).sum(), yi) + np.linspace(-0.12, 0.12, len(v))[~b], s=40, facecolor="white",
                   edgecolor=col, linewidth=1.2, zorder=3)
        med = float(np.median(v))
        a1.plot([med, med], [yi - 0.28, yi + 0.28], color=col, lw=3, solid_capstyle="round", zorder=4)
        a1.text(med, yi + 0.36, f"{med:.2f}", ha="center", fontsize=10, color="#222")
    a1.set_yticks(y)
    a1.set_yticklabels([LABEL[a] for a, _ in order], fontsize=11)
    a1.set_xlabel("distance to real streets at matched density (lower is closer)", fontsize=10.5)
    a1.set_title("Realism on the 6 tuning towns\n(dot = town; open dot = density not reached; bar = median)",
                 fontsize=11)
    a1.grid(axis="x", color="#e3e5e8"); a1.set_axisbelow(True)
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_ylim(-0.6, len(order) - 0.4)
    P10, P90 = br["P10"], br["P90"]
    a2.axvspan(P10, P90, color="#dfe7f3", zorder=0)
    a2.text(np.sqrt(P10 * P90), len(order) - 0.45, "middle 80 % of real training towns", ha="center", fontsize=9,
            color="#3b5b92")
    for yi, (arm, _) in zip(y, order):
        a = br["arms"][arm]
        lo, hi = a["median_lowest"], a["median_highest"]
        col = MAIN if arm == "ours" else "#3b5b92"
        a2.plot([lo, hi], [yi, yi], color=col, lw=5, solid_capstyle="round", alpha=0.85)
        a2.text(hi * 1.12, yi, f"{a['share_folds1to4_inside'] * 100:.0f} % of towns inside", va="center", fontsize=9,
                color="#333")
    a2.set_xscale("log")
    a2.set_xlim(1, 3000)
    a2.set_yticks(y); a2.set_yticklabels([])
    a2.set_xlabel("junctions / km² reached from the lowest to the highest density setting (median over towns)",
                  fontsize=10.5)
    a2.set_title("Density range each method can produce", fontsize=11)
    a2.spines[["top", "right"]].set_visible(False)
    a2.grid(axis="x", color="#e3e5e8", which="both"); a2.set_axisbelow(True)
    a2.set_ylim(-0.6, len(order) - 0.4)
    fig.suptitle("Head-to-head, town from scratch: frozen methods on the tuning towns (not the test)", fontsize=13,
                 y=0.965)
    fig.text(0.5, 0.915, "Baselines chose their settings on these 6 towns; ours was frozen before. The test runs later "
             "on 30 development towns and once on 33 sealed towns.", ha="center", fontsize=9.5, color="#444")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "tuning_summary.png"
    fig.savefig(f, dpi=130)
    print(f)
    print(json.dumps({a: {t: v for t, v in vals.items()} for a, vals in rows}, indent=0))


SHORT = {"dead_end_link_share": "dead ends", "main_link_share": "main-main links", "link_med_m": "link length",
         "blocks_per_junction": "blocks/junction", "sharp_bends_per_km": "sharp bends", "blocks_ge_min_share": "big blocks"}


def ratios(gen, real):
    """Per composite measure: (gen + floor) / (real + floor), in the composite's order."""
    from m22_factorial_summary import COMPOSITE, measures
    g, r = measures(gen), measures(real)
    return {k: (g[k] + f) / (r[k] + f) for k, f in COMPOSITE.items() if np.isfinite(g[k]) and np.isfinite(r[k])}


def worst2(rt):
    w = sorted(rt.items(), key=lambda kv: -abs(np.log(kv[1])))[:2]
    return ", ".join(f"{SHORT[k]} {v:.2g}×" if v >= 0.095 else f"{SHORT[k]} {v:.1g}×" for k, v in w)


def nearest(sw, real):
    return min(sw, key=lambda t: abs(np.log((t[1]["shared"]["gen"].get("junctions_per_km2", 0) + 1) /
                                            (real["junctions_per_km2"] + 1))))


def _legend(fig, y=0.025):
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=MAIN, lw=2.2, label="main road"),
                        Line2D([], [], color=LOCAL, lw=1, label="local street"),
                        Line2D([], [], color=PATH, lw=1, ls=(0, (2, 1.5)), label="footpath / stairs"),
                        Line2D([], [], marker="*", color="w", mec="#111", ms=11, lw=0, label="start point")],
               loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(0.5, y))


def ranked(sid):
    """Real streets, then the six methods ordered by matched-density distance (best first), then a table of what the
    score counts: per method the 6 measures as gen / real, with the two that enter the median boxed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import m22_h2h as HH
    inp = HH.inputs(sid)
    z8, w8, ox, oy = inp["z8"], inp["w8"], inp["ox"], inp["oy"]
    gr = inp["real"]["vehicular"]["unit_native"]
    real = inp["rm"]
    rows = []
    for arm in ARMS:
        sw = sweep(arm, sid)
        if sw:
            c, br = matched(arm, sid)
            kb, r = nearest(sw, real)
            rows.append((c, arm, br, kb, r))
    rows.sort(key=lambda t: t[0])
    fig, axs = plt.subplots(2, 4, figsize=(15, 10))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.85, bottom=0.08, wspace=0.04, hspace=0.24)
    ax = axs[0, 0]
    base(ax, z8, w8)
    draw_graph(ax, np.asarray(gr.nodes, float) - [ox, oy], gr.edges, gr.edge_class)
    ax.plot(*inp["start"], marker="*", ms=10, color="#ffffff", mec="#111", mew=0.8)
    ax.set_title(f"Real streets (OpenStreetMap)\n{real['junctions_per_km2']:.0f} junctions/km²\n ", fontsize=9.5)
    for k, (c, arm, br, kb, r) in enumerate(rows):
        ax = axs.flat[1 + k]
        base(ax, z8, w8)
        g = r["shared"]["graph"]
        draw_graph(ax, g["nodes"], g["edges"], g["cls"])
        ax.plot(*inp["start"], marker="*", ms=10, color="#ffffff", mec="#111", mew=0.8)
        ax.set_title(f"#{k + 1}  {LABEL[arm].split(' (')[0]}  (×{kb:g}): score {c:.2f}{'' if br else ' †'}\n"
                     f"{r['shared']['gen'].get('junctions_per_km2', 0):.0f} junctions/km²\nworst: "
                     f"{worst2(ratios(r['shared']['gen'], real))}", fontsize=9,
                     fontweight="bold" if arm == "ours" else "normal")
    ax = axs.flat[7]
    pos = ax.get_position()
    ax.set_position([pos.x0 + 0.075, pos.y0 + 0.07, pos.width - 0.075, pos.height - 0.07])
    keys = list(SHORT)
    M = np.array([[ratios(r["shared"]["gen"], real).get(kk, np.nan) for kk in keys] for _, _, _, _, r in rows])
    L_ = np.abs(np.log(M))
    ax.imshow(np.minimum(L_, 2.3), cmap="Oranges", vmin=0, vmax=2.6, aspect="auto")
    for i in range(M.shape[0]):
        order = np.argsort(L_[i])
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f"{v:.2g}×" if v >= 0.095 else f"{v:.1g}×", ha="center", va="center", fontsize=7.5,
                    color="#111" if L_[i, j] < 1.4 else "white")
        for j in order[2:4]:
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#1f3a68", lw=1.8))
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([SHORT[kk] for kk in keys], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"#{i + 1} {LABEL[a].split(' (')[0]}" for i, (_, a, _, _, _) in enumerate(rows)], fontsize=8)
    ax.set_title("Generated / real per measure\n(1× = like real; boxed = used by the median)", fontsize=9)
    fig.suptitle(f"Tuning town {sid}: methods ordered by realism score (best first)", fontsize=13, y=0.982)
    fig.text(0.5, 0.928, "Score = median over 6 street measures of |log(generated / real)| at matched density (lower "
             "is closer). The median uses only the 3rd and 4th worst measures,\nso the two worst measures of a method do "
             "not count. Panels show the run nearest the real density, after the shared guarantee pass. † = density "
             "not reached.", ha="center", fontsize=9, color="#444", va="center", linespacing=1.4)
    _legend(fig)
    fig.text(0.99, 0.005, "Training town (folds 1-4). Baselines were tuned on this town; ours was not.", ha="right",
             fontsize=8, color="#666")
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"ranked_{sid}.png"
    fig.savefig(f, dpi=130)
    print(f)


def ours_sweep(sid):
    """Real streets and ours at its five density settings on the same town."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import m22_h2h as HH
    inp = HH.inputs(sid)
    z8, w8, ox, oy = inp["z8"], inp["w8"], inp["ox"], inp["oy"]
    gr = inp["real"]["vehicular"]["unit_native"]
    real = inp["rm"]
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.08, wspace=0.03, hspace=0.17)
    ax = axs[0, 0]
    base(ax, z8, w8)
    draw_graph(ax, np.asarray(gr.nodes, float) - [ox, oy], gr.edges, gr.edge_class, lw=0.8)
    ax.plot(*inp["start"], marker="*", ms=12, color="#ffffff", mec="#111", mew=0.8)
    ax.set_title(f"Real streets (OpenStreetMap)\n{real['junctions_per_km2']:.0f} junctions/km²", fontsize=10.5)
    c, br = matched("ours", sid)
    for k, (kb, r) in enumerate(sweep("ours", sid)):
        ax = axs.flat[1 + k]
        base(ax, z8, w8)
        g = r["shared"]["graph"]
        draw_graph(ax, g["nodes"], g["edges"], g["cls"], lw=0.8)
        ax.plot(*inp["start"], marker="*", ms=12, color="#ffffff", mec="#111", mew=0.8)
        gen = r["shared"]["gen"]
        ax.set_title(f"Ours, density ×{kb:g}: {gen.get('junctions_per_km2', 0):.0f} junctions/km², "
                     f"{gen.get('km', 0):.0f} km; score {r['shared']['composite']:.2f}\n"
                     f"main roads {r['info'].get('mains_km', 0):.1f} km; worst: {worst2(ratios(gen, real))}",
                     fontsize=10)
    fig.suptitle(f"Our generator (frozen) at its five density settings: tuning town {sid}", fontsize=13, y=0.982)
    fig.text(0.5, 0.928, f"Score = median over 6 measures of |log(generated / real)| for that run (lower is closer). "
             f"At the real density ({real['junctions_per_km2']:.0f} junctions/km²) the interpolated score is {c:.2f}"
             f"{'' if br else ' (real density not reached: nearest setting)'}.\nAfter block closure and the guarantee "
             f"pass.", ha="center", fontsize=9.5, color="#444", va="center", linespacing=1.4)
    _legend(fig)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"ours_sweep_{sid}.png"
    fig.savefig(f, dpi=130)
    print(f)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "summary":
        summary()
    elif a and a[0] in ("ranked", "sweep"):
        for s_ in a[1:] or ["DUC_1539", "UC_4340", "DUC_2328", "DUC_1397", "DUC_7831", "DUC_2524"]:
            (ranked if a[0] == "ranked" else ours_sweep)(s_)
    else:
        for s in (a[1:] if a else []) or ["DUC_1539", "UC_4340"]:
            gallery(s)
