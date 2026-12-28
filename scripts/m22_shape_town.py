"""Latest-version pictures, KAIST / Gung-dong dev site (demo, not evaluation).
    town  : whole domain + a 1,000 m view, seed 2: controls off | bend limit 60° + minimum block 2,500 m² | real OSM
    sens  : bend-limit sensitivity, 768 m flat and steep views, seed 2: controls off | 45° | 60° | 90° | 135° | real
    .venv/bin/python scripts/m22_shape_town.py town|sens
Outputs: outputs/m22/hier/kaist_gungdong/shape_dev/latest_town_s2.png, bend_sensitivity_s2.png (+ numbers CSV).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
os.environ.setdefault("HIER_SITE", "kaist_gungdong")
import m22_shape_dev as D  # noqa: E402

B, S = D.B, D.S
SEED = 2


def draw(ax, st, big, hs, L, N, E, C, view, contour_step, lw=1.0):
    from matplotlib.collections import LineCollection
    from site_benchmark import MARGIN, contours
    ax.imshow(hs, extent=(-MARGIN, L + MARGIN, -MARGIN, L + MARGIN))
    contours(ax, st, big, step=contour_step, lw=0.25)
    for k in (3, 2, 1, 0):
        m = C == k
        if m.any():
            ax.add_collection(LineCollection(N[E[m]], colors=S.COL[k], linewidths=S.WID[k] * lw, capstyle="round",
                                             zorder=4))
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_xticks([])
    ax.set_yticks([])


def measures_line(N, E, C, Cpoly, land, sl, L):
    import m22_hier as H
    keep = C != 3
    km, nb, _, _ = B.bends(N, E, keep, sl)
    m = H.shape_measures(N, E, C, Cpoly, land)
    deg = np.bincount(E[keep].ravel(), minlength=len(N))
    import shapely
    inn = shapely.contains_xy(Cpoly, N[:, 0], N[:, 1])
    j = int(((deg >= 3) & inn).sum()) / land
    return (f"junctions/km² {j:.0f} · street km {km.sum():.0f} · sharp bends/km {nb.sum() / km.sum():.1f} · "
            f"tiny blocks/km² {m['tiny_blocks_per_km2']:.0f}"), {"junctions_per_km2": j, "street_km": km.sum(),
                                                                 "bends_per_km": nb.sum() / km.sum(),
                                                                 "tiny_blocks_per_km2": m["tiny_blocks_per_km2"],
                                                                 "blocks_ge_2500": m["blocks_ge_min_share"]}


def legend(fig):
    from matplotlib.lines import Line2D
    hand = [Line2D([], [], color=S.COL[0], lw=2.4, label="main road"),
            Line2D([], [], color=S.COL[2], lw=1.0, label="local street"),
            Line2D([], [], color=S.COL[3], lw=0.8, label="path / stairs")]
    fig.legend(handles=hand, loc="lower center", ncol=3, fontsize=12, frameon=False)


def town():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from urbanmorph.graphs.main_roads import grid_from_domain
    from site_benchmark import hillshade
    st, big, mask4, _ = S.site_inputs()
    L = st.L
    z8, _ = grid_from_domain(big["elev"], big["water"], L)
    sl = B.slope_field(z8, L)
    Cpoly = S.limits_poly(mask4, L)
    land = float(Cpoly.area / 1e6)
    hs = hillshade(st, big, mask4)
    (N0, E0, C0), _ = D.graph("final", SEED, "closure")
    (N1, E1, C1), _ = D.graph("shape60in_k6", SEED, "blocks_opened")
    RN, RE, RC = S.real_graph(st)
    win = B.windows(sl, N0, E0, C0 != 3, L)                  # densest 768 m steep window; 1,000 m view around it
    x0, y0, _ = win["steep"]
    x0, y0 = float(np.clip(x0 - 116, 0, L - 1000)), float(np.clip(y0 - 116, 0, L - 1000))
    cols = [("controls off (current default)", N0, E0, C0),
            ("bend limit 60° + minimum block 2,500 m² (latest)", N1, E1, C1),
            ("real OSM streets and paths", RN, RE, RC)]
    fig, axs = plt.subplots(2, 3, figsize=(24, 16))
    rows = []
    for c, (name, N, E, C) in enumerate(cols):
        line, vals = measures_line(N, E, C, Cpoly, land, sl, L)
        rows.append({"arm": name, **vals})
        draw(axs[0, c], st, big, hs, L, N, E, C, (-40, L + 40, -40, L + 40), 50, lw=0.8)
        axs[0, c].set_title(f"{name}\n{line}", fontsize=12)
        draw(axs[1, c], st, big, hs, L, N, E, C, (x0, x0 + 1000, y0, y0 + 1000), 10, lw=1.4)
        axs[1, c].set_title("1,000 m view, hillside (10 m contours)", fontsize=12)
        for a in (axs[0, c],):
            a.plot([x0, x0 + 1000, x0 + 1000, x0, x0], [y0, y0, y0 + 1000, y0 + 1000, y0], color="#f1c40f", lw=2)
    legend(fig)
    fig.suptitle(f"KAIST / Gung-dong ({L:,.0f} m square), M22 generator, seed {SEED} — latest version vs current default "
                 "vs real (demo site, not evaluation). Max drive grade 12 %, stairs allowed.", fontsize=16)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    out = D.OUT / f"latest_town_s{SEED}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    import pandas as pd
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(out)


def sens():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from urbanmorph.graphs.main_roads import grid_from_domain
    from site_benchmark import hillshade
    st, big, mask4, _ = S.site_inputs()
    L = st.L
    z8, _ = grid_from_domain(big["elev"], big["water"], L)
    sl = B.slope_field(z8, L)
    Cpoly = S.limits_poly(mask4, L)
    land = float(Cpoly.area / 1e6)
    hs = hillshade(st, big, mask4)
    arms = [("controls off", "final", "closure")] + [(f"bend limit {a}°", f"shape{a}in_k6", "blocks_opened")
                                                     for a in (45, 60, 90, 135)]
    rows = []
    G = {}
    for name, tag, stage in arms:
        for seed in (1, 2):
            (N, E, C), _ = D.graph(tag, seed, stage)
            _, vals = measures_line(N, E, C, Cpoly, land, sl, L)
            rows.append({"arm": name, "seed": seed, **vals})
            if seed == SEED:
                G[name] = (N, E, C)
    RN, RE, RC = S.real_graph(st)
    _, rv = measures_line(RN, RE, RC, Cpoly, land, sl, L)
    rows.append({"arm": "real OSM", "seed": 0, **rv})
    G["real OSM"] = (RN, RE, RC)
    df = pd.DataFrame(rows)
    df.to_csv(D.OUT / "bend_sensitivity_numbers.csv", index=False)
    agg = df.groupby("arm", sort=False).mean(numeric_only=True).drop(columns="seed")
    print(agg.round(2).to_string())
    N0, E0, C0 = G["controls off"]
    win = B.windows(sl, N0, E0, C0 != 3, L)
    for key in ("flat", "steep"):
        x0, y0, ms = win[key]
        fig, axs = plt.subplots(2, 3, figsize=(18, 12))
        for ax, name in zip(axs.ravel(), list(G)):
            N, E, C = G[name]
            draw(ax, st, big, hs, L, N, E, C, (x0, x0 + 768, y0, y0 + 768), 10, lw=1.3)
            r = agg.loc[name]
            ax.set_title(f"{name}{' (+ min block 2,500 m²)' if name.startswith('bend') else ''}\n"
                         f"sharp bends/km {r.bends_per_km:.1f} · junctions/km² {r.junctions_per_km2:.0f} · "
                         f"street km {r.street_km:.0f}", fontsize=11)
        legend(fig)
        fig.suptitle(f"KAIST / Gung-dong, seed {SEED}: bend-limit sensitivity, {key} 768 m view (median slope {ms:.0%}); "
                     "numbers = whole domain, mean of seeds 1–2", fontsize=13)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95), h_pad=3.0)
        out = D.OUT / f"bend_sensitivity_{key}_s{SEED}.png"
        fig.savefig(out, dpi=120)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    {"town": town, "sens": sens}[sys.argv[1]]()
