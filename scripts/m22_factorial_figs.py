"""All-pairs controls study: figures (3:2) from outputs/m22/factorial/summary/ (written by m22_factorial_summary.py).

  fig 1  factorial_coupling.png  - six 10 x 10 maps (lower triangle), one per soft response: interaction size divided by
                                   the seed-noise threshold; outlined cells = coupled (Holm p < 0.05 and size > threshold);
                                   diagonal = main-effect size / threshold (signed arrow up/down).
  fig 2  factorial_hard.png      - one 10 x 10 map per hard control: lowest share satisfied over the 4 cells of each pair.

    python scripts/m22_factorial_figs.py [--summary DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import m22_factorial as FX  # noqa: E402

F = FX.FACTORS
SHORT = {"A": "drive grade", "B": "density", "C": "start", "D": "region", "E": "connect to", "F": "bend limit",
         "G": "path grade", "H": "stairs", "J": "guarantee", "K": "min block"}
SOFT_PANELS = [("composite", "Realism error (composite)"), ("km_per_km2", "Street km per km²"),
               ("junctions_per_km2", "Junctions per km²"), ("dead_end_link_share", "Dead-end share"),
               ("sharp_bends_per_km", "Sharp bends per km"), ("blocks_ge_min_share", "Blocks ≥ 2,500 m² share")]
HARD_NAMES = {"hard_grade": "Drive grade cap", "hard_path_grade": "Path grade cap", "hard_no_stairs": "No stairs when off",
              "hard_connected": "Every street joined to mains", "one_piece": "Network in one piece",
              "hard_start": "Start on the network", "hard_connect_to": "Connect-to points reached",
              "hard_region": "Nothing outside the region"}
INK, MUTED = "#1f1f1f", "#6b6b6b"
CMAP = plt.get_cmap("Blues")


def _labels(ax):
    ax.set_xticks(range(10), [SHORT[f] for f in F], rotation=55, ha="right", fontsize=7, color=INK)
    ax.set_yticks(range(10), [SHORT[f] for f in F], fontsize=7, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def coupling(R: pd.DataFrame, out: Path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.subplots_adjust(left=0.07, right=0.86, top=0.86, bottom=0.08, wspace=0.42, hspace=0.42)
    vmax = 3.0
    for ax, (resp, title) in zip(axes.flat, SOFT_PANELS):
        d = R[R.response == resp].set_index("term")
        if d.empty:
            ax.set_visible(False)
            continue
        th = float(d.threshold.iloc[0])
        M = np.full((10, 10), np.nan)
        for a in range(10):
            for b in range(a):
                t = f"{F[b]}x{F[a]}"
                M[a, b] = d.loc[t, "size"] / th
        ax.imshow(np.clip(M, 0, vmax), cmap=CMAP, vmin=0, vmax=vmax)
        for a in range(10):
            for b in range(a):
                t = f"{F[b]}x{F[a]}"
                v = M[a, b]
                ax.text(b, a, f"{v:.1f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 0.6 * vmax else INK)
                if bool(d.loc[t, "coupled"]):
                    ax.add_patch(plt.Rectangle((b - .5, a - .5), 1, 1, fill=False, ec="#b3261e", lw=2))
            me = d.loc[F[a], "size"] / th                       # main effect, signed (high minus low level)
            ax.text(a, a, f"{'▲' if me > 0 else '▼'}{abs(me):.1f}", ha="center", va="center", fontsize=6, color=MUTED)
        ax.set_title(f"{title}\nthreshold {th:.2f} (log scale)", fontsize=9, color=INK)
        _labels(ax)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.89, 0.25, 0.012, 0.5]))
    cb.set_label("interaction size ÷ seed-noise threshold (capped at 3)", fontsize=8, color=INK)
    fig.suptitle("All-pairs controls study: does one setting change another setting's effect?\n"
                 "red outline = coupled (Holm p < 0.05 and above threshold); diagonal = main effect ÷ threshold "
                 "(▲ higher at the second level)", fontsize=10, color=INK)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def hard(H: pd.DataFrame, out: Path):
    ctr = [c for c in HARD_NAMES if c in set(H.control)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 10))
    fig.subplots_adjust(left=0.07, right=0.88, top=0.86, bottom=0.1, wspace=0.45, hspace=0.45)
    cmap = plt.get_cmap("Oranges").copy()
    cmap.set_under("white")                                   # 100 % in every cell -> blank
    cmap.set_bad("white")
    for ax in axes.flat[len(ctr):]:
        ax.set_visible(False)
    for ax, c in zip(axes.flat, ctr):
        d = H[H.control == c].set_index("pair")
        M = np.full((10, 10), np.nan)
        for a in range(10):
            for b in range(a):
                M[a, b] = d.loc[f"{F[b]}x{F[a]}", "min_cell_share"]
        miss = 1 - M
        ax.imshow(np.clip(miss, -1, 0.1), cmap=cmap, vmin=1e-9, vmax=0.1)
        for a in range(10):
            for b in range(a):
                v = M[a, b]
                if not np.isfinite(v):                        # the control does not apply in this pair's cells
                    ax.text(b, a, "–", ha="center", va="center", fontsize=6, color=MUTED)
                elif v < 1:
                    ax.text(b, a, f"{100 * v:.0f}", ha="center", va="center", fontsize=6,
                            color="white" if 1 - v > 0.06 else INK)
        ov = float(d.overall.iloc[0])
        ax.set_title(f"{HARD_NAMES[c]}\noverall {100 * ov:.1f} % satisfied", fontsize=9, color=INK)
        _labels(ax)
    sm = plt.cm.ScalarMappable(cmap=plt.get_cmap("Oranges"), norm=plt.Normalize(0, 10))
    cb = fig.colorbar(sm, cax=fig.add_axes([0.91, 0.25, 0.012, 0.5]))
    cb.set_label("% of runs missing in the worst of the 4 cells (capped at 10 %)", fontsize=8, color=INK)
    fig.suptitle("All-pairs controls study: hard controls in every pair of settings\n"
                 "blank = 100 % in all 4 cells; numbers = % satisfied in the worst cell; – = control not tested "
                 "in that pair", fontsize=10, color=INK)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    a = sys.argv[1:]
    S = Path(a[a.index("--summary") + 1]) if "--summary" in a else FX.OUT / "summary"
    R = pd.read_csv(S / "factorial_effects.csv")
    H = pd.read_csv(S / "factorial_hard.csv")
    coupling(R, S / "factorial_coupling.png")
    hard(H, S / "factorial_hard.png")
    print(json.dumps({"written": [str(S / "factorial_coupling.png"), str(S / "factorial_hard.png")]}))


if __name__ == "__main__":
    main()
