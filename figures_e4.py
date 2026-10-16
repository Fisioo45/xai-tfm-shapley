"""
Figure for E4 (real data), from analysis/e4/metrics.csv and agreement.csv.

Left : how evenly correlated feature pairs share credit (0.5 = equal split), TFMs averaged
Right: agreement between the 3 TFMs (global Kendall tau), per dataset
Filled = imputation, hollow = remove-and-recontextualize; datasets sorted by the RaR - imputation gap.

Usage:
  python figures_e4.py --dir analysis/e4
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import TFMS  # noqa: E402
from figures_e1e2 import GRID, INK, INK2  # noqa: E402

COLOR = "#2a78d6"
NAMES = {"blood_transfusion": "blood transfusion", "breast_w": "breast-w", "energy_efficiency": "energy efficiency",
         "space_ga": "space_ga", "white_wine": "white wine"}


def dumbbell(ax, wide, title, xlabel, xlim, ref=None):
    wide = wide.assign(gap=wide["recontextualize"] - wide["imputation"]).sort_values("gap")
    for y, (name, r) in enumerate(wide.iterrows()):
        ax.plot([r.imputation, r.recontextualize], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(r.imputation, y, "o", ms=6, color=COLOR, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.plot(r.recontextualize, y, "o", ms=6, mfc="white", color=COLOR, markeredgewidth=1.3, zorder=3)
    ax.set_yticks(range(len(wide)))
    ax.set_yticklabels([NAMES.get(n, n) for n in wide.index])
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color=GRID, lw=0.6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="analysis/e4")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "legend.frameon": False, "savefig.dpi": 300})
    df = pd.read_csv(os.path.join(a.dir, "metrics.csv"))
    ag = pd.read_csv(os.path.join(a.dir, "agreement.csv"))
    ev = df[df.correlated & df.model.isin(TFMS)].pivot_table(index="dataset", columns="paradigm",
                                                              values="pair_evenness")
    tt = ag[ag.kind == "TFM-TFM"].pivot_table(index="dataset", columns="paradigm", values="global_tau")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    dumbbell(axes[0], ev, "Credit split within correlated pairs\n(9 datasets with |ρ| ≥ 0.7)",
             "Evenness (0.5 = equal split)", (0.2, 0.52), ref=0.5)
    dumbbell(axes[1], tt, "Agreement between the three TFMs\n(12 datasets)",
             "Global Kendall τ between TFM explanations", (0.55, 1.0))
    filled = plt.Line2D([], [], marker="o", color=COLOR, ls="none", ms=6, label="Imputation")
    hollow = plt.Line2D([], [], marker="o", color=COLOR, mfc="white", markeredgewidth=1.3, ls="none", ms=6,
                        label="Remove-and-recontextualize")
    fig.legend(handles=[filled, hollow], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(a.dir, f"fig_e4_real_data.{ext}"), bbox_inches="tight")
    print(f"Figure written to {a.dir}")


if __name__ == "__main__":
    main()
