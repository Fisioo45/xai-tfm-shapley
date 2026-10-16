"""
Figures for E3 and E5, from analysis/e3/*.csv. Same encoding as figures_e1e2.py:
colour + marker = model, filled = imputation, hollow = remove-and-recontextualize / retraining.

  fig_e3_stability_sources.(png|pdf) : per-instance top-4 agreement, one panel per source
  fig_e5_context_ensembling.(png|pdf): agreement vs number of averaged contexts K

Usage:
  python figures_e3.py --dir analysis/e3
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from figures_e1e2 import GRID, INK, INK2, ORDER, STYLE  # noqa: E402

SOURCES = [("context", "Training context\n(20 subsamples)"), ("model_seed", "Model seed"),
           ("background", "Imputation background\n(20 rows)"), ("explainer", "Coalition sampling\n(256 of 1,023)")]
METRIC_LABEL = "Per-instance top-4 agreement (Jaccard; 1 = identical)"


def legend_handles():
    filled = plt.Line2D([], [], marker="o", color=INK2, ls="none", ms=6, label="Imputation")
    hollow = plt.Line2D([], [], marker="o", color=INK2, mfc="white", markeredgewidth=1.3, ls="none", ms=6,
                        label="Remove-and-recontextualize / retraining")
    return [filled, hollow]


def fig_sources(stab, out):
    fig, axes = plt.subplots(1, len(SOURCES), figsize=(7.2, 2.7), sharey=True, sharex=True)
    ypos = {m: i for i, m in enumerate(reversed(ORDER))}
    for ax, (src, title) in zip(axes, SOURCES):
        sub = stab[stab.source == src]
        for model in ORDER:
            st, y = STYLE[model], ypos[model]
            vals = {r.paradigm: r.local_j4 for r in sub[sub.model == model].itertuples()}
            if len(vals) == 2:
                ax.plot([vals["imputation"], vals["recontextualize"]], [y, y], color=GRID, lw=2, zorder=1)
            if "imputation" in vals:
                ax.plot(vals["imputation"], y, marker=st["marker"], ms=6, color=st["color"],
                        markeredgecolor="white", markeredgewidth=0.6, ls="none", zorder=3)
            if "recontextualize" in vals:
                ax.plot(vals["recontextualize"], y, marker=st["marker"], ms=6, mfc="white", color=st["color"],
                        markeredgewidth=1.3, ls="none", zorder=3)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlim(0.35, 1.02)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([STYLE[m]["label"] for m in ypos])
    fig.supxlabel(METRIC_LABEL, fontsize=9, color=INK)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.05), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_e3_stability_sources.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig_ensembling(e5, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    panels = [("imputation", "Imputation"), ("recontextualize", "Remove-and-recontextualize / retraining")]
    for ax, (par, title) in zip(axes, panels):
        sub = e5[e5.paradigm == par]
        for model in ORDER:
            g = sub[sub.model == model].sort_values("K")
            if g.empty:
                continue
            st = STYLE[model]
            ax.plot(g.K, g.local_j4, color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, lw=1.5,
                    markeredgecolor="white", markeredgewidth=0.6, label=st["label"])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks([1, 2, 4, 5, 10])
        ax.set_xlabel("Contexts averaged (K, each 1,000 rows)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0.35, 1.02)
    axes[0].set_ylabel("Per-instance top-4 agreement\nbetween independent ensembles")
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_e5_context_ensembling.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="analysis/e3")
    a = ap.parse_args()
    fig_sources(pd.read_csv(os.path.join(a.dir, "stability_by_source.csv")), a.dir)
    fig_ensembling(pd.read_csv(os.path.join(a.dir, "e5_context_ensembling.csv")), a.dir)
    print(f"Figures written to {a.dir}")


if __name__ == "__main__":
    main()
