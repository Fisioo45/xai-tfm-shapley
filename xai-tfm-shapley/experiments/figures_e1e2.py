"""
Draft figures for E1 and E2, drawn from analysis/e1e2/metrics.csv.

  fig_e2_proxy_credit.(png|pdf) : proxy credit vs correlation, one panel per paradigm
  fig_e1_noise_mass.(png|pdf)   : attribution on pure-noise features, per family

Error bars: mean +/- 1 standard error across conditions (draft; bootstrap CIs later).

Usage:
  python figures_e1e2.py --metrics analysis/e1e2/metrics.csv --out analysis/e1e2
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colour = model (fixed order, validated: 3 hues pass all-pairs CVD checks).
# Boosted trees are neutral greys with dashed lines; markers are a second channel.
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
STYLE = {
    "tabicl_v2": dict(label="TabICLv2", color="#2a78d6", marker="o", ls="-"),
    "tabpfn_v2": dict(label="TabPFN v2", color="#eb6834", marker="s", ls="-"),
    "tabpfn_35": dict(label="TabPFN-3.5", color="#1baf7a", marker="^", ls="-"),
    "xgboost": dict(label="XGBoost", color="#52514e", marker="D", ls="--"),
    "catboost": dict(label="CatBoost", color="#9a998f", marker="v", ls="--"),
}
ORDER = list(STYLE)
FAMILY_TITLE = {"linear": "Linear", "additive": "Additive nonlinear", "interaction": "Interaction"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 300,
})


def mean_se(s):
    return s.mean(), (s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0.0)


def fig_proxy_credit(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    panels = [("imputation", "Imputation\n(true to the model)"),
              ("recontextualize", "Remove-and-recontextualize / retraining\n(true to the data)")]
    for ax, (par, title) in zip(axes, panels):
        sub = df[df.paradigm == par]
        for model in ORDER:
            g = sub[sub.model == model]
            if g.empty:
                continue
            st = STYLE[model]
            stats = g.groupby("rho")["proxy_credit"].apply(lambda s: pd.Series(mean_se(s), index=["m", "se"])).unstack()
            ax.errorbar(stats.index, stats.m, yerr=stats.se, color=st["color"], ls=st["ls"],
                        marker=st["marker"], ms=5, lw=1.5, capsize=2, elinewidth=0.8,
                        markeredgecolor="white", markeredgewidth=0.6, label=st["label"])
        ax.axhline(0.5, color=INK2, lw=0.8, ls=":")
        ax.text(0.02, 0.505, "equal split", color=INK2, fontsize=8, va="bottom")
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks([0, 0.5, 0.8, 0.95])
        ax.set_xlabel("Correlation of proxy with its source (ρ)")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0, 0.55)
    axes[0].set_ylabel("Proxy credit\n(share of x1, x2 credit on x5, x6)")
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_e2_proxy_credit.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig_noise_mass(df, out):
    families = [f for f in FAMILY_TITLE if f in set(df.family)]
    fig, axes = plt.subplots(1, len(families), figsize=(7.2, 2.6), sharey=True, sharex=True)
    axes = np.atleast_1d(axes)
    ypos = {m: i for i, m in enumerate(reversed(ORDER))}
    xmax = df.groupby(["family", "model", "paradigm"])["noise_mass"].mean().max() * 100
    for ax, fam in zip(axes, families):
        sub = df[df.family == fam]
        for model in ORDER:
            st, y = STYLE[model], ypos[model]
            vals = {}
            for par in ("imputation", "recontextualize"):
                g = sub[(sub.model == model) & (sub.paradigm == par)]["noise_mass"] * 100
                if len(g):
                    vals[par] = g.mean()
            if len(vals) == 2:
                ax.plot([vals["imputation"], vals["recontextualize"]], [y, y], color=GRID, lw=2, zorder=1)
            if "imputation" in vals:
                ax.plot(vals["imputation"], y, marker=st["marker"], ms=6, color=st["color"],
                        markeredgecolor="white", markeredgewidth=0.6, ls="none", zorder=3)
            if "recontextualize" in vals:
                ax.plot(vals["recontextualize"], y, marker=st["marker"], ms=6, mfc="white",
                        color=st["color"], markeredgewidth=1.3, ls="none", zorder=3)
        ax.set_title(FAMILY_TITLE[fam], fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlim(0, xmax * 1.08)
    axes[0].set_yticks(list(ypos.values()))
    axes[0].set_yticklabels([STYLE[m]["label"] for m in ypos])
    filled = plt.Line2D([], [], marker="o", color=INK2, ls="none", ms=6, label="Imputation")
    hollow = plt.Line2D([], [], marker="o", color=INK2, mfc="white", markeredgewidth=1.3,
                        ls="none", ms=6, label="Remove-and-recontextualize / retraining")
    fig.legend(handles=[filled, hollow], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04), fontsize=8)
    fig.supxlabel("Attribution on pure-noise features x7\u2013x10 (% of total |\u03c6|)", fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_e1_noise_mass.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="analysis/e1e2/metrics.csv")
    ap.add_argument("--out", default="analysis/e1e2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.metrics)
    fig_proxy_credit(df, a.out)
    fig_noise_mass(df, a.out)
    print(f"Figures written to {a.out}")


if __name__ == "__main__":
    main()
