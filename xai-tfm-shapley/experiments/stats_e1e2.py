"""
Statistical tests for E1 and E2 (protocol: paired tests, Holm correction, effect sizes).

Every comparison is paired by condition (same data, same instances).
  E2a  remove-and-recontextualize vs imputation, proxy credit, per TFM and rho > 0
  E2b  do TFMs agree more under RaR? spread across the 3 TFMs, RaR vs imputation
  E2c  proxy credit rises with rho (Spearman), per model and paradigm
  E1a  noise attribution across the 5 models (imputation): Friedman + pairwise Wilcoxon
  E1b  TFM recontextualization vs XGBoost retraining: noise attribution
  E1c  predictive accuracy (test R2) across models

Usage:
  python stats_e1e2.py --metrics analysis/e1e2/metrics.csv --out analysis/e1e2/stats.txt
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon

TFMS = ["tabicl_v2", "tabpfn_v2", "tabpfn_35"]
ALL = TFMS + ["xgboost", "catboost"]


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(a, b):
    """Wilcoxon signed-rank on a - b, with rank-biserial effect size (+1: a always larger)."""
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    if len(d) < 3:
        return np.nan, np.nan, len(d)
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    r_rb = (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
    return wilcoxon(d).pvalue, r_rb, len(d)


def wide(df, metric, paradigm, models):
    sub = df[(df.paradigm == paradigm) & (df.model.isin(models))]
    return sub.pivot_table(index="cid", columns="model", values=metric)


def fmt_p(p):
    return "<1e-4" if p < 1e-4 else f"{p:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="analysis/e1e2/metrics.csv")
    ap.add_argument("--out", default="analysis/e1e2/stats.txt")
    a = ap.parse_args()
    df = pd.read_csv(a.metrics)
    rho_of = df.drop_duplicates("cid").set_index("cid")["rho"]
    L = []

    # ---------------- E2a
    L.append("E2a  Proxy credit: remove-and-recontextualize minus imputation (paired by condition)")
    rows = []
    for m in TFMS:
        imp, rar = wide(df, "proxy_credit", "imputation", [m])[m], wide(df, "proxy_credit", "recontextualize", [m])[m]
        for rho in sorted(rho_of.unique()):
            ids = rho_of.index[rho_of == rho].intersection(imp.index).intersection(rar.index)
            p, r, n = paired(rar[ids], imp[ids])
            rows.append(dict(model=m, rho=rho, n=n, mean_diff=(rar[ids] - imp[ids]).mean(), p=p, r_rb=r))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.fillna(1))
    L.append(t.to_string(index=False, formatters={"p": fmt_p, "p_holm": fmt_p, "mean_diff": "{:.3f}".format,
                                                   "r_rb": "{:.2f}".format}))

    # ---------------- E2b
    L.append("\nE2b  Spread of proxy credit across the 3 TFMs (SD per condition), rho > 0")
    sd_imp = wide(df, "proxy_credit", "imputation", TFMS).std(axis=1)
    sd_rar = wide(df, "proxy_credit", "recontextualize", TFMS).std(axis=1)
    ids = sd_imp.index[rho_of[sd_imp.index] > 0].intersection(sd_rar.index)
    p, r, n = paired(sd_rar[ids], sd_imp[ids])
    L.append(f"  median SD imputation {sd_imp[ids].median():.4f} | recontextualize {sd_rar[ids].median():.4f} "
             f"| Wilcoxon p {fmt_p(p)}, r_rb {r:.2f}, n {n}")

    # ---------------- E2c
    L.append("\nE2c  Proxy credit vs rho (Spearman over all conditions)")
    for par in ("imputation", "recontextualize"):
        for m in ALL:
            s = df[(df.model == m) & (df.paradigm == par)]
            if len(s):
                rs = spearmanr(s.rho, s.proxy_credit)
                L.append(f"  {par:16s} {m:10s} rho_s {rs.statistic:.2f}  p {fmt_p(rs.pvalue)}")

    # ---------------- E1a
    L.append("\nE1a  Noise attribution, imputation, 5 models: Friedman test")
    w = wide(df, "noise_mass", "imputation", ALL).dropna()
    fr = friedmanchisquare(*[w[m] for m in ALL])
    L.append(f"  chi2 {fr.statistic:.1f}, p {fmt_p(fr.pvalue)}, n {len(w)}; mean ranks (1 = least noise): "
             + ", ".join(f"{m} {v:.2f}" for m, v in w.rank(axis=1).mean().sort_values().items()))
    rows = []
    for tfm in TFMS:
        for g in ("xgboost", "catboost"):
            p, r, n = paired(w[tfm], w[g])
            rows.append(dict(pair=f"{tfm} vs {g}", median_diff=(w[tfm] - w[g]).median(), p=p, r_rb=r, n=n))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    L.append(t.to_string(index=False, formatters={"p": fmt_p, "p_holm": fmt_p,
                                                   "median_diff": "{:.3f}".format, "r_rb": "{:.2f}".format}))

    # ---------------- E1b
    L.append("\nE1b  Noise attribution: TFM recontextualization vs XGBoost retraining")
    wr = wide(df, "noise_mass", "recontextualize", TFMS + ["xgboost"]).dropna()
    rows = []
    for tfm in TFMS:
        p, r, n = paired(wr[tfm], wr["xgboost"])
        rows.append(dict(pair=f"{tfm} RaR vs xgboost retrain", median_tfm=wr[tfm].median(),
                         median_xgb=wr["xgboost"].median(), p=p, r_rb=r, n=n))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p)
    L.append(t.to_string(index=False, formatters={"p": fmt_p, "p_holm": fmt_p, "median_tfm": "{:.3f}".format,
                                                   "median_xgb": "{:.3f}".format, "r_rb": "{:.2f}".format}))

    # ---------------- E1c
    L.append("\nE1c  Test R2 (one value per condition and model)")
    acc = wide(df, "test_r2", "imputation", ALL).dropna()
    fr = friedmanchisquare(*[acc[m] for m in ALL])
    L.append(f"  Friedman chi2 {fr.statistic:.1f}, p {fmt_p(fr.pvalue)}; mean R2: "
             + ", ".join(f"{m} {acc[m].mean():.3f}" for m in ALL))

    text = "\n".join(L)
    print(text)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
