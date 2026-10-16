"""
Analysis for E4 (real datasets). Per condition, model and paradigm:
  test_score        AUC (classification) or R2 (regression)
  shadow_mass       share of global |phi| on the 2 shadow features (known useless; lower is better)
  shadow_in_top3    a shadow feature among the 3 most important features
  pair_evenness     for correlated real pairs (|Spearman| >= 0.7): min(G_i, G_j) / (G_i + G_j),
                    0 = all credit on one member, 0.5 = equal split (E2 on real data)
  deletion_gain     global deletion check: how much faster the prediction moves when features are
                    removed in the explanation's order than in random order (paradigm's own operator)
Across models (per condition and paradigm):
  agreement         per-instance top-3 Jaccard and global Kendall tau between every pair of models;
                    the key test is TFM-vs-TFM agreement under RaR vs imputation (E2b on real data)

Statistics: splits are averaged per dataset first; paired Wilcoxon tests across datasets.

Usage:
  python analyze_e4.py --results results/e4 --out analysis/e4
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analyze_e3 import tau_b_rows
from common import GBDTS, TFMS
from shapley_estimators import exact_shapley, kernel_estimate, popcount

PAR = {"imp": "imputation", "rar": "recontextualize"}
TOPK = 3


# ------------------------------------------------------------------ loading
def load(results):
    conds, phis, tables, scores = {}, {}, {}, {}
    for cdir in sorted(glob.glob(os.path.join(results, "*", ""))):
        cpath = os.path.join(cdir, "condition.json")
        if not os.path.exists(cpath):
            continue
        cond = json.load(open(cpath))
        d = cond["d"]
        with np.load(os.path.join(cdir, "plan.npz")) as p:
            pm, pw = p["masks"], p["weights"]
        conds[cond["cid"]] = cond
        for f in glob.glob(os.path.join(cdir, "*.npz")):
            model = os.path.basename(f)[:-4]
            if model == "plan" or model.endswith(".tmp"):
                continue
            try:
                z = np.load(f)
                meta = json.loads(str(z["meta"]))
            except Exception:  # noqa: BLE001
                continue
            scores[(cond["cid"], model)] = meta["test_score"]
            for p in ("imp", "rar"):
                if f"values_{p}" not in z.files:
                    continue
                vt = {int(m): v for m, v in zip(z[f"masks_{p}"], z[f"values_{p}"])}
                phi = exact_shapley(vt, d) if len(vt) == 1 << d else kernel_estimate(vt, pm, pw, d)
                key = (cond["cid"], model, PAR[p])
                phis[key] = phi
                tables[key] = (vt, z[f"deletion_order_{p}"], pm)
    return conds, phis, tables, scores


# ------------------------------------------------------------------ metrics
def deletion_gain(vt, order, plan_masks, d):
    full = (1 << d) - 1
    v_full = vt[full]
    total = np.abs(vt[0] - v_full).mean()
    if total <= 0:
        return np.nan
    m, curve = full, []
    for j in order[:-1]:
        m &= ~(1 << int(j))
        curve.append(np.abs(vt[m] - v_full).mean() / total)
    rand = []
    for k in range(1, d):                 # k features removed -> coalitions of size d - k
        same = [int(s) for s in plan_masks if popcount(int(s)) == d - k and int(s) in vt]
        rand.append(np.mean([np.abs(vt[s] - v_full).mean() for s in same]) / total if same else np.nan)
    return float(np.mean(curve) - np.nanmean(rand))


def per_explanation(cond, phi):
    G = np.abs(phi).mean(0)
    sh = cond["shadow_idx"]
    top3 = set(np.argsort(-G)[:TOPK].tolist())
    out = dict(shadow_mass=G[sh].sum() / G.sum(), shadow_in_top3=int(bool(top3 & set(sh))))
    if cond["corr_pairs"]:
        out["pair_evenness"] = float(np.mean([min(G[i], G[j]) / (G[i] + G[j]) if G[i] + G[j] > 0 else 0.5
                                              for i, j, _ in cond["corr_pairs"]]))
    return out


def agreement(a, b, k=TOPK):
    ta, tb = np.argsort(-np.abs(a), 1)[:, :k], np.argsort(-np.abs(b), 1)[:, :k]
    local = np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(ta, tb)])
    return dict(local_topk=float(local),
                global_tau=float(tau_b_rows(np.abs(a).mean(0), np.abs(b).mean(0))[0]))


def paired(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.allclose(x, y):
        return np.nan, len(x), np.nan
    return wilcoxon(x, y).pvalue, len(x), float(np.mean(x > y))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/e4")
    ap.add_argument("--out", default="analysis/e4")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    conds, phis, tables, scores = load(a.results)

    rows = []
    for (cid, model, par), phi in phis.items():
        cond = conds[cid]
        vt, order, pm = tables[(cid, model, par)]
        rows.append(dict(cid=cid, dataset=cond["name"], task=cond["task"], correlated=bool(cond["corr_pairs"]),
                         model=model, paradigm=par, test_score=scores[(cid, model)],
                         deletion_gain=deletion_gain(vt, order, pm, cond["d"]), **per_explanation(cond, phi)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "metrics.csv"), index=False)

    arows = []
    models = [m for m in TFMS + GBDTS if any(k[1] == m for k in phis)]
    for cid, cond in conds.items():
        for par in PAR.values():
            for m1, m2 in itertools.combinations(models, 2):
                if (cid, m1, par) in phis and (cid, m2, par) in phis:
                    kind = "TFM-TFM" if m1 in TFMS and m2 in TFMS else (
                        "TFM-GBDT" if (m1 in TFMS) != (m2 in TFMS) else "GBDT-GBDT")
                    arows.append(dict(cid=cid, dataset=cond["name"], correlated=bool(cond["corr_pairs"]),
                                      paradigm=par, pair=f"{m1}~{m2}", kind=kind,
                                      **agreement(phis[(cid, m1, par)], phis[(cid, m2, par)])))
    ag = pd.DataFrame(arows)
    ag.to_csv(os.path.join(a.out, "agreement.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    L = [f"{df.cid.nunique()} conditions, {df.dataset.nunique()} datasets, "
         f"{df[['cid', 'model']].drop_duplicates().shape[0]} model runs\n"]
    keys = ["model", "paradigm"]
    L.append("== Accuracy and explanation metrics (mean over conditions) ==")
    L.append(df.groupby(keys)[["test_score", "shadow_mass", "shadow_in_top3", "deletion_gain"]].mean().to_string())
    L.append("\n== Shadow-feature attribution by dataset (TFMs averaged vs GBDTs) ==")
    df["family"] = np.where(df.model.isin(TFMS), "TFM", df.model)
    L.append(df.pivot_table(index="dataset", columns=["family", "paradigm"], values="shadow_mass").to_string())

    L.append("\n== E2 on real data: pair evenness (0.5 = equal split), datasets with correlated pairs ==")
    c = df[df.correlated & df.model.isin(TFMS)]
    if not c.empty:
        ev = c.pivot_table(index="dataset", columns="paradigm", values="pair_evenness")
        L.append(ev.to_string())
        if {"imputation", "recontextualize"} <= set(ev.columns):
            p, n, share = paired(ev["recontextualize"], ev["imputation"])
            L.append(f"  RaR more even than imputation in {share:.0%} of {n} datasets, Wilcoxon p {p:.3g}")

    L.append("\n== E2b on real data: TFM-TFM agreement, RaR vs imputation ==")
    t = ag[ag.kind == "TFM-TFM"]
    if not t.empty:
        for metric in ("local_topk", "global_tau"):
            w = t.pivot_table(index="dataset", columns="paradigm", values=metric)
            L.append(f"-- {metric} --\n" + w.to_string())
            if {"imputation", "recontextualize"} <= set(w.columns):
                p, n, share = paired(w["recontextualize"], w["imputation"])
                L.append(f"  RaR agreement higher in {share:.0%} of {n} datasets, Wilcoxon p {p:.3g}")
        L.append("\n-- by correlated vs uncorrelated datasets (local_topk) --")
        L.append(t.pivot_table(index="correlated", columns="paradigm", values="local_topk").to_string())
    L.append("\n== Agreement by model pair type (local_topk) ==")
    L.append(ag.pivot_table(index="kind", columns="paradigm", values="local_topk").to_string())

    L.append("\n== E1 on real data: shadow mass, TFMs vs GBDTs (dataset means) ==")
    for par in PAR.values():
        w = df[df.paradigm == par].pivot_table(index="dataset", columns="family", values="shadow_mass")
        for g in ("xgboost", "catboost"):
            if "TFM" in w and g in w:
                p, n, share = paired(w[g], w["TFM"])
                L.append(f"  {par:16s} {g:9s} > TFM in {share:.0%} of {n} datasets, Wilcoxon p {p:.3g}")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
