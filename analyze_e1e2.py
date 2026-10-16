"""
Analysis for E1 (correctness) and E2 (paradigm): raw coalition values -> Shapley values -> metrics.

Works on partial results: whatever (condition, model) files exist are analysed.

Outputs (in --out, default analysis/e1e2):
  metrics.csv        one row per condition x model x paradigm
  approx_error.csv   exact vs 256-coalition KernelSHAP, on the exact-value conditions
  summary.txt        the tables printed to the console

Usage:
  python analyze_e1e2.py --results results/e1e2
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import common as C
from shapley_estimators import exact_shapley, kernel_estimate, plan_kernel_hybrid

PARADIGM_NAME = {"imp": "imputation", "rar": "recontextualize"}
SUBSETS_ALL = 1 << C.D


# ------------------------------------------------------------------ Shapley values
def value_table(masks, values):
    return {int(m): v for m, v in zip(masks, values)}


def shapley_from_file(value_of, plan_masks, plan_weights):
    """Exact when every coalition was evaluated, otherwise KernelSHAP on the shared plan."""
    if len(value_of) == SUBSETS_ALL:
        return exact_shapley(value_of, C.D), "exact"
    return kernel_estimate(value_of, plan_masks, plan_weights, C.D), "kernel256"


# ------------------------------------------------------------------ metrics
def metrics(phi, cond):
    """phi: (n_instances, d). Global importance = mean |phi| per feature."""
    G = np.abs(phi).mean(axis=0)
    total = G.sum()
    top4 = set(np.argsort(-G)[:4].tolist())
    informative = set(C.INFORMATIVE)
    proxies = list(C.PROXIES)                  # x5, x6
    sources = list(C.PROXIES.values())         # x1, x2
    # local (per-instance) precision@4
    local_top = np.argsort(-np.abs(phi), axis=1)[:, :4]
    local_p4 = np.mean([len(informative & set(r.tolist())) / 4 for r in local_top])
    out = {
        "precision_at_4": len(informative & top4) / 4,
        "local_precision_at_4": local_p4,
        "noise_mass": G[C.NOISE].sum() / total,
        "proxy_mass": G[proxies].sum() / total,
        # share of the (source + proxy) credit that goes to the proxies
        "proxy_credit": G[proxies].sum() / (G[proxies].sum() + G[sources].sum()),
        "proxy_in_top4": int(bool(set(proxies) & top4)),
    }
    if cond["family"] == "linear":
        out["kendall_true_order"] = kendalltau(G[C.INFORMATIVE], C.LINEAR_WEIGHTS).statistic
    return out


def rel_error(phi_hat, phi):
    return float(np.sqrt(((phi_hat - phi) ** 2).mean()) / np.abs(phi).mean())


# ------------------------------------------------------------------ main loop
def analyse(results_dir):
    rows, approx_rows = [], []
    for cdir in sorted(glob.glob(os.path.join(results_dir, "*", ""))):
        cpath = os.path.join(cdir, "condition.json")
        ppath = os.path.join(cdir, "plan.npz")
        if not (os.path.exists(cpath) and os.path.exists(ppath)):
            continue
        cond = json.load(open(cpath))
        with np.load(ppath) as p:
            plan_masks, plan_weights = p["masks"], p["weights"]
        for fpath in sorted(glob.glob(os.path.join(cdir, "*.npz"))):
            model = os.path.basename(fpath)[:-4]
            if model == "plan" or model.endswith(".tmp"):
                continue
            try:
                d = np.load(fpath)
                meta = json.loads(str(d["meta"]))
            except Exception:  # noqa: BLE001 - unfinished or damaged file
                continue
            for par in ("imp", "rar"):
                if f"values_{par}" not in d.files:
                    continue
                value_of = value_table(d[f"masks_{par}"], d[f"values_{par}"])
                phi, estimator = shapley_from_file(value_of, plan_masks, plan_weights)
                row = {"cid": cond["cid"], "family": cond["family"], "rho": cond["rho"],
                       "noise": cond["noise"], "rep": cond["rep"], "model": model,
                       "paradigm": PARADIGM_NAME[par], "estimator": estimator,
                       "test_r2": meta.get("test_r2"), **metrics(phi, cond)}
                rows.append(row)
                if estimator == "exact":
                    phi_hat = kernel_estimate(value_of, plan_masks, plan_weights, C.D)
                    G, G_hat = np.abs(phi).mean(0), np.abs(phi_hat).mean(0)
                    approx_rows.append({
                        "cid": cond["cid"], "model": model, "paradigm": PARADIGM_NAME[par],
                        "rel_rmse": rel_error(phi_hat, phi),
                        "same_global_top4": int(set(np.argsort(-G)[:4]) == set(np.argsort(-G_hat)[:4])),
                        "kendall_global": kendalltau(G, G_hat).statistic,
                    })
    return pd.DataFrame(rows), pd.DataFrame(approx_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/e1e2")
    ap.add_argument("--out", default="analysis/e1e2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df, ax = analyse(a.results)
    if df.empty:
        raise SystemExit(f"No finished results found in {a.results}")
    df.to_csv(os.path.join(a.out, "metrics.csv"), index=False)
    if not ax.empty:
        ax.to_csv(os.path.join(a.out, "approx_error.csv"), index=False)

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    lines = [f"Finished model runs: {df[['cid', 'model']].drop_duplicates().shape[0]} "
             f"across {df['cid'].nunique()} conditions\n"]
    keys = ["model", "paradigm"]
    cols = ["precision_at_4", "local_precision_at_4", "noise_mass", "proxy_credit", "test_r2"]
    lines.append("== E1: correctness, mean over conditions ==")
    lines.append(df.groupby(keys)[cols].mean().to_string())
    lines.append("\n== E2: proxy credit by correlation (share of x1/x2 credit going to x5/x6) ==")
    lines.append(df.pivot_table(index=keys, columns="rho", values="proxy_credit").to_string())
    if "kendall_true_order" in df:
        lines.append("\n== Linear family: Kendall tau with the true weight order of x1-x4 ==")
        lines.append(df.dropna(subset=["kendall_true_order"])
                     .groupby(keys)["kendall_true_order"].mean().to_string())
    if not ax.empty:
        lines.append("\n== Approximation error (256-coalition KernelSHAP vs exact) ==")
        lines.append(ax.groupby(keys)[["rel_rmse", "same_global_top4", "kendall_global"]]
                     .agg(["mean", "max"]).to_string())
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
