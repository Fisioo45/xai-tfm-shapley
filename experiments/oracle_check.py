"""
Why do the TFMs agree under remove-and-recontextualize (RaR)?

Hypothesis: each paradigm recovers its own target.
  * RaR on a good TFM refits on the features in S, so v(S) ~ E[y | x_S]: the best prediction
    from those features. Its Shapley values should approach the CONDITIONAL (observational)
    Shapley values of the data-generating process, whatever the model.
  * Imputation keeps one fitted model and averages over background rows, so its Shapley values
    should approach the INTERVENTIONAL Shapley values of the true function (if the model is accurate).

For the linear synthetic family with Gaussian features both targets have closed forms:
  E[x_inf | x_S] = Sigma_{inf,S} Sigma_{S,S}^{-1} x_S                (conditional, any S)
  interventional:  phi_i = w_i (x_i - mean_bg x_i) for informative i, 0 otherwise

This script recomputes both oracles for every linear-family condition of E1/E2 (same seeds,
same instances, same background rows) and compares each model's explanation with each oracle.
CPU only; uses the saved results.

Usage:
  python oracle_check.py --results results/e1e2 --out analysis/oracle
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common as C
from shapley_estimators import exact_shapley, kernel_estimate

PAR = {"imp": "imputation", "rar": "recontextualize"}


def regenerate(cond, n_train, n_query, n_test):
    """Re-create the condition exactly as common.make_synthetic did, keeping the scale (m, s)."""
    rng = np.random.default_rng(cond["seed"])
    n = n_train + n_query + n_test
    X = rng.standard_normal((n, C.D))
    for proxy, src in C.PROXIES.items():
        X[:, proxy] = cond["rho"] * X[:, src] + math.sqrt(1 - cond["rho"] ** 2) * X[:, proxy]
    g = C.signal("linear", X)
    m, s = g.mean(), g.std()
    Xq = X[n_train:n_train + n_query].astype(np.float32).astype(np.float64)
    Xtr = X[:n_train].astype(np.float32).astype(np.float64)
    return Xtr, Xq, m, s


def population_cov(rho):
    S = np.eye(C.D)
    for proxy, src in C.PROXIES.items():
        S[proxy, src] = S[src, proxy] = rho
    return S


def oracle_conditional(Xq, rho, m, s):
    """Exact conditional Shapley values of E[y | x_S] for the linear-Gaussian design."""
    w = np.zeros(C.D)
    w[C.INFORMATIVE] = C.LINEAR_WEIGHTS
    Sig = population_cov(rho)
    table = {}
    for mask in range(1 << C.D):
        S = C.cols_of(mask)
        if not S:
            table[mask] = np.full(len(Xq), -m / s)
            continue
        beta = np.linalg.solve(Sig[np.ix_(S, S)], Sig[S, :] @ w)    # E[w.x | x_S] = beta . x_S
        table[mask] = (Xq[:, S] @ beta - m) / s
    return exact_shapley(table, C.D)


def oracle_interventional(Xq, bg, m, s):
    w = np.zeros(C.D)
    w[C.INFORMATIVE] = C.LINEAR_WEIGHTS
    return (Xq - bg.mean(0)) * w / s


def compare(phi, ref):
    rel = np.sqrt(((phi - ref) ** 2).mean()) / np.abs(ref).mean()
    corr = np.corrcoef(phi.ravel(), ref.ravel())[0, 1]
    return rel, corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/e1e2")
    ap.add_argument("--out", default="analysis/oracle")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for cdir in sorted(glob.glob(os.path.join(a.results, "linear_*", ""))):
        cond = json.load(open(os.path.join(cdir, "condition.json")))
        with np.load(os.path.join(cdir, "plan.npz")) as p:
            pm, pw = p["masks"], p["weights"]
        Xtr, Xq, m, s = regenerate(cond, cond["n_train"], cond["n_query"], 500)
        bg = Xtr[np.array(cond["bg_idx"])]
        refs = {"conditional": oracle_conditional(Xq, cond["rho"], m, s),
                "interventional": oracle_interventional(Xq, bg, m, s)}
        for f in glob.glob(os.path.join(cdir, "*.npz")):
            model = os.path.basename(f)[:-4]
            if model == "plan":
                continue
            d = np.load(f)
            for p in ("imp", "rar"):
                if f"values_{p}" not in d.files:
                    continue
                vt = {int(k): v for k, v in zip(d[f"masks_{p}"], d[f"values_{p}"])}
                phi = exact_shapley(vt, C.D) if len(vt) == C.FULL + 1 else kernel_estimate(vt, pm, pw, C.D)
                for oname, ref in refs.items():
                    rel, corr = compare(phi, ref)
                    rows.append(dict(cid=cond["cid"], rho=cond["rho"], noise=cond["noise"], model=model,
                                     paradigm=PAR[p], oracle=oname, rel_error=rel, corr=corr))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "oracle_comparison.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    L = ["Relative error of each explanation against each oracle (lower = closer), linear family, rho > 0"]
    sub = df[df.rho > 0]
    L.append(sub.pivot_table(index=["model", "paradigm"], columns="oracle", values="rel_error").to_string())
    L.append("\nSame, by correlation rho (TFMs only, mean over models):")
    L.append(sub[sub.model.isin(C.TFMS)].pivot_table(index=["paradigm", "oracle"], columns="rho",
                                                     values="rel_error").to_string())
    L.append("\nPaired test per TFM and paradigm: is the explanation closer to its own oracle? (rho > 0)")
    own = {"recontextualize": "conditional", "imputation": "interventional"}
    for model in C.TFMS:
        for par, mine in own.items():
            other = "interventional" if mine == "conditional" else "conditional"
            w = sub[(sub.model == model) & (sub.paradigm == par)].pivot_table(
                index="cid", columns="oracle", values="rel_error")
            p = wilcoxon(w[mine], w[other]).pvalue
            share = (w[mine] < w[other]).mean()
            L.append(f"  {model:10s} {par:16s} closer to {mine:14s} in {share:.0%} of {len(w)} conditions, p {p:.1e}")
    text = "\n".join(L)
    print(text)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
