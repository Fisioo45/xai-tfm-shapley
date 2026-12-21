"""
Analysis of E6: is remove-and-recontextualize (RaR) a better estimator of conditional Shapley values
than the existing conditional estimators? CPU only; reads the E1/E2, E4 and E6 results.

Synthetic data (all three families). The features are Gaussian and the regression function is known, so
E[y | x_S] has a closed form for every coalition S (conditional_oracle below) and the exact conditional
Shapley values follow. For each model and method:
  rel_error    RMSE of the Shapley values against the exact conditional ones / mean |reference|
  corr         correlation with the exact conditional Shapley values
  vf_rmse      RMSE of v(S; x) against E[y | x_S] over the coalitions of the plan (value-function error)
  risk         mean squared error of v(S; x) against the observed y of the explained instances
  proxy_credit, noise_mass as in E1/E2 (the oracle's own values are reported alongside)
Imputation is included as the interventional reference (it targets a different quantity).

Real data (E4). No ground truth, so:
  shadow_mass  share of global |phi| on the two shadow features (lower is better)
  risk         mean squared error (Brier score for classification) of v(S; x) against the observed y,
               averaged over the coalitions; for any S, E(y - v)^2 = E(y - E[y|x_S])^2 + E(E[y|x_S] - v)^2,
               so a lower risk means a value function closer to the conditional expectation
  agreement    Kendall tau of global importance, and mean per-instance correlation, with RaR of the same model

All Shapley values are computed with the same KernelSHAP plan (256 coalitions), so differences come from
the value functions only.

Usage (from the experiments folder):
  python analyze_e6.py --e1e2 results/e1e2 --e4 results/e4 --e6 results/e6 --out analysis/e6
"""
import argparse
import glob
import json
import math
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, wilcoxon

import common as C
from shapley_estimators import exact_shapley, kernel_estimate

E1E2_TAGS = {"imp": "imputation", "rar": "RaR"}
E6_TAGS = {"gauss": "Gaussian", "emp": "empirical", "sur": "surrogate"}
COND_METHODS = ["RaR", "Gaussian", "empirical", "surrogate", "TreeSHAP-path"]


# ------------------------------------------------------------------ oracles (synthetic)
def regenerate_scale(cond, n_train=1000, n_query=50, n_test=500):
    """Mean and sd used to standardise the signal in common.make_synthetic."""
    rng = np.random.default_rng(cond["seed"])
    X = rng.standard_normal((n_train + n_query + n_test, C.D))
    for proxy, src in C.PROXIES.items():
        X[:, proxy] = cond["rho"] * X[:, src] + math.sqrt(1 - cond["rho"] ** 2) * X[:, proxy]
    g = C.signal(cond["family"], X)
    return g.mean(), g.std()


def conditional_oracle(family, Xq, mask, rho, m, s):
    """E[y | x_S] in closed form. x1..x4 are independent of each other; x1 and x2 are correlated (rho)
    with their proxies x5 and x6 and independent of everything else."""
    n = len(Xq)
    mu, var = np.zeros((n, 4)), np.ones((n, 4))
    for j in range(4):
        if mask >> j & 1:
            mu[:, j], var[:, j] = Xq[:, j], 0.0
        elif j in C.PROXIES.values():
            p = [k for k, v in C.PROXIES.items() if v == j][0]
            if mask >> p & 1:
                mu[:, j], var[:, j] = rho * Xq[:, p], 1 - rho ** 2

    def p_pos(k):                                    # P(x_k > 0 | x_S)
        sd = np.sqrt(var[:, k])
        return np.where(sd > 0, norm.cdf(mu[:, k] / np.where(sd > 0, sd, 1)), (mu[:, k] > 0).astype(float))

    if family == "linear":
        g = mu @ np.array(C.LINEAR_WEIGHTS)
    elif family == "additive":
        g = (np.sin(2 * mu[:, 0]) * np.exp(-2 * var[:, 0]) + 0.5 * (mu[:, 1] ** 2 + var[:, 1] - 1)
             + p_pos(2) + 0.5 * mu[:, 3])
    else:
        g = mu[:, 0] * mu[:, 1] + 1.5 * mu[:, 2] * p_pos(3) + 0.5 * mu[:, 0]
    return (g - m) / s


def interventional_oracle(family, Xq, bg, m, s):
    table = {}
    for mask in range(1 << C.D):
        S = C.cols_of(mask)
        Z = np.tile(bg, (len(Xq), 1))
        Z[:, S] = np.repeat(Xq[:, S], len(bg), axis=0)
        table[mask] = ((C.signal(family, Z) - m) / s).reshape(len(Xq), len(bg)).mean(1)
    return exact_shapley(table, C.D)


# ------------------------------------------------------------------ helpers
def load_tables(path, tags):
    out, meta = {}, {}
    with np.load(path) as z:
        for t, name in tags.items():
            if f"values_{t}" in z.files:
                out[name] = {int(k): v for k, v in zip(z[f"masks_{t}"], z[f"values_{t}"])}
        if "phi_tree" in z.files:
            out["TreeSHAP-path"] = z["phi_tree"]
        if "meta" in z.files:
            meta = json.loads(str(z["meta"]))
    return out, meta


def rel_error(phi, ref):
    return float(np.sqrt(((phi - ref) ** 2).mean()) / np.abs(ref).mean())


def shares(phi):
    G = np.abs(phi).mean(0)
    return G, G / G.sum()


def paired(df, value, a, b, by="cid"):
    """Wilcoxon signed-rank test of method a vs method b (same model), paired by `by`."""
    w = df.pivot_table(index=by, columns="method", values=value)
    if a not in w or b not in w:
        return None
    w = w[[a, b]].dropna()
    if len(w) < 5:
        return None
    return (w[a] < w[b]).mean(), wilcoxon(w[a], w[b]).pvalue, len(w)


# ------------------------------------------------------------------ synthetic
def synthetic(e1e2, e6):
    rows, times = [], []
    for cpath in sorted(glob.glob(os.path.join(e6, "*", "condition.json"))):
        cdir = os.path.dirname(cpath)
        cond = json.load(open(cpath))
        old = os.path.join(e1e2, cond["cid"])
        if not os.path.isdir(old):
            continue
        with np.load(os.path.join(cdir, "plan.npz")) as p:
            pm, pw, Xq, yq = p["masks"], p["weights"], p["Xq"].astype(np.float64), p["yq"].astype(np.float64)
        with np.load(os.path.join(old, "plan.npz")) as p:
            assert np.array_equal(p["masks"], pm), f"coalition plans differ: {cond['cid']}"
        old_cond = json.load(open(os.path.join(old, "condition.json")))
        m, s = regenerate_scale(cond, old_cond["n_train"], old_cond["n_query"])
        rho, fam = cond["rho"], cond["family"]
        vstar = {k: conditional_oracle(fam, Xq, k, rho, m, s) for k in range(1 << C.D)}
        ref_c = exact_shapley(vstar, C.D)
        Xtr = C.make_synthetic(fam, rho, cond["noise"], old_cond["n_train"], old_cond["n_query"], 500,
                               cond["seed"])[0][0].astype(np.float64)
        ref_i = interventional_oracle(fam, Xq, Xtr[np.array(old_cond["bg_idx"])], m, s)
        eval_masks = [0] + [int(k) for k in pm] + [C.FULL]
        interior = [int(k) for k in pm]
        _, sh_c = shares(ref_c)
        oracle_row = dict(proxy_credit=sh_c[[4, 5]].sum() / sh_c[[0, 1, 4, 5]].sum(), noise_mass=sh_c[C.NOISE].sum())
        rows.append(dict(cid=cond["cid"], family=fam, rho=rho, model="oracle", method="conditional oracle",
                         rel_error=0.0, corr=1.0, **oracle_row))
        for model in C.TFMS + C.GBDTS:
            tabs = {}
            for src, tags in ((os.path.join(old, f"{model}.npz"), E1E2_TAGS), (os.path.join(cdir, f"{model}.npz"), E6_TAGS)):
                if os.path.exists(src):
                    t, meta = load_tables(src, tags)
                    tabs.update(t)
                    for k, v in meta.get("timing", {}).items():
                        times.append(dict(part="syn", model=model, item=k, sec=v))
            for method, tab in tabs.items():
                if isinstance(tab, dict):
                    phi = kernel_estimate(tab, pm, pw, C.D)
                    vf = np.sqrt(np.mean([(tab[k] - vstar[k]) ** 2 for k in eval_masks]))
                    risk = np.mean([(tab[k] - yq) ** 2 for k in interior])
                else:
                    phi, vf, risk = tab, np.nan, np.nan
                _, sh = shares(phi)
                rows.append(dict(cid=cond["cid"], family=fam, rho=rho, model=model, method=method,
                                 rel_error=rel_error(phi, ref_c), corr=float(np.corrcoef(phi.ravel(), ref_c.ravel())[0, 1]),
                                 rel_error_interventional=rel_error(phi, ref_i), vf_rmse=vf, risk=risk,
                                 proxy_credit=sh[[4, 5]].sum() / sh[[0, 1, 4, 5]].sum(), noise_mass=sh[C.NOISE].sum()))
    return pd.DataFrame(rows), pd.DataFrame(times)


# ------------------------------------------------------------------ real data
def real(e4, e6):
    rows, times = [], []
    for cpath in sorted(glob.glob(os.path.join(e6, "*", "condition.json"))):
        cdir = os.path.dirname(cpath)
        cond = json.load(open(cpath))
        old = os.path.join(e4, cond["cid"])
        if not os.path.isdir(old):
            continue
        d, sh_idx = cond["d"], cond["shadow_idx"]
        with np.load(os.path.join(cdir, "plan.npz")) as p:
            pm, pw, yq = p["masks"], p["weights"], p["yq"].astype(np.float64)
        with np.load(os.path.join(old, "plan.npz")) as p:
            assert np.array_equal(p["masks"], pm), f"coalition plans differ: {cond['cid']}"
        interior = [int(k) for k in pm]
        for model in C.TFMS + C.GBDTS:
            tabs = {}
            for src, tags in ((os.path.join(old, f"{model}.npz"), E1E2_TAGS), (os.path.join(cdir, f"{model}.npz"), E6_TAGS)):
                if os.path.exists(src):
                    t, meta = load_tables(src, tags)
                    tabs.update(t)
                    for k, v in meta.get("timing", {}).items():
                        times.append(dict(part="real", model=model, item=k, sec=v))
            phis = {}
            for method, tab in tabs.items():
                phis[method] = kernel_estimate(tab, pm, pw, d) if isinstance(tab, dict) else tab
            for method, phi in phis.items():
                G, sh = shares(phi)
                r = dict(cid=cond["cid"], dataset=cond["name"], task=cond["task"], model=model, method=method,
                         shadow_mass=sh[sh_idx].sum(),
                         risk=np.mean([(tabs[method][k] - yq) ** 2 for k in interior]) if isinstance(tabs[method], dict) else np.nan)
                if "RaR" in phis and method != "RaR":
                    Gr, _ = shares(phis["RaR"])
                    r["tau_vs_rar"] = kendalltau(G, Gr).statistic
                    r["inst_corr_vs_rar"] = np.nanmean([np.corrcoef(a, b)[0, 1] for a, b in zip(phi, phis["RaR"])])
                rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(times)


# ------------------------------------------------------------------ report
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1e2", default="results/e1e2")
    ap.add_argument("--e4", default="results/e4")
    ap.add_argument("--e6", default="results/e6")
    ap.add_argument("--out", default="analysis/e6")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    L = []
    syn, t1 = synthetic(a.e1e2, os.path.join(a.e6, "syn"))
    rl, t2 = real(a.e4, os.path.join(a.e6, "real"))
    times = pd.concat([t1, t2])

    if len(syn):
        syn.to_csv(os.path.join(a.out, "e6_synthetic.csv"), index=False)
        print(f"synthetic: {syn.cid.nunique()} conditions")
        L.append(f"== Synthetic: {syn.cid.nunique()} conditions, error against the exact conditional Shapley values ==")
        corr = syn[syn.rho > 0]
        for val in ("rel_error", "vf_rmse", "risk", "corr"):
            L.append(f"\n-- {val} (rho > 0; mean over conditions) --")
            L.append(corr.pivot_table(index="model", columns="method", values=val).to_string())
        L.append("\n-- rel_error by family (rho > 0) --")
        L.append(corr.pivot_table(index=["family", "model"], columns="method", values="rel_error").to_string())
        L.append("\n-- rel_error by rho (TFMs, mean over the three models) --")
        L.append(syn[syn.model.isin(C.TFMS)].pivot_table(index="method", columns="rho", values="rel_error").to_string())
        L.append("\n-- proxy credit and noise mass (rho > 0), with the conditional oracle --")
        L.append(corr.pivot_table(index=["model", "method"], values=["proxy_credit", "noise_mass"]).to_string())
        L.append("\n-- Imputation against its own (interventional) oracle, for reference (all rho) --")
        L.append(syn[syn.method == "imputation"].groupby("model").rel_error_interventional.mean().to_string())
        L.append("\n-- Paired tests (rho > 0): is RaR closer to the conditional oracle than each baseline of the same model? --")
        for model in C.TFMS + ["xgboost"]:
            sub = corr[corr.model == model]
            for b in ("Gaussian", "empirical", "surrogate"):
                for val in ("rel_error", "vf_rmse"):
                    r = paired(sub, val, "RaR", b)
                    if r:
                        L.append(f"  {model:10s} {val:9s} RaR < {b:9s} in {r[0]:.0%} of {r[2]} conditions, p {r[1]:.1e}")
        L.append("\n-- Does risk on observed y rank methods like the oracle error does? (Spearman per condition, TFMs) --")
        sub = syn[syn.method.isin(["RaR", "Gaussian", "empirical", "surrogate", "imputation"]) & syn.model.isin(C.TFMS)]
        if len(sub) == 0:   # no TFM results: use all models
            sub = syn[syn.method.isin(["RaR", "Gaussian", "empirical", "surrogate", "imputation"])]
        rs = pd.Series([g[["risk", "vf_rmse"]].corr("spearman").iloc[0, 1] for _, g in sub.groupby(["cid", "model"])])
        L.append(f"  median {rs.median():.2f}, mean {rs.mean():.2f} over {len(rs)} condition-model pairs")

    if len(rl):
        rl.to_csv(os.path.join(a.out, "e6_real.csv"), index=False)
        print(f"real: {rl.cid.nunique()} conditions")
        ds = rl.groupby(["dataset", "model", "method"], as_index=False).mean(numeric_only=True)
        L.append(f"\n== Real data: {rl.cid.nunique()} conditions, {rl.dataset.nunique()} datasets (dataset means) ==")
        for val in ("shadow_mass", "risk", "tau_vs_rar", "inst_corr_vs_rar"):
            L.append(f"\n-- {val} --")
            L.append(ds.pivot_table(index="model", columns="method", values=val).to_string())
        L.append("\n-- risk by dataset (TFMs, mean over models) --")
        L.append(ds[ds.model.isin(C.TFMS)].pivot_table(index="dataset", columns="method", values="risk").to_string())
        L.append("\n-- Paired tests over datasets: RaR vs each baseline of the same model --")
        for model in C.TFMS + ["xgboost"]:
            sub = ds[ds.model == model]
            for b in ("Gaussian", "empirical", "surrogate"):
                for val in ("risk", "shadow_mass"):
                    r = paired(sub, val, "RaR", b, by="dataset")
                    if r:
                        L.append(f"  {model:10s} {val:11s} RaR < {b:9s} in {r[0]:.0%} of {r[2]} datasets, p {r[1]:.1e}")

    if len(times):
        L.append("\n== Run time per explanation of 50 instances (median seconds) ==")
        L.append(times.pivot_table(index="model", columns=["part", "item"], values="sec", aggfunc="median").to_string())
    text = "\n".join(L)
    print(text)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
