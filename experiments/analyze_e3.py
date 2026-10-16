"""
Analysis for E3 (stability) and E5 (context-ensembled explanations).

Stability = agreement between explanations of the SAME 50 instances by the same model and
paradigm, when exactly one source of randomness changes. Metrics per pair of explanations:
  global_tau   Kendall tau between global importance vectors (mean |phi| per feature)
  global_j4    Jaccard overlap of the global top-4 feature sets
  local_tau    Kendall tau between |phi| rankings, per instance, averaged
  rel_dist     RMS difference of phi divided by mean |phi| (magnitude disagreement)
Rank metrics and magnitude metrics are both reported: magnitudes can look stable while
rankings churn (Hwang et al. 2026).

Sources (see run_e3.py):
  context       ctx00-ctx19                 (20 explanations)
  model_seed    ctx00 + mseed1-9 (+ gseed10-19 for GBDTs)
  background    ctx00 + bg20s1-9            (imputation only)
  explainer     10 coalition plans re-sampled from exact_ctx00 (no extra GPU time)
  ctx_size      5 subsamples per n in {200, 500, 1000, 3000}

E5: average phi over K disjoint context subsamples (K in 1, 2, 4, 5, 10), many random
partitions of the 20 contexts; stability between ensembles and correctness of ensembles.

Usage:
  python analyze_e3.py --results results/e3 --out analysis/e3
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import pandas as pd

import common as C
from analyze_e1e2 import metrics as correctness
from shapley_estimators import exact_shapley, kernel_estimate, plan_kernel_hybrid

PAR = {"imp": "imputation", "rar": "recontextualize"}
COND = dict(family="interaction")   # what analyze_e1e2.metrics needs


# ------------------------------------------------------------------ loading
def load(results):
    with np.load(os.path.join(results, "plan.npz")) as p:
        plan_m, plan_w = p["masks"], p["weights"]
    phis, value_tables = {}, {}
    for udir in sorted(glob.glob(os.path.join(results, "*", ""))):
        upath = os.path.join(udir, "unit.json")
        if not os.path.exists(upath):
            continue
        u = json.load(open(upath))
        for f in glob.glob(os.path.join(udir, "*.npz")):
            model = os.path.basename(f)[:-4]
            try:
                d = np.load(f)
            except Exception:  # noqa: BLE001
                continue
            for p in ("imp", "rar"):
                if f"values_{p}" not in d.files:
                    continue
                vt = {int(m): v for m, v in zip(d[f"masks_{p}"], d[f"values_{p}"])}
                phi = exact_shapley(vt, C.D) if len(vt) == C.FULL + 1 else \
                    kernel_estimate(vt, plan_m, plan_w, C.D)
                phis[(u["uid"], model, PAR[p])] = phi
                if u["uid"] == "exact_ctx00":
                    value_tables[(model, PAR[p])] = vt
    return phis, value_tables


# ------------------------------------------------------------------ pair metrics
_IU = np.triu_indices(C.D, 1)


def tau_b_rows(X, Y):
    """Kendall tau-b for each row pair of X, Y (n, d); same statistic as scipy, vectorised."""
    X, Y = np.atleast_2d(X), np.atleast_2d(Y)
    iu = _IU if X.shape[1] == C.D else np.triu_indices(X.shape[1], 1)
    sx = np.sign(X[:, :, None] - X[:, None, :])[:, iu[0], iu[1]]
    sy = np.sign(Y[:, :, None] - Y[:, None, :])[:, iu[0], iu[1]]
    denom = np.sqrt((sx != 0).sum(1) * (sy != 0).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, (sx * sy).sum(1) / denom, np.nan)


def pair_metrics(a, b):
    Ga, Gb = np.abs(a).mean(0), np.abs(b).mean(0)
    top_a, top_b = set(np.argsort(-Ga)[:4]), set(np.argsort(-Gb)[:4])
    local = tau_b_rows(np.abs(a), np.abs(b))
    ta, tb = np.argsort(-np.abs(a), axis=1)[:, :4], np.argsort(-np.abs(b), axis=1)[:, :4]
    local_j4 = np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(ta, tb)])
    return dict(local_j4=float(local_j4), global_tau=float(tau_b_rows(Ga, Gb)[0]),
                global_j4=len(top_a & top_b) / len(top_a | top_b),
                local_tau=float(np.nanmean(local)),
                rel_dist=float(np.sqrt(((a - b) ** 2).mean()) / (0.5 * (np.abs(a).mean() + np.abs(b).mean()))))


def pairwise(explanations):
    rows = [pair_metrics(a, b) for a, b in itertools.combinations(explanations, 2)]
    return pd.DataFrame(rows).mean().to_dict() if rows else {}


def random_baseline(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    taus, js = [], []
    for _ in range(n):
        a, b = rng.permutation(C.D), rng.permutation(C.D)
        taus.append(float(tau_b_rows(a.astype(float), b.astype(float))[0]))
        js.append(len(set(a[:4]) & set(b[:4])) / len(set(a[:4]) | set(b[:4])))
    return np.mean(taus), np.mean(js)


# ------------------------------------------------------------------ sources
def source_units(model):
    ctx = [f"ctx{k:02d}" for k in range(20)]
    seeds = ["ctx00"] + [f"mseed{s}" for s in range(1, 10)]
    if model in C.GBDTS:
        seeds += [f"gseed{s}" for s in range(10, 20)]
    return {"context": ctx, "model_seed": seeds,
            "background": ["ctx00"] + [f"bg20s{s}" for s in range(1, 10)]}


def explainer_variants(vt, n_plans=10, budget=256):
    return [kernel_estimate(vt, *plan_kernel_hybrid(C.D, budget, 9000 + s), C.D) for s in range(n_plans)]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/e3")
    ap.add_argument("--out", default="analysis/e3")
    ap.add_argument("--partitions", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    phis, vtables = load(a.results)
    models = sorted({k[1] for k in phis}, key=lambda m: (C.TFMS + C.GBDTS).index(m))
    tau0, j0 = random_baseline()

    # ---- E3: stability by source
    rows = []
    for model in models:
        for par in PAR.values():
            for src, units in source_units(model).items():
                ex = [phis[(u, model, par)] for u in units if (u, model, par) in phis]
                if len(ex) >= 2:
                    rows.append(dict(model=model, paradigm=par, source=src, n=len(ex), **pairwise(ex)))
            if (model, par) in vtables:
                ex = explainer_variants(vtables[(model, par)])
                rows.append(dict(model=model, paradigm=par, source="explainer", n=len(ex), **pairwise(ex)))
    stab = pd.DataFrame(rows)
    stab.to_csv(os.path.join(a.out, "stability_by_source.csv"), index=False)

    # ---- budget: error against exact and stability, per budget
    rows = []
    for (model, par), vt in vtables.items():
        ex = exact_shapley(vt, C.D)
        for budget in (64, 128, 256, 512):
            ests = explainer_variants(vt, budget=budget)
            err = np.mean([np.sqrt(((e - ex) ** 2).mean()) / np.abs(ex).mean() for e in ests])
            rows.append(dict(model=model, paradigm=par, budget=budget, rel_error_vs_exact=err, **pairwise(ests)))
    budget_df = pd.DataFrame(rows)
    budget_df.to_csv(os.path.join(a.out, "explainer_budget.csv"), index=False)

    # ---- context size
    rows = []
    for model in models:
        for par in PAR.values():
            for n in (200, 500, 1000, 3000):
                units = [f"ctx{s:02d}" for s in range(5)] if n == 1000 else [f"n{n}s{s}" for s in range(5)]
                ex = [phis[(u, model, par)] for u in units if (u, model, par) in phis]
                if len(ex) >= 2:
                    corr = pd.DataFrame([correctness(e, COND) for e in ex]).mean().to_dict()
                    rows.append(dict(model=model, paradigm=par, n_ctx=n, **pairwise(ex),
                                     precision_at_4=corr["precision_at_4"], noise_mass=corr["noise_mass"],
                                     proxy_credit=corr["proxy_credit"]))
    size_df = pd.DataFrame(rows)
    size_df.to_csv(os.path.join(a.out, "context_size.csv"), index=False)

    # ---- background size (imputation): agreement between the two seeds at each size
    rows = []
    for model in models:
        for b, units in {20: ["ctx00", "bg20s1"], 50: ["bg50s0", "bg50s1"], 100: ["bg100s0", "bg100s1"]}.items():
            ex = [phis[(u, model, "imputation")] for u in units if (u, model, "imputation") in phis]
            if len(ex) == 2:
                rows.append(dict(model=model, bg_size=b, **pair_metrics(*ex)))
    bg_df = pd.DataFrame(rows)
    bg_df.to_csv(os.path.join(a.out, "background_size.csv"), index=False)

    # ---- E5: context ensembling
    rng = np.random.default_rng(0)
    rows = []
    for model in models:
        for par in PAR.values():
            ex = [phis[(f"ctx{k:02d}", model, par)] for k in range(20) if (f"ctx{k:02d}", model, par) in phis]
            if len(ex) < 20:
                continue
            ex = np.stack(ex)
            for K in (1, 2, 4, 5, 10):
                accum = []
                for _ in range(a.partitions if K > 1 else 1):
                    groups = rng.permutation(20).reshape(20 // K, K)
                    ens = [ex[g].mean(0) for g in groups]
                    accum.append({**pairwise(ens),
                                  **pd.DataFrame([correctness(e, COND) for e in ens]).mean().to_dict()})
                m = pd.DataFrame(accum).mean().to_dict()
                rows.append(dict(model=model, paradigm=par, K=K, **{k: m[k] for k in
                            ["local_j4", "global_tau", "global_j4", "local_tau", "rel_dist", "precision_at_4",
                             "noise_mass", "proxy_credit"]}))
    e5 = pd.DataFrame(rows)
    e5.to_csv(os.path.join(a.out, "e5_context_ensembling.csv"), index=False)

    # ---- summary
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    L = [f"Random-ranking baseline: tau {tau0:.3f}, top-4 Jaccard {j0:.3f}\n",
         "== E3: stability by source of randomness (mean over pairs; 1 = identical) =="]
    for metric in ("local_j4", "global_j4", "global_tau", "local_tau", "rel_dist"):
        L.append(f"\n-- {metric} --")
        L.append(stab.pivot_table(index=["model", "paradigm"], columns="source", values=metric)
                 .reindex(columns=["context", "model_seed", "background", "explainer"]).to_string())
    L.append("\n== Explainer budget (exact_ctx00): error vs exact, and local_tau between plans ==")
    L.append(budget_df.pivot_table(index=["model", "paradigm"], columns="budget",
                                   values="rel_error_vs_exact").to_string())
    L.append(budget_df.pivot_table(index=["model", "paradigm"], columns="budget", values="local_tau").to_string())
    L.append("\n== Context size: stability across 5 subsamples, and correctness ==")
    for metric in ("local_j4", "local_tau", "rel_dist", "noise_mass", "proxy_credit"):
        L.append(f"\n-- {metric} --")
        L.append(size_df.pivot_table(index=["model", "paradigm"], columns="n_ctx", values=metric).to_string())
    L.append("\n== Background size (imputation): agreement between two background draws ==")
    for metric in ("local_j4", "local_tau", "rel_dist"):
        L.append(f"-- {metric} --")
        L.append(bg_df.pivot_table(index="model", columns="bg_size", values=metric).to_string())
    L.append("\n== E5: context ensembling (K contexts averaged) ==")
    for metric in ("local_j4", "local_tau", "rel_dist", "global_tau", "precision_at_4", "noise_mass", "proxy_credit"):
        L.append(f"\n-- {metric} --")
        L.append(e5.pivot_table(index=["model", "paradigm"], columns="K", values=metric).to_string())
    text = "\n".join(L)
    print(text)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
