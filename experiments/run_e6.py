"""
E6: remove-and-recontextualize (RaR) against existing conditional Shapley estimators.

RaR targets the conditional (observational) Shapley values. This experiment asks whether it estimates
them better than the established ways of doing so with one fitted model: Gaussian conditional sampling,
the empirical conditional approach, a masked surrogate model, and (GBDTs only) path-dependent TreeSHAP.
See conditional_baselines.py.

It re-creates the E1/E2 and E4 conditions exactly (same seeds, contexts, instances and coalition plans),
refits each model, and evaluates the baseline value functions on the same coalitions. The imputation and
RaR values are NOT recomputed: analyze_e6.py reads them from the E1/E2 and E4 results.

  --part syn    synthetic conditions of E1/E2 (default: reps 0-2, low noise = 36 conditions);
                exact conditional Shapley values are available for all three families
  --part real   the 36 E4 conditions (12 OpenML datasets x 3 splits)

Each baseline uses K = 20 samples per instance and coalition, the size of the imputation background,
so it costs about as much as imputation (one prediction call of 50 x 20 rows per coalition).

Usage (from the experiments folder):
  python run_e6.py --part syn --smoke            # a few minutes, writes to results/e6_smoke
  python run_e6.py --part syn                    # about 5-7 GPU-hours on an RTX 4060
  python run_e6.py --part real                   # about 5-7 GPU-hours
  python run_e6.py --part syn --max-hours 8      # stop cleanly; rerun the same command to resume
"""
import argparse
import json
import os
import time
import traceback

import numpy as np

import common as C
import run_e4 as E4
from conditional_baselines import (EmpiricalConditional, GaussianConditional, MaskedSurrogate,
                                   tree_shap_path, v_empirical, v_gaussian)
from run_e1e2 import build_grid, log, save_atomic
from shapley_estimators import plan_kernel_hybrid

ALL_MODELS = C.TFMS + C.GBDTS
METHODS = ("gauss", "emp", "sur")


def is_done(path):
    if not os.path.exists(path):
        return False
    try:
        with np.load(path) as z:
            return all(f"values_{m}" in z.files for m in METHODS) and "meta" in z.files
    except Exception:  # noqa: BLE001
        return False


# ------------------------------------------------------------------ one model
def run_methods(model, Xtr, Xq, d, masks, K, seed):
    """Values of the three baselines on `masks` (which include 0 and the full mask)."""
    out, timing = {}, {}
    ftr = C.predict_chunked(model, Xtr)
    base = float(ftr.mean())                      # v(empty) = mean prediction over the context
    gc, ec = GaussianConditional(Xtr), EmpiricalConditional(Xtr)
    fns = {"gauss": lambda m: v_gaussian(model, Xq, gc, m, K, seed, base),
           "emp": lambda m: v_empirical(model, Xq, ec, m, K, base)}
    for tag, fn in fns.items():
        t0 = time.perf_counter()
        out[f"values_{tag}"] = np.stack([fn(int(m)) for m in masks])
        timing[f"{tag}_sec"] = time.perf_counter() - t0
        C.free_gpu()
    t0 = time.perf_counter()
    sur = MaskedSurrogate(Xtr, ftr, seed=seed)
    out["values_sur"] = np.stack([sur.value(Xq, int(m)) for m in masks])
    timing["sur_sec"] = time.perf_counter() - t0
    for tag in METHODS:
        out[f"masks_{tag}"] = np.asarray(masks, dtype=np.int64)
    return out, timing


def fit_model(name, Xtr, ytr, task, seed):
    if name in C.TFMS:
        factory = C.tfm_factory(name, kv_cache=(name == "tabicl_v2")) if task == "syn" else \
            E4.tfm_factory(name, task, kv_cache=(name == "tabicl_v2"))
        return factory().fit(Xtr, ytr)
    if task == "syn":
        factory, _ = C.gbdt_factory(name, Xtr, ytr, seed)
    else:
        factory, _ = E4.gbdt_factory(name, task, Xtr, ytr, seed)
    return factory().fit(Xtr, ytr)


def run_one(name, Xtr, ytr, Xq, d, masks, task, seed, K):
    model = fit_model(name, Xtr, ytr, task, seed)
    out, timing = run_methods(model, Xtr, Xq, d, masks, K, seed)
    if name in C.GBDTS:
        t0 = time.perf_counter()
        out["phi_tree"] = tree_shap_path(model, Xq)
        timing["tree_sec"] = time.perf_counter() - t0
    del model
    C.free_gpu()
    return out, {"timing": timing}


# ------------------------------------------------------------------ conditions
def syn_conditions(a):
    grid = [c for c in build_grid(5) if c["rep"] < a.reps and c["noise"] in a.noise]
    if a.smoke:
        grid = [c for c in grid if c["cid"] in ("interaction_rho0.80_low_rep0", "additive_rho0.50_low_rep0")]
    for c in grid:
        n_tr, n_q = (300, 10) if a.smoke else (1000, 50)
        (Xtr, ytr), (Xq, yq), _ = C.make_synthetic(c["family"], c["rho"], c["noise"], n_tr, n_q, 500, c["seed"])
        plan_m, plan_w = plan_kernel_hybrid(C.D, 32 if a.smoke else 256, c["seed"] + 2)
        yield c["cid"], c, "syn", c["seed"], Xtr, ytr, Xq, yq, C.D, plan_m, plan_w


def query_labels(X, y, did, split, n_query):
    """Labels of the explained instances of an E4 condition (same random stream as run_e4.make_condition)."""
    rng = np.random.default_rng(100_000 + 1000 * did + split)
    rng.choice(X.shape[1], E4.N_SHADOW, replace=False)
    for _ in range(E4.N_SHADOW):
        rng.permutation(len(X))
    order = rng.permutation(len(X))
    q = order[:max(n_query + 50, int(0.2 * len(X)))][:n_query]
    return X[q], np.asarray(y)[q]


def real_conditions(a):
    datasets = [x for x in E4.DATASETS if x[2] in ("diabetes", "airfoil")] if a.smoke else E4.DATASETS
    n_ctx, n_q = (300, 10) if a.smoke else (1000, 50)
    for did, task, short in datasets:
        X, y_raw, names = E4.load_dataset(did, a.openml_cache)
        y, _ = E4.encode_target(y_raw, task)
        for split in range(1 if a.smoke else E4.N_SPLITS):
            meta, (Xtr, ytr), Xq, _, _ = E4.make_condition(X, y, names, task, did, split, n_ctx, n_q, 500, 20)
            Xq_real, yq = query_labels(X, y, did, split, n_q)
            assert np.array_equal(Xq_real, Xq[:, :meta["d_real"]]), "query rows do not match run_e4"
            d = meta["d"]
            plan_m, plan_w = plan_kernel_hybrid(d, E4.budget_for(d, 32 if a.smoke else 256), 7000 + did + split)
            cond = {**meta, "cid": f"{short}_split{split}", "name": short}
            yield cond["cid"], cond, task, split, Xtr, ytr, Xq, yq, d, plan_m, plan_w


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["syn", "real"], required=True)
    ap.add_argument("--out-dir", default=None, help="default results/e6/<part>")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--reps", type=int, default=3, help="synthetic: replicates 0..reps-1")
    ap.add_argument("--noise", nargs="+", default=["low"], help="synthetic: noise levels")
    ap.add_argument("--k", type=int, default=20, help="samples per instance and coalition")
    ap.add_argument("--only", default=None, help="run only conditions whose id contains this")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--openml-cache", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.out_dir = a.out_dir or (f"results/e6_smoke/{a.part}" if a.smoke else f"results/e6/{a.part}")
    os.makedirs(a.out_dir, exist_ok=True)
    logfile = os.path.join(a.out_dir, "run_log.txt")
    with open(os.path.join(a.out_dir, "run_config.json"), "w") as f:
        json.dump({"args": vars(a), "versions": C.versions()}, f, indent=2)
    conds = syn_conditions(a) if a.part == "syn" else real_conditions(a)
    log(f"start E6 ({a.part}) -> {a.out_dir}", logfile)

    t_start = time.time()
    for cid, cond, task, seed, Xtr, ytr, Xq, yq, d, plan_m, plan_w in conds:
        cdir = os.path.join(a.out_dir, cid)
        if a.only and a.only not in cid:
            continue
        if all(is_done(os.path.join(cdir, f"{m}.npz")) for m in a.models):
            continue
        os.makedirs(cdir, exist_ok=True)
        if not os.path.exists(os.path.join(cdir, "condition.json")):
            with open(os.path.join(cdir, "condition.json"), "w") as f:
                json.dump({**cond, "task": task, "d": d, "k": a.k}, f, indent=2)
            save_atomic(os.path.join(cdir, "plan.npz"), masks=plan_m, weights=plan_w, Xq=Xq, yq=yq)
        masks = np.concatenate([[0], plan_m, [(1 << d) - 1]]).astype(np.int64)
        for name in a.models:
            path = os.path.join(cdir, f"{name}.npz")
            if is_done(path):
                continue
            if a.max_hours and (time.time() - t_start) / 3600 >= a.max_hours:
                log("max-hours reached; stopping cleanly.", logfile)
                return
            t0 = time.time()
            try:
                out, info = run_one(name, Xtr, ytr, Xq, d, masks, task, seed, a.k)
            except Exception as err:  # noqa: BLE001
                C.free_gpu()
                log(f"ERROR {cid} {name}: {type(err).__name__}: {err}", logfile)
                with open(os.path.join(a.out_dir, "errors.txt"), "a", encoding="utf-8") as f:
                    f.write(f"--- {cid} {name}\n{traceback.format_exc()}\n")
                continue
            save_atomic(path, **out, meta=np.array(json.dumps(info)))
            tm = info["timing"]
            log(f"{cid} {name}: {(time.time() - t0) / 60:.1f} min (" +
                ", ".join(f"{k[:-4]} {v:.0f}s" for k, v in tm.items()) + ")", logfile)
    log(f"finished in {(time.time() - t_start) / 3600:.2f} h", logfile)


if __name__ == "__main__":
    main()
