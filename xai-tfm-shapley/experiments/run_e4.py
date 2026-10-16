"""
E4 (real data) runner: 12 OpenML datasets x 3 random splits, same 5 models and 2 paradigms.

No ground truth on real data, so the design adds what can be checked:
  * 2 SHADOW features per dataset: permuted copies of real columns (known to carry no signal).
    Attribution they receive measures noise credit, as in E1.
  * Correlated pairs (|Spearman| >= 0.7 between real features) are recorded, so E2's
    paradigm effect (credit split between correlated features) can be tested on real data.
  * Cross-model agreement: do the 3 TFMs agree more under remove-and-recontextualize? (E2b on real data)
  * Global deletion check: after the explanation, features are removed in order of importance
    with the paradigm's own removal operator (d-1 extra coalitions, ~5% cost).

Datasets: OpenML-CC18 (binary classification) and OpenML-CTR23 (regression), 500-20,000 rows,
4-11 features, chosen to mix strongly correlated and uncorrelated feature sets.
Classification explains the predicted probability of the positive (second) class.
Context capped at 1,000 training rows (as in E1-E3); 50 explained test instances; 20 background rows.
Coalition budget: all coalitions when d <= 8 (exact), 256 for d <= 10, 384 for d = 11-13.

Requires: pip install openml   (datasets download once, ~10 MB in total)

Usage:
  python run_e4.py --smoke                        # ~10 min, 2 small datasets -> results/e4_smoke
  python run_e4.py --out-dir results/e4    # full run, ~16 GPU-hours
"""
import argparse
import itertools
import json
import os
import time
import traceback

import numpy as np

import common as C
from run_e1e2 import is_complete, log, save_atomic
from shapley_estimators import exact_shapley, kernel_estimate, plan_kernel_hybrid

# (OpenML id, task, short name). Correlated feature pairs noted from a Spearman scan.
DATASETS = [
    (15, "clf", "breast_w"),            # 9 features, strongly correlated cell measures
    (37, "clf", "diabetes"),            # 8 features, no pair above 0.61 (control)
    (1480, "clf", "ilpd"),              # 10 features, 3 correlated pairs (0.77-0.96)
    (1489, "clf", "phoneme"),           # 5 features, max 0.31 (control)
    (40983, "clf", "wilt"),             # 5 features, one pair 0.91
    (1464, "clf", "blood_transfusion"), # 4 features, an exact duplicate pair (1.0)
    (44956, "reg", "abalone"),          # 8 features, all size measures 0.89-0.98
    (44957, "reg", "airfoil"),          # 5 features, one pair 0.88
    (44959, "reg", "concrete"),         # 8 features, max 0.69 (control)
    (44960, "reg", "energy_efficiency"),# 8 features, near-duplicate geometry (up to 1.0)
    (45402, "reg", "space_ga"),         # 6 features, 0.98-0.99
    (44971, "reg", "white_wine"),       # 11 features, moderate (0.78-0.82)
]
N_SPLITS = 3
N_SHADOW = 2
CORR_THRESHOLD = 0.7
ALL_MODELS = C.TFMS + C.GBDTS


# ------------------------------------------------------------------ data
def load_dataset(did, cache_dir=None):
    import openml
    import pandas as pd
    if cache_dir:
        openml.config.set_root_cache_directory(cache_dir)
    ds = openml.datasets.get_dataset(did, download_data=True, download_qualities=False,
                                     download_features_meta_data=False)
    X, y, _, names = ds.get_data(target=ds.default_target_attribute)
    X = X.copy()
    for c in X.columns:   # ordinal-encode non-numeric columns; median-impute the few missing values
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes.replace(-1, np.nan)
        X[c] = X[c].astype(float).fillna(X[c].median())
    return X.to_numpy(np.float32), y, list(names)


def encode_target(y, task):
    if task == "clf":
        classes = sorted(set(y.astype(str)))
        return (y.astype(str) == classes[-1]).to_numpy().astype(int), classes
    yv = y.to_numpy(np.float64)
    return ((yv - yv.mean()) / yv.std()).astype(np.float32), None


def make_condition(X, y, names, task, did, split, n_ctx, n_query, n_test, n_bg):
    rng = np.random.default_rng(100_000 + 1000 * did + split)
    d_real = X.shape[1]
    shadow_src = rng.choice(d_real, N_SHADOW, replace=False)
    shadows = np.stack([X[rng.permutation(len(X)), j] for j in shadow_src], axis=1)
    Xa = np.concatenate([X, shadows], axis=1).astype(np.float32)
    order = rng.permutation(len(Xa))
    n_test_pool = max(n_query + 50, int(0.2 * len(Xa)))
    te, tr = order[:n_test_pool], order[n_test_pool:]
    tr_ctx = tr[:n_ctx]
    q, acc = te[:n_query], te[n_query:n_query + n_test]
    bg = tr_ctx[rng.choice(len(tr_ctx), n_bg, replace=False)]
    from scipy.stats import spearmanr
    rho = np.abs(spearmanr(X[tr_ctx]).statistic) if d_real > 2 else np.array([[1.0]])
    pairs = [(int(i), int(j), float(rho[i, j])) for i, j in itertools.combinations(range(d_real), 2)
             if rho[i, j] >= CORR_THRESHOLD]
    meta = dict(did=did, task=task, split=split, d_real=d_real, d=d_real + N_SHADOW,
                feature_names=names + [f"shadow_{names[j]}" for j in shadow_src],
                shadow_idx=list(range(d_real, d_real + N_SHADOW)), shadow_src=shadow_src.tolist(),
                corr_pairs=pairs, n_ctx=len(tr_ctx), n_query=len(q), n_test=len(acc))
    return meta, (Xa[tr_ctx], y[tr_ctx]), Xa[q], (Xa[acc], y[acc]), Xa[bg]


def budget_for(d, base):
    if (1 << d) - 2 <= base:
        return (1 << d) - 2                       # exact: every coalition
    return base if d <= 10 else int(base * 1.5)


# ------------------------------------------------------------------ models
class Proba:
    """Wrap a classifier so .predict returns P(positive class): the value functions stay unchanged."""
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.model.predict_proba(X))[:, 1]


def tfm_factory(name, task, kv_cache=False):
    if task == "reg":
        return C.tfm_factory(name, kv_cache=kv_cache)
    if name == "tabicl_v2":
        from tabicl import TabICLClassifier
        return lambda: Proba(TabICLClassifier(kv_cache=kv_cache))
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    version = getattr(ModelVersion, C.TABPFN_VERSIONS[name])
    return lambda: Proba(TabPFNClassifier.create_default_for_version(version))


def gbdt_factory(name, task, Xtr, ytr, seed):
    if task == "reg":
        return C.gbdt_factory(name, Xtr, ytr, seed)
    if name == "xgboost":
        from sklearn.model_selection import GridSearchCV
        from xgboost import XGBClassifier
        base = dict(learning_rate=0.05, subsample=0.8, tree_method="hist", n_jobs=-1, random_state=seed)
        search = GridSearchCV(XGBClassifier(**base), {"max_depth": [2, 4, 6], "n_estimators": [200, 600]},
                              cv=3, scoring="neg_log_loss").fit(Xtr, ytr)
        params = {**base, **search.best_params_}
        return (lambda: Proba(XGBClassifier(**params))), params
    from catboost import CatBoostClassifier
    params = dict(iterations=500, verbose=0, random_seed=seed, allow_writing_files=False)
    return (lambda: Proba(CatBoostClassifier(**params))), params


def score(task, y, p):
    from sklearn.metrics import r2_score, roc_auc_score
    return float(roc_auc_score(y, p)) if task == "clf" else float(r2_score(y, p))


# ------------------------------------------------------------------ value functions (any d)
def cols(mask, d):
    return [j for j in range(d) if mask >> j & 1]


def v_imp(model, Xq, bg, mask, d):
    full = (1 << d) - 1
    if mask == full:
        return C.predict_chunked(model, Xq)
    Z = np.tile(bg, (len(Xq), 1))
    c = cols(mask, d)
    if c:
        Z[:, c] = np.repeat(Xq[:, c], len(bg), axis=0)
    return C.predict_chunked(model, Z).reshape(len(Xq), len(bg)).mean(axis=1)


def v_rar(factory, Xtr, ytr, Xq, mask, d, base_value):
    c = cols(mask, d)
    if not c:
        return np.full(len(Xq), base_value)
    return np.asarray(factory().fit(Xtr[:, c], ytr).predict(Xq[:, c]), dtype=np.float64)


def phi_of(table, d, plan_m, plan_w):
    if len(table) == 1 << d:
        return exact_shapley(table, d)
    return kernel_estimate(table, plan_m, plan_w, d)


def evaluate(value_fn, masks, table):
    for m in masks:
        m = int(m)
        if m not in table:
            table[m] = value_fn(m)


def deletion_masks(phi, d):
    """Remove features one by one in order of global importance: FULL minus top-1, top-2, ..."""
    order = np.argsort(-np.abs(phi).mean(0))
    full, masks = (1 << d) - 1, []
    m = full
    for j in order[:-1]:
        m &= ~(1 << int(j))
        masks.append(m)
    return order, masks


# ------------------------------------------------------------------ one model, one condition
def run_model(name, meta, train, Xq, acc, bg, plan_m, plan_w, args):
    task, d = meta["task"], meta["d"]
    Xtr, ytr = train
    full = (1 << d) - 1
    base_masks = [0] + [int(m) for m in plan_m] + [full]
    all_masks = list(range(1 << d))
    out, info = {}, {"timing": {}}
    base_value = float(np.mean(ytr))

    def finish(tag, table, fn):
        phi = phi_of(table, d, plan_m, plan_w)
        order, dmasks = deletion_masks(phi, d)
        t0 = time.perf_counter()
        evaluate(fn, dmasks, table)
        info["timing"][f"{tag}_deletion_sec"] = time.perf_counter() - t0
        masks = np.array(sorted(table), dtype=np.int64)
        out[f"masks_{tag}"] = masks
        out[f"values_{tag}"] = np.stack([table[int(m)] for m in masks])
        out[f"deletion_order_{tag}"] = order

    if name in C.TFMS:
        model = tfm_factory(name, task, kv_cache=(name == "tabicl_v2"))().fit(Xtr, ytr)
        info["test_score"] = score(task, acc[1], C.predict_chunked(model, acc[0]))
        fn = lambda m: v_imp(model, Xq, bg, m, d)  # noqa: E731
        table = {}
        t0 = time.perf_counter()
        evaluate(fn, base_masks, table)
        info["timing"]["imp_sec"] = time.perf_counter() - t0
        finish("imp", table, fn)
        del model
        C.free_gpu()
        factory = tfm_factory(name, task)
        fn = lambda m: v_rar(factory, Xtr, ytr, Xq, m, d, base_value)  # noqa: E731
        table = {}
        t0 = time.perf_counter()
        evaluate(fn, base_masks, table)
        info["timing"]["rar_sec"] = time.perf_counter() - t0
        finish("rar", table, fn)
        C.free_gpu()
    else:
        factory, params = gbdt_factory(name, task, Xtr, ytr, meta["split"])
        info["params"] = params
        model = factory().fit(Xtr, ytr)
        info["test_score"] = score(task, acc[1], model.predict(acc[0]))
        fn = lambda m: v_imp(model, Xq, bg, m, d)  # noqa: E731
        table = {}
        evaluate(fn, all_masks, table)          # GBDT imputation: always exact (cheap)
        finish("imp", table, fn)
        if name == "xgboost" and not args.no_gbdt_retrain:
            fn = lambda m: v_rar(factory, Xtr, ytr, Xq, m, d, base_value)  # noqa: E731
            table = {}
            t0 = time.perf_counter()
            evaluate(fn, base_masks, table)
            info["timing"]["rar_sec"] = time.perf_counter() - t0
            finish("rar", table, fn)
    return out, info


def top_line(out, d, plan_m, plan_w, names):
    parts = []
    for tag in ("imp", "rar"):
        if f"values_{tag}" in out:
            table = {int(m): v for m, v in zip(out[f"masks_{tag}"], out[f"values_{tag}"])}
            phi = phi_of(table, d, plan_m, plan_w) if len(table) == 1 << d else \
                kernel_estimate(table, plan_m, plan_w, d)
            top = np.argsort(-np.abs(phi).mean(0))[:3]
            parts.append(f"{tag}: {', '.join(names[j] for j in top)}")
    return " | ".join(parts)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/e4")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--n-ctx", type=int, default=1000)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-bg", type=int, default=20)
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    ap.add_argument("--only", default=None, help="run only conditions whose id contains this")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-gbdt-retrain", action="store_true")
    ap.add_argument("--openml-cache", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    datasets = DATASETS
    if a.smoke:
        a.out_dir, a.n_ctx, a.n_query, a.n_test, a.budget, a.splits = "results/e4_smoke", 300, 10, 100, 32, 1
        datasets = [x for x in DATASETS if x[2] in ("diabetes", "airfoil")]
    os.makedirs(a.out_dir, exist_ok=True)
    logfile = os.path.join(a.out_dir, "run_log.txt")
    with open(os.path.join(a.out_dir, "run_config.json"), "w") as f:
        json.dump({"args": vars(a), "datasets": DATASETS, "versions": C.versions()}, f, indent=2)

    conds = [(did, task, short, s) for did, task, short in datasets for s in range(a.splits)]
    if a.only:
        conds = [c for c in conds if a.only in f"{c[2]}_split{c[3]}"]
    todo = sum(not is_complete(os.path.join(a.out_dir, f"{c[2]}_split{c[3]}", f"{m}.npz"))
               for c in conds for m in a.models)
    log(f"start: {len(conds)} conditions, {todo} model runs to do -> {a.out_dir}", logfile)

    t_start, cache = time.time(), {}
    for did, task, short, split in conds:
        cid = f"{short}_split{split}"
        cdir = os.path.join(a.out_dir, cid)
        if all(is_complete(os.path.join(cdir, f"{m}.npz")) for m in a.models):
            continue
        os.makedirs(cdir, exist_ok=True)
        if did not in cache:
            X, y_raw, names = load_dataset(did, a.openml_cache)
            y, classes = encode_target(y_raw, task)
            cache = {did: (X, y, names, classes)}            # keep one dataset in memory
        X, y, names, classes = cache[did]
        meta, train, Xq, acc, bg = make_condition(X, y, names, task, did, split,
                                                  a.n_ctx, a.n_query, a.n_test, a.n_bg)
        d = meta["d"]
        plan_m, plan_w = plan_kernel_hybrid(d, budget_for(d, a.budget), 7000 + did + split)
        if not os.path.exists(os.path.join(cdir, "condition.json")):
            with open(os.path.join(cdir, "condition.json"), "w") as f:
                json.dump({**meta, "cid": cid, "name": short, "classes": classes,
                           "budget": int(len(plan_m))}, f, indent=2)
            save_atomic(os.path.join(cdir, "plan.npz"), masks=plan_m, weights=plan_w)
        for name in a.models:
            path = os.path.join(cdir, f"{name}.npz")
            if is_complete(path):
                continue
            if a.max_hours and (time.time() - t_start) / 3600 >= a.max_hours:
                log("max-hours reached; stopping cleanly.", logfile)
                return
            t0 = time.time()
            try:
                out, info = run_model(name, meta, train, Xq, acc, bg, plan_m, plan_w, a)
            except Exception as err:  # noqa: BLE001
                C.free_gpu()
                log(f"ERROR {cid} {name}: {type(err).__name__}: {err}", logfile)
                with open(os.path.join(a.out_dir, "errors.txt"), "a", encoding="utf-8") as f:
                    f.write(f"--- {cid} {name}\n{traceback.format_exc()}\n")
                continue
            save_atomic(path, **out, meta=np.array(json.dumps(info)))
            metric = "AUC" if task == "clf" else "R2"
            log(f"{cid} (d={d}, {len(plan_m)} coalitions) {name}: {(time.time() - t0) / 60:.1f} min, "
                f"{metric} {info['test_score']:.3f} | top-3 {top_line(out, d, plan_m, plan_w, meta['feature_names'])}",
                logfile)
    log(f"finished in {(time.time() - t_start) / 3600:.2f} h", logfile)


if __name__ == "__main__":
    main()
