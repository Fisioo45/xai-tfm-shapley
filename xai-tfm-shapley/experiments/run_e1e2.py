"""
E1 (correctness) and E2 (paradigm) runner: the synthetic grid.

For every condition (family x rho x noise x replicate) and every model, it evaluates the
value function v(S) on a shared coalition plan and SAVES THE RAW COALITION VALUES.
Shapley values and all metrics are computed afterwards by the analysis script, so the
estimator can be changed later without rerunning anything on the GPU.

  TFMs  : imputation (one fitted model, 20 background rows) and
          remove-and-recontextualize (refit per coalition), on the KernelSHAP plan
  GBDTs : imputation on ALL coalitions (cheap, so always exact);
          XGBoost also gets retrain-per-coalition, the classical analogue of RaR

Validation conditions evaluate ALL coalitions for every model, giving exact Shapley
values to measure the approximation error.

Results are written one file per (condition, model), atomically, so the run can be
stopped at any time and resumed: finished files are skipped.

Usage:
  python run_e1e2.py --smoke                 # ~10 min check, writes to results/smoke
  python run_e1e2.py                         # full grid
  python run_e1e2.py --max-hours 9           # stop cleanly before 9 hours have passed
  python run_e1e2.py --models tabicl_v2 xgboost catboost
"""
import argparse
import itertools
import json
import os
import time
import traceback

import numpy as np

import common as C
from shapley_estimators import plan_kernel_hybrid, kernel_estimate

ALL_MODELS = C.TFMS + C.GBDTS
ALL_INTERIOR = np.arange(1, C.FULL, dtype=np.int64)


# ------------------------------------------------------------------ grid
def build_grid(reps):
    """Replicate is the OUTER loop: an early stop still leaves complete replicates."""
    grid = []
    for rep, family, rho, noise in itertools.product(range(reps), C.FAMILIES, C.RHOS,
                                                     list(C.NOISE_SD)):
        cid = f"{family}_rho{rho:.2f}_{noise}_rep{rep}"
        grid.append(dict(cid=cid, family=family, rho=rho, noise=noise, rep=rep,
                         seed=10_000 + len(grid)))
    return grid


def is_validation(cond):
    """Exact-value conditions: replicate 0, low noise, linear and interaction, all rho."""
    return cond["rep"] == 0 and cond["noise"] == "low" and cond["family"] in ("linear", "interaction")


# ------------------------------------------------------------------ io
def save_atomic(path, **arrays):
    """Write to a temp file, force it to disk, then rename: a crash never leaves a half file."""
    tmp = path + ".tmp.npz"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def is_complete(path):
    """A result file counts as done only if it opens and holds its arrays (power-cut safe)."""
    if not os.path.exists(path):
        return False
    try:
        with np.load(path) as d:
            return "values_imp" in d.files and "meta" in d.files and d["values_imp"].size > 0
    except Exception:  # noqa: BLE001 - unreadable file: redo it
        return False


def log(msg, logfile):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


# ------------------------------------------------------------------ one model, one condition
def run_model(name, cond, data, bg, masks_main, exact, args):
    (Xtr, ytr), (Xq, _), (Xte, yte) = data
    seed = cond["seed"]
    out, timing, meta = {}, {}, {}
    masks_tfm = np.concatenate([[0], ALL_INTERIOR if exact else masks_main, [C.FULL]])
    masks_all = np.concatenate([[0], ALL_INTERIOR, [C.FULL]])

    if name in C.TFMS:
        # imputation: one fitted model; KV cache only for TabICL (identical outputs there)
        model = C.tfm_factory(name, kv_cache=(name == "tabicl_v2"))()
        model.fit(Xtr, ytr)
        meta["test_r2"] = r2(yte, np.asarray(model.predict(Xte)))
        t0 = time.perf_counter()
        out["values_imp"] = np.stack([C.v_imputation(model, Xq, bg, int(m)) for m in masks_tfm])
        timing["imp_sec"] = time.perf_counter() - t0
        out["masks_imp"] = masks_tfm
        del model
        C.free_gpu()
        # remove-and-recontextualize
        factory = C.tfm_factory(name, kv_cache=False)
        t0 = time.perf_counter()
        out["values_rar"] = np.stack([C.v_recontextualize(factory, Xtr, ytr, Xq, int(m))
                                      for m in masks_tfm])
        timing["rar_sec"] = time.perf_counter() - t0
        out["masks_rar"] = masks_tfm
        C.free_gpu()
    else:
        factory, params = C.gbdt_factory(name, Xtr, ytr, seed)
        meta["params"] = params
        model = factory()
        model.fit(Xtr, ytr)
        meta["test_r2"] = r2(yte, np.asarray(model.predict(Xte)))
        t0 = time.perf_counter()
        out["values_imp"] = np.stack([C.v_imputation(model, Xq, bg, int(m)) for m in masks_all])
        timing["imp_sec"] = time.perf_counter() - t0
        out["masks_imp"] = masks_all
        if name == "xgboost" and not args.no_gbdt_retrain:
            t0 = time.perf_counter()
            out["values_rar"] = np.stack([C.v_recontextualize(factory, Xtr, ytr, Xq, int(m))
                                          for m in masks_tfm])
            timing["rar_sec"] = time.perf_counter() - t0
            out["masks_rar"] = masks_tfm
    meta["timing"] = timing
    return out, meta


def sanity_line(out, masks_main, weights_main):
    """Global importance ranking (mean |phi|) per paradigm, for a quick look in the log."""
    full_masks, full_weights = plan_kernel_hybrid(C.D, len(ALL_INTERIOR), 0)  # exact plan
    parts = []
    for p in ("imp", "rar"):
        if f"values_{p}" not in out:
            continue
        masks, vals = out[f"masks_{p}"], out[f"values_{p}"]
        value_of = {int(m): v for m, v in zip(masks, vals)}
        interior = masks[(masks != 0) & (masks != C.FULL)]
        if len(interior) == len(ALL_INTERIOR):
            plan_m, plan_w = full_masks, full_weights
        else:
            plan_m, plan_w = masks_main, weights_main
        phi = kernel_estimate(value_of, plan_m, plan_w, C.D)
        gap = np.abs(phi.sum(1) - (value_of[C.FULL] - value_of[0])).max()
        order = np.argsort(-np.abs(phi).mean(0))[:4] + 1
        parts.append(f"{p}: top-4 x{','.join(map(str, order))} (efficiency gap {gap:.1e})")
    return " | ".join(parts)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/e1e2")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--n-train", type=int, default=1000)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--n-bg", type=int, default=20)
    ap.add_argument("--only", default=None, help="run only conditions whose id contains this")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-gbdt-retrain", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    grid = build_grid(args.reps)
    if args.smoke:
        args.out_dir, args.n_train, args.n_query, args.n_test, args.budget = \
            "results/smoke", 300, 10, 100, 32
        grid = [c for c in grid if c["cid"] == "interaction_rho0.80_low_rep0"]
    if args.only:
        grid = [c for c in grid if args.only in c["cid"]]

    os.makedirs(args.out_dir, exist_ok=True)
    logfile = os.path.join(args.out_dir, "run_log.txt")
    with open(os.path.join(args.out_dir, "run_config.json"), "w") as f:
        json.dump({"args": vars(args), "versions": C.versions()}, f, indent=2)
    log(f"start: {len(grid)} conditions x {len(args.models)} models -> {args.out_dir}", logfile)

    # ETA weights: an exact-value condition evaluates ~4x more coalitions than a normal one
    def cost(c):
        return (C.FULL + 1) / (args.budget + 2) if (is_validation(c) and not args.smoke) else 1.0

    t_start, run_sec, done_w = time.time(), 0.0, 0.0
    todo_w = sum(cost(c) for c in grid for m in args.models
                 if not is_complete(os.path.join(args.out_dir, c['cid'], f'{m}.npz')))
    for ci, cond in enumerate(grid):
        cdir = os.path.join(args.out_dir, cond["cid"])
        os.makedirs(cdir, exist_ok=True)
        exact = is_validation(cond) and not args.smoke
        data = C.make_synthetic(cond["family"], cond["rho"], cond["noise"],
                                args.n_train, args.n_query, args.n_test, cond["seed"])
        bg_idx = np.random.default_rng(cond["seed"] + 1).choice(args.n_train, args.n_bg, replace=False)
        bg = data[0][0][bg_idx]
        masks_main, weights_main = plan_kernel_hybrid(C.D, args.budget, cond["seed"] + 2)
        meta_path = os.path.join(cdir, "condition.json")
        if not os.path.exists(meta_path):
            with open(meta_path, "w") as f:
                json.dump({**cond, "exact": exact, "bg_idx": bg_idx.tolist(),
                           "n_train": args.n_train, "n_query": args.n_query,
                           "n_bg": args.n_bg, "budget": args.budget}, f, indent=2)
            save_atomic(os.path.join(cdir, "plan.npz"), masks=masks_main, weights=weights_main)

        for name in args.models:
            path = os.path.join(cdir, f"{name}.npz")
            if is_complete(path):
                continue
            if os.path.exists(path):
                log(f"damaged result file, redoing: {path}", logfile)
            elapsed_h = (time.time() - t_start) / 3600
            if args.max_hours and elapsed_h >= args.max_hours:
                log(f"max-hours reached ({elapsed_h:.2f} h); stopping cleanly.", logfile)
                return
            t0 = time.time()
            try:
                out, meta = run_model(name, cond, data, bg, masks_main, exact, args)
            except Exception as err:  # noqa: BLE001 - log and keep the night going
                C.free_gpu()
                log(f"ERROR {cond['cid']} {name}: {type(err).__name__}: {err}", logfile)
                with open(os.path.join(args.out_dir, "errors.txt"), "a", encoding="utf-8") as f:
                    f.write(f"--- {cond['cid']} {name}\n{traceback.format_exc()}\n")
                continue
            sec = time.time() - t0
            save_atomic(path, **out, meta=np.array(json.dumps(meta)))
            run_sec, done_w = run_sec + sec, done_w + cost(cond)
            eta_h = run_sec / done_w * (todo_w - done_w) / 3600
            log(f"{ci + 1}/{len(grid)} {cond['cid']} {name}: {sec / 60:.1f} min, "
                f"test R2 {meta['test_r2']:.3f} | {sanity_line(out, masks_main, weights_main)}"
                f" | rough ETA {eta_h:.1f} h", logfile)

    total_h = (time.time() - t_start) / 3600
    log(f"finished in {total_h:.2f} h", logfile)


if __name__ == "__main__":
    main()
