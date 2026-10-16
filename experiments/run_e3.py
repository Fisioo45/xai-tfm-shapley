"""
E3 (stability) runner, which also produces the inputs for E5 (context-ensembled explanations).

One fixed setting (interaction family, rho = 0.5, low noise) and one fixed set of 50 explained
instances. Each "unit" changes exactly ONE source of randomness relative to the baseline unit
ctx00, so the variance of the explanations can be attributed to that source:

  A  ctx00-ctx19   context subsample: 20 random training sets of 1,000 rows from a 5,000-row pool
                   (also the input for E5: averaging explanations over K context subsamples)
  D  exact_ctx00   all 1,023 coalitions on ctx00: explainer randomness and budget are then
                   studied afterwards for free, by re-sampling coalition plans
  C  mseed1-9      model seed (TFM random_state, GBDT seed) on ctx00
     gseed10-19    extra GBDT seeds (CPU only, cheap) for a 20-seed GBDT reference
  E  bg20s1-9      imputation background seed (20 rows), imputation only
     bg50s0-1, bg100s0-1   background size check, imputation only
  B  n200/n500/n3000 x s0-4   context size (n = 1,000 is covered by ctx00-ctx04)

The background is drawn from a separate 200-row pool, so it stays fixed when the context changes.
All units share one 256-coalition KernelSHAP plan (except exact_ctx00).
Units run in the order above: the most important ones finish first.

Results: one file per (unit, model), atomic, resumable, power-cut safe (same as run_e1e2.py).

Usage:
  python run_e3.py --smoke                       # ~10 min check -> results/e3_smoke
  python run_e3.py --out-dir results/e3   # full run, ~24 GPU-hours
"""
import argparse
import json
import os
import time
import traceback

import numpy as np

import common as C
from run_e1e2 import is_complete, log, r2, save_atomic
from shapley_estimators import kernel_estimate, plan_kernel_hybrid

SETTING = dict(family="interaction", rho=0.5, noise="low")
DATA_SEED = 777
POOL, BG_POOL = 5000, 200
ALL_MODELS = C.TFMS + C.GBDTS
ALL_INTERIOR = np.arange(1, C.FULL, dtype=np.int64)


# ------------------------------------------------------------------ units
def unit(uid, ctx_seed=0, n_ctx=1000, model_seed=None, bg_seed=0, bg_size=20,
         exact=False, paradigms=("imp", "rar"), models=None, group=""):
    return dict(uid=uid, group=group, ctx_seed=ctx_seed, n_ctx=n_ctx, model_seed=model_seed,
                bg_seed=bg_seed, bg_size=bg_size, exact=exact, paradigms=list(paradigms),
                models=list(models or ALL_MODELS))


def build_units():
    U = [unit(f"ctx{k:02d}", ctx_seed=k, group="A_context") for k in range(20)]
    U.append(unit("exact_ctx00", exact=True, group="D_exact"))
    U += [unit(f"mseed{s}", model_seed=s, group="C_model_seed") for s in range(1, 10)]
    U += [unit(f"gseed{s}", model_seed=s, models=C.GBDTS, group="C_model_seed") for s in range(10, 20)]
    U += [unit(f"bg20s{s}", bg_seed=s, paradigms=("imp",), group="E_background") for s in range(1, 10)]
    U += [unit(f"bg{b}s{s}", bg_seed=s, bg_size=b, paradigms=("imp",), group="E_background")
          for b in (50, 100) for s in (0, 1)]
    U += [unit(f"n{n}s{s}", ctx_seed=s, n_ctx=n, group="B_context_size")
          for n in (200, 500, 3000) for s in range(5)]
    return U


# ------------------------------------------------------------------ data
def load_data(n_query, n_test):
    (Xp, yp), (Xq, _), (Xte, yte) = C.make_synthetic(
        SETTING["family"], SETTING["rho"], SETTING["noise"], POOL + BG_POOL, n_query, n_test, DATA_SEED)
    return (Xp[:POOL], yp[:POOL]), Xp[POOL:], Xq, (Xte, yte)


def unit_inputs(u, pool, bgpool):
    (Xp, yp) = pool
    idx = np.random.default_rng(1000 + u["ctx_seed"]).choice(len(Xp), u["n_ctx"], replace=False)
    bidx = np.random.default_rng(2000 + u["bg_seed"]).choice(len(bgpool), u["bg_size"], replace=False)
    return Xp[idx], yp[idx], bgpool[bidx], idx, bidx


# ------------------------------------------------------------------ one model, one unit
def run_unit_model(name, u, Xtr, ytr, Xq, test, bg, plan_masks, no_gbdt_retrain):
    Xte, yte = test
    masks = np.concatenate([[0], ALL_INTERIOR if u["exact"] else plan_masks, [C.FULL]])
    masks_all = np.concatenate([[0], ALL_INTERIOR, [C.FULL]])
    out, timing, meta = {}, {}, {}
    if name in C.TFMS:
        if "imp" in u["paradigms"]:
            model = C.tfm_factory(name, kv_cache=(name == "tabicl_v2"), random_state=u["model_seed"])()
            model.fit(Xtr, ytr)
            meta["test_r2"] = r2(yte, np.asarray(model.predict(Xte)))
            t0 = time.perf_counter()
            out["values_imp"] = np.stack([C.v_imputation(model, Xq, bg, int(m)) for m in masks])
            out["masks_imp"] = masks
            timing["imp_sec"] = time.perf_counter() - t0
            del model
            C.free_gpu()
        if "rar" in u["paradigms"]:
            factory = C.tfm_factory(name, kv_cache=False, random_state=u["model_seed"])
            t0 = time.perf_counter()
            out["values_rar"] = np.stack([C.v_recontextualize(factory, Xtr, ytr, Xq, int(m)) for m in masks])
            out["masks_rar"] = masks
            timing["rar_sec"] = time.perf_counter() - t0
            if "test_r2" not in meta:
                meta["test_r2"] = r2(yte, np.asarray(factory().fit(Xtr, ytr).predict(Xte)))
            C.free_gpu()
    else:
        seed = 0 if u["model_seed"] is None else int(u["model_seed"])
        factory, params = C.gbdt_factory(name, Xtr, ytr, seed)
        meta["params"] = params
        model = factory()
        model.fit(Xtr, ytr)
        meta["test_r2"] = r2(yte, np.asarray(model.predict(Xte)))
        if "imp" in u["paradigms"]:
            out["values_imp"] = np.stack([C.v_imputation(model, Xq, bg, int(m)) for m in masks_all])
            out["masks_imp"] = masks_all
        if name == "xgboost" and "rar" in u["paradigms"] and not no_gbdt_retrain:
            t0 = time.perf_counter()
            out["values_rar"] = np.stack([C.v_recontextualize(factory, Xtr, ytr, Xq, int(m)) for m in masks])
            out["masks_rar"] = masks
            timing["rar_sec"] = time.perf_counter() - t0
    meta["timing"] = timing
    return out, meta


def top4_line(out, plan_masks, plan_weights):
    full_m, full_w = plan_kernel_hybrid(C.D, len(ALL_INTERIOR), 0)
    parts = []
    for p in ("imp", "rar"):
        if f"values_{p}" not in out:
            continue
        masks = out[f"masks_{p}"]
        value_of = {int(m): v for m, v in zip(masks, out[f"values_{p}"])}
        m, w = (full_m, full_w) if len(masks) == len(ALL_INTERIOR) + 2 else (plan_masks, plan_weights)
        phi = kernel_estimate(value_of, m, w, C.D)
        parts.append(f"{p}: top-4 x{','.join(map(str, np.argsort(-np.abs(phi).mean(0))[:4] + 1))}")
    return " | ".join(parts)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results/e3")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--only", default=None, help="run only units whose id contains this")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--no-gbdt-retrain", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    units = build_units()
    if a.smoke:
        a.out_dir, a.n_query, a.n_test, a.budget = "results/e3_smoke", 10, 100, 32
        keep = {"ctx00": 300, "ctx01": 300, "mseed1": 300, "bg50s0": 300, "n200s0": 200}
        units = [dict(u, n_ctx=keep[u["uid"]]) for u in units if u["uid"] in keep]
    if a.only:
        units = [u for u in units if a.only in u["uid"]]

    os.makedirs(a.out_dir, exist_ok=True)
    logfile = os.path.join(a.out_dir, "run_log.txt")
    pool, bgpool, Xq, test = load_data(a.n_query, a.n_test)
    plan_masks, plan_weights = plan_kernel_hybrid(C.D, a.budget, 4242)
    if not os.path.exists(os.path.join(a.out_dir, "plan.npz")):
        save_atomic(os.path.join(a.out_dir, "plan.npz"), masks=plan_masks, weights=plan_weights)
    with open(os.path.join(a.out_dir, "run_config.json"), "w") as f:
        json.dump({"args": vars(a), "setting": SETTING, "data_seed": DATA_SEED, "pool": POOL,
                   "bg_pool": BG_POOL, "versions": C.versions()}, f, indent=2)
    todo = [(u, m) for u in units for m in u["models"] if m in a.models
            and not is_complete(os.path.join(a.out_dir, u["uid"], f"{m}.npz"))]
    log(f"start: {len(units)} units, {len(todo)} model runs to do -> {a.out_dir}", logfile)

    t_start = time.time()
    for u in units:
        udir = os.path.join(a.out_dir, u["uid"])
        os.makedirs(udir, exist_ok=True)
        Xtr, ytr, bg, idx, bidx = unit_inputs(u, pool, bgpool)
        upath = os.path.join(udir, "unit.json")
        if not os.path.exists(upath):
            with open(upath, "w") as f:
                json.dump({**u, "ctx_idx": idx.tolist(), "bg_idx": bidx.tolist(), "budget": a.budget}, f)
        for name in u["models"]:
            if name not in a.models:
                continue
            path = os.path.join(udir, f"{name}.npz")
            if is_complete(path):
                continue
            if a.max_hours and (time.time() - t_start) / 3600 >= a.max_hours:
                log("max-hours reached; stopping cleanly.", logfile)
                return
            t0 = time.time()
            try:
                out, meta = run_unit_model(name, u, Xtr, ytr, Xq, test, bg, plan_masks, a.no_gbdt_retrain)
            except Exception as err:  # noqa: BLE001
                C.free_gpu()
                log(f"ERROR {u['uid']} {name}: {type(err).__name__}: {err}", logfile)
                with open(os.path.join(a.out_dir, "errors.txt"), "a", encoding="utf-8") as f:
                    f.write(f"--- {u['uid']} {name}\n{traceback.format_exc()}\n")
                continue
            save_atomic(path, **out, meta=np.array(json.dumps(meta)))
            log(f"{u['group']} {u['uid']} {name}: {(time.time() - t0) / 60:.1f} min, "
                f"test R2 {meta['test_r2']:.3f} | {top4_line(out, plan_masks, plan_weights)}", logfile)
    log(f"finished in {(time.time() - t_start) / 3600:.2f} h", logfile)


if __name__ == "__main__":
    main()
