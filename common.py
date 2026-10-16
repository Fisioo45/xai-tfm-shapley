"""
Shared pieces for all experiments: synthetic data, model builders, value functions.
"""
import math

import numpy as np

D = 10                      # features in the synthetic design
FULL = (1 << D) - 1         # mask with every feature present

# Ground truth of the synthetic design (0-based feature indices)
INFORMATIVE = [0, 1, 2, 3]          # x1-x4 drive the target
PROXIES = {4: 0, 5: 1}              # x5 ~ x1, x6 ~ x2 (correlated, not causal)
NOISE = [6, 7, 8, 9]                # x7-x10 pure noise
LINEAR_WEIGHTS = [1.0, 0.75, 0.5, 0.25]

FAMILIES = ["linear", "additive", "interaction"]
RHOS = [0.0, 0.5, 0.8, 0.95]
NOISE_SD = {"low": 0.25, "high": 1.0}   # noise sd relative to a unit-variance signal

TFMS = ["tabicl_v2", "tabpfn_v2", "tabpfn_35"]
GBDTS = ["xgboost", "catboost"]
TABPFN_VERSIONS = {"tabpfn_v2": "V2", "tabpfn_25": "V2_5", "tabpfn_35": "V3_5",
                   "tabpfn_35_fast": "V3_5_FAST"}


# ------------------------------------------------------------------ data
def signal(family, X):
    x1, x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    if family == "linear":
        w = LINEAR_WEIGHTS
        return w[0] * x1 + w[1] * x2 + w[2] * x3 + w[3] * x4
    if family == "additive":
        return np.sin(2 * x1) + 0.5 * (x2 ** 2 - 1) + (x3 > 0) + 0.5 * x4
    if family == "interaction":
        return x1 * x2 + 1.5 * x3 * (x4 > 0) + 0.5 * x1
    raise ValueError(family)


def make_synthetic(family, rho, noise, n_train, n_query, n_test, seed):
    """Train / query (explained) / test splits from one draw. Signal scaled to unit variance."""
    rng = np.random.default_rng(seed)
    n = n_train + n_query + n_test
    X = rng.standard_normal((n, D))
    for proxy, src in PROXIES.items():
        X[:, proxy] = rho * X[:, src] + math.sqrt(1 - rho ** 2) * X[:, proxy]
    g = signal(family, X)
    g = (g - g.mean()) / g.std()
    y = g + NOISE_SD[noise] * rng.standard_normal(n)
    X, y = X.astype(np.float32), y.astype(np.float32)
    a, b = n_train, n_train + n_query
    return (X[:a], y[:a]), (X[a:b], y[a:b]), (X[b:], y[b:])


# ------------------------------------------------------------------ models
def tfm_factory(name, kv_cache=False, random_state=None):
    """Zero-argument builder of a fresh, unfitted TFM regressor.
    random_state=None keeps each library's default (TabPFN 0, TabICL 42), as in E1/E2."""
    seed = {} if random_state is None else {"random_state": int(random_state)}
    if name == "tabicl_v2":
        from tabicl import TabICLRegressor
        return lambda: TabICLRegressor(kv_cache=kv_cache, **seed)
    if name in TABPFN_VERSIONS:
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        version = getattr(ModelVersion, TABPFN_VERSIONS[name])
        return lambda: TabPFNRegressor.create_default_for_version(version, **seed)
    raise ValueError(name)


def tune_xgboost(Xtr, ytr, seed):
    """Small fixed grid, 3-fold CV on the full feature set. Returns the chosen params."""
    from sklearn.model_selection import GridSearchCV
    from xgboost import XGBRegressor
    base = XGBRegressor(learning_rate=0.05, subsample=0.8, tree_method="hist",
                        n_jobs=-1, random_state=seed)
    grid = {"max_depth": [2, 4, 6], "n_estimators": [200, 600]}
    search = GridSearchCV(base, grid, cv=3, scoring="neg_mean_squared_error").fit(Xtr, ytr)
    params = dict(learning_rate=0.05, subsample=0.8, tree_method="hist", n_jobs=-1,
                  random_state=seed, **search.best_params_)
    return params


def gbdt_factory(name, Xtr, ytr, seed):
    """Returns (factory, params). XGBoost is tuned once on the full feature set."""
    if name == "xgboost":
        from xgboost import XGBRegressor
        params = tune_xgboost(Xtr, ytr, seed)
        return (lambda: XGBRegressor(**params)), params
    if name == "catboost":
        from catboost import CatBoostRegressor
        params = dict(iterations=500, verbose=0, random_seed=seed, allow_writing_files=False)
        return (lambda: CatBoostRegressor(**params)), params
    raise ValueError(name)


# ------------------------------------------------------------------ value functions
def cols_of(mask, d=D):
    return [j for j in range(d) if mask >> j & 1]


MAX_PREDICT_ROWS = 2500   # rows per predict call; keeps TabPFN-3.5 inside 8 GB of GPU memory


def predict_chunked(model, Z, max_rows=MAX_PREDICT_ROWS):
    """Predict in chunks. Test rows are independent in these models, so results are unchanged
    (checked: max difference 1.5e-6 for TabPFN v2, 0 for TabICLv2)."""
    if len(Z) <= max_rows:
        return np.asarray(model.predict(Z), dtype=np.float64)
    return np.concatenate([np.asarray(model.predict(Z[i:i + max_rows]), dtype=np.float64)
                           for i in range(0, len(Z), max_rows)])


def v_imputation(model, Xq, bg, mask):
    """Interventional value: absent features taken from background rows, averaged."""
    cols = cols_of(mask)
    n_q, n_bg = len(Xq), len(bg)
    if mask == FULL:
        return predict_chunked(model, Xq)
    Z = np.tile(bg, (n_q, 1))
    if cols:
        Z[:, cols] = np.repeat(Xq[:, cols], n_bg, axis=0)
    return predict_chunked(model, Z).reshape(n_q, n_bg).mean(axis=1)


def v_recontextualize(factory, Xtr, ytr, Xq, mask):
    """Remove-and-recontextualize (refit on present features). Empty set = training mean."""
    cols = cols_of(mask)
    if not cols:
        return np.full(len(Xq), float(ytr.mean()))
    model = factory()
    model.fit(Xtr[:, cols], ytr)
    return np.asarray(model.predict(Xq[:, cols]), dtype=np.float64)


# ------------------------------------------------------------------ GPU housekeeping
def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def versions():
    import importlib.metadata as md
    out = {}
    for pkg in ["numpy", "torch", "tabpfn", "tabicl", "xgboost", "catboost", "scikit-learn"]:
        try:
            out[pkg] = md.version(pkg)
        except Exception:  # noqa: BLE001
            out[pkg] = None
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        out["gpu"] = None
    return out
