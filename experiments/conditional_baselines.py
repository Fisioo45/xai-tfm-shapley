"""
Existing estimators of CONDITIONAL (observational) Shapley values, used as baselines for
remove-and-recontextualize (RaR) in E6. All of them keep one fitted model f and change how absent
features are handled; RaR instead refits the model on the present features.

  gauss   Gaussian conditional sampling (Aas et al., 2021): absent features are drawn from the
          multivariate normal fitted to the training context, conditional on the present ones.
  emp     Empirical conditional (Aas et al., 2021): absent features are taken from the K training rows
          closest to the instance on the present features (scaled Mahalanobis distance), weighted by a
          Gaussian kernel with bandwidth sigma = 0.1.
  sur     Surrogate model (Frye et al., 2021; Covert et al., 2021): one gradient-boosting model is
          trained on the training context with random feature subsets masked (NaN) to predict f(x);
          v(S; x) is its prediction with the absent features masked.
  tree    Path-dependent TreeSHAP for the GBDTs (Lundberg et al., 2020), the default "observational"
          option of tree explainers. It returns attributions directly, not a value function.

Every value function returns v(S; x) for all explained instances, like common.v_imputation, so the
same coalition plan and the same KernelSHAP estimator are used for every method.
"""
import numpy as np

from common import predict_chunked


def cols_of(mask, d):
    return [j for j in range(d) if mask >> j & 1]


def _cov(X, ridge):
    S = np.atleast_2d(np.cov(X, rowvar=False))
    return S + ridge * max(float(np.mean(np.diag(S))), 1e-12) * np.eye(len(S))


def _sqrt_psd(A):
    w, V = np.linalg.eigh((A + A.T) / 2)
    return V * np.sqrt(np.clip(w, 0, None))


# ------------------------------------------------------------------ Gaussian conditional
class GaussianConditional:
    def __init__(self, Xtr, ridge=1e-6):
        X = np.asarray(Xtr, dtype=np.float64)
        self.d = X.shape[1]
        self.mu, self.S = X.mean(0), _cov(X, ridge)

    def samples(self, Xq, mask, K, seed):
        """(n_q * K, d) rows: present features from Xq, absent ones drawn from p(x_A | x_S).
        The same K standard-normal draws are used for every instance (common random numbers)."""
        d, Xq = self.d, np.asarray(Xq, dtype=np.float64)
        S, A = cols_of(mask, d), [j for j in range(d) if not mask >> j & 1]
        mean = np.tile(self.mu[A], (len(Xq), 1))
        cov = self.S[np.ix_(A, A)]
        if S:
            B = np.linalg.solve(self.S[np.ix_(S, S)], self.S[np.ix_(S, A)]).T   # (|A|, |S|)
            mean = mean + (Xq[:, S] - self.mu[S]) @ B.T
            cov = cov - B @ self.S[np.ix_(S, A)]
        eps = np.random.default_rng(seed).standard_normal((K, len(A))) @ _sqrt_psd(cov).T
        Z = np.empty((len(Xq) * K, d))
        Z[:, A] = np.repeat(mean, K, axis=0) + np.tile(eps, (len(Xq), 1))
        Z[:, S] = np.repeat(Xq[:, S], K, axis=0)
        return Z.astype(np.float32)


def v_gaussian(model, Xq, gc, mask, K, seed, base):
    full = (1 << gc.d) - 1
    if mask == full:
        return predict_chunked(model, Xq)
    if mask == 0:
        return np.full(len(Xq), base)
    pred = predict_chunked(model, gc.samples(Xq, mask, K, seed + mask))
    return pred.reshape(len(Xq), K).mean(axis=1)


# ------------------------------------------------------------------ empirical conditional
class EmpiricalConditional:
    def __init__(self, Xtr, sigma=0.1, ridge=1e-6):
        self.X = np.asarray(Xtr, dtype=np.float64)
        self.d, self.sigma = self.X.shape[1], sigma
        self.S = _cov(self.X, ridge)

    def neighbours(self, Xq, mask, K):
        """Indices (n_q, K) of the K closest training rows on the present features, and their
        normalised kernel weights."""
        S = cols_of(mask, self.d)
        P = np.linalg.pinv(self.S[np.ix_(S, S)])
        diff = np.asarray(Xq, dtype=np.float64)[:, None, S] - self.X[None, :, S]   # (q, n, |S|)
        D2 = np.einsum("qns,st,qnt->qn", diff, P, diff) / len(S)
        idx = np.argpartition(D2, K - 1, axis=1)[:, :K]
        d2 = np.take_along_axis(D2, idx, axis=1)
        w = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * self.sigma ** 2))
        return idx, w / w.sum(1, keepdims=True)


def v_empirical(model, Xq, ec, mask, K, base):
    full = (1 << ec.d) - 1
    if mask == full:
        return predict_chunked(model, Xq)
    if mask == 0:
        return np.full(len(Xq), base)
    idx, w = ec.neighbours(Xq, mask, K)
    S = cols_of(mask, ec.d)
    Z = ec.X[idx.ravel()].copy()
    Z[:, S] = np.repeat(np.asarray(Xq, dtype=np.float64)[:, S], K, axis=0)
    pred = predict_chunked(model, Z.astype(np.float32)).reshape(len(Xq), K)
    return (pred * w).sum(axis=1)


# ------------------------------------------------------------------ surrogate
class MaskedSurrogate:
    """Gradient boosting trained on masked copies of the training context to predict f(x).
    Subset sizes follow the Shapley kernel; 10% of rows are unmasked and 10% fully masked."""

    def __init__(self, Xtr, ftr, copies=20, seed=0):
        from sklearn.ensemble import HistGradientBoostingRegressor
        X = np.asarray(Xtr, dtype=np.float64)
        n, d = X.shape
        self.d = d
        rng = np.random.default_rng(seed)
        size_p = np.array([(d - 1) / (s * (d - s)) for s in range(1, d)])
        size_p = 0.8 * size_p / size_p.sum()
        sizes = rng.choice(np.arange(d + 1), size=n * copies, p=np.r_[0.1, size_p, 0.1])
        present = rng.random((n * copies, d)).argsort(axis=1) < sizes[:, None]
        Xa = np.tile(X, (copies, 1))
        Xa[~present] = np.nan
        self.model = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, early_stopping=True,
                                                   validation_fraction=0.1, n_iter_no_change=20,
                                                   random_state=seed)
        self.model.fit(Xa, np.tile(np.asarray(ftr, dtype=np.float64), copies))

    def value(self, Xq, mask):
        Z = np.asarray(Xq, dtype=np.float64).copy()
        Z[:, [j for j in range(self.d) if not mask >> j & 1]] = np.nan
        return self.model.predict(Z)


# ------------------------------------------------------------------ path-dependent TreeSHAP
def tree_shap_path(model, Xq):
    """Path-dependent TreeSHAP of a fitted XGBoost or CatBoost model (raw output: the regression value,
    or the log-odds for classifiers). Accepts the Proba wrapper of run_e4."""
    m = getattr(model, "model", model)
    X = np.asarray(Xq, dtype=np.float32)
    if type(m).__module__.startswith("xgboost"):
        import xgboost
        return m.get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)[:, :-1]
    from catboost import Pool
    return np.asarray(m.get_feature_importance(Pool(X), type="ShapValues"))[:, :-1]
