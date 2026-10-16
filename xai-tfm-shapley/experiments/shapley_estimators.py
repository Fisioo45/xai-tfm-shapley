"""
Shapley value estimators that share ONE coalition set across all explained instances.

Every function works on coalition masks as integers (bit j = feature j present) and a
value matrix: values[k] = v(mask_k) for every explained instance (shape: n_instances).
Sharing coalitions across instances is what keeps foundation-model runs affordable:
each coalition costs one model call, whatever the number of instances.
"""
import math

import numpy as np


# ------------------------------------------------------------------ helpers
def popcount(m):
    return bin(int(m)).count("1")


def mask_matrix(masks, d):
    """(K,) int masks -> (K, d) 0/1 float matrix."""
    masks = np.asarray(masks, dtype=np.int64)
    return ((masks[:, None] >> np.arange(d)) & 1).astype(np.float64)


def kernel_size_weights(d):
    """Shapley-kernel mass per coalition size s = 1..d-1 (sums to 1)."""
    w = np.array([0.0] + [(d - 1) / (s * (d - s)) for s in range(1, d)])
    return w / w.sum()


# ------------------------------------------------------------------ exact
def exact_shapley(value_of, d):
    """value_of: dict mask -> (n,) values, containing all 2^d masks."""
    fact = [math.factorial(k) for k in range(d + 1)]
    n = len(value_of[0])
    phi = np.zeros((n, d))
    for i in range(d):
        bit = 1 << i
        for S in range(1 << d):
            if S & bit:
                continue
            s = popcount(S)
            phi[:, i] += fact[s] * fact[d - s - 1] / fact[d] * (value_of[S | bit] - value_of[S])
    return phi


# ------------------------------------------------------------------ coalition plans
def plan_kernel_hybrid(d, budget, seed):
    """
    KernelSHAP coalition plan in the style of the shap library (Lundberg & Lee, 2017):
    coalition sizes are enumerated completely from the outside in (1 and d-1, then 2 and
    d-2, ...) while the budget allows; the remaining budget is spent on paired samples
    (S and its complement) from the not-yet-enumerated sizes, drawn by kernel weight.

    Returns (unique_masks, weights): weights are the least-squares weights of each mask.
    """
    rng = np.random.default_rng(seed)
    size_w = kernel_size_weights(d)
    full = (1 << d) - 1
    by_size = {s: [m for m in range(1, full) if popcount(m) == s] for s in range(1, d)}

    weights, left = {}, budget
    enumerated = set()
    lo, hi = 1, d - 1
    while lo <= hi:
        sizes = [lo] if lo == hi else [lo, hi]
        need = sum(len(by_size[s]) for s in sizes)
        if need > left:
            break
        for s in sizes:
            for m in by_size[s]:
                weights[m] = size_w[s] / len(by_size[s])
            enumerated.add(s)
        left -= need
        lo, hi = lo + 1, hi - 1

    rest = [s for s in range(1, d) if s not in enumerated]
    if rest and left >= 2:
        rest_mass = size_w[rest].sum()
        p = size_w[rest] / rest_mass
        counts, picked = {}, set()
        draws = 0
        while len(picked) < left - 1 and draws < 100 * budget:
            s = rng.choice(rest, p=p)
            m = int(sum(1 << j for j in rng.choice(d, size=s, replace=False)))
            for mm in (m, full ^ m):              # paired sampling
                counts[mm] = counts.get(mm, 0) + 1
                picked.add(mm)
            draws += 1
        total = sum(counts.values())
        for m, c in counts.items():
            weights[m] = rest_mass * c / total
    masks = np.array(sorted(weights), dtype=np.int64)
    return masks, np.array([weights[m] for m in masks])


def plan_permutation(d, budget, seed):
    """Antithetic permutation sampling: each permutation and its reverse. Returns the
    unique interior coalitions needed and the list of permutations used."""
    rng = np.random.default_rng(seed)
    full = (1 << d) - 1
    needed, perms = set(), []
    while True:
        p = rng.permutation(d)
        new = set()
        for perm in (p, p[::-1]):
            m = 0
            for j in perm[:-1]:
                m |= 1 << int(j)
                new.add(m)
        if len(needed | new) > budget and perms:
            break
        needed |= new
        perms += [p, p[::-1]]
        if len(needed) >= budget:
            break
    needed.discard(0)
    needed.discard(full)
    return np.array(sorted(needed), dtype=np.int64), perms


# ------------------------------------------------------------------ estimators
def kernel_estimate(value_of, masks, weights, d):
    """Constrained weighted least squares (efficiency enforced exactly)."""
    full = (1 << d) - 1
    v0, v1 = value_of[0], value_of[full]
    Z = mask_matrix(masks, d)                                  # (K, d)
    Y = np.stack([value_of[int(m)] for m in masks]) - v0       # (K, n)
    A = (Z * weights[:, None]).T @ Z                           # (d, d)
    b = (Z * weights[:, None]).T @ Y                           # (d, n)
    Ainv = np.linalg.pinv(A)
    ones = np.ones(d)
    Ainv_b, Ainv_1 = Ainv @ b, Ainv @ ones
    lam = (ones @ Ainv_b - (v1 - v0)) / (ones @ Ainv_1)        # (n,)
    return (Ainv_b - np.outer(Ainv_1, lam)).T                  # (n, d)


def permutation_estimate(value_of, perms, d):
    n = len(value_of[0])
    phi = np.zeros((n, d))
    for perm in perms:
        m = 0
        for j in perm:
            new = m | (1 << int(j))
            phi[:, int(j)] += value_of[new] - value_of[m]
            m = new
    return phi / len(perms)
