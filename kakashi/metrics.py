"""Metrics and statistics used across RQ1-RQ4 (Sec. 4)."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------- detection
def auprc(y, s) -> float:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y)
    return float("nan") if y.min() == y.max() else float(average_precision_score(y, s))


def auroc(y, s) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    return float("nan") if y.min() == y.max() else float(roc_auc_score(y, s))


def f1_at(y, s, tau: float = 0.5) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(np.asarray(y), (np.asarray(s) >= tau).astype(int), zero_division=0))


def tune_threshold(y, s) -> float:
    """tau* maximising F1 on the dev slice."""
    y, s = np.asarray(y), np.asarray(s)
    if y.min() == y.max():
        return 0.5
    cands = np.unique(np.concatenate([s, [0.5]]))
    if len(cands) > 400:
        cands = np.quantile(s, np.linspace(0, 1, 400))
    best = max(cands, key=lambda t: (f1_at(y, s, t), -abs(t - 0.5)))
    return float(best)


def fpr_at_recall(y, s, recall: float = 0.95) -> float:
    from sklearn.metrics import roc_curve
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    return float(fpr[np.searchsorted(tpr, recall)])


def collapse_rate(template_ids, s, tau: float = 0.5, frac: float = 0.95, min_count: int = 3) -> float:
    """Fraction of templates (with >= min_count lines) for which >frac of predictions
    fall in one class. Also reported at the dataset level as ``global_collapse``."""
    t = np.asarray(template_ids)
    p = (np.asarray(s) >= tau).astype(int)
    tot, col = 0, 0
    for tid in np.unique(t):
        m = t == tid
        if m.sum() < min_count:
            continue
        tot += 1
        col += max(p[m].mean(), 1 - p[m].mean()) > frac
    return float(col / tot) if tot else float("nan")


def global_collapse(s, tau: float = 0.5, frac: float = 0.95) -> bool:
    p = (np.asarray(s) >= tau).mean()
    return bool(max(p, 1 - p) > frac)


# ----------------------------------------------------------------------------- calibration
def ece(y, p, n_bins: int = 15) -> float:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reliability_curve(y, p, n_bins: int = 15):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append((b, float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return rows


def brier(y, p) -> float:
    return float(np.mean((np.clip(np.asarray(p, float), 0, 1) - np.asarray(y, float)) ** 2))


# ----------------------------------------------------------------------------- ranking
def ndcg_at_k(y, s, k: int = 20, n_tiebreaks: int = 50, seed: int = 0) -> float:
    """nDCG@k. Ties in ``s`` are broken at random and the result averaged, so a
    constant scorer gets the expected (chance) value, not the input order's."""
    y, s = np.asarray(y, float), np.asarray(s, float)
    ideal = np.sort(y)[::-1][:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    idcg = float((ideal * disc[:len(ideal)]).sum())
    if idcg <= 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_tiebreaks if len(np.unique(s)) < len(s) else 1):
        order = np.lexsort((rng.random(len(s)), -s))[:k]
        vals.append(float((y[order] * disc[:len(order)]).sum()) / idcg)
    return float(np.mean(vals))


# ----------------------------------------------------------------------------- agreement
def fleiss_kappa(ratings: np.ndarray) -> float:
    """ratings: [n_items, n_runs] of categorical labels."""
    r = np.asarray(ratings)
    cats = np.unique(r)
    n, m = r.shape
    if len(cats) == 1:
        return 1.0
    counts = np.stack([(r == c).sum(1) for c in cats], 1).astype(float)
    p_j = counts.sum(0) / (n * m)
    P_i = ((counts ** 2).sum(1) - m) / (m * (m - 1))
    Pbar, Pe = P_i.mean(), (p_j ** 2).sum()
    return float((Pbar - Pe) / (1 - Pe)) if Pe < 1 else 1.0


def cohen_kappa(a, b) -> float:
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


# ----------------------------------------------------------------------------- statistics
def bootstrap_ci(fn: Callable, *arrays, n: int = 1000, alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a) for a in arrays]
    N = len(arrays[0])
    vals = []
    for _ in range(n):
        idx = rng.integers(0, N, N)
        v = fn(*[a[idx] for a in arrays])
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def wilson_ci(k: int, n: int, alpha: float = 0.05):
    if n == 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0, c - h)), float(min(1, c + h))


def mcnemar(y, pred_a, pred_b) -> tuple[float, float]:
    """Exact (binomial) McNemar test on paired correctness. Returns (b, p)."""
    y = np.asarray(y)
    ca, cb = np.asarray(pred_a) == y, np.asarray(pred_b) == y
    b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
    if b + c == 0:
        return 0.0, 1.0
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return float(b - c), float(p)


def wilcoxon(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 2 or np.allclose(a[m], b[m]):
        return float("nan")
    return float(stats.wilcoxon(a[m], b[m]).pvalue)


def holm(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    q = p[ok][idx]
    m = len(q)
    adj = np.maximum.accumulate((m - np.arange(m)) * q)
    res = np.empty(m)
    res[idx] = np.minimum(adj, 1)
    out[ok] = res
    return out.tolist()


def paired_bootstrap_diff(fn: Callable, y, s_a, s_b, n: int = 1000, alpha: float = 0.05, seed: int = 0,
                          stratified: bool = True):
    """Algorithm 5 (alg:paired), CI part. Paired (same resampled items for both scorers), class-stratified bootstrap of
    fn(y, s_a) - fn(y, s_b). Returns (observed diff, lo, hi, two-sided p), where p is the
    bootstrap p-value 2*min(P(diff<=0), P(diff>=0))."""
    y, s_a, s_b = np.asarray(y), np.asarray(s_a, float), np.asarray(s_b, float)
    rng = np.random.default_rng(seed)
    obs = fn(y, s_a) - fn(y, s_b)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = []
    for _ in range(n):
        if stratified:
            idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        else:
            idx = rng.integers(0, len(y), len(y))
        v = fn(y[idx], s_a[idx]) - fn(y[idx], s_b[idx])
        if not np.isnan(v):
            d.append(v)
    d = np.array(d)
    if not len(d):
        return float(obs), float("nan"), float("nan"), float("nan")
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return float(obs), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)), float(p)


def paired_permutation_test(fn: Callable, y, s_a, s_b, n: int = 1000, seed: int = 0) -> float:
    """Algorithm 5 (alg:paired), test part. Two-sided paired permutation test for fn(y, s_a) - fn(y, s_b): under H0 the two
    scorers are exchangeable on each item, so their scores are swapped item-wise at random.
    Scores are rank-normalised first so that differently scaled scorers can be swapped."""
    from scipy.stats import rankdata
    y = np.asarray(y)
    a = rankdata(s_a) / len(s_a)
    b = rankdata(s_b) / len(s_b)
    rng = np.random.default_rng(seed)
    obs = abs(fn(y, a) - fn(y, b))
    cnt = 0
    for _ in range(n):
        sw = rng.random(len(y)) < 0.5
        pa, pb = np.where(sw, b, a), np.where(sw, a, b)
        cnt += abs(fn(y, pa) - fn(y, pb)) >= obs - 1e-12
    return float((cnt + 1) / (n + 1))


def ece_equal_mass(y, p, n_bins: int = 15) -> float:
    """ECE with equal-mass (quantile) bins, a check on the equal-width estimate."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    order = np.argsort(p, kind="stable")
    e = 0.0
    for chunk in np.array_split(order, n_bins):
        if len(chunk):
            e += len(chunk) / len(p) * abs(y[chunk].mean() - p[chunk].mean())
    return float(e)
