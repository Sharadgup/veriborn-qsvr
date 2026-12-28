"""Conference-grade metrics & statistical tests (Kappa, F1, AUROC, FPR95, AURC, ECE, Cliff's delta, Holm, Friedman)."""

from __future__ import annotations

import math
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare


def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n = len(y_true)
    if n == 0:
        return 0.0
    po = float(np.mean(y_true == y_pred))
    classes = np.union1d(y_true, y_pred)
    pe = sum(float(np.mean(y_true == c) * np.mean(y_pred == c)) for c in classes)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    classes = np.union1d(y_true, y_pred)
    f1s = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def auroc_and_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> tuple[float, float]:
    """Exact AUROC (higher score = ID) and FPR@95%TPR (lower is better)."""
    id_s = np.asarray(id_scores, dtype=np.float64)
    ood_s = np.asarray(ood_scores, dtype=np.float64)
    # Exact Mann-Whitney U AUROC (handles ties as 0.5)
    gt = np.sum(id_s[:, None] > ood_s[None, :])
    eq = np.sum(id_s[:, None] == ood_s[None, :])
    auroc = float((gt + 0.5 * eq) / (len(id_s) * len(ood_s)))
    # Threshold at 5th percentile of ID scores -> 95% TPR on ID
    thresh = float(np.quantile(id_s, 0.05))
    fpr95 = float(np.mean(ood_s >= thresh))
    return auroc, fpr95


def aurc_and_eaurc(confidences: np.ndarray, errors: np.ndarray) -> tuple[float, float]:
    """Exact empirical AURC and Excess-AURC (Geifman et al., ICLR 2019)."""
    conf = np.asarray(confidences, dtype=np.float64)
    err = np.asarray(errors, dtype=np.float64)
    n = len(err)
    order = np.argsort(-conf, kind="mergesort")
    sorted_err = err[order]
    cum_err = np.cumsum(sorted_err)
    coverages = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_err / coverages
    aurc = float(np.mean(risks))

    # Optimal hindsight AURC
    r_hat = float(np.mean(err))
    if r_hat <= 0.0:
        opt_aurc = 0.0
    elif r_hat >= 1.0:
        opt_aurc = 1.0
    else:
        opt_aurc = float(r_hat + (1.0 - r_hat) * math.log(1.0 - r_hat))
    return aurc, max(0.0, aurc - opt_aurc)


def expected_calibration_error(confidences: np.ndarray, corrects: np.ndarray, n_bins: int = 15) -> float:
    """Equal-width ECE (Guo et al., ICML 2017) with M=15 bins."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(corrects, dtype=np.float64)
    n = len(conf)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def mean_ci95(values: list[float] | np.ndarray) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return mean, 0.0
    se = float(np.std(arr, ddof=1) / math.sqrt(len(arr)))
    return mean, 1.96 * se


def cliffs_delta(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    """Non-parametric effect size Cliff's delta in [-1, 1]."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    gt = np.sum(ax[:, None] > ay[None, :])
    lt = np.sum(ax[:, None] < ay[None, :])
    return float((gt - lt) / (len(ax) * len(ay)))


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni adjusted p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def safe_wilcoxon(x: list[float], y: list[float]) -> float:
    diff = np.asarray(x) - np.asarray(y)
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    return float(wilcoxon(x, y).pvalue)


def safe_friedman(groups: list[list[float]]) -> tuple[float, float]:
    stat, p = friedmanchisquare(*groups)
    return float(stat), float(p)
