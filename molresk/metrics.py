"""Evaluation metrics and paired bootstrap confidence intervals for MolResK."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Pearson correlation coefficient r over finite entries."""
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    a = a[m] - a[m].mean()
    b = b[m] - b[m].mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 1e-12 else 0.0


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Spearman rank correlation over finite entries."""
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return float("nan")
    res = spearmanr(a[m], b[m]).statistic
    return float(res) if np.isfinite(res) else 0.0


def reg_secondary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute Pearson r, RMSE, MAE, and Spearman rho for 1D regression endpoints."""
    a = np.asarray(y_true, dtype=np.float64).ravel()
    b = np.asarray(y_pred, dtype=np.float64).ravel()
    rmse = float(math.sqrt(mean_squared_error(a, b)))
    mae = float(mean_absolute_error(a, b))
    sp = spearman_rho(a, b)
    return {"pearson_r": pearson_r(a, b), "rmse": rmse, "mae": mae, "spearman_r": sp}


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, obs: np.ndarray | None = None) -> Dict[str, float]:
    """Compute RMSE, MAE, R^2, Pearson r, and Spearman rho across observed targets."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if p.ndim == 1:
        p = p[:, None]
    obs_mask = np.isfinite(y) if obs is None else np.asarray(obs, dtype=bool)

    rmses, maes, r2s, prs, srs = [], [], [], [], []
    for t in range(y.shape[1]):
        m = obs_mask[:, t] & np.isfinite(y[:, t]) & np.isfinite(p[:, t])
        if m.sum() < 2:
            continue
        yt, pt = y[m, t], p[m, t]
        rmses.append(float(math.sqrt(mean_squared_error(yt, pt))))
        maes.append(float(mean_absolute_error(yt, pt)))
        r2s.append(float(r2_score(yt, pt)))
        prs.append(pearson_r(yt, pt))
        srs.append(spearman_rho(yt, pt))
    return {
        "rmse": float(np.mean(rmses)) if rmses else float("nan"),
        "mae": float(np.mean(maes)) if maes else float("nan"),
        "r2": float(np.mean(r2s)) if r2s else float("nan"),
        "pearson_r": float(np.mean(prs)) if prs else float("nan"),
        "spearman_r": float(np.mean(srs)) if srs else float("nan"),
    }


def macro_observed_auc(y_true: np.ndarray, y_prob: np.ndarray, obs_mask: np.ndarray | None = None) -> float:
    """Compute macro ROC-AUC strictly over tasks with observed positive and negative labels."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if p.ndim == 1:
        p = p[:, None]
    m_all = np.isfinite(y) if obs_mask is None else np.asarray(obs_mask, dtype=bool)
    aucs = []
    for t in range(y.shape[1]):
        m = m_all[:, t] & np.isfinite(y[:, t]) & np.isfinite(p[:, t])
        if m.sum() < 2:
            continue
        yt = y[m, t]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(float(roc_auc_score(yt, p[m, t])))
    return float(np.mean(aucs)) if aucs else float("nan")


def pooled_fillzero_auc(y_true: np.ndarray, y_prob: np.ndarray, obs: np.ndarray | None = None) -> float:
    """Historical Survey Table 4 pooled/fill-zero ROC-AUC (protocol-matched reference only)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if obs is not None:
        y = np.where(np.asarray(obs, dtype=bool), y, 0.0)
    yf = (y.ravel() > 0.5).astype(np.int32)
    pf = p.ravel()
    if (yf == 1).any() and (yf == 0).any():
        return float(roc_auc_score(yf, pf))
    return float("nan")


def paired_bootstrap_reg(
    y_true: np.ndarray,
    pred_new: np.ndarray,
    pred_base: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261116,
) -> Dict[str, object]:
    """Paired bootstrap 95% confidence interval for Pearson r difference."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    s_base = pearson_r(y_true, pred_base)
    s_new = pearson_r(y_true, pred_new)
    ix = rng.randint(0, n, size=(n_boot, n))
    diffs = np.array([pearson_r(y_true[i], pred_new[i]) - pearson_r(y_true[i], pred_base[i]) for i in ix])
    diffs = diffs[np.isfinite(diffs)]
    return {
        "base": round(s_base, 6),
        "new": round(s_new, 6),
        "delta": round(float(s_new - s_base), 6),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 6), round(float(np.percentile(diffs, 97.5)), 6)],
    }


def paired_bootstrap_cls(
    y_true: np.ndarray,
    obs_mask: np.ndarray,
    prob_new: np.ndarray,
    prob_base: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261116,
) -> Dict[str, object]:
    """Paired bootstrap 95% confidence interval for macro observed ROC-AUC difference."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    s_base = macro_observed_auc(y_true, prob_base, obs_mask)
    s_new = macro_observed_auc(y_true, prob_new, obs_mask)
    diffs = []
    for _ in range(n_boot):
        i = rng.randint(0, n, size=n)
        b0 = macro_observed_auc(y_true[i], prob_base[i], obs_mask[i])
        b1 = macro_observed_auc(y_true[i], prob_new[i], obs_mask[i])
        if np.isfinite(b0) and np.isfinite(b1):
            diffs.append(b1 - b0)
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    return {
        "base": round(s_base, 6),
        "new": round(s_new, 6),
        "delta": round(float(s_new - s_base), 6),
        "ci95": [round(float(np.percentile(diffs_arr, 2.5)), 6), round(float(np.percentile(diffs_arr, 97.5)), 6)],
    }
