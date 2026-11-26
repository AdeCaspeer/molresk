"""
Positive-definite task-correlation estimators and Higham elliptope projection
for optional Kronecker multi-task coupling in MolResK.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .metrics import pearson_r


def higham_psd_correlation(
    R_in: np.ndarray,
    max_iter: int = 50,
    eig_floor: float = 1e-4,
) -> np.ndarray:
    """
    Higham alternating projections onto the unit-diagonal correlation elliptope,
    followed by eigenvalue clipping (>= eig_floor) and unit-diagonal congruence rescaling.
    Preserves strict positive definiteness (C_PSD > 0) with exact unit diagonal.
    """
    X = 0.5 * (R_in + R_in.T).astype(np.float64)
    np.fill_diagonal(X, 1.0)
    delta_S = np.zeros_like(X)
    for _ in range(max_iter):
        R_k = X - delta_S
        vals, vecs = np.linalg.eigh(0.5 * (R_k + R_k.T))
        X_psd = vecs @ np.diag(np.clip(vals, eig_floor, None)) @ vecs.T
        delta_S = X_psd - R_k
        X = X_psd.copy()
        np.fill_diagonal(X, 1.0)
    vals, vecs = np.linalg.eigh(0.5 * (X + X.T))
    X = vecs @ np.diag(np.clip(vals, eig_floor, None)) @ vecs.T
    d = np.sqrt(np.clip(np.diag(X), 1e-12, None))
    X = X / (d[:, None] * d[None, :])
    np.fill_diagonal(X, 1.0)
    return X


def standardize_oof_columns(pred_mat: np.ndarray) -> np.ndarray:
    """Z-score standardize each task's OOF prediction column over the current fitting set."""
    out = np.zeros_like(pred_mat, dtype=np.float64)
    for t in range(pred_mat.shape[1]):
        col = pred_mat[:, t]
        sd = float(col.std())
        out[:, t] = (col - float(col.mean())) / sd if sd > 1e-12 else 0.0
    return out


def build_oof_signed_higham_corr(oof_preds: np.ndarray) -> np.ndarray:
    """
    Primary MolResK multi-task coupling estimator (JCTC M3):
    Signed Pearson correlation across single-task standardized OOF predictions projected via Higham.
    """
    n_tasks = oof_preds.shape[1]
    R = np.eye(n_tasks, dtype=np.float64)
    for p in range(n_tasks):
        for q in range(p + 1, n_tasks):
            r = pearson_r(oof_preds[:, p], oof_preds[:, q])
            R[p, q] = R[q, p] = r if np.isfinite(r) else 0.0
    return higham_psd_correlation(R)


def build_label_corr_psd(
    y_anc: np.ndarray,
    obs_anc: np.ndarray,
    shrink: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Comparison baseline: observed training label correlation shrunk by shrink*I + Higham."""
    n_tasks = y_anc.shape[1]
    R = np.eye(n_tasks, dtype=np.float64)
    N_ov = np.zeros((n_tasks, n_tasks), dtype=np.int64)
    for p in range(n_tasks):
        for q in range(p + 1, n_tasks):
            m = obs_anc[:, p].astype(bool) & obs_anc[:, q].astype(bool)
            n = int(m.sum())
            N_ov[p, q] = N_ov[q, p] = n
            if n >= 8:
                r = pearson_r(y_anc[m, p], y_anc[m, q])
                R[p, q] = R[q, p] = r if np.isfinite(r) else 0.0
    return higham_psd_correlation((1.0 - shrink) * R + shrink * np.eye(n_tasks)), N_ov


def build_oof_residual_higham_corr(
    y_anc: np.ndarray,
    oof_preds: np.ndarray,
    obs_anc: np.ndarray,
    shrink: float = 0.1,
) -> np.ndarray:
    """Attribution comparison variant: jointly observed OOF residual correlation + Higham."""
    n_tasks = y_anc.shape[1]
    R = np.eye(n_tasks, dtype=np.float64)
    res = y_anc.astype(np.float64) - oof_preds.astype(np.float64)
    for p in range(n_tasks):
        for q in range(p + 1, n_tasks):
            m = obs_anc[:, p].astype(bool) & obs_anc[:, q].astype(bool) & np.isfinite(res[:, p]) & np.isfinite(res[:, q])
            if int(m.sum()) >= 8:
                r = pearson_r(res[m, p], res[m, q])
                R[p, q] = R[q, p] = r if np.isfinite(r) else 0.0
    return higham_psd_correlation((1.0 - shrink) * R + shrink * np.eye(n_tasks))
