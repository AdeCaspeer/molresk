"""
Leak-free OOF + validation composite scoring and conservative fallback selection
rules for MolResK.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from .metrics import macro_observed_auc, pearson_r

MU_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)
ETA_GRID: Tuple[float, ...] = (0.0, 0.05, 0.15, 0.3, 0.6)
R_GRID: Tuple[int, ...] = (8, 16, -1)  # -1 denotes full-rank r = inf (Q_inf = I)
LAMBDA_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 50.0)
C_GRID: Tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
RHO_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
DELTA_OOF: float = 1e-3
DELTA_DIMENSION: float = 0.0


def compute_oof_and_val_score_cls(
    folds: List[Tuple[np.ndarray, np.ndarray]],
    fold_val_probs: List[np.ndarray],
    fold_hold_probs: List[np.ndarray],
    y_tr: np.ndarray,
    obs_tr: np.ndarray,
    y_val: np.ndarray,
    obs_val: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Classification composite selection score:
      - M_OOF: within each task, valid folds are weighted by positive-negative pair count
               w_{k,t} = n_{k,t}^+ * n_{k,t}^-, then macro-averaged across tasks.
      - M_val: macro observed ROC-AUC of the equal-weight ensemble of fold models on D_val.
      - S_cls = alpha * M_val + (1 - alpha) * M_OOF,  alpha = n_val / (n_val + n_train).
    """
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
        obs_tr = obs_tr[:, None]
        y_val = y_val[:, None]
        obs_val = obs_val[:, None]
    n_tasks = y_tr.shape[1]
    task_oof_aucs = []
    for t in range(n_tasks):
        num = 0.0
        den = 0.0
        for (_, v_f), p_f in zip(folds, fold_val_probs):
            m = obs_tr[v_f, t].astype(bool)
            if m.sum() < 2:
                continue
            yt = y_tr[v_f[m], t]
            n_pos = int((yt == 1).sum())
            n_neg = int((yt == 0).sum())
            if n_pos >= 1 and n_neg >= 1:
                w_pair = float(n_pos * n_neg)
                num += w_pair * float(roc_auc_score(yt, p_f[m, t]))
                den += w_pair
        if den > 0:
            task_oof_aucs.append(num / den)
    metric_oof = float(np.mean(task_oof_aucs)) if task_oof_aucs else 0.5
    ens_val = np.mean(np.stack(fold_hold_probs, axis=0), axis=0)
    metric_val = macro_observed_auc(y_val, ens_val, obs_val)
    alpha_val = float(len(y_val)) / float(len(y_val) + len(y_tr))
    comb = alpha_val * metric_val + (1.0 - alpha_val) * metric_oof
    return comb, metric_oof, metric_val


def compute_oof_and_val_score_reg(
    folds: List[Tuple[np.ndarray, np.ndarray]],
    fold_val_preds: List[np.ndarray],
    fold_hold_preds: List[np.ndarray],
    y_tr: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Regression composite selection score:
      - M_OOF: holdout-block-size-weighted Pearson r across forward-chaining / scaffold folds.
      - M_val: Pearson r of the prefix-size-weighted fold-model ensemble on D_val.
      - S_reg = 0.5 * M_val + 0.5 * M_OOF.
    """
    y_tr_1d = y_tr.reshape(-1)
    y_val_1d = y_val.reshape(-1)
    v_sizes = np.array([len(v_f) for _, v_f in folds], dtype=np.float64)
    a_sizes = np.array([len(a_f) for a_f, _ in folds], dtype=np.float64)
    oof_rs = np.array([pearson_r(y_tr_1d[v_f], p_f.reshape(-1)) for (_, v_f), p_f in zip(folds, fold_val_preds)])
    metric_oof = float(np.sum(v_sizes * oof_rs) / np.sum(v_sizes))
    w_a = a_sizes / np.sum(a_sizes)
    ens_val = sum(w * p_h.reshape(-1) for w, p_h in zip(w_a, fold_hold_preds))
    metric_val = pearson_r(y_val_1d, ens_val)
    comb = 0.5 * metric_val + 0.5 * metric_oof
    return comb, metric_oof, metric_val


def select_residual_profile(
    profiled: Dict,
    base_score: float,
    eta_candidates: Tuple[float, ...],
    delta_activation: float = DELTA_OOF,
    delta_dimension: float = DELTA_DIMENSION,
):
    """Separate positive-kernel activation from dimension preference.

    Each value starts with its validation selection score; remaining fields are
    opaque, so the fixed-lambda and lambda-profiled benchmark share this policy.
    Activation compares the best positive score to the classical score ONCE.
    Dimension preference may only select a candidate that still clears activation
    and lies within delta_dimension of the best positive score. Full rank needs no
    supervised projection, followed by smaller finite ranks; smaller eta breaks
    exact ties. With delta_dimension=0, the maximum score wins.
    """
    if not np.isfinite(base_score) or any(not np.isfinite(x) or x < 0 for x in (delta_activation, delta_dimension)):
        raise ValueError("Scores must be finite and selection margins nonnegative")
    def preference(key):
        eta, rank = key
        return (0 if rank == -1 else 1, rank if rank > 0 else 0, eta)
    valid = sorted([key for key, value in profiled.items()
                    if key[0] in eta_candidates and key[0] > 0 and np.isfinite(value[0])], key=preference)
    if not valid:
        raise ValueError("No finite positive-residual candidate score")
    top = max(valid, key=lambda key: float(profiled[key][0]))
    best_score = float(profiled[top][0])
    floor = float(base_score) + float(delta_activation)
    if best_score < floor - 1e-12:
        return None, top
    eligible = [key for key in valid if float(profiled[key][0]) >= floor - 1e-12
                and float(profiled[key][0]) >= best_score - float(delta_dimension) - 1e-12]
    return min(eligible, key=preference), top


def select_molresk_regime(
    profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float]],
    s0: float,
    mu0: float,
    c0: float,
    oof0: float,
    val0: float,
    eta_candidates: Tuple[float, ...] = (0.05, 0.15, 0.3, 0.6),
    delta_oof: float = DELTA_OOF,
    delta_dimension: float = DELTA_DIMENSION,
) -> Tuple[float, float, float, int, float, float, float, str]:
    """
    delta_oof is the activation margin (retained name for API compatibility).
    delta_dimension independently controls dimension preference. At its default
    zero value, choose the highest-scoring positive candidate if it clears the
    classical activation margin; no second activation-sized margin is applied.
    """
    selected, _ = select_residual_profile(profiled, s0, eta_candidates, delta_oof, delta_dimension)
    if selected is None:
        return (mu0, c0, 0.0, -1, s0, oof0, val0, "classical_fallback")
    eta, rank = selected
    score, mu, C, oof, val = profiled[selected]
    return (mu, C, eta, rank, score, oof, val, "full_rank_fm" if rank == -1 else "finite_krylov")
