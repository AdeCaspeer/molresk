"""
Descriptor-conditioned ridge residualization and task-permutation-invariant
SIMPLS orthonormal subspace projection for MolResK.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple, Union

import numpy as np


def fit_descriptor_residualizer(
    P_all: np.ndarray,
    U_all: np.ndarray,
    anchor_idx: np.ndarray,
    ridge_scale: float = 1e-2,
    return_diagnostics: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, object]]]:
    """
    Closed-form descriptor-conditioned ridge residualization of frozen embeddings U
    against standardized physicochemical descriptors P strictly on anchor set A:
        Theta_lambda = (P_{c,A}^T P_{c,A} + lambda * |A| * I_{d_p})^{-1} P_{c,A}^T U_{c,A}
        R_lambda(x)  = (u(x) - u_bar_A) - (p(x) - p_bar_A) Theta_lambda

    Properties:
      - Finite ridge_scale > 0 satisfies the exact shrinkage identity
        P_{c,A}^T R_{lambda,A} = lambda * |A| * Theta_lambda (continuous shrinkage, not hard OLS projection).
      - ridge_scale -> +inf (or math.isinf) yields Theta_inf = 0 and R_inf = U - u_bar_A (Raw-FM limit).
      - Does NOT normalize rows to the unit sphere, preserving residual norms for Euclidean Gaussian kernels.
    """
    P64 = np.asarray(P_all, dtype=np.float64)
    U64 = np.asarray(U_all, dtype=np.float64)
    P_anc = P64[anchor_idx]
    U_anc = U64[anchor_idx]
    p_mean = P_anc.mean(axis=0, keepdims=True)
    u_mean = U_anc.mean(axis=0, keepdims=True)
    Pc = P_anc - p_mean
    Uc = U_anc - u_mean
    n_a, d_p = Pc.shape

    if math.isinf(ridge_scale) or ridge_scale >= 1e12:
        theta_p = np.zeros((d_p, U64.shape[1]), dtype=np.float64)
        U_res_all = U64 - u_mean
        r2_collinear = 0.0
        ident_err = 0.0
    else:
        lam_eff = float(ridge_scale) * float(n_a)
        reg = lam_eff * np.eye(d_p, dtype=np.float64)
        theta_p = np.linalg.solve(Pc.T @ Pc + reg, Pc.T @ Uc)
        U_res_all = (U64 - u_mean) - (P64 - p_mean) @ theta_p
        res_anc = U_res_all[anchor_idx]
        uc_norm2 = float(np.sum(Uc * Uc))
        r2_collinear = 1.0 - float(np.sum(res_anc * res_anc)) / max(uc_norm2, 1e-12)
        ident_err = float(np.max(np.abs(Pc.T @ res_anc - lam_eff * theta_p)))

    if not return_diagnostics:
        return U_res_all

    info: Dict[str, object] = {
        "theta_p": theta_p,
        "p_mean": p_mean,
        "u_mean": u_mean,
        "ridge_scale": float(ridge_scale),
        "r2_collinear": float(r2_collinear),
        "shrinkage_identity_max_err": ident_err,
    }
    return U_res_all, info


def fit_orthonormal_simpls_basis(
    U_res_anc: np.ndarray,
    y_anc: np.ndarray,
    obs_anc: np.ndarray,
    r: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Task-permutation-invariant sequential rank-1 dominant-SVD SIMPLS deflation (De Jong, 1993)
    followed by thin QR orthonormalization Q_r^T Q_r = I_r over observed unit-L2 centered targets.

    - When r <= 0 or r >= d_emb (denoting full-rank r = inf), returns Q_inf = I_{d_emb}.
    - Under non-degenerate dominant singular values (sigma_1(S_k) > sigma_2(S_k)), the rank-r
      projector Q_r Q_r^T is invariant to task column permutations.
    - Also returns closed-form linear PLS weights B_lin in R^{d_emb x T} for linear baseline comparison.
    """
    n_a, d_emb = U_res_anc.shape
    if y_anc.ndim == 1:
        y_anc = y_anc[:, None]
        obs_anc = obs_anc[:, None]
    n_tasks = y_anc.shape[1]

    Y_tilde = np.zeros((n_a, n_tasks), dtype=np.float64)
    y_means = np.zeros(n_tasks, dtype=np.float64)
    y_stds = np.ones(n_tasks, dtype=np.float64)
    active_cols = []
    for t in range(n_tasks):
        m = obs_anc[:, t].astype(bool)
        if m.sum() >= 2:
            vals = y_anc[m, t]
            mu_t = float(vals.mean())
            sd_t = float(vals.std())
            y_means[t] = mu_t
            y_stds[t] = max(sd_t, 1e-8)
            centered = np.where(m, y_anc[:, t] - mu_t, 0.0)
            l2 = float(np.linalg.norm(centered))
            if l2 > 1e-12:
                Y_tilde[:, t] = centered / l2
                active_cols.append(t)

    if r <= 0 or r >= d_emb:
        return np.eye(d_emb, dtype=np.float64), np.zeros((d_emb, n_tasks), dtype=np.float64), y_means, y_stds

    if not active_cols:
        _, _, vt = np.linalg.svd(U_res_anc, full_matrices=False)
        Q_r = vt[:r].T.copy()
        return Q_r, np.zeros((d_emb, n_tasks), dtype=np.float64), y_means, y_stds

    S = U_res_anc.T @ Y_tilde[:, active_cols]
    R_list = []
    V_orth = np.zeros((d_emb, 0), dtype=np.float64)

    for _ in range(r):
        u_svd, s_vals, _ = np.linalg.svd(S, full_matrices=False)
        if s_vals[0] < 1e-12:
            break
        r_a = u_svd[:, 0]
        t_a = U_res_anc @ r_a
        t_norm = float(np.linalg.norm(t_a))
        if t_norm < 1e-12:
            break
        t_a = t_a / t_norm
        r_a = r_a / t_norm
        p_a = U_res_anc.T @ t_a
        if V_orth.shape[1] > 0:
            p_a = p_a - V_orth @ (V_orth.T @ p_a)
        v_norm = float(np.linalg.norm(p_a))
        if v_norm > 1e-12:
            v_a = p_a / v_norm
            V_orth = np.column_stack([V_orth, v_a])
            S = S - np.outer(v_a, v_a.T @ S)
        R_list.append(r_a)

    if not R_list:
        _, _, vt = np.linalg.svd(U_res_anc, full_matrices=False)
        Q_r = vt[:r].T.copy()
    else:
        R_mat = np.column_stack(R_list)
        Q_r, _ = np.linalg.qr(R_mat, mode="reduced")

    Z_anc = U_res_anc @ Q_r
    d_r = Q_r.shape[1]
    C_lin = np.zeros((d_r, n_tasks), dtype=np.float64)
    reg_z = 1e-4 * np.eye(d_r, dtype=np.float64)
    for t in range(n_tasks):
        m = obs_anc[:, t].astype(bool)
        if m.sum() >= 2:
            Zm = Z_anc[m]
            ym_std = (y_anc[m, t] - y_means[t]) / y_stds[t]
            C_lin[:, t] = np.linalg.solve(Zm.T @ Zm + reg_z * float(m.sum()), Zm.T @ ym_std)
    B_lin = Q_r @ C_lin
    return Q_r, B_lin, y_means, y_stds
