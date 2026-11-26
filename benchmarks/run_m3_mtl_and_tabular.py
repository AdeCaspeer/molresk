#!/usr/bin/env python3
"""Milestone M3 (Runs R008 & R009):
- R008 (Block 4 — Claim 2): Cross-Scaffold / Forward-Time OOF-Gated S1 Kronecker Transfer
  on Table 4 multi-task panels (`clintox`, `sider`, `tox21`, `muv`) and Table 5 Biogen `ADME-6`
  union under the strict pure-structure S1 holdout mask M^{(t*)}, with leak-free fold anchor
  standardization/orthogonalization and chronological quartile ordering on ADME-6.
  Compares:
    1. `Rho0_SingleTask` (rho = 0)
    2. `Ungated_Label_Em` (dense observed label correlation selected on val only)
    3. `SignalThresh_Overlap` (kappa / sqrt(N_pq - 3) overlap-SNR threshold on val)
    4. `Label_with_OOF_RhoGate` (Omega_label + OOF+val parsimony gate)
    5. `CoBGT_FM_S1_Kronecker` (Signed Higham PSD Omega_OOF + OOF+val parsimony gate)
- R009 (Block 3 — Claim 1 Simplicity Defense): Feature-matched `Ridge / L2-Logistic` and
  `HistGBM` trained on:
    (a) `[210 Desc + BinSingle FP]`
    (b) `[210 Desc + 4290 RichCount FP + 16 Orthogonalized-SIMPLS]`
    (c) `[210 Desc + 4290 RichCount FP + 768 MolDeBERTa-mtr]` (5,268 features)
  across all 13 Survey datasets.
"""
from __future__ import annotations

import json
import math
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

import sys
from pathlib import Path

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
from dataset_io import CACHE_DIR, load_benchmark_dataset
from molresk import (
    C_GRID,
    DELTA_OOF,
    build_forward_time_folds,
    build_scaffold_oof_folds,
    compute_S_MM_tiled,
    compute_factor_B,
    compute_factor_E_FM,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    fit_descriptor_residualizer,
    fit_orthonormal_simpls_basis,
    higham_psd_correlation,
    macro_observed_auc,
    paired_bootstrap_cls,
    paired_bootstrap_reg,
    pearson_r,
    predict_from_weights,
    scale_multiview_counts_on_anchor,
    select_stratified_scaffold_landmarks,
    solve_kronecker_lbfgs,
    spectral_factor_from_gram,
    standardize_descriptors_on_anchor,
)

EXP_ROOT = _MOLRESK_ROOT


ADME_TASKS = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]
MTL_CLS_TASKS = ["clintox", "sider", "tox21", "muv"]
ALL_13_TASKS = ADME_TASKS + ["bace", "bbbp", "clintox", "sider", "tox21", "hiv", "muv"]


# ---------------------------------------------------------------------------
# Task Correlation Estimators (Label, SignalThresh, Signed OOF Higham)
# ---------------------------------------------------------------------------

def build_label_corr_psd(y_anc: np.ndarray, obs_anc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Empirical observed label correlation shrunk by 0.1*I and projected via Higham."""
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
    return higham_psd_correlation(0.9 * R + 0.1 * np.eye(n_tasks)), N_ov


def build_oof_signed_higham_corr(oof_preds: np.ndarray) -> np.ndarray:
    """Universal signed Pearson correlation across standardized OOF predictions projected via Higham."""
    n_tasks = oof_preds.shape[1]
    R = np.eye(n_tasks, dtype=np.float64)
    for p in range(n_tasks):
        for q in range(p + 1, n_tasks):
            r = pearson_r(oof_preds[:, p], oof_preds[:, q])
            R[p, q] = R[q, p] = r if np.isfinite(r) else 0.0
    return higham_psd_correlation(R)


def build_signalthresh_corr(oof_preds: np.ndarray, N_ov: np.ndarray, kappa: float = 2.58) -> np.ndarray:
    """Sample-overlap SNR soft-thresholded correlation (Pilot 4 contrast)."""
    n_tasks = oof_preds.shape[1]
    R = np.eye(n_tasks, dtype=np.float64)
    for p in range(n_tasks):
        for q in range(p + 1, n_tasks):
            r = pearson_r(oof_preds[:, p], oof_preds[:, q])
            r = r if np.isfinite(r) else 0.0
            n = max(int(N_ov[p, q]), 4)
            thresh = kappa / math.sqrt(max(n - 3, 1))
            val = math.copysign(max(0.0, abs(r) - thresh), r)
            R[p, q] = R[q, p] = val
    return higham_psd_correlation(R)


def standardize_oof_columns(pred_mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(pred_mat, dtype=np.float64)
    for t in range(pred_mat.shape[1]):
        col = pred_mat[:, t]
        sd = float(col.std())
        out[:, t] = (col - float(col.mean())) / sd if sd > 1e-12 else 0.0
    return out


# ---------------------------------------------------------------------------
# R008 Part A: Table 4 Multi-Task Classification (`clintox`, `sider`, `tox21`, `muv`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_cls_anchor_coordinates(
    d: Dict[str, object], u_all: np.ndarray, fit_idx: np.ndarray,
    eval_indices: Dict[str, np.ndarray], device: torch.device, *,
    mu: float, eta: float, r: int, landmarks_idx: np.ndarray | None = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Refit every kernel statistic and supervised map on this fitting set.

    Both exact and Nyström callers use this path, including inner OOF models.
    Query kernels are streamed so the large-task path never retains a full
    training-by-landmark kernel in addition to its spectral coordinates.
    """
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    if not len(fit_idx):
        raise ValueError("An anchor model needs a nonempty fitting set")
    if landmarks_idx is None:
        lm_idx = fit_idx
    else:
        pool = np.asarray(landmarks_idx, dtype=np.int64)
        lm_idx = pool[np.isin(pool, fit_idx)]
        if not len(lm_idx):
            local = select_stratified_scaffold_landmarks(d["smiles"][fit_idx], m_landmarks=2048, seed=42)
            lm_idx = fit_idx[local]

    p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], fit_idx)
    counts = scale_multiview_counts_on_anchor(d["fp"], fit_idx, mode="rawcount_mv")
    p_lm = torch.tensor(p_all[lm_idx], dtype=torch.float64, device=device)
    w0 = d["w0"].to(device=device, dtype=torch.float64)
    _, gamma = compute_factor_B(p_lm, p_lm, w0, d["gamma_override"])
    z_all = z_lm = None
    if eta > 0.0:
        residual = fit_descriptor_residualizer(p_all, u_all, fit_idx, ridge_scale=50.0)
        basis, _, _, _ = fit_orthonormal_simpls_basis(
            residual[fit_idx], d["y"][fit_idx], d["observed"][fit_idx], r=r,
        )
        z_all = residual @ basis
        z_lm = torch.tensor(z_all[lm_idx], dtype=torch.float64, device=device)

    def kernel_rows(indices):
        pq = torch.tensor(p_all[indices], dtype=torch.float64, device=device)
        B, _ = compute_factor_B(pq, p_lm, w0, gamma)
        if mu > 0.0:
            S = compute_S_MM_tiled(counts[indices], counts[lm_idx], device=device).to(device=device, dtype=torch.float64)
            B = B * torch.exp(-mu * (1.0 - S))
        if eta > 0.0:
            zq = torch.tensor(z_all[indices], dtype=torch.float64, device=device)
            B = B * compute_factor_E_FM(zq, z_lm, eta)
        return B

    K_mm = kernel_rows(lm_idx)
    projector, _ = spectral_factor_from_gram(K_mm)

    def coordinates(indices):
        indices = np.asarray(indices, dtype=np.int64)
        if not len(indices):
            return projector.new_empty((0, projector.shape[1]))
        return torch.cat([kernel_rows(indices[i:i + 1024]) @ projector
                          for i in range(0, len(indices), 1024)], dim=0)

    phi_fit = K_mm @ projector if np.array_equal(fit_idx, lm_idx) else coordinates(fit_idx)
    return phi_fit, {name: coordinates(idx) for name, idx in eval_indices.items()}


def build_cls_oof_predictions(
    d: Dict[str, object], u_all: np.ndarray, fit_idx: np.ndarray, device: torch.device, *,
    mu: float, eta: float, r: int, C: float, landmarks_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Generate block-standardized OOF predictions entirely within fit_idx.

    Hyperparameters are fixed by the caller. Rows without a valid inner split
    stay NaN and are omitted by the finite-entry correlation estimator.
    """
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    n_tasks = d["y"].shape[1]
    predictions = np.full((len(fit_idx), n_tasks), np.nan, dtype=np.float64)
    for inner_train, inner_hold in build_scaffold_oof_folds(d["smiles"][fit_idx], n_folds=5):
        if not len(inner_train) or not len(inner_hold):
            continue
        train_idx, hold_idx = fit_idx[inner_train], fit_idx[inner_hold]
        phi, query = build_cls_anchor_coordinates(
            d, u_all, train_idx, {"hold": hold_idx}, device,
            mu=mu, eta=eta, r=r, landmarks_idx=landmarks_idx,
        )
        weights, intercept, means, stds = solve_kronecker_lbfgs(
            phi, d["y"][train_idx], d["observed"][train_idx],
            C=C, Omega_np=np.eye(n_tasks), is_reg=False, max_iter=60,
        )
        pred = predict_from_weights(query["hold"], weights, intercept, means, stds, is_reg=False)
        predictions[inner_hold] = standardize_oof_columns(pred)
    return predictions


def run_r008_cls_panel(ds: str, device: torch.device) -> Dict[str, object]:
    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    is_large = bool(d["large"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
    n_tasks = y_tr.shape[1]

    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
    st_cache = np.load(CACHE_DIR / f"single_task_oof_{ds}.npz", allow_pickle=False)
    ch = json.loads(str(st_cache["chosen_json"]))

    mu_hat = float(ch["mu"])
    eta_hat = float(ch["eta"])
    r_hat = -1 if ch["r"] == "inf" else int(ch["r"])
    c_hat = float(ch["C"])

    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)

    lm_global = None
    if is_large:
        lm_local = select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)
        lm_global = tr_idx[lm_local]

    Phi_full_tr, Phi_full_eval = build_cls_anchor_coordinates(
        d, u_mtr, tr_idx, {"val": va_idx, "test": te_idx}, device,
        mu=mu_hat, eta=eta_hat, r=r_hat, landmarks_idx=lm_global,
    )
    fold_phis, fold_oof_correlations = [], []
    for f_tr_loc, f_va_loc in folds:
        anc_idx = tr_idx[f_tr_loc]
        pa, pe = build_cls_anchor_coordinates(
            d, u_mtr, anc_idx, {"oof_val": tr_idx[f_va_loc], "hold_val": va_idx}, device,
            mu=mu_hat, eta=eta_hat, r=r_hat, landmarks_idx=lm_global,
        )
        fold_phis.append((f_tr_loc, f_va_loc, pa, pe))
        # Refit inner models here; slicing a globally generated OOF matrix is insufficient.
        inner_oof = build_cls_oof_predictions(
            d, u_mtr, anc_idx, device, mu=mu_hat, eta=eta_hat, r=r_hat,
            C=c_hat, landmarks_idx=lm_global,
        )
        fold_oof_correlations.append(build_oof_signed_higham_corr(inner_oof))

    c_candidates = sorted(set([0.1, 1.0, 10.0, c_hat])) if not is_large else sorted(set([1.0, 10.0, c_hat]))

    # Baseline rho=0 OOF + val score
    fold_oof_0, fold_val_0 = [], []
    for f_tr_loc, _, pa, pe in fold_phis:
        B_e, b_v, ym, ys = solve_kronecker_lbfgs(pa, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=c_hat, Omega_np=np.eye(n_tasks), is_reg=False, max_iter=65)
        fold_oof_0.append(predict_from_weights(pe["oof_val"], B_e, b_v, ym, ys, is_reg=False))
        fold_val_0.append(predict_from_weights(pe["hold_val"], B_e, b_v, ym, ys, is_reg=False))
    sc_0, _, _ = compute_oof_and_val_score_cls(folds, fold_oof_0, fold_val_0, y_tr, obs_tr, y_va, obs_va)

    # Full-training correlation uses newly generated independent-model OOF predictions.
    oof_st = np.full_like(y_tr, np.nan, dtype=np.float64)
    for (_, f_va_loc), pred in zip(folds, fold_oof_0):
        oof_st[f_va_loc] = standardize_oof_columns(pred)
    Om_label_full, N_ov_full = build_label_corr_psd(y_tr, obs_tr)
    Om_oof_full = build_oof_signed_higham_corr(oof_st)
    Om_sig_full = build_signalthresh_corr(oof_st, N_ov_full, kappa=2.58)

    B_e0, b_v0, ym0, ys0 = solve_kronecker_lbfgs(Phi_full_tr, y_tr, obs_tr, C=c_hat, Omega_np=np.eye(n_tasks), is_reg=False, max_iter=80)
    p_va_0 = predict_from_weights(Phi_full_eval["val"], B_e0, b_v0, ym0, ys0, is_reg=False)
    p_te_0 = predict_from_weights(Phi_full_eval["test"], B_e0, b_v0, ym0, ys0, is_reg=False)
    val_only_0 = macro_observed_auc(y_va, p_va_0, obs_va)

    def sweep_omega_family(mode_name: str, use_oof_gate: bool) -> Dict[str, object]:
        if mode_name == "Rho0":
            return {"rho": 0.0, "C": c_hat, "pred_test": p_te_0, "test_auc": macro_observed_auc(y_te, p_te_0, obs_te)}

        best_pos = (-1e9, 0.0, c_hat, p_te_0)
        for rho in (0.25, 0.5, 0.75, 1.0):
            if mode_name == "Label":
                Om_full_r = (1.0 - rho) * np.eye(n_tasks) + rho * Om_label_full
            elif mode_name == "SignalThresh":
                Om_full_r = (1.0 - rho) * np.eye(n_tasks) + rho * Om_sig_full
            else:
                Om_full_r = (1.0 - rho) * np.eye(n_tasks) + rho * Om_oof_full

            for C in c_candidates:
                B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(Phi_full_tr, y_tr, obs_tr, C=C, Omega_np=Om_full_r, is_reg=False, max_iter=75)
                p_va = predict_from_weights(Phi_full_eval["val"], B_ef, b_vf, ymf, ysf, is_reg=False)
                p_te = predict_from_weights(Phi_full_eval["test"], B_ef, b_vf, ymf, ysf, is_reg=False)

                val_sc = macro_observed_auc(y_va, p_va, obs_va)
                if not use_oof_gate:
                    sc = val_sc
                else:
                    fold_oof_r, fold_val_r = [], []
                    for fold_no, (f_tr_loc, _, pa, pe) in enumerate(fold_phis):
                        if mode_name == "Label":
                            Om_f_base, _ = build_label_corr_psd(y_tr[f_tr_loc], obs_tr[f_tr_loc])
                        else:
                            Om_f_base = fold_oof_correlations[fold_no]
                        Om_f = (1.0 - rho) * np.eye(n_tasks) + rho * Om_f_base
                        B_f, b_f, ymf_k, ysf_k = solve_kronecker_lbfgs(pa, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=C, Omega_np=Om_f, is_reg=False, max_iter=60)
                        fold_oof_r.append(predict_from_weights(pe["oof_val"], B_f, b_f, ymf_k, ysf_k, is_reg=False))
                        fold_val_r.append(predict_from_weights(pe["hold_val"], B_f, b_f, ymf_k, ysf_k, is_reg=False))
                    sc, _, _ = compute_oof_and_val_score_cls(folds, fold_oof_r, fold_val_r, y_tr, obs_tr, y_va, obs_va)
                    if val_sc < val_only_0:
                        sc = -1e9

                if sc > best_pos[0] + 1e-12:
                    best_pos = (sc, rho, C, p_te)

        thresh = (sc_0 + DELTA_OOF) if use_oof_gate else val_only_0
        if best_pos[0] >= thresh:
            return {"rho": best_pos[1], "C": best_pos[2], "pred_test": best_pos[3], "test_auc": macro_observed_auc(y_te, best_pos[3], obs_te)}
        return {"rho": 0.0, "C": c_hat, "pred_test": p_te_0, "test_auc": macro_observed_auc(y_te, p_te_0, obs_te)}

    arm_rho0 = sweep_omega_family("Rho0", use_oof_gate=True)
    arm_em_ungated = sweep_omega_family("Label", use_oof_gate=False)
    arm_sig_ungated = sweep_omega_family("SignalThresh", use_oof_gate=False)
    arm_label_gated = sweep_omega_family("Label", use_oof_gate=True)
    arm_oof_gated = sweep_omega_family("OOF", use_oof_gate=True)

    res = {
        "dataset": ds,
        "tasks": n_tasks,
        "correlation_protocol": "nested_scaffold_oof_v2",
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Rho0_SingleTask": round(arm_rho0["test_auc"], 4),
            "Ungated_Label_Em": round(arm_em_ungated["test_auc"], 4),
            "SignalThresh_Overlap": round(arm_sig_ungated["test_auc"], 4),
            "Label_with_OOF_RhoGate": round(arm_label_gated["test_auc"], 4),
            "CoBGT_FM_S1_Kronecker": round(arm_oof_gated["test_auc"], 4),
        },
        "selected_rho": {
            "Ungated_Label_Em": arm_em_ungated["rho"],
            "SignalThresh_Overlap": arm_sig_ungated["rho"],
            "Label_with_OOF_RhoGate": arm_label_gated["rho"],
            "CoBGT_FM_S1_Kronecker": arm_oof_gated["rho"],
        },
        "paired_bootstrap_vs_Rho0": {
            "CoBGT_FM_S1_Kronecker_vs_Rho0": paired_bootstrap_cls(y_te, obs_te, arm_oof_gated["pred_test"], arm_rho0["pred_test"]),
            "SignalThresh_vs_Rho0": paired_bootstrap_cls(y_te, obs_te, arm_sig_ungated["pred_test"], arm_rho0["pred_test"]),
            "CoBGT_FM_S1_vs_SignalThresh": paired_bootstrap_cls(y_te, obs_te, arm_oof_gated["pred_test"], arm_sig_ungated["pred_test"]),
        },
    }
    print(
        f"[R008 CLS {ds:8s}] Rho0={res['scores']['Rho0_SingleTask']:.4f} | "
        f"Em={res['scores']['Ungated_Label_Em']:.4f} (rho={arm_em_ungated['rho']}) | "
        f"SigThresh={res['scores']['SignalThresh_Overlap']:.4f} (rho={arm_sig_ungated['rho']}) | "
        f"LblGate={res['scores']['Label_with_OOF_RhoGate']:.4f} (rho={arm_label_gated['rho']}) | "
        f"CoBGT_FM_S1={res['scores']['CoBGT_FM_S1_Kronecker']:.4f} (rho={arm_oof_gated['rho']}) [{res['elapsed_s']}s]",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# R008 Part B: Table 5 Biogen `ADME-6` Union in Strict Pure-Structure `S1` Mode (Fixing B1)
# ---------------------------------------------------------------------------

def run_r008_adme_s1_union(device: torch.device) -> Dict[str, object]:
    """Build canonical-SMILES union of the 6 Biogen ADME endpoints and evaluate
    strict pure-structure S1 Kronecker coupling with holdout mask M^{(t*)},
    chronological quartile alignment, and leak-free fold anchor isolation.
    """
    ds_objs = {ep: load_benchmark_dataset(ep, device) for ep in ADME_TASKS}
    u_mtr_objs = {ep: np.load(CACHE_DIR / f"moldeberta_mtr_{ep}.npz")["u"].astype(np.float64) for ep in ADME_TASKS}
    st_caches = {ep: np.load(CACHE_DIR / f"single_task_oof_{ep}.npz", allow_pickle=False) for ep in ADME_TASKS}

    # Build union compound table keyed by canonical SMILES
    smi_to_uid: Dict[str, int] = {}
    phys_list, fp_list, mtr_list = [], [], []
    n_eps = len(ADME_TASKS)
    Y_union_list, OBS_union_list = [], []
    row_to_uid: Dict[str, np.ndarray] = {}
    # Record each compound's relative chronological position [0, 1) in each endpoint's split_train
    train_rel_time: List[Dict[int, float]] = []

    for j, ep in enumerate(ADME_TASKS):
        d = ds_objs[ep]
        u_m = u_mtr_objs[ep]
        uids = np.empty(len(d["smiles"]), dtype=np.int64)
        for i, smi in enumerate(d["smiles"]):
            s_str = str(smi)
            if s_str not in smi_to_uid:
                uid = len(phys_list)
                smi_to_uid[s_str] = uid
                phys_list.append(d["phys_raw"][i])
                fp_list.append(d["fp"][i])
                mtr_list.append(u_m[i])
                Y_union_list.append(np.zeros(n_eps, dtype=np.float64))
                OBS_union_list.append(np.zeros(n_eps, dtype=bool))
                train_rel_time.append({})
            uid = smi_to_uid[s_str]
            uids[i] = uid
            if d["observed"][i, 0]:
                Y_union_list[uid][j] = float(d["y"][i, 0])
                OBS_union_list[uid][j] = True
        row_to_uid[ep] = uids
        tr_ep = d["split_train"]
        n_tr_ep = max(len(tr_ep), 1)
        for rank_idx, row_i in enumerate(tr_ep):
            u = int(uids[row_i])
            train_rel_time[u][j] = float(rank_idx) / float(n_tr_ep)

    phys_U = np.asarray(phys_list, dtype=np.float64)
    fp_U = np.asarray(fp_list, dtype=np.float32)
    mtr_U = np.asarray(mtr_list, dtype=np.float64)
    Y_U = np.asarray(Y_union_list, dtype=np.float64)
    OBS_U = np.asarray(OBS_union_list, dtype=bool)

    results_adme_s1 = {}
    for t_idx, target_ep in enumerate(ADME_TASKS):
        t_ep0 = time.time()
        d_t = ds_objs[target_ep]
        uids_t = row_to_uid[target_ep]
        tr_rows = d_t["split_train"]
        va_rows = d_t["split_val"]
        te_rows = d_t["split_test"]
        va_uids = uids_t[va_rows]
        te_uids = uids_t[te_rows]

        holdout_uids = set(va_uids.tolist()) | set(te_uids.tolist())
        # Strict S1 inductive mask: zero out ALL endpoints for any molecule in target val or test!
        M_s1 = OBS_U.copy()
        for q_idx, q_ep in enumerate(ADME_TASKS):
            d_q = ds_objs[q_ep]
            uids_q = row_to_uid[q_ep]
            tr_uids_q = set(uids_q[d_q["split_train"]].tolist())
            for u in range(len(phys_U)):
                if (u in holdout_uids) or (u not in tr_uids_q):
                    M_s1[u, q_idx] = False

        raw_anc_uids = np.where(M_s1.any(axis=1))[0]
        # Order raw_anc_uids chronologically: use target endpoint's relative training time if present,
        # else max relative training time across observed auxiliary endpoints so no late auxiliary assay leaks early!
        def chrono_key(u: int) -> Tuple[float, int]:
            rt = train_rel_time[u]
            if t_idx in rt:
                return (rt[t_idx], u)
            return (max(rt.values()) if rt else 0.5, u)

        anc_uids = np.asarray(sorted(raw_anc_uids.tolist(), key=chrono_key), dtype=np.int64)

        ch_t = json.loads(str(st_caches[target_ep]["chosen_json"]))
        mu_hat = float(ch_t["mu"])
        eta_hat = float(ch_t["eta"])
        r_hat = -1 if ch_t["r"] == "inf" else int(ch_t["r"])
        c_hat = float(ch_t["C"])
        c_candidates = sorted(set([0.1, 1.0, 10.0, 100.0, 1000.0, c_hat]))

        # Helper: build leak-free Phi matrices strictly from a subset of union indices anc_sub
        def build_union_phi_isolated(anc_sub: np.ndarray, eval_uid_dict: Dict[str, np.ndarray], mask_sub: np.ndarray):
            p_all_sub, _ = standardize_descriptors_on_anchor(phys_U, anc_sub)
            P_a = torch.tensor(p_all_sub[anc_sub], dtype=torch.float64, device=device)
            B_a, gamma_u = compute_factor_B(P_a, P_a, d_t["w0"], None)

            c_mv_sub = scale_multiview_counts_on_anchor(fp_U, anc_sub, mode="rawcount_mv")
            S_a = compute_S_MM_tiled(c_mv_sub[anc_sub], c_mv_sub[anc_sub], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
            K_a = B_a if mu_hat <= 0.0 else B_a * torch.exp(-mu_hat * (1.0 - S_a))

            if eta_hat > 0.0:
                u_perp_sub = fit_descriptor_residualizer(p_all_sub, mtr_U, anc_sub)
                Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_perp_sub[anc_sub], Y_U[anc_sub], mask_sub, r=r_hat)
                z_sub_all = u_perp_sub @ Q_r
                z_a = torch.tensor(z_sub_all[anc_sub], dtype=torch.float64, device=device)
                K_a = K_a * compute_factor_E_FM(z_a, z_a, eta_hat)
            else:
                z_sub_all = None
                z_a = None

            R_proj, _ = spectral_factor_from_gram(K_a)
            Phi_a = K_a @ R_proj
            Phi_eval = {}
            for k_name, q_uids in eval_uid_dict.items():
                Pq = torch.tensor(p_all_sub[q_uids], dtype=torch.float64, device=device)
                Bq, _ = compute_factor_B(Pq, P_a, d_t["w0"], gamma_u)
                Sq = compute_S_MM_tiled(c_mv_sub[q_uids], c_mv_sub[anc_sub], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
                Kq = Bq if mu_hat <= 0.0 else Bq * torch.exp(-mu_hat * (1.0 - Sq))
                if eta_hat > 0.0 and z_sub_all is not None:
                    zq = torch.tensor(z_sub_all[q_uids], dtype=torch.float64, device=device)
                    Kq = Kq * compute_factor_E_FM(zq, z_a, eta_hat)
                Phi_eval[k_name] = Kq @ R_proj
            return Phi_a, Phi_eval

        # 4 chronological quartiles of anc_uids for forward-chaining OOF folds k in {1, 2, 3}
        edges = np.linspace(0, len(anc_uids), 5, dtype=np.int64)
        fold_data = []
        oof_std_blocks = []

        for k in range(1, 4):
            f_tr_pos = np.arange(0, edges[k], dtype=np.int64)
            f_va_pos = np.arange(edges[k], edges[k + 1], dtype=np.int64)
            anc_k = anc_uids[f_tr_pos]
            val_k = anc_uids[f_va_pos]
            mask_k = M_s1[anc_k]

            pa_k, pe_k = build_union_phi_isolated(anc_k, {"oof_val": val_k, "hold_val": va_uids}, mask_k)
            # Single-task (rho=0) OOF prediction on fold k across all 6 endpoints, standardized per fold!
            B_0k, b_0k, ym_0k, ys_0k = solve_kronecker_lbfgs(
                pa_k, Y_U[anc_k], mask_k, C=c_hat, Omega_np=np.eye(n_eps), is_reg=True, max_iter=80
            )
            p_oof_0k = predict_from_weights(pe_k["oof_val"], B_0k, b_0k, ym_0k, ys_0k, is_reg=True)
            p_val_0k = predict_from_weights(pe_k["hold_val"], B_0k, b_0k, ym_0k, ys_0k, is_reg=True)
            p_oof_0k_std = standardize_oof_columns(p_oof_0k)
            oof_std_blocks.append(p_oof_0k_std)

            # Fold-isolated Omega_OOF(A_k): use earlier OOF blocks if k >= 2, else internal 2-split of A_k
            if len(oof_std_blocks) >= 2:
                Om_oof_k = build_oof_signed_higham_corr(np.concatenate(oof_std_blocks[:-1], axis=0))
            else:
                # Internal chronological half-split of A_1 so fold 1 never uses future blocks!
                half = len(anc_k) // 2
                anc_1a, anc_1b = anc_k[:half], anc_k[half:]
                pa_1a, pe_1b = build_union_phi_isolated(anc_1a, {"half_b": anc_1b}, M_s1[anc_1a])
                B_1a, b_1a, ym_1a, ys_1a = solve_kronecker_lbfgs(
                    pa_1a, Y_U[anc_1a], M_s1[anc_1a], C=c_hat, Omega_np=np.eye(n_eps), is_reg=True, max_iter=60
                )
                p_1b = standardize_oof_columns(predict_from_weights(pe_1b["half_b"], B_1a, b_1a, ym_1a, ys_1a, is_reg=True))
                Om_oof_k = build_oof_signed_higham_corr(p_1b)

            Om_lbl_k, _ = build_label_corr_psd(Y_U[anc_k], mask_k)
            fold_data.append({
                "f_tr_pos": f_tr_pos,
                "f_va_pos": f_va_pos,
                "anc_k": anc_k,
                "val_k": val_k,
                "mask_k": mask_k,
                "pa_k": pa_k,
                "pe_k": pe_k,
                "p_oof_0k": p_oof_0k,
                "p_val_0k": p_val_0k,
                "Om_oof_k": Om_oof_k,
                "Om_lbl_k": Om_lbl_k,
            })

        Phi_full_anc, Phi_full_eval = build_union_phi_isolated(anc_uids, {"val": va_uids, "test": te_uids}, M_s1[anc_uids])
        Om_label_full, N_ov_full = build_label_corr_psd(Y_U[anc_uids], M_s1[anc_uids])
        all_oof_std = np.concatenate(oof_std_blocks, axis=0)
        Om_oof_full = build_oof_signed_higham_corr(all_oof_std)
        Om_sig_full = build_signalthresh_corr(all_oof_std, N_ov_full, kappa=2.58)

        y_va_t = d_t["y"][va_rows, 0]
        y_te_t = d_t["y"][te_rows, 0]

        # Score function on union folds using exact target-endpoint observed cells + prefix-weighted val ensemble!
        def score_union_folds(fold_oof_t_list: List[np.ndarray], fold_val_t_list: List[np.ndarray]) -> Tuple[float, float, float]:
            oof_rs, v_weights, a_weights, valid_val_preds = [], [], [], []
            for fd, p_o, p_v in zip(fold_data, fold_oof_t_list, fold_val_t_list):
                m_t = M_s1[fd["val_k"], t_idx]
                if m_t.sum() >= 3:
                    oof_rs.append(pearson_r(Y_U[fd["val_k"][m_t], t_idx], p_o[m_t]))
                    v_weights.append(float(m_t.sum()))
                a_weights.append(float(M_s1[fd["anc_k"], t_idx].sum()))
                valid_val_preds.append(p_v)
            v_w = np.asarray(v_weights, dtype=np.float64)
            a_w = np.asarray(a_weights, dtype=np.float64)
            metric_oof = float(np.sum(v_w * np.asarray(oof_rs)) / max(float(v_w.sum()), 1.0)) if oof_rs else 0.0
            w_norm = a_w / max(float(a_w.sum()), 1.0)
            ens_val = sum(w * pv for w, pv in zip(w_norm, valid_val_preds))
            metric_val = pearson_r(y_va_t, ens_val)
            return 0.5 * metric_val + 0.5 * metric_oof, metric_oof, metric_val

        # Consistent rho=0 baseline evaluated on the exact same union folds and full union anchor set!
        sc_0, oof_0, val_0 = score_union_folds(
            [fd["p_oof_0k"][:, t_idx] for fd in fold_data],
            [fd["p_val_0k"][:, t_idx] for fd in fold_data],
        )
        B_0f, b_0f, ym_0f, ys_0f = solve_kronecker_lbfgs(
            Phi_full_anc, Y_U[anc_uids], M_s1[anc_uids], C=c_hat, Omega_np=np.eye(n_eps), is_reg=True, max_iter=80
        )
        p_va_0 = predict_from_weights(Phi_full_eval["val"], B_0f, b_0f, ym_0f, ys_0f, is_reg=True)[:, t_idx]
        p_te_0 = predict_from_weights(Phi_full_eval["test"], B_0f, b_0f, ym_0f, ys_0f, is_reg=True)[:, t_idx]
        val_only_0 = pearson_r(y_va_t, p_va_0)
        test_r_rho0 = pearson_r(y_te_t, p_te_0)

        def eval_mtl_arm(mode_name: str, use_oof_gate: bool):
            best = (-1e9, 0.0, c_hat, p_te_0)
            Om_base_full = Om_label_full if mode_name == "Label" else (Om_sig_full if mode_name == "SignalThresh" else Om_oof_full)

            for rho in (0.25, 0.5, 0.75, 1.0):
                Om_r_full = (1.0 - rho) * np.eye(n_eps) + rho * Om_base_full
                for C in c_candidates:
                    B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(
                        Phi_full_anc, Y_U[anc_uids], M_s1[anc_uids], C=C, Omega_np=Om_r_full, is_reg=True, max_iter=80
                    )
                    p_va = predict_from_weights(Phi_full_eval["val"], B_ef, b_vf, ymf, ysf, is_reg=True)[:, t_idx]
                    p_te = predict_from_weights(Phi_full_eval["test"], B_ef, b_vf, ymf, ysf, is_reg=True)[:, t_idx]

                    if not use_oof_gate:
                        sc = pearson_r(y_va_t, p_va)
                    else:
                        f_oofs, f_vals = [], []
                        for fd in fold_data:
                            Om_f_base = fd["Om_lbl_k"] if mode_name == "Label" else fd["Om_oof_k"]
                            Om_f = (1.0 - rho) * np.eye(n_eps) + rho * Om_f_base
                            B_k, b_k, ymk, ysk = solve_kronecker_lbfgs(
                                fd["pa_k"], Y_U[fd["anc_k"]], fd["mask_k"], C=C, Omega_np=Om_f, is_reg=True, max_iter=65
                            )
                            f_oofs.append(predict_from_weights(fd["pe_k"]["oof_val"], B_k, b_k, ymk, ysk, is_reg=True)[:, t_idx])
                            f_vals.append(predict_from_weights(fd["pe_k"]["hold_val"], B_k, b_k, ymk, ysk, is_reg=True)[:, t_idx])
                        sc, _, _ = score_union_folds(f_oofs, f_vals)

                    if sc > best[0] + 1e-12:
                        best = (sc, rho, C, p_te)

            thresh_sc = (sc_0 + DELTA_OOF) if use_oof_gate else val_only_0
            if best[0] >= thresh_sc:
                return {"rho": best[1], "C": best[2], "pred_test": best[3], "test_r": pearson_r(y_te_t, best[3])}
            return {"rho": 0.0, "C": c_hat, "pred_test": p_te_0, "test_r": test_r_rho0}

        arm_em = eval_mtl_arm("Label", use_oof_gate=False)
        arm_sig = eval_mtl_arm("SignalThresh", use_oof_gate=False)
        arm_lbl_gate = eval_mtl_arm("Label", use_oof_gate=True)
        arm_oof_gate = eval_mtl_arm("OOF", use_oof_gate=True)

        results_adme_s1[target_ep] = {
            "elapsed_s": round(time.time() - t_ep0, 2),
            "scores": {
                "Rho0_SingleTask": round(test_r_rho0, 4),
                "Ungated_Label_Em": round(arm_em["test_r"], 4),
                "SignalThresh_Overlap": round(arm_sig["test_r"], 4),
                "Label_with_OOF_RhoGate": round(arm_lbl_gate["test_r"], 4),
                "CoBGT_FM_S1_Kronecker": round(arm_oof_gate["test_r"], 4),
            },
            "selected_rho": {
                "Ungated_Label_Em": arm_em["rho"],
                "SignalThresh_Overlap": arm_sig["rho"],
                "Label_with_OOF_RhoGate": arm_lbl_gate["rho"],
                "CoBGT_FM_S1_Kronecker": arm_oof_gate["rho"],
            },
            "paired_bootstrap_vs_Rho0": {
                "CoBGT_FM_S1_vs_Rho0": paired_bootstrap_reg(y_te_t, arm_oof_gate["pred_test"], p_te_0),
                "Label_OOFGate_vs_Rho0": paired_bootstrap_reg(y_te_t, arm_lbl_gate["pred_test"], p_te_0),
                "Ungated_Em_vs_Rho0": paired_bootstrap_reg(y_te_t, arm_em["pred_test"], p_te_0),
            },
        }
        sc_d = results_adme_s1[target_ep]["scores"]
        print(
            f"[R008 ADME-S1 {target_ep:13s}] Rho0={sc_d['Rho0_SingleTask']:.4f} | "
            f"Em={sc_d['Ungated_Label_Em']:.4f} | SigThresh={sc_d['SignalThresh_Overlap']:.4f} | "
            f"LblGate={sc_d['Label_with_OOF_RhoGate']:.4f} (rho={arm_lbl_gate['rho']}) | "
            f"CoBGT_FM_S1={sc_d['CoBGT_FM_S1_Kronecker']:.4f} (rho={arm_oof_gate['rho']}) [{results_adme_s1[target_ep]['elapsed_s']}s]",
            flush=True,
        )

    return results_adme_s1


# ---------------------------------------------------------------------------
# R009 (Block 3): Feature-Matched Tabular Baselines (`Ridge/L2-LogReg` & `HistGBM`)
# ---------------------------------------------------------------------------

def run_r009_feature_matched_tabular(device: torch.device) -> Dict[str, object]:
    out_tab = {}
    for ds in ALL_13_TASKS:
        t0 = time.time()
        d = load_benchmark_dataset(ds, device)
        is_reg = bool(d["is_reg"])
        tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
        y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
        y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

        p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
        c_bin_single = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="bin_single")
        c_mv_rich = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
        u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)

        # Extract 16-d descriptor-orthogonalized orthonormal SIMPLS features fitted strictly on tr_idx
        u_perp = fit_descriptor_residualizer(p_all, u_mtr, tr_idx)
        Q16, _, _, _ = fit_orthonormal_simpls_basis(u_perp[tr_idx], y_tr, obs_tr, r=16)
        z16_all = (u_perp @ Q16).astype(np.float32)

        X_base = np.concatenate([p_all.astype(np.float32), c_bin_single], axis=1)
        X_pls16 = np.concatenate([p_all.astype(np.float32), c_mv_rich, z16_all], axis=1)
        X_full = np.concatenate([p_all.astype(np.float32), c_mv_rich, u_mtr.astype(np.float32)], axis=1)

        st_cache = np.load(CACHE_DIR / f"single_task_oof_{ds}.npz", allow_pickle=False)
        pred_cobgt_fm = st_cache["test_preds"].astype(np.float64)

        def fit_linear_tabular(X_mat: np.ndarray) -> np.ndarray:
            Xtr_t = torch.tensor(X_mat[tr_idx], dtype=torch.float64, device=device)
            Xva_t = torch.tensor(X_mat[va_idx], dtype=torch.float64, device=device)
            Xte_t = torch.tensor(X_mat[te_idx], dtype=torch.float64, device=device)
            if is_reg:
                best = (-1e9, None)
                # Dual/primal exact L2 Ridge with unpenalized intercept on GPU
                xm = Xtr_t.mean(dim=0, keepdim=True)
                Xc = Xtr_t - xm
                ym = float(y_tr[:, 0].mean())
                yc = torch.tensor(y_tr[:, 0] - ym, dtype=torch.float64, device=device)
                K_lin = Xc @ Xc.T
                n_tr = K_lin.shape[0]
                eye_n = torch.eye(n_tr, dtype=torch.float64, device=device)
                for alpha in (1.0, 10.0, 100.0, 1000.0, 5000.0):
                    dual_a = torch.linalg.solve(K_lin + alpha * eye_n, yc)
                    w_lin = Xc.T @ dual_a
                    pv = ((Xva_t - xm) @ w_lin + ym).cpu().numpy()
                    rv = pearson_r(y_va[:, 0], pv)
                    if rv > best[0]:
                        pte = ((Xte_t - xm) @ w_lin + ym).cpu().numpy()[:, None]
                        best = (rv, pte)
                return best[1]
            else:
                best = (-1e9, None)
                for C_val in (0.01, 0.1, 1.0, 10.0):
                    B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(
                        Xtr_t, y_tr, obs_tr, C=C_val, Omega_np=None, is_reg=False, max_iter=80
                    )
                    p_va_c = predict_from_weights(Xva_t, B_ef, b_vf, ymf, ysf, is_reg=False)
                    av = macro_observed_auc(y_va, p_va_c, obs_va)
                    if av > best[0]:
                        p_te_c = predict_from_weights(Xte_t, B_ef, b_vf, ymf, ysf, is_reg=False)
                        best = (av, p_te_c)
                return best[1]

        def fit_histgbm_tabular(X_mat: np.ndarray, tail_m_cols: int) -> np.ndarray:
            # Keep [210 Desc + top-384 variance FP cols + tail MFM/PLS cols] when X_mat has >1500 cols
            if X_mat.shape[1] > 1500:
                fp_end = X_mat.shape[1] - tail_m_cols
                var_fp = X_mat[tr_idx, 210:fp_end].var(axis=0)
                top_fp = 210 + np.argsort(var_fp)[-384:]
                if tail_m_cols > 64:
                    # Compress 768 MFM columns to top-64 training SVD directions (strictly fit on tr_idx!)
                    tail_tr = X_mat[tr_idx, fp_end:]
                    tm = tail_tr.mean(axis=0, keepdims=True)
                    _, _, vt = np.linalg.svd(tail_tr - tm, full_matrices=False)
                    tail_64 = ((X_mat[:, fp_end:] - tm) @ vt[:64].T).astype(np.float32)
                    X_use = np.concatenate([X_mat[:, :210], X_mat[:, top_fp], tail_64], axis=1)
                else:
                    cols_keep = np.r_[np.arange(0, 210), top_fp, np.arange(fp_end, X_mat.shape[1])]
                    X_use = X_mat[:, cols_keep]
            else:
                X_use = X_mat
            Xtr, Xva, Xte = X_use[tr_idx], X_use[va_idx], X_use[te_idx]
            configs = [(0.05, 31, 20)]
            if is_reg:
                best = (-1e9, None)
                for lr, leaves, min_s in configs:
                    gbm = HistGradientBoostingRegressor(
                        learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_s,
                        max_iter=100, l2_regularization=1.0, random_state=42
                    )
                    gbm.fit(Xtr, y_tr[:, 0])
                    pv = gbm.predict(Xva)
                    rv = pearson_r(y_va[:, 0], pv)
                    if rv > best[0]:
                        best = (rv, gbm.predict(Xte)[:, None])
                return best[1]
            else:
                n_t = y_tr.shape[1]
                best = (-1e9, None)
                for lr, leaves, min_s in configs:
                    p_va_c = np.full((len(va_idx), n_t), 0.5, dtype=np.float64)
                    p_te_c = np.full((len(te_idx), n_t), 0.5, dtype=np.float64)
                    for t in range(n_t):
                        m = obs_tr[:, t].astype(bool)
                        if m.sum() < 4 or len(np.unique(y_tr[m, t])) < 2:
                            continue
                        gbm = HistGradientBoostingClassifier(
                            learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=min_s,
                            max_iter=90, l2_regularization=1.0, random_state=42
                        )
                        gbm.fit(Xtr[m], y_tr[m, t].astype(int))
                        p_va_c[:, t] = gbm.predict_proba(Xva)[:, 1]
                        p_te_c[:, t] = gbm.predict_proba(Xte)[:, 1]
                    av = macro_observed_auc(y_va, p_va_c, obs_va)
                    if av > best[0]:
                        best = (av, p_te_c)
                return best[1]

        p_lin_base = fit_linear_tabular(X_base)
        p_lin_pls16 = fit_linear_tabular(X_pls16)
        p_lin_full = fit_linear_tabular(X_full)
        p_gbm_base = fit_histgbm_tabular(X_base, tail_m_cols=0)
        p_gbm_pls16 = fit_histgbm_tabular(X_pls16, tail_m_cols=16)
        p_gbm_full = fit_histgbm_tabular(X_full, tail_m_cols=768)

        metric_fn = (lambda p: pearson_r(y_te[:, 0], p[:, 0])) if is_reg else (lambda p: macro_observed_auc(y_te, p, obs_te))
        n_b = 200 if len(te_idx) > 3000 else 1000
        boot_fn = (
            (lambda p_new, p_b: paired_bootstrap_reg(y_te[:, 0], p_new[:, 0], p_b[:, 0]))
            if is_reg
            else (lambda p_new, p_b: paired_bootstrap_cls(y_te, obs_te, p_new, p_b, n_boot=n_b))
        )

        out_tab[ds] = {
            "elapsed_s": round(time.time() - t0, 2),
            "scores": {
                "Ridge_LogReg_Desc_BinFP": round(metric_fn(p_lin_base), 4),
                "Ridge_LogReg_Desc_RichFP_PLS16": round(metric_fn(p_lin_pls16), 4),
                "Ridge_LogReg_Full_Desc_RichFP_MFM": round(metric_fn(p_lin_full), 4),
                "HistGBM_Desc_BinFP": round(metric_fn(p_gbm_base), 4),
                "HistGBM_Desc_RichFP_PLS16": round(metric_fn(p_gbm_pls16), 4),
                "HistGBM_Full_Desc_RichFP_MFM": round(metric_fn(p_gbm_full), 4),
                "CoBGT_FM_SingleTask": round(metric_fn(pred_cobgt_fm), 4),
            },
            "paired_bootstrap_CoBGT_FM_vs_Tabular": {
                "vs_Ridge_LogReg_Full": boot_fn(pred_cobgt_fm, p_lin_full),
                "vs_Ridge_LogReg_PLS16": boot_fn(pred_cobgt_fm, p_lin_pls16),
                "vs_HistGBM_Full": boot_fn(pred_cobgt_fm, p_gbm_full),
                "vs_HistGBM_PLS16": boot_fn(pred_cobgt_fm, p_gbm_pls16),
            },
        }
        sc = out_tab[ds]["scores"]
        print(
            f"[R009 Tabular {ds:13s}] Lin(Full)={sc['Ridge_LogReg_Full_Desc_RichFP_MFM']:.4f} | "
            f"Lin(PLS16)={sc['Ridge_LogReg_Desc_RichFP_PLS16']:.4f} | "
            f"GBM(Full)={sc['HistGBM_Full_Desc_RichFP_MFM']:.4f} | "
            f"GBM(PLS16)={sc['HistGBM_Desc_RichFP_PLS16']:.4f} | "
            f"CoBGT_FM={sc['CoBGT_FM_SingleTask']:.4f} [{out_tab[ds]['elapsed_s']}s]",
            flush=True,
        )
    return out_tab


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-r008-cls", action="store_true", help="Only refresh R008_cls_table4_mtl in existing JSON.")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_path = EXP_ROOT / "results" / "jctc_survey_m3_mtl_and_tabular.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.only_r008_cls and out_path.exists():
        out = json.loads(out_path.read_text(encoding="utf-8"))
        out["R008_cls_table4_mtl"] = {ds: run_r008_cls_panel(ds, device) for ds in MTL_CLS_TASKS}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"=== Updated R008_cls_table4_mtl in {round(time.time() - t0, 2)}s -> {out_path} ===", flush=True)
        return

    print("=== Running M3: R008 (S1 Kronecker Multi-Task Suite on Table 4 & Table 5) ===", flush=True)
    r008_cls = {ds: run_r008_cls_panel(ds, device) for ds in MTL_CLS_TASKS}
    r008_adme = run_r008_adme_s1_union(device)
    out = {
        "milestone": "M3",
        "runs": ["R008", "R009"],
        "R008_cls_table4_mtl": r008_cls,
        "R008_adme_table5_s1_union": r008_adme,
        "R009_feature_matched_tabular": {},
    }
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== Running M3: R009 (Feature-Matched Tabular Baselines Across All 13 Datasets) ===", flush=True)
    r009_tab = run_r009_feature_matched_tabular(device)
    out["R009_feature_matched_tabular"] = r009_tab
    out["total_elapsed_s"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== M3 COMPLETE in {out['total_elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
