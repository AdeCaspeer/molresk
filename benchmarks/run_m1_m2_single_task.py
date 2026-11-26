#!/usr/bin/env python3
"""Milestones M1 & M2 (Runs R003, R004, R005, R006, R007):
- R003 (Block 1): Clean Classical Backbone on 11 small/medium tasks:
    `Exact B*T_bin^mu`, `Exact B*T_BinRich^mu`, `Exact B*T_MV^mu` (RawCountMM)
- R004 (Block 1): Large-Scale Stratified-Scaffold Nystrom on HIV (41k) & MUV (93k)
    across 5 landmark seeds (42-46) at m=2048 + m in {1024, 2048, 4096} sensitivity
- R005 (Block 2): Core OOF-Gated `MolResK (rho=0, MolDeBERTa-123M-mtr)` on all 13 tasks
- R006 (Block 2): Self-Supervised Control `MolResK (rho=0, DistilBERT-MLM)` on all 13 tasks
- R007 (Block 2): Prior-Art & Mechanism Isolation Controls on all 13 tasks:
    1. `Standalone Linear MFM-PLS` (Wijaya & Babaei, ICML 2026)
    2. `Additive (Exact B*T_MV^mu + Linear MFM-PLS)` (selected via OOF+val)
    3. `Standalone E_FM` (no B*T_MV)
    4. `Raw-FM` (r=inf fixed, unorthogonalized)
    5. `In-Sample Krylov E_FM` (Q_r fitted on full y_tr with orth_mode='perp', val-only selection)
    6. `No-Theta_P OOF E_FM` (unorthogonalized embeddings u - u_bar inside OOF gate)
"""
from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import sys
from pathlib import Path

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
from dataset_io import CACHE_DIR, load_benchmark_dataset
from molresk import (
    C_GRID,
    DELTA_OOF,
    MU_GRID,
    build_forward_time_folds,
    build_scaffold_oof_folds,
    compute_S_MM_tiled,
    compute_factor_B,
    compute_factor_E_FM,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    fit_descriptor_residualizer,
    fit_orthonormal_simpls_basis,
    macro_observed_auc,
    paired_bootstrap_cls,
    paired_bootstrap_reg,
    pearson_r,
    predict_from_weights,
    reg_secondary_metrics,
    scale_multiview_counts_on_anchor,
    select_stratified_scaffold_landmarks,
    solve_kronecker_lbfgs,
    solve_spectral_krr_sherman_morrison,
    spectral_factor_from_gram,
    standardize_descriptors_on_anchor,
)

EXP_ROOT = _MOLRESK_ROOT


ADME_TASKS = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]
CLS_SMALL_TASKS = ["bace", "bbbp", "clintox", "sider", "tox21"]
CLS_LARGE_TASKS = ["hiv", "muv"]


# ---------------------------------------------------------------------------
# Helper: Precompute Leak-Free Anchor Bundle (for an OOF fold A_k or full D_tr)
# ---------------------------------------------------------------------------

def build_anchor_bundle(
    d: Dict[str, object],
    anchor_idx: np.ndarray,
    eval_indices_dict: Dict[str, np.ndarray],
    u_mtr_all: np.ndarray,
    u_mlm_all: np.ndarray,
    device: torch.device,
    landmarks_sub_idx: Optional[np.ndarray] = None,
    compute_alt_t_modes: bool = False,
) -> Dict[str, object]:
    """Compute leak-free anchor statistics strictly on anchor_idx (or landmarks_sub_idx subset of anchor_idx)."""
    eff_anc = anchor_idx if landmarks_sub_idx is None else landmarks_sub_idx
    p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], anchor_idx)
    P_anc_t = torch.tensor(p_all[eff_anc], dtype=torch.float64, device=device)

    B_anc, gamma_a = compute_factor_B(P_anc_t, P_anc_t, d["w0"], d["gamma_override"])
    B_eval = {}
    for k_name, idx_arr in eval_indices_dict.items():
        P_q = torch.tensor(p_all[idx_arr], dtype=torch.float64, device=device)
        B_eval[k_name], _ = compute_factor_B(P_q, P_anc_t, d["w0"], gamma_a)

    # Multi-view RawCountMM (primary T_MV)
    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode="rawcount_mv")
    S_mv_anc = compute_S_MM_tiled(c_mv_all[eff_anc], c_mv_all[eff_anc], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
    S_mv_eval = {
        k_name: compute_S_MM_tiled(c_mv_all[idx_arr], c_mv_all[eff_anc], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
        for k_name, idx_arr in eval_indices_dict.items()
    }

    alt_S = {}
    if compute_alt_t_modes:
        for mode in ("bin_single", "bin_rich"):
            c_m = scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode=mode)
            s_a = compute_S_MM_tiled(c_m[eff_anc], c_m[eff_anc], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            s_e = {
                k_name: compute_S_MM_tiled(c_m[idx_arr], c_m[eff_anc], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
                for k_name, idx_arr in eval_indices_dict.items()
            }
            alt_S[mode] = (s_a, s_e)

    y_anc = d["y"][anchor_idx]
    obs_anc = d["observed"][anchor_idx]

    def build_fm_spaces(u_all: np.ndarray):
        u_perp_all = fit_descriptor_residualizer(p_all, u_all, anchor_idx, ridge_scale=1e-2)
        u_cent_all = u_all - u_all[anchor_idx].mean(axis=0, keepdims=True)
        spaces = {}
        lin_preds = {}
        for r in (8, 16, -1):
            Q_r, B_lin, ym_l, ys_l = fit_orthonormal_simpls_basis(u_perp_all[anchor_idx], y_anc, obs_anc, r=r)
            z_all = u_perp_all @ Q_r
            z_anc_t = torch.tensor(z_all[eff_anc], dtype=torch.float64, device=device)
            z_eval_t = {k: torch.tensor(z_all[idx], dtype=torch.float64, device=device) for k, idx in eval_indices_dict.items()}
            spaces[("perp", r)] = (z_anc_t, z_eval_t)
            if r in (8, 16):
                raw_lp = u_perp_all @ B_lin
                if d["is_reg"]:
                    lin_preds[("perp", r)] = {k: (raw_lp[idx] * ys_l[None, :] + ym_l[None, :]) for k, idx in eval_indices_dict.items()}
                else:
                    # Convert standardized score prediction to calibrated probability around prevalence ym_l
                    logit_bias = np.log(np.clip(ym_l, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_l, 1e-4, 1.0 - 1e-4))
                    lin_preds[("perp", r)] = {k: 1.0 / (1.0 + np.exp(-np.clip(raw_lp[idx] + logit_bias[None, :], -40.0, 40.0))) for k, idx in eval_indices_dict.items()}

            Q_r_no, B_lin_no, ym_no, ys_no = fit_orthonormal_simpls_basis(u_cent_all[anchor_idx], y_anc, obs_anc, r=r)
            z_no_all = u_cent_all @ Q_r_no
            z_no_anc_t = torch.tensor(z_no_all[eff_anc], dtype=torch.float64, device=device)
            z_no_eval_t = {k: torch.tensor(z_no_all[idx], dtype=torch.float64, device=device) for k, idx in eval_indices_dict.items()}
            spaces[("noperp", r)] = (z_no_anc_t, z_no_eval_t)
            if r in (8, 16):
                raw_lp_no = u_cent_all @ B_lin_no
                if d["is_reg"]:
                    lin_preds[("noperp", r)] = {k: (raw_lp_no[idx] * ys_no[None, :] + ym_no[None, :]) for k, idx in eval_indices_dict.items()}
                else:
                    logit_bias_no = np.log(np.clip(ym_no, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_no, 1e-4, 1.0 - 1e-4))
                    lin_preds[("noperp", r)] = {k: 1.0 / (1.0 + np.exp(-np.clip(raw_lp_no[idx] + logit_bias_no[None, :], -40.0, 40.0))) for k, idx in eval_indices_dict.items()}

        return spaces, lin_preds

    mtr_spaces, mtr_lin = build_fm_spaces(u_mtr_all)
    mlm_spaces, mlm_lin = build_fm_spaces(u_mlm_all)

    return {
        "anchor_idx": anchor_idx,
        "eff_anc": eff_anc,
        "B_anc": B_anc,
        "B_eval": B_eval,
        "S_mv_anc": S_mv_anc,
        "S_mv_eval": S_mv_eval,
        "alt_S": alt_S,
        "mtr_spaces": mtr_spaces,
        "mtr_lin": mtr_lin,
        "mlm_spaces": mlm_spaces,
        "mlm_lin": mlm_lin,
    }


def eval_single_kernel_config(
    bundle: Dict[str, object],
    d: Dict[str, object],
    mu: float,
    eta: float,
    r: int,
    C_list: Tuple[float, ...],
    fm_source: str = "mtr",
    orth_mode: str = "perp",
    t_mode: str = "rawcount_mv",
    standalone_e: bool = False,
) -> Dict[float, Dict[str, np.ndarray]]:
    """Evaluate all C in C_list for a fixed (mu, eta, r) kernel on bundle."""
    anchor_idx = bundle["anchor_idx"]
    eff_anc = bundle["eff_anc"]
    is_nystrom = len(eff_anc) < len(anchor_idx)
    is_reg = bool(d["is_reg"])

    if standalone_e:
        Base_anc = torch.ones_like(bundle["B_anc"])
        Base_eval = {k: torch.ones_like(v) for k, v in bundle["B_eval"].items()}
    else:
        if t_mode == "rawcount_mv":
            S_a, S_e = bundle["S_mv_anc"], bundle["S_mv_eval"]
        else:
            S_a, S_e = bundle["alt_S"][t_mode]
        if mu <= 0.0:
            Base_anc = bundle["B_anc"]
            Base_eval = dict(bundle["B_eval"])
        else:
            Base_anc = bundle["B_anc"] * torch.exp(-mu * (1.0 - S_a))
            Base_eval = {k: bundle["B_eval"][k] * torch.exp(-mu * (1.0 - S_e[k])) for k in S_e}

    if eta <= 0.0:
        K_mm = Base_anc
        K_eval = Base_eval
    else:
        spaces = bundle["mtr_spaces"] if fm_source == "mtr" else bundle["mlm_spaces"]
        z_a, z_e = spaces[(orth_mode, r)]
        E_a = compute_factor_E_FM(z_a, z_a, eta)
        K_mm = Base_anc * E_a
        K_eval = {k: Base_eval[k] * compute_factor_E_FM(z_e[k], z_a, eta) for k in Base_eval}

    R_proj, lam_pos = spectral_factor_from_gram(K_mm)
    if not is_nystrom:
        Phi_anc = K_mm @ R_proj
    else:
        Phi_anc = K_eval["train_full"] @ R_proj
    Phi_eval = {k: K_eval[k] @ R_proj for k in K_eval if k != "train_full"}

    y_anc = d["y"][anchor_idx]
    obs_anc = d["observed"][anchor_idx]
    preds_by_c: Dict[float, Dict[str, np.ndarray]] = {}

    if is_reg and not is_nystrom and y_anc.shape[1] == 1 and obs_anc.all():
        ym = float(y_anc[:, 0].mean())
        ys = max(float(y_anc[:, 0].std()), 1e-8)
        y_std_t = torch.tensor((y_anc[:, 0] - ym) / ys, dtype=torch.float64, device=Phi_anc.device)
        for C in C_list:
            w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_anc, lam_pos, y_std_t, C=C)
            preds_by_c[C] = {
                k: ((Phi_eval[k] @ w_sm + b_sm).cpu().numpy() * ys + ym)
                for k in Phi_eval
            }
    else:
        for C in C_list:
            B_eff, b_vec, ym_v, ys_v = solve_kronecker_lbfgs(
                Phi_anc, y_anc, obs_anc, C=C, Omega_np=None, is_reg=is_reg, max_iter=80
            )
            preds_by_c[C] = {
                k: predict_from_weights(Phi_eval[k], B_eff, b_vec, ym_v, ys_v, is_reg=is_reg)
                for k in Phi_eval
            }
    return preds_by_c


# ---------------------------------------------------------------------------
# Run Full Single-Task Suite on a Small/Medium Dataset (6 ADME + 5 CLS)
# ---------------------------------------------------------------------------

def evaluate_small_medium_dataset(ds: str, device: torch.device) -> Dict[str, object]:
    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    is_reg = bool(d["is_reg"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
    u_mlm = np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64)

    folds = (
        build_forward_time_folds(len(tr_idx), n_blocks=4)
        if is_reg
        else build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    )

    fold_bundles = []
    for f_tr_loc, f_va_loc in folds:
        anc_global = tr_idx[f_tr_loc]
        eval_dict = {"oof_val": tr_idx[f_va_loc], "hold_val": va_idx}
        fb = build_anchor_bundle(
            d, anc_global, eval_dict, u_mtr, u_mlm, device,
            landmarks_sub_idx=None, compute_alt_t_modes=True,
        )
        fold_bundles.append(fb)

    full_bundle = build_anchor_bundle(
        d, tr_idx, {"val": va_idx, "test": te_idx}, u_mtr, u_mlm, device,
        landmarks_sub_idx=None, compute_alt_t_modes=True,
    )

    def score_oof_val(fold_oof_list: List[np.ndarray], fold_val_list: List[np.ndarray]) -> Tuple[float, float, float]:
        if is_reg:
            return compute_oof_and_val_score_reg(folds, fold_oof_list, fold_val_list, y_tr, y_va)
        return compute_oof_and_val_score_cls(folds, fold_oof_list, fold_val_list, y_tr, obs_tr, y_va, obs_va)

    def val_only_metric(pred_va: np.ndarray) -> float:
        return pearson_r(y_va[:, 0], pred_va[:, 0]) if is_reg else macro_observed_auc(y_va, pred_va, obs_va)

    def test_metric(pred_te: np.ndarray) -> float:
        return pearson_r(y_te[:, 0], pred_te[:, 0]) if is_reg else macro_observed_auc(y_te, pred_te, obs_te)

    # --- Block 1 (R003): Classical Backbone Variants (eta = 0) ---
    c_grid_b1 = C_GRID if is_reg else (0.1, 1.0, 10.0, 100.0)
    classical_arms = {}
    for t_mode, arm_name in [
        ("bin_single", "Exact_B_Tbin"),
        ("bin_rich", "Exact_B_TBinRich"),
        ("rawcount_mv", "Exact_B_TMV"),
    ]:
        best_sc = -1e9
        best_hp = None
        best_fold_oofs = None
        best_fold_vals = None
        for mu in MU_GRID:
            fold_preds_by_c = [
                eval_single_kernel_config(fb, d, mu=mu, eta=0.0, r=-1, C_list=c_grid_b1, t_mode=t_mode)
                for fb in fold_bundles
            ]
            for C in c_grid_b1:
                f_oofs = [fp_c[C]["oof_val"] for fp_c in fold_preds_by_c]
                f_vals = [fp_c[C]["hold_val"] for fp_c in fold_preds_by_c]
                sc, m_oof, m_val = score_oof_val(f_oofs, f_vals)
                if sc > best_sc + 1e-12:
                    best_sc = sc
                    best_hp = (mu, C, m_oof, m_val)
                    best_fold_oofs = f_oofs
                    best_fold_vals = f_vals
        mu_star, c_star, m_oof_s, m_val_s = best_hp
        full_preds = eval_single_kernel_config(full_bundle, d, mu=mu_star, eta=0.0, r=-1, C_list=(c_star,), t_mode=t_mode)[c_star]
        classical_arms[arm_name] = {
            "mu": mu_star,
            "C": c_star,
            "score_comb": best_sc,
            "metric_oof": m_oof_s,
            "metric_val": m_val_s,
            "fold_oofs": best_fold_oofs,
            "fold_vals": best_fold_vals,
            "pred_val": full_preds["val"],
            "pred_test": full_preds["test"],
            "test_score": test_metric(full_preds["test"]),
        }

    mu_star_tmv = classical_arms["Exact_B_TMV"]["mu"]
    c_star_tmv = classical_arms["Exact_B_TMV"]["C"]
    mu_cand_fm = MU_GRID if is_reg else (tuple(sorted(set([mu_star_tmv, 0.5]))) if d["y"].shape[1] <= 2 else (mu_star_tmv,))
    c_cand_fm = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, c_star_tmv])))

    # --- Block 2 (R005, R006, R007): OOF-Gated MolResK & Mechanism Controls ---
    def run_cobgt_fm_pipeline(fm_source: str, orth_mode: str) -> Dict[str, object]:
        profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float]] = {}
        s0 = classical_arms["Exact_B_TMV"]["score_comb"]
        mu0 = classical_arms["Exact_B_TMV"]["mu"]
        c0 = classical_arms["Exact_B_TMV"]["C"]
        profiled[(0.0, -1)] = (s0, mu0, c0, classical_arms["Exact_B_TMV"]["metric_oof"], classical_arms["Exact_B_TMV"]["metric_val"])

        for r in (8, 16, -1):
            for eta in (0.05, 0.15, 0.3, 0.6):
                best_cell = (-1e9, 0.0, 1.0, 0.0, 0.0)
                for mu in mu_cand_fm:
                    fold_preds_by_c = [
                        eval_single_kernel_config(
                            fb, d, mu=mu, eta=eta, r=r, C_list=c_cand_fm,
                            fm_source=fm_source, orth_mode=orth_mode, t_mode="rawcount_mv",
                        )
                        for fb in fold_bundles
                    ]
                    for C in c_cand_fm:
                        sc, m_oof, m_val = score_oof_val(
                            [fp_c[C]["oof_val"] for fp_c in fold_preds_by_c],
                            [fp_c[C]["hold_val"] for fp_c in fold_preds_by_c],
                        )
                        if sc > best_cell[0] + 1e-12:
                            best_cell = (sc, mu, C, m_oof, m_val)
                profiled[(eta, r)] = best_cell

        best_inf_eta = max((0.05, 0.15, 0.3, 0.6), key=lambda e: profiled[(e, -1)][0])
        s_inf, mu_inf, c_inf, oof_inf, val_inf = profiled[(best_inf_eta, -1)]

        best_r8_eta = max((0.05, 0.15, 0.3, 0.6), key=lambda e: profiled[(e, 8)][0])
        best_r16_eta = max((0.05, 0.15, 0.3, 0.6), key=lambda e: profiled[(e, 16)][0])
        if profiled[(best_r16_eta, 16)][0] >= profiled[(best_r8_eta, 8)][0] + DELTA_OOF:
            r_fin, eta_fin = 16, best_r16_eta
        else:
            r_fin, eta_fin = 8, best_r8_eta
        s_fin, mu_fin, c_fin, oof_fin, val_fin = profiled[(eta_fin, r_fin)]

        if s_fin >= max(s0, s_inf) + DELTA_OOF:
            chosen = (mu_fin, c_fin, eta_fin, r_fin, s_fin, oof_fin, val_fin, "finite_krylov")
        elif s_inf >= s0 + DELTA_OOF:
            chosen = (mu_inf, c_inf, best_inf_eta, -1, s_inf, oof_inf, val_inf, "full_rank_fm")
        else:
            chosen = (mu0, c0, 0.0, -1, s0, classical_arms["Exact_B_TMV"]["metric_oof"], classical_arms["Exact_B_TMV"]["metric_val"], "classical_fallback")

        mu_hat, c_hat, eta_hat, r_hat, sc_hat, oof_hat, val_hat, regime = chosen
        full_preds = eval_single_kernel_config(
            full_bundle, d, mu=mu_hat, eta=eta_hat, r=r_hat, C_list=(c_hat,),
            fm_source=fm_source, orth_mode=orth_mode, t_mode="rawcount_mv",
        )[c_hat]

        return {
            "chosen": {
                "mu": mu_hat, "C": c_hat, "eta": eta_hat, "r": "inf" if r_hat == -1 else r_hat,
                "regime": regime, "score_comb": sc_hat, "metric_oof": oof_hat, "metric_val": val_hat,
            },
            "pred_val": full_preds["val"],
            "pred_test": full_preds["test"],
            "test_score": test_metric(full_preds["test"]),
            "profiled_inf": {
                "mu": mu_inf, "C": c_inf, "eta": best_inf_eta, "score_comb": s_inf,
                "pred_test": eval_single_kernel_config(
                    full_bundle, d, mu=mu_inf, eta=best_inf_eta, r=-1, C_list=(c_inf,),
                    fm_source=fm_source, orth_mode=orth_mode, t_mode="rawcount_mv",
                )[c_inf]["test"],
            },
        }

    cobgt_fm_mtr = run_cobgt_fm_pipeline(fm_source="mtr", orth_mode="perp")
    cobgt_fm_mlm = run_cobgt_fm_pipeline(fm_source="mlm", orth_mode="perp")
    cobgt_fm_noperp = run_cobgt_fm_pipeline(fm_source="mtr", orth_mode="noperp")

    raw_fm_test_pred = (
        cobgt_fm_noperp["profiled_inf"]["pred_test"]
        if cobgt_fm_noperp["profiled_inf"]["score_comb"] >= classical_arms["Exact_B_TMV"]["score_comb"] + DELTA_OOF
        else classical_arms["Exact_B_TMV"]["pred_test"]
    )

    # Control: In-Sample Krylov E_FM (orth_mode="perp", Q_r fitted to full y_tr, selected on official val only without OOF gate!)
    best_insample = (-1e9, None, None)
    for r in (8, 16):
        for eta in (0.05, 0.15, 0.3, 0.6):
            for mu in mu_cand_fm:
                preds_c = eval_single_kernel_config(
                    full_bundle, d, mu=mu, eta=eta, r=r, C_list=c_cand_fm,
                    fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv",
                )
                for C, pv_pt in preds_c.items():
                    sv = val_only_metric(pv_pt["val"])
                    if sv > best_insample[0] + 1e-12:
                        best_insample = (sv, pv_pt["test"], {"mu": mu, "eta": eta, "r": r, "C": C, "val_score": sv})

    # Control: Standalone E_FM (mu=0, B=1, pure MolDeBERTa kernel)
    best_e_only = (-1e9, None)
    for r in (8, 16, -1):
        for eta in (0.15, 0.3, 0.6):
            fold_preds_by_c = [
                eval_single_kernel_config(fb, d, mu=0.0, eta=eta, r=r, C_list=c_cand_fm, fm_source="mtr", orth_mode="noperp", standalone_e=True)
                for fb in fold_bundles
            ]
            for C in c_cand_fm:
                sc, _, _ = score_oof_val([fp_c[C]["oof_val"] for fp_c in fold_preds_by_c], [fp_c[C]["hold_val"] for fp_c in fold_preds_by_c])
                if sc > best_e_only[0] + 1e-12:
                    best_e_only = (sc, (eta, r, C))
    eta_eo, r_eo, c_eo = best_e_only[1]
    e_only_test_pred = eval_single_kernel_config(
        full_bundle, d, mu=0.0, eta=eta_eo, r=r_eo, C_list=(c_eo,), fm_source="mtr", orth_mode="noperp", standalone_e=True
    )[c_eo]["test"]

    # Control: Wijaya & Babaei (ICML 2026) Standalone Linear MFM-PLS & Additive (selected via OOF+val!)
    best_lin = (-1e9, None, None, None, None, None)
    for r in (8, 16):
        oof_l = [fb["mtr_lin"][("noperp", r)]["oof_val"] for fb in fold_bundles]
        val_l = [fb["mtr_lin"][("noperp", r)]["hold_val"] for fb in fold_bundles]
        sc_l, _, _ = score_oof_val(oof_l, val_l)
        if sc_l > best_lin[0]:
            best_lin = (sc_l, r, oof_l, val_l, full_bundle["mtr_lin"][("noperp", r)]["val"], full_bundle["mtr_lin"][("noperp", r)]["test"])
    lin_oof_list, lin_val_list, lin_pls_val, lin_pls_test = best_lin[2], best_lin[3], best_lin[4], best_lin[5]

    tmv_oofs = classical_arms["Exact_B_TMV"]["fold_oofs"]
    tmv_vals = classical_arms["Exact_B_TMV"]["fold_vals"]
    tmv_test = classical_arms["Exact_B_TMV"]["pred_test"]
    best_add = (-1e9, None, 0.0)
    for alpha_b in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        blend_oofs = [(1.0 - alpha_b) * o0 + alpha_b * o1 for o0, o1 in zip(tmv_oofs, lin_oof_list)]
        blend_vals = [(1.0 - alpha_b) * v0 + alpha_b * v1 for v0, v1 in zip(tmv_vals, lin_val_list)]
        sc_b, _, _ = score_oof_val(blend_oofs, blend_vals)
        if sc_b > best_add[0] + 1e-12:
            best_add = (sc_b, (1.0 - alpha_b) * tmv_test + alpha_b * lin_pls_test, alpha_b)
    add_pls_test = best_add[1]

    # Save standardized per-fold OOF predictions of winning single-task MolResK (mtr) for Milestone M3!
    ch = cobgt_fm_mtr["chosen"]
    r_ch_int = -1 if ch["r"] == "inf" else int(ch["r"])
    oof_full_mat = np.zeros_like(y_tr, dtype=np.float64)
    for (_, f_va_loc), fb in zip(folds, fold_bundles):
        p_f = eval_single_kernel_config(
            fb, d, mu=ch["mu"], eta=ch["eta"], r=r_ch_int, C_list=(ch["C"],),
            fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv",
        )[ch["C"]]["oof_val"]
        # Standardize per fold and per task so inter-fold offsets never bias Omega_OOF
        p_f_std = np.zeros_like(p_f)
        for t in range(p_f.shape[1]):
            col = p_f[:, t]
            sd_c = float(col.std())
            p_f_std[:, t] = (col - float(col.mean())) / sd_c if sd_c > 1e-12 else 0.0
        oof_full_mat[f_va_loc] = p_f_std

    np.savez_compressed(
        CACHE_DIR / f"single_task_oof_{ds}.npz",
        oof_preds=oof_full_mat,
        val_preds=cobgt_fm_mtr["pred_val"],
        test_preds=cobgt_fm_mtr["pred_test"],
        chosen_json=json.dumps(ch),
    )

    boot_fn = (
        (lambda p_new, p_base: paired_bootstrap_reg(y_te[:, 0], p_new[:, 0], p_base[:, 0]))
        if is_reg
        else (lambda p_new, p_base: paired_bootstrap_cls(y_te, obs_te, p_new, p_base))
    )

    out_ds = {
        "dataset": ds,
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Exact_B_Tbin": round(classical_arms["Exact_B_Tbin"]["test_score"], 4),
            "Exact_B_TBinRich": round(classical_arms["Exact_B_TBinRich"]["test_score"], 4),
            "Exact_B_TMV": round(classical_arms["Exact_B_TMV"]["test_score"], 4),
            "Linear_MFM_PLS_ICML26": round(test_metric(lin_pls_test), 4),
            "Additive_BTMV_LinPLS": round(test_metric(add_pls_test), 4),
            "Standalone_E_FM": round(test_metric(e_only_test_pred), 4),
            "Raw_FM": round(test_metric(raw_fm_test_pred), 4),
            "InSample_PLS_NoOOF": round(test_metric(best_insample[1]), 4),
            "NoThetaP_OOF_EFM": round(cobgt_fm_noperp["test_score"], 4),
            "CoBGT_FM_MolDeBERTa_mtr": round(cobgt_fm_mtr["test_score"], 4),
            "CoBGT_FM_DistilBERT_MLM": round(cobgt_fm_mlm["test_score"], 4),
        },
        "chosen_configs": {
            "Exact_B_TMV": {k: classical_arms["Exact_B_TMV"][k] for k in ("mu", "C", "score_comb", "metric_oof", "metric_val")},
            "CoBGT_FM_MolDeBERTa_mtr": cobgt_fm_mtr["chosen"],
            "CoBGT_FM_DistilBERT_MLM": cobgt_fm_mlm["chosen"],
            "InSample_PLS_NoOOF": best_insample[2],
            "Additive_alpha": best_add[2],
        },
        "paired_bootstrap_vs_Exact_B_TMV": {
            "CoBGT_FM_mtr_vs_B_TMV": boot_fn(cobgt_fm_mtr["pred_test"], tmv_test),
            "CoBGT_FM_MLM_vs_B_TMV": boot_fn(cobgt_fm_mlm["pred_test"], tmv_test),
            "InSample_PLS_vs_B_TMV": boot_fn(best_insample[1], tmv_test),
        },
        "paired_bootstrap_CoBGT_FM_mtr_vs_controls": {
            "vs_Exact_B_Tbin": boot_fn(cobgt_fm_mtr["pred_test"], classical_arms["Exact_B_Tbin"]["pred_test"]),
            "vs_Linear_MFM_PLS": boot_fn(cobgt_fm_mtr["pred_test"], lin_pls_test),
            "vs_Additive_LinPLS": boot_fn(cobgt_fm_mtr["pred_test"], add_pls_test),
            "vs_Raw_FM": boot_fn(cobgt_fm_mtr["pred_test"], raw_fm_test_pred),
            "vs_InSample_PLS": boot_fn(cobgt_fm_mtr["pred_test"], best_insample[1]),
            "vs_NoThetaP": boot_fn(cobgt_fm_mtr["pred_test"], cobgt_fm_noperp["pred_test"]),
        },
    }
    if is_reg:
        out_ds["secondary_metrics_CoBGT_FM_mtr"] = reg_secondary_metrics(y_te[:, 0], cobgt_fm_mtr["pred_test"][:, 0])
        out_ds["secondary_metrics_Exact_B_TMV"] = reg_secondary_metrics(y_te[:, 0], tmv_test[:, 0])

    s = out_ds["scores"]
    print(
        f"[{ds:13s}] B_Tbin={s['Exact_B_Tbin']:.4f} | B_TMV={s['Exact_B_TMV']:.4f} | "
        f"LinPLS={s['Linear_MFM_PLS_ICML26']:.4f} | AddPLS={s['Additive_BTMV_LinPLS']:.4f} | "
        f"InSamp={s['InSample_PLS_NoOOF']:.4f} | RawFM={s['Raw_FM']:.4f} | "
        f"CoBGT_FM(mtr)={s['CoBGT_FM_MolDeBERTa_mtr']:.4f} ({cobgt_fm_mtr['chosen']['regime']}) | "
        f"CoBGT_FM(MLM)={s['CoBGT_FM_DistilBERT_MLM']:.4f} [{out_ds['elapsed_s']}s]",
        flush=True,
    )
    return out_ds


# ---------------------------------------------------------------------------
# Run Screening-Scale Nyström Suite on HIV (41k) & MUV (93k) (Fixing B2)
# ---------------------------------------------------------------------------

def evaluate_large_nystrom_dataset(ds: str, device: torch.device) -> Dict[str, object]:
    """Full OOF-isolated Nyström evaluation on HIV (41k) & MUV (93k) across 5 landmark seeds
    plus all Block 1 & Block 2 controls and m in {1024, 2048, 4096} sensitivity.
    """
    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
    u_mlm = np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64)

    # 5 scaffold OOF folds on D_tr
    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    p_all_shared, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
    c_bin_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="bin_single")
    c_br_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="bin_rich")

    def precompute_landmark_tables(
        m_landmarks: int, seed: int, need_bin: bool = True, need_br: bool = False
    ) -> Dict[str, object]:
        lm_local = select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=m_landmarks, seed=seed)
        lm_global = tr_idx[lm_local]

        p_all = p_all_shared
        P_lm = torch.tensor(p_all[lm_global], dtype=torch.float64, device=device)
        B_mm, gamma_a = compute_factor_B(P_lm, P_lm, d["w0"], d["gamma_override"])

        def get_B_split(idx_arr):
            outs = []
            for i in range(0, len(idx_arr), 4096):
                sl = idx_arr[i : i + 4096]
                Pq = torch.tensor(p_all[sl], dtype=torch.float64, device=device)
                b_blk, _ = compute_factor_B(Pq, P_lm, d["w0"], gamma_a)
                outs.append(b_blk.float().cpu())
            return torch.cat(outs, dim=0)

        B_tr_cpu = get_B_split(tr_idx)
        B_va_gpu = get_B_split(va_idx).to(device=device, dtype=torch.float64)
        B_te_gpu = get_B_split(te_idx).to(device=device, dtype=torch.float64)

        S_mv_mm = compute_S_MM_tiled(c_mv_all[lm_global], c_mv_all[lm_global], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
        S_mv_tr_cpu = compute_S_MM_tiled(c_mv_all[tr_idx], c_mv_all[lm_global], device=device, binary_fast=False).cpu()
        S_mv_va_gpu = compute_S_MM_tiled(c_mv_all[va_idx], c_mv_all[lm_global], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
        S_mv_te_gpu = compute_S_MM_tiled(c_mv_all[te_idx], c_mv_all[lm_global], device=device, binary_fast=False).to(device=device, dtype=torch.float64)

        if need_bin:
            S_bin_mm = compute_S_MM_tiled(c_bin_all[lm_global], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            S_bin_tr_cpu = compute_S_MM_tiled(c_bin_all[tr_idx], c_bin_all[lm_global], device=device, binary_fast=True).cpu()
            S_bin_va_gpu = compute_S_MM_tiled(c_bin_all[va_idx], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            S_bin_te_gpu = compute_S_MM_tiled(c_bin_all[te_idx], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            s_bin_tuple = (S_bin_mm, S_bin_tr_cpu, S_bin_va_gpu, S_bin_te_gpu)
        else:
            s_bin_tuple = None

        if need_br:
            S_br_mm = compute_S_MM_tiled(c_br_all[lm_global], c_br_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            S_br_tr_cpu = compute_S_MM_tiled(c_br_all[tr_idx], c_br_all[lm_global], device=device, binary_fast=True).cpu()
            S_br_va_gpu = compute_S_MM_tiled(c_br_all[va_idx], c_br_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            S_br_te_gpu = compute_S_MM_tiled(c_br_all[te_idx], c_br_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
            s_br_tuple = (S_br_mm, S_br_tr_cpu, S_br_va_gpu, S_br_te_gpu)
        else:
            s_br_tuple = None

        return {
            "lm_local": lm_local,
            "lm_global": lm_global,
            "p_all": p_all,
            "B_mm": B_mm, "B_tr_cpu": B_tr_cpu, "B_va_gpu": B_va_gpu, "B_te_gpu": B_te_gpu,
            "S_mv": (S_mv_mm, S_mv_tr_cpu, S_mv_va_gpu, S_mv_te_gpu),
            "S_bin": s_bin_tuple,
            "S_br": s_br_tuple,
        }

    def build_phi_full_and_folds(
        tbl: Dict[str, object],
        mu: float,
        eta: float,
        r: int,
        fm_source: str = "mtr",
        orth_mode: str = "perp",
        t_mode: str = "rawcount_mv",
        standalone_e: bool = False,
        include_folds: bool = True,
    ):
        """Construct full-train Phi and (optionally) leak-free OOF fold Phi matrices where each fold k
        fits Theta_P(A_k) and Q_r(A_k) strictly on A_k = D_tr^{(-k)} and restricts landmarks to M_k = M cap A_k!
        """
        lm_local = tbl["lm_local"]
        lm_global = tbl["lm_global"]
        B_mm, B_tr_cpu, B_va_gpu, B_te_gpu = tbl["B_mm"], tbl["B_tr_cpu"], tbl["B_va_gpu"], tbl["B_te_gpu"]
        S_mm, S_tr_cpu, S_va_gpu, S_te_gpu = (
            tbl["S_mv"] if t_mode == "rawcount_mv" else (tbl["S_bin"] if t_mode == "bin_single" else tbl["S_br"])
        )
        u_src = u_mtr if fm_source == "mtr" else u_mlm

        # Full D_tr representation
        if eta > 0.0:
            p_all_f = p_all_shared
            u_base_f = fit_descriptor_residualizer(p_all_f, u_src, tr_idx) if orth_mode == "perp" else (u_src - u_src[tr_idx].mean(axis=0, keepdims=True))
            Q_f, _, _, _ = fit_orthonormal_simpls_basis(u_base_f[tr_idx], y_tr, obs_tr, r=r)
            z_full = u_base_f @ Q_f
            z_lm = torch.tensor(z_full[lm_global], dtype=torch.float64, device=device)
            z_va = torch.tensor(z_full[va_idx], dtype=torch.float64, device=device)
            z_te = torch.tensor(z_full[te_idx], dtype=torch.float64, device=device)
            E_mm = compute_factor_E_FM(z_lm, z_lm, eta)
            E_va = compute_factor_E_FM(z_va, z_lm, eta)
            E_te = compute_factor_E_FM(z_te, z_lm, eta)
        else:
            z_full = None
            z_lm = None
            E_mm = torch.ones_like(B_mm)
            E_va = torch.ones_like(B_va_gpu)
            E_te = torch.ones_like(B_te_gpu)

        if standalone_e:
            Base_mm = torch.ones_like(B_mm)
            Base_va = torch.ones_like(B_va_gpu)
            Base_te = torch.ones_like(B_te_gpu)
        else:
            Base_mm = B_mm if mu <= 0.0 else B_mm * torch.exp(-mu * (1.0 - S_mm))
            Base_va = B_va_gpu if mu <= 0.0 else B_va_gpu * torch.exp(-mu * (1.0 - S_va_gpu))
            Base_te = B_te_gpu if mu <= 0.0 else B_te_gpu * torch.exp(-mu * (1.0 - S_te_gpu))

        R_full, _ = spectral_factor_from_gram(Base_mm * E_mm, rel_tol=1e-7)
        R_full_32 = R_full.float()
        Phi_va_full = (Base_va * E_va) @ R_full
        Phi_te_full = (Base_te * E_te) @ R_full

        phi_tr_chunks = []
        base_tr_lm_cpu_chunks = []
        for i in range(0, len(tr_idx), 8192):
            ie = min(i + 8192, len(tr_idx))
            if standalone_e:
                b_c32 = torch.ones((ie - i, len(lm_global)), dtype=torch.float32, device=device)
            else:
                b_c32 = B_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
                if mu > 0.0:
                    s_c32 = S_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
                    b_c32 = b_c32 * torch.exp(-mu * (1.0 - s_c32))
            if include_folds:
                base_tr_lm_cpu_chunks.append(b_c32.cpu())
            if eta > 0.0 and z_full is not None:
                z_c = torch.tensor(z_full[tr_idx[i:ie]], dtype=torch.float64, device=device)
                k_c32 = b_c32 * compute_factor_E_FM(z_c, z_lm, eta).float()
            else:
                k_c32 = b_c32
            phi_tr_chunks.append((k_c32 @ R_full_32).double())
        Phi_tr_full = torch.cat(phi_tr_chunks, dim=0)

        if not include_folds:
            return Phi_tr_full, Phi_va_full, Phi_te_full, []

        Base_tr_lm_cpu = torch.cat(base_tr_lm_cpu_chunks, dim=0)

        # Build leak-free OOF fold Phi matrices (restricting landmarks to M_k = M cap A_k)
        fold_phis = []
        for f_tr_loc, f_va_loc in folds:
            anc_g = tr_idx[f_tr_loc]
            in_a_mask = np.isin(lm_local, f_tr_loc)
            lm_sub_pos = np.where(in_a_mask)[0]
            lm_sub_pos_t = torch.tensor(lm_sub_pos, dtype=torch.long, device=device)
            lm_sub_global = lm_global[lm_sub_pos]

            if standalone_e:
                Base_mm_k = torch.ones((len(lm_sub_pos), len(lm_sub_pos)), dtype=torch.float64, device=device)
                Base_va_k = torch.ones((len(va_idx), len(lm_sub_pos)), dtype=torch.float64, device=device)
            else:
                Base_mm_k = Base_mm[lm_sub_pos_t][:, lm_sub_pos_t]
                Base_va_k = Base_va[:, lm_sub_pos_t]

            if eta > 0.0:
                p_all_k, _ = standardize_descriptors_on_anchor(d["phys_raw"], anc_g)
                u_base_k = fit_descriptor_residualizer(p_all_k, u_src, anc_g) if orth_mode == "perp" else (u_src - u_src[anc_g].mean(axis=0, keepdims=True))
                Q_k, _, _, _ = fit_orthonormal_simpls_basis(u_base_k[anc_g], y_tr[f_tr_loc], obs_tr[f_tr_loc], r=r)
                z_k = u_base_k @ Q_k
                z_lm_k = torch.tensor(z_k[lm_sub_global], dtype=torch.float64, device=device)
                z_va_k = torch.tensor(z_k[va_idx], dtype=torch.float64, device=device)
                E_mm_k = compute_factor_E_FM(z_lm_k, z_lm_k, eta)
                E_va_k = compute_factor_E_FM(z_va_k, z_lm_k, eta)
            else:
                z_k = None
                z_lm_k = None
                E_mm_k = torch.ones_like(Base_mm_k)
                E_va_k = torch.ones_like(Base_va_k)

            R_k, _ = spectral_factor_from_gram(Base_mm_k * E_mm_k, rel_tol=1e-7)
            R_k_32 = R_k.float()
            Phi_hold_val_k = (Base_va_k * E_va_k) @ R_k

            def map_tr_subset(sub_loc: np.ndarray) -> torch.Tensor:
                chunks = []
                for i in range(0, len(sub_loc), 8192):
                    sl_loc = sub_loc[i : i + 8192]
                    b_c32 = Base_tr_lm_cpu[sl_loc][:, lm_sub_pos].to(device=device, dtype=torch.float32)
                    if eta > 0.0 and z_k is not None:
                        z_c = torch.tensor(z_k[tr_idx[sl_loc]], dtype=torch.float64, device=device)
                        b_c32 = b_c32 * compute_factor_E_FM(z_c, z_lm_k, eta).float()
                    chunks.append((b_c32 @ R_k_32).double())
                return torch.cat(chunks, dim=0)

            Phi_anc_k = map_tr_subset(f_tr_loc)
            Phi_oof_k = map_tr_subset(f_va_loc)
            fold_phis.append((f_tr_loc, f_va_loc, Phi_anc_k, Phi_oof_k, Phi_hold_val_k))

        return Phi_tr_full, Phi_va_full, Phi_te_full, fold_phis

    def eval_config_oof_and_test(
        tbl: Dict[str, object],
        mu: float,
        eta: float,
        r: int,
        c_list: Tuple[float, ...],
        fm_source: str = "mtr",
        orth_mode: str = "perp",
        t_mode: str = "rawcount_mv",
        standalone_e: bool = False,
        use_oof: bool = True,
    ):
        Phi_tr, Phi_va, Phi_te, fold_phis = build_phi_full_and_folds(
            tbl, mu=mu, eta=eta, r=r, fm_source=fm_source, orth_mode=orth_mode,
            t_mode=t_mode, standalone_e=standalone_e, include_folds=use_oof,
        )
        best_c_res = (-1e9, None, None, None, None)
        for C in c_list:
            B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(Phi_tr, y_tr, obs_tr, C=C, Omega_np=None, is_reg=False, max_iter=60)
            pv = predict_from_weights(Phi_va, B_ef, b_vf, ymf, ysf, is_reg=False)
            pte = predict_from_weights(Phi_te, B_ef, b_vf, ymf, ysf, is_reg=False)
            if not use_oof:
                sc = macro_observed_auc(y_va, pv, obs_va)
                oof_list = None
            else:
                oof_list, val_list = [], []
                for f_tr_loc, _, pa_k, po_k, ph_k in fold_phis:
                    B_k, b_k, ymk, ysk = solve_kronecker_lbfgs(pa_k, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=C, Omega_np=None, is_reg=False, max_iter=50)
                    oof_list.append(predict_from_weights(po_k, B_k, b_k, ymk, ysk, is_reg=False))
                    val_list.append(predict_from_weights(ph_k, B_k, b_k, ymk, ysk, is_reg=False))
                sc, _, _ = compute_oof_and_val_score_cls(folds, oof_list, val_list, y_tr, obs_tr, y_va, obs_va)
            if sc > best_c_res[0] + 1e-12:
                best_c_res = (sc, C, pv, pte, oof_list)
        return best_c_res  # (score, C, pred_val, pred_test, oof_list)

    # Full Block 1 & Block 2 evaluation on seed 42 (m = 2048)
    tbl42 = precompute_landmark_tables(m_landmarks=2048, seed=42, need_bin=True, need_br=True)
    c_grid_large = (0.1, 1.0, 10.0, 100.0)
    mu_grid_pos = (0.25, 0.5, 1.0, 2.0)

    # 1. B_only (mu = 0)
    res_b_only = eval_config_oof_and_test(tbl42, mu=0.0, eta=0.0, r=-1, c_list=c_grid_large, t_mode="rawcount_mv", use_oof=True)

    # 2. Exact_B_Tbin, Exact_B_TBinRich, Exact_B_TMV
    def sweep_mu_classical(t_mode_name: str):
        best = res_b_only + (0.0,)
        for mu in mu_grid_pos:
            cand = eval_config_oof_and_test(tbl42, mu=mu, eta=0.0, r=-1, c_list=c_grid_large, t_mode=t_mode_name, use_oof=True)
            if cand[0] > best[0] + 1e-12:
                best = cand + (mu,)
        return best  # (score, C, pv, pte, oof_list, mu)

    res_tbin = sweep_mu_classical("bin_single")
    res_tbr = sweep_mu_classical("bin_rich")
    res_tmv = sweep_mu_classical("rawcount_mv")
    s0, c0, pv_tmv, pte_tmv, oof_tmv, mu_star = res_tmv

    # 3. Parsimony-Gated MolResK (mtr, mlm, noperp) across r in {8, 16, -1}, eta in {0.15, 0.3}
    def run_parsimony_large(fm_source: str, orth_mode: str):
        profiled = {(0.0, -1): (s0, c0, pv_tmv, pte_tmv, oof_tmv)}
        for r_val in (8, 16, -1):
            for eta in (0.15, 0.3):
                profiled[(eta, r_val)] = eval_config_oof_and_test(
                    tbl42, mu=mu_star, eta=eta, r=r_val, c_list=(1.0, 10.0, 100.0),
                    fm_source=fm_source, orth_mode=orth_mode, t_mode="rawcount_mv", use_oof=True,
                )
        best_inf_eta = max((0.15, 0.3), key=lambda e: profiled[(e, -1)][0])
        res_inf = profiled[(best_inf_eta, -1)]

        best_r8_eta = max((0.15, 0.3), key=lambda e: profiled[(e, 8)][0])
        best_r16_eta = max((0.15, 0.3), key=lambda e: profiled[(e, 16)][0])
        if profiled[(best_r16_eta, 16)][0] >= profiled[(best_r8_eta, 8)][0] + DELTA_OOF:
            r_fin, eta_fin = 16, best_r16_eta
        else:
            r_fin, eta_fin = 8, best_r8_eta
        res_fin = profiled[(eta_fin, r_fin)]

        if res_fin[0] >= max(s0, res_inf[0]) + DELTA_OOF:
            win = res_fin + (eta_fin, r_fin, "finite_krylov")
        elif res_inf[0] >= s0 + DELTA_OOF:
            win = res_inf + (best_inf_eta, -1, "full_rank_fm")
        else:
            win = profiled[(0.0, -1)] + (0.0, -1, "classical_fallback")
        return win, res_inf  # win = (sc, C, pv, pte, oof_list, eta, r, regime)

    win_mtr, inf_mtr = run_parsimony_large("mtr", "perp")
    win_mlm, _ = run_parsimony_large("mlm", "perp")
    win_noperp, inf_noperp = run_parsimony_large("mtr", "noperp")
    pte_raw_fm = inf_noperp[3] if inf_noperp[0] >= s0 + DELTA_OOF else pte_tmv

    # 4. In-Sample PLS (orth_mode="perp", val-only selection without OOF gate)
    best_insamp = (-1e9, None, None)
    for r_val in (8, 16):
        for eta in (0.15, 0.3):
            cand = eval_config_oof_and_test(
                tbl42, mu=mu_star, eta=eta, r=r_val, c_list=(1.0, 10.0, 100.0),
                fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv", use_oof=False,
            )
            if cand[0] > best_insamp[0]:
                best_insamp = (cand[0], cand[3], {"mu": mu_star, "eta": eta, "r": r_val, "C": cand[1]})

    # 5. Standalone E_FM (mu=0, B=1)
    best_eonly = (-1e9, None)
    for r_val in (16, -1):
        cand = eval_config_oof_and_test(
            tbl42, mu=0.0, eta=0.3, r=r_val, c_list=(1.0, 10.0),
            fm_source="mtr", orth_mode="noperp", standalone_e=True, use_oof=True,
        )
        if cand[0] > best_eonly[0]:
            best_eonly = (cand[0], cand[3])

    # 6. Wijaya & Babaei (ICML 2026) Standalone Linear MFM-PLS & Additive (selected via OOF+val!)
    p_all_42 = tbl42["p_all"]
    u_cent_42 = u_mtr - u_mtr[tr_idx].mean(axis=0, keepdims=True)
    _, B_lin16, ym_l, _ = fit_orthonormal_simpls_basis(u_cent_42[tr_idx], y_tr, obs_tr, r=16)
    logit_b = np.log(np.clip(ym_l, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_l, 1e-4, 1.0 - 1e-4))
    lin_pls_val = 1.0 / (1.0 + np.exp(-np.clip(u_cent_42[va_idx] @ B_lin16 + logit_b[None, :], -40.0, 40.0)))
    lin_pls_test = 1.0 / (1.0 + np.exp(-np.clip(u_cent_42[te_idx] @ B_lin16 + logit_b[None, :], -40.0, 40.0)))

    lin_oof_list, lin_val_list = [], []
    for f_tr_loc, f_va_loc in folds:
        anc_g = tr_idx[f_tr_loc]
        uc_k = u_mtr - u_mtr[anc_g].mean(axis=0, keepdims=True)
        _, B_lk, ymk, _ = fit_orthonormal_simpls_basis(uc_k[anc_g], y_tr[f_tr_loc], obs_tr[f_tr_loc], r=16)
        lb_k = np.log(np.clip(ymk, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ymk, 1e-4, 1.0 - 1e-4))
        lin_oof_list.append(1.0 / (1.0 + np.exp(-np.clip(uc_k[tr_idx[f_va_loc]] @ B_lk + lb_k[None, :], -40.0, 40.0))))
        lin_val_list.append(1.0 / (1.0 + np.exp(-np.clip(uc_k[va_idx] @ B_lk + lb_k[None, :], -40.0, 40.0))))

    best_add = (-1e9, None, 0.0)
    for alpha_b in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        b_oofs = [(1.0 - alpha_b) * o0 + alpha_b * o1 for o0, o1 in zip(oof_tmv, lin_oof_list)]
        b_vals = [(1.0 - alpha_b) * pv_tmv + alpha_b * v1 for v1 in lin_val_list]
        sc_b, _, _ = compute_oof_and_val_score_cls(folds, b_oofs, b_vals, y_tr, obs_tr, y_va, obs_va)
        if sc_b > best_add[0] + 1e-12:
            best_add = (sc_b, (1.0 - alpha_b) * pte_tmv + alpha_b * lin_pls_test, alpha_b)

    # Save standardized OOF predictions for MUV / HIV so R008 & R009 can load them directly!
    oof_full_mat = np.zeros_like(y_tr, dtype=np.float64)
    for (_, f_va_loc), p_f in zip(folds, win_mtr[4]):
        p_f_std = np.zeros_like(p_f)
        for t in range(p_f.shape[1]):
            col = p_f[:, t]
            sd_c = float(col.std())
            p_f_std[:, t] = (col - float(col.mean())) / sd_c if sd_c > 1e-12 else 0.0
        oof_full_mat[f_va_loc] = p_f_std

    ch_large = {
        "mu": mu_star,
        "C": win_mtr[1],
        "eta": win_mtr[5],
        "r": "inf" if win_mtr[6] == -1 else win_mtr[6],
        "regime": win_mtr[7],
        "score_comb": win_mtr[0],
    }
    np.savez_compressed(
        CACHE_DIR / f"single_task_oof_{ds}.npz",
        oof_preds=oof_full_mat,
        val_preds=win_mtr[2],
        test_preds=win_mtr[3],
        chosen_json=json.dumps(ch_large),
    )

    # 5 Landmark Seeds (42..46) at m=2048 using locked (mu_star, ch_large)
    seeds_summary = {
        42: {
            "B_only": (macro_observed_auc(y_te, res_b_only[3], obs_te), res_b_only[3]),
            "Exact_B_Tbin": (macro_observed_auc(y_te, res_tbin[3], obs_te), res_tbin[3]),
            "Exact_B_TMV": (macro_observed_auc(y_te, pte_tmv, obs_te), pte_tmv),
            "CoBGT_FM_MolDeBERTa_mtr": (macro_observed_auc(y_te, win_mtr[3], obs_te), win_mtr[3]),
            "CoBGT_FM_DistilBERT_MLM": (macro_observed_auc(y_te, win_mlm[3], obs_te), win_mlm[3]),
        }
    }
    for s in (43, 44, 45, 46):
        ts = time.time()
        tbl_s = precompute_landmark_tables(m_landmarks=2048, seed=s, need_bin=True, need_br=False)
        rb_s = eval_config_oof_and_test(tbl_s, mu=0.0, eta=0.0, r=-1, c_list=(res_b_only[1],), t_mode="rawcount_mv", use_oof=False)
        rtb_s = eval_config_oof_and_test(tbl_s, mu=res_tbin[5], eta=0.0, r=-1, c_list=(res_tbin[1],), t_mode="bin_single", use_oof=False)
        rtmv_s = eval_config_oof_and_test(tbl_s, mu=mu_star, eta=0.0, r=-1, c_list=(c0,), t_mode="rawcount_mv", use_oof=False)
        rfm_s = eval_config_oof_and_test(tbl_s, mu=mu_star, eta=win_mtr[5], r=win_mtr[6], c_list=(win_mtr[1],), fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv", use_oof=False)
        rmlm_s = eval_config_oof_and_test(tbl_s, mu=mu_star, eta=win_mlm[5], r=win_mlm[6], c_list=(win_mlm[1],), fm_source="mlm", orth_mode="perp", t_mode="rawcount_mv", use_oof=False)
        seeds_summary[s] = {
            "B_only": (macro_observed_auc(y_te, rb_s[3], obs_te), rb_s[3]),
            "Exact_B_Tbin": (macro_observed_auc(y_te, rtb_s[3], obs_te), rtb_s[3]),
            "Exact_B_TMV": (macro_observed_auc(y_te, rtmv_s[3], obs_te), rtmv_s[3]),
            "CoBGT_FM_MolDeBERTa_mtr": (macro_observed_auc(y_te, rfm_s[3], obs_te), rfm_s[3]),
            "CoBGT_FM_DistilBERT_MLM": (macro_observed_auc(y_te, rmlm_s[3], obs_te), rmlm_s[3]),
        }
        print(
            f"[{ds:5s} seed={s} m=2048] B_only={seeds_summary[s]['B_only'][0]:.4f} | "
            f"B_Tbin={seeds_summary[s]['Exact_B_Tbin'][0]:.4f} | B_TMV={seeds_summary[s]['Exact_B_TMV'][0]:.4f} | "
            f"CoBGT_FM(mtr)={seeds_summary[s]['CoBGT_FM_MolDeBERTa_mtr'][0]:.4f} [{round(time.time()-ts, 1)}s]",
            flush=True,
        )

    # Landmark count sensitivity m in {1024, 2048, 4096} at seed 42
    m_sens = {"2048": {"Exact_B_TMV": round(seeds_summary[42]["Exact_B_TMV"][0], 4), "CoBGT_FM_MolDeBERTa_mtr": round(seeds_summary[42]["CoBGT_FM_MolDeBERTa_mtr"][0], 4)}}
    for m_val in (1024, 4096):
        tbl_m = precompute_landmark_tables(m_landmarks=m_val, seed=42, need_bin=False, need_br=False)
        rtmv_m = eval_config_oof_and_test(tbl_m, mu=mu_star, eta=0.0, r=-1, c_list=(c0,), t_mode="rawcount_mv", use_oof=False)
        rfm_m = eval_config_oof_and_test(tbl_m, mu=mu_star, eta=win_mtr[5], r=win_mtr[6], c_list=(win_mtr[1],), fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv", use_oof=False)
        m_sens[str(m_val)] = {
            "Exact_B_TMV": round(macro_observed_auc(y_te, rtmv_m[3], obs_te), 4),
            "CoBGT_FM_MolDeBERTa_mtr": round(macro_observed_auc(y_te, rfm_m[3], obs_te), 4),
        }

    def agg_5seed(key: str):
        vals = [seeds_summary[s][key][0] for s in (42, 43, 44, 45, 46)]
        ens_p = np.mean([seeds_summary[s][key][1] for s in (42, 43, 44, 45, 46)], axis=0)
        return {
            "seed42": round(vals[0], 4),
            "mean_5seed": round(float(np.mean(vals)), 4),
            "sd_5seed": round(float(np.std(vals)), 4),
            "ens_5seed_auc": round(macro_observed_auc(y_te, ens_p, obs_te), 4),
        }

    scores_42 = {
        "B_only": round(seeds_summary[42]["B_only"][0], 4),
        "Exact_B_Tbin": round(seeds_summary[42]["Exact_B_Tbin"][0], 4),
        "Exact_B_TBinRich": round(macro_observed_auc(y_te, res_tbr[3], obs_te), 4),
        "Exact_B_TMV": round(seeds_summary[42]["Exact_B_TMV"][0], 4),
        "Linear_MFM_PLS_ICML26": round(macro_observed_auc(y_te, lin_pls_test, obs_te), 4),
        "Additive_BTMV_LinPLS": round(macro_observed_auc(y_te, best_add[1], obs_te), 4),
        "Standalone_E_FM": round(macro_observed_auc(y_te, best_eonly[1], obs_te), 4),
        "Raw_FM": round(macro_observed_auc(y_te, pte_raw_fm, obs_te), 4),
        "InSample_PLS_NoOOF": round(macro_observed_auc(y_te, best_insamp[1], obs_te), 4),
        "NoThetaP_OOF_EFM": round(macro_observed_auc(y_te, win_noperp[3], obs_te), 4),
        "CoBGT_FM_MolDeBERTa_mtr": round(seeds_summary[42]["CoBGT_FM_MolDeBERTa_mtr"][0], 4),
        "CoBGT_FM_DistilBERT_MLM": round(seeds_summary[42]["CoBGT_FM_DistilBERT_MLM"][0], 4),
    }

    print(
        f"[{ds:13s}] B_only={scores_42['B_only']:.4f} | B_Tbin={scores_42['Exact_B_Tbin']:.4f} | "
        f"B_TMV={scores_42['Exact_B_TMV']:.4f} | LinPLS={scores_42['Linear_MFM_PLS_ICML26']:.4f} | "
        f"CoBGT_FM(mtr)={scores_42['CoBGT_FM_MolDeBERTa_mtr']:.4f} ({ch_large['regime']}) | "
        f"CoBGT_FM(MLM)={scores_42['CoBGT_FM_DistilBERT_MLM']:.4f} [{round(time.time()-t0, 1)}s]",
        flush=True,
    )

    return {
        "dataset": ds,
        "elapsed_s": round(time.time() - t0, 2),
        "scores": scores_42,
        "chosen_configs": {
            "Exact_B_TMV": {"mu": mu_star, "C": c0, "score_comb": s0},
            "CoBGT_FM_MolDeBERTa_mtr": ch_large,
            "InSample_PLS_NoOOF": best_insamp[2],
            "Additive_alpha": best_add[2],
        },
        "nystrom_5seed_summary": {
            k: agg_5seed(k)
            for k in ("B_only", "Exact_B_Tbin", "Exact_B_TMV", "CoBGT_FM_MolDeBERTa_mtr", "CoBGT_FM_DistilBERT_MLM")
        },
        "landmark_m_sensitivity_seed42": m_sens,
        "paired_bootstrap_vs_Exact_B_TMV": {
            "CoBGT_FM_mtr_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], pte_tmv),
            "CoBGT_FM_MLM_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, win_mlm[3], pte_tmv),
            "Exact_B_TMV_vs_B_only": paired_bootstrap_cls(y_te, obs_te, pte_tmv, res_b_only[3]),
        },
        "paired_bootstrap_CoBGT_FM_mtr_vs_controls": {
            "vs_B_only": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], res_b_only[3]),
            "vs_Exact_B_Tbin": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], res_tbin[3]),
            "vs_Linear_MFM_PLS": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], lin_pls_test),
            "vs_Additive_LinPLS": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], best_add[1]),
            "vs_Raw_FM": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], pte_raw_fm),
            "vs_InSample_PLS": paired_bootstrap_cls(y_te, obs_te, win_mtr[3], best_insamp[1]),
        },
    }


def main():
    import argparse
    ap = argparse.ArgumentParser(description="MolResK M1 & M2 Single-Task Survey Benchmark Runner")
    ap.add_argument("--datasets", nargs="*", default=None, help="Optional subset of datasets to evaluate (default: all 13)")
    ap.add_argument("--force", action="store_true", help="Re-evaluate even if cached in output JSON")
    args = ap.parse_args()

    t0 = time.time()
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_path = EXP_ROOT / "results" / "jctc_survey_m1_m2_single_task.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"adme_table5": {}, "cls_small_table4": {}, "cls_large_table4": {}}
    if out_path.exists():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            for k in ("adme_table5", "cls_small_table4", "cls_large_table4"):
                if k in loaded and isinstance(loaded[k], dict):
                    out[k] = loaded[k]
        except Exception:
            pass

    target_set = set(args.datasets) if args.datasets else set(ADME_TASKS + CLS_SMALL_TASKS + CLS_LARGE_TASKS)

    adme_run = [ep for ep in ADME_TASKS if ep in target_set]
    if adme_run:
        print(f"=== Running M1 & M2 on Table 5 Biogen ADME Endpoints: {adme_run} ===", flush=True)
        for ep in adme_run:
            if args.force or ep not in out["adme_table5"]:
                out["adme_table5"][ep] = evaluate_small_medium_dataset(ep, device)
                out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    cls_small_run = [ds for ds in CLS_SMALL_TASKS if ds in target_set]
    if cls_small_run:
        print(f"=== Running M1 & M2 on Table 4 Small/Medium Classification Tasks: {cls_small_run} ===", flush=True)
        for ds in cls_small_run:
            if args.force or ds not in out["cls_small_table4"]:
                out["cls_small_table4"][ds] = evaluate_small_medium_dataset(ds, device)
                out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    cls_large_run = [ds for ds in CLS_LARGE_TASKS if ds in target_set]
    if cls_large_run:
        print(f"=== Running M1 & M2 on Table 4 Screening Tasks (5 Seeds + m Sensitivity): {cls_large_run} ===", flush=True)
        for ds in cls_large_run:
            if args.force or ds not in out["cls_large_table4"]:
                out["cls_large_table4"][ds] = evaluate_large_nystrom_dataset(ds, device)
                out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    out["total_elapsed_s"] = round(time.time() - t0, 2)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== M1 & M2 COMPLETE in {out['total_elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
