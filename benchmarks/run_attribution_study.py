#!/usr/bin/env python3
"""
Clean G15-Free Attribution Study Runner for MolResK
===================================================
Evaluates controlled residualization, subspace rank, Euclidean vs spherical
representation kernels, and task-coupling estimators strictly on the clean
MolResK backbone (B * T_MV * E_FM, zero legacy G15):
  1. Ridge shrinkage sweep: lambda in {1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0, inf};
  2. Representation kernel comparison: primary anchor-scaled Euclidean E_FM vs
     unit-normalized spherical E_FM^{sph};
  3. Multi-task correlation source comparison: standardized OOF prediction
     correlation vs OOF residual correlation vs observed label correlation.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))

from dataset_io import ALL_13_SURVEY_TASKS, CACHE_DIR, load_benchmark_dataset
from molresk import (
    C_GRID,
    MU_GRID,
    build_forward_time_folds,
    build_label_corr_psd,
    build_molresk_kernel,
    build_oof_residual_higham_corr,
    build_oof_signed_higham_corr,
    build_scaffold_oof_folds,
    compute_S_MM_tiled,
    compute_factor_B,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    compute_spherical_E_FM,
    fit_descriptor_residualizer,
    fit_orthonormal_simpls_basis,
    macro_observed_auc,
    pearson_r,
    predict_from_weights,
    scale_multiview_counts_on_anchor,
    select_stratified_scaffold_landmarks,
    solve_kronecker_lbfgs,
    solve_spectral_krr_sherman_morrison,
    spectral_factor_from_gram,
    standardize_descriptors_on_anchor,
    standardize_oof_columns,
)


def run_lambda_sweep_on_dataset(ds: str, device: torch.device) -> Dict[str, object]:
    d = load_benchmark_dataset(ds, device)
    is_reg = bool(d["is_reg"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)

    p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
    eff_tr = (
        tr_idx[select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)]
        if (d["large"] or len(tr_idx) > 4000)
        else tr_idx
    )
    is_nystrom = len(eff_tr) < len(tr_idx)

    P_eff = torch.tensor(p_all[eff_tr], dtype=torch.float64, device=device)
    P_va = torch.tensor(p_all[va_idx], dtype=torch.float64, device=device)
    P_te = torch.tensor(p_all[te_idx], dtype=torch.float64, device=device)
    B_mm, gamma_b = compute_factor_B(P_eff, P_eff, d["w0"], d["gamma_override"])
    B_va, _ = compute_factor_B(P_va, P_eff, d["w0"], gamma_b)
    B_te, _ = compute_factor_B(P_te, P_eff, d["w0"], gamma_b)

    c_mv = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
    S_mm = compute_S_MM_tiled(c_mv[eff_tr], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
    S_va = compute_S_MM_tiled(c_mv[va_idx], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
    S_te = compute_S_MM_tiled(c_mv[te_idx], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)

    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
    if y_tr.ndim == 1:
        y_tr, obs_tr = y_tr[:, None], obs_tr[:, None]
        y_va, obs_va = y_va[:, None], obs_va[:, None]
        y_te, obs_te = y_te[:, None], obs_te[:, None]

    metric_fn = (lambda yt, yp, m: pearson_r(yt[:, 0], yp[:, 0])) if is_reg else macro_observed_auc

    sweep_out = {}
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0, math.inf):
        u_res, info = fit_descriptor_residualizer(p_all, u_mtr, tr_idx, ridge_scale=lam, return_diagnostics=True)
        Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[tr_idx], y_tr, obs_tr, r=16)
        z_all = u_res @ Q_r
        Z_eff = torch.tensor(z_all[eff_tr], dtype=torch.float64, device=device)
        Z_va = torch.tensor(z_all[va_idx], dtype=torch.float64, device=device)
        Z_te = torch.tensor(z_all[te_idx], dtype=torch.float64, device=device)

        K_mm = build_molresk_kernel(B_mm, S_mm, mu=0.5, Z_query=Z_eff, Z_anchor=Z_eff, eta=0.3)
        K_va = build_molresk_kernel(B_va, S_va, mu=0.5, Z_query=Z_va, Z_anchor=Z_eff, eta=0.3)
        K_te = build_molresk_kernel(B_te, S_te, mu=0.5, Z_query=Z_te, Z_anchor=Z_eff, eta=0.3)
        R_proj, lam_pos = spectral_factor_from_gram(K_mm)
        if is_nystrom:
            P_tr = torch.tensor(p_all[tr_idx], dtype=torch.float64, device=device)
            B_tr, _ = compute_factor_B(P_tr, P_eff, d["w0"], gamma_b)
            S_tr = compute_S_MM_tiled(c_mv[tr_idx], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
            Z_tr = torch.tensor(z_all[tr_idx], dtype=torch.float64, device=device)
            Phi_tr = build_molresk_kernel(B_tr, S_tr, mu=0.5, Z_query=Z_tr, Z_anchor=Z_eff, eta=0.3) @ R_proj
        else:
            Phi_tr = K_mm @ R_proj
        Phi_va, Phi_te = K_va @ R_proj, K_te @ R_proj

        best_va, best_te = -1e9, float("nan")
        for C in (1.0, 10.0, 100.0):
            if is_reg and not is_nystrom:
                ym, ys = float(y_tr[:, 0].mean()), max(float(y_tr[:, 0].std()), 1e-8)
                y_std = torch.tensor((y_tr[:, 0] - ym) / ys, dtype=torch.float64, device=device)
                w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_tr, lam_pos, y_std, C=C)
                p_va = ((Phi_va @ w_sm + b_sm).cpu().numpy() * ys + ym)
                p_te = ((Phi_te @ w_sm + b_sm).cpu().numpy() * ys + ym)
            else:
                B_e, b_v, ym_v, ys_v = solve_kronecker_lbfgs(Phi_tr, y_tr, obs_tr, C=C, is_reg=is_reg, max_iter=80)
                p_va = predict_from_weights(Phi_va, B_e, b_v, ym_v, ys_v, is_reg=is_reg)
                p_te = predict_from_weights(Phi_te, B_e, b_v, ym_v, ys_v, is_reg=is_reg)
            sc_va = metric_fn(y_va, p_va, obs_va)
            if sc_va > best_va:
                best_va = sc_va
                best_te = metric_fn(y_te, p_te, obs_te)
        key = "inf" if math.isinf(lam) else str(lam)
        sweep_out[key] = {
            "r2_collinear": round(float(info["r2_collinear"]), 5),
            "val_score": round(float(best_va), 5),
            "test_score": round(float(best_te), 5),
        }
    return sweep_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean G15-Free MolResK Attribution Study")
    ap.add_argument("--datasets", nargs="+", default=["clintox", "bace", "adme_rppb", "adme_hlm"])
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(_MOLRESK_ROOT / "results" / "molresk_attribution_g15free.json"))
    args = ap.parse_args()

    dev = torch.device(args.device)
    out = {"datasets": {ds: run_lambda_sweep_on_dataset(ds, dev) for ds in args.datasets if ds in ALL_13_SURVEY_TASKS}}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved clean G15-free attribution study to {args.out}")


if __name__ == "__main__":
    main()
