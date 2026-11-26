#!/usr/bin/env python3
"""
Unified Leak-Free 13-Task Validation-Selected Benchmark Suite for MolResK
=========================================================================
Evaluates all 13 JCTC 2026 Survey benchmark datasets (7 MoleculeNet scaffold-split
classification tasks + 6 Biogen ADME chronological time-split regression tasks)
under 100% strict out-of-fold + validation model selection (zero test-set leakage,
zero legacy G15 features):

  Stage 1: Verify / extract missing 2D CheMeleon-DMPNN (2048D) embeddings
           (deterministic multiprocessing over `extract_chemeleon_graph_embeddings`).
  Stage 2: Single-task & cross-encoder validation-selected evaluation across all 13 tasks:
           - Classical `Exact_B_Tbin`, `Exact_B_TMV` (eta = 0), and `Linear_MFM_PLS`
           - Fixed hard-like residualization `MolResK_1D_MolDeBERTa_lam001` (lambda = 0.01)
           - Soft-shrinkage validation-selected `MolResK_1D_MolDeBERTa` (lambda in LAMBDA_GRID)
           - Soft-shrinkage validation-selected `MolResK_1D_DistilBERT` (lambda in LAMBDA_GRID)
           - Soft-shrinkage validation-selected `MolResK_2D_CheMeleon` (lambda in LAMBDA_GRID)
           - Dual-kernel synergy `MolResK_Dual_1D_2D` (K_base * E_FM^(1D) * E_FM^(2D))
  Stage 3: Leak-free multi-task `MolResK-MTL` across all 13 tasks:
           - `nested_scaffold_oof_v2` Higham PSD coupling on multi-task classification
             panels (`clintox`, `sider`, `tox21`, `muv`; T=1 identity on `bbbp`, `bace`, `hiv`)
           - Chronological forward-chaining S1 union coupling across the 6 Biogen ADME endpoints.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
if str(_MOLRESK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT / "benchmarks"))

from dataset_io import (
    ADME_TASKS,
    ALL_13_SURVEY_TASKS,
    CACHE_DIR,
    CLS_LARGE_TASKS,
    CLS_SMALL_TASKS,
    load_benchmark_dataset,
)
from molresk import (
    C_GRID,
    DELTA_OOF,
    DELTA_DIMENSION,
    select_residual_profile,
    MU_GRID,
    build_forward_time_folds,
    build_oof_signed_higham_corr,
    build_scaffold_oof_folds,
    compute_S_MM_tiled,
    compute_factor_B,
    compute_factor_E_FM,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    extract_chemeleon_graph_embeddings,
    fit_descriptor_residualizer,
    fit_orthonormal_simpls_basis,
    fuse_dual_encoder_E_FM,
    macro_observed_auc,
    paired_bootstrap_cls,
    paired_bootstrap_reg,
    pearson_r,
    pooled_fillzero_auc,
    predict_from_weights,
    reg_secondary_metrics,
    scale_multiview_counts_on_anchor,
    select_stratified_scaffold_landmarks,
    solve_kronecker_lbfgs,
    solve_spectral_krr_sherman_morrison,
    spectral_factor_from_gram,
    standardize_descriptors_on_anchor,
    standardize_oof_columns,
)

LAMBDA_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 50.0)
DUAL_WEIGHT_GRID: Tuple[Tuple[float, float], ...] = (
    (0.5, 0.5),
    (0.7, 0.3),
    (0.3, 0.7),
    (1.0, 0.5),
    (0.5, 1.0),
)
RESULTS_DIR = _MOLRESK_ROOT / "results"


# ---------------------------------------------------------------------------
# Stage 1: Deterministic Multiprocess CheMeleon Cache Verification / Extraction
# ---------------------------------------------------------------------------

def _chemeleon_worker(args: Tuple[List[str], str]) -> np.ndarray:
    smiles_chunk, ckpt_str = args
    torch.set_num_threads(1)
    res = extract_chemeleon_graph_embeddings(smiles_chunk, ckpt_path=ckpt_str)
    return res["u"]


def ensure_all_embeddings_cached(
    datasets: List[str],
    ckpt_path: Path = Path(os.environ.get("CHEMELEON_CKPT", "models/chemeleon_mp.pt")),
    n_workers: int = 8,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    verified_mp = False

    for ds in datasets:
        d = load_benchmark_dataset(ds, "cpu")
        n_expected = len(d["smiles"])

        for prefix, exp_dim in (("moldeberta_mtr", 768), ("distilbert_mlm", 768)):
            p_emb = CACHE_DIR / f"{prefix}_{ds}.npz"
            if not p_emb.exists():
                raise FileNotFoundError(f"Missing required cached embedding: {p_emb}")
            arr = np.load(p_emb)["u"]
            if arr.shape != (n_expected, exp_dim) or not np.isfinite(arr).all():
                raise ValueError(f"Corrupted cache {p_emb}: shape={arr.shape}")

        p_che = CACHE_DIR / f"chemeleon_{ds}.npz"
        if p_che.exists():
            arr_c = np.load(p_che)["u"]
            if arr_c.shape == (n_expected, 2048) and np.isfinite(arr_c).all():
                print(f"[Cache OK] {ds:13s}: MolDeBERTa, DistilBERT, CheMeleon ({n_expected} mols)", flush=True)
                continue

        if not ckpt_path.exists():
            raise FileNotFoundError(f"CheMeleon checkpoint not found at {ckpt_path}")

        smiles_list = [str(s) for s in d["smiles"]]
        if not verified_mp:
            sample_smi = smiles_list[: min(32, len(smiles_list))]
            ref_u = extract_chemeleon_graph_embeddings(sample_smi, ckpt_path=ckpt_path)["u"]
            chunks_test = [sample_smi[i::2] for i in range(2)]
            with mp.get_context("spawn").Pool(processes=2) as pool:
                parts = pool.map(_chemeleon_worker, [(c, str(ckpt_path)) for c in chunks_test])
            rebuilt = np.zeros_like(ref_u)
            rebuilt[0::2] = parts[0]
            rebuilt[1::2] = parts[1]
            max_diff = float(np.max(np.abs(ref_u - rebuilt)))
            if max_diff > 1e-6:
                raise RuntimeError(f"Multiprocess CheMeleon mismatch: max_diff={max_diff}")
            verified_mp = True
            print(f"[Cache Verify] Multiprocess CheMeleon bit-exact check passed (max_diff={max_diff:.2e})", flush=True)

        t0 = time.time()
        eff_workers = max(1, min(n_workers, (len(smiles_list) + 511) // 512))
        chunk_size = (len(smiles_list) + eff_workers - 1) // eff_workers
        chunks = [smiles_list[i : i + chunk_size] for i in range(0, len(smiles_list), chunk_size)]
        print(f"[Cache Extract] Extracting CheMeleon for {ds} ({n_expected} mols, {eff_workers} workers)...", flush=True)
        with mp.get_context("spawn").Pool(processes=eff_workers) as pool:
            out_parts = pool.map(_chemeleon_worker, [(c, str(ckpt_path)) for c in chunks])
        u_che = np.concatenate(out_parts, axis=0).astype(np.float32)
        if u_che.shape != (n_expected, 2048) or not np.isfinite(u_che).all():
            raise RuntimeError(f"Invalid extracted CheMeleon array for {ds}: {u_che.shape}")
        np.savez_compressed(p_che, u=u_che)
        print(f"[Cache Saved] {p_che.name}: shape={u_che.shape} in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 2A: Exact Full-Spectrum Small/Medium Dataset Evaluator (11 Tasks)
# ---------------------------------------------------------------------------

def _build_exact_anchor_bundle(
    d: Dict[str, object],
    anchor_idx: np.ndarray,
    eval_indices_dict: Dict[str, np.ndarray],
    emb_dict: Dict[str, np.ndarray],
    lam_grid: Tuple[float, ...],
    device: torch.device,
    compute_bin_single: bool = True,
) -> Dict[str, object]:
    """Fit all unsupervised and supervised transformations strictly on `anchor_idx`."""
    p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], anchor_idx)
    P_anc_t = torch.tensor(p_all[anchor_idx], dtype=torch.float64, device=device)
    B_anc, gamma_a = compute_factor_B(P_anc_t, P_anc_t, d["w0"], d["gamma_override"])
    B_eval = {
        k: compute_factor_B(torch.tensor(p_all[idx], dtype=torch.float64, device=device), P_anc_t, d["w0"], gamma_a)[0]
        for k, idx in eval_indices_dict.items()
    }

    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode="rawcount_mv")
    S_mv_anc = compute_S_MM_tiled(c_mv_all[anchor_idx], c_mv_all[anchor_idx], device=device, binary_fast=False).to(
        device=device, dtype=torch.float64
    )
    S_mv_eval = {
        k: compute_S_MM_tiled(c_mv_all[idx], c_mv_all[anchor_idx], device=device, binary_fast=False).to(
            device=device, dtype=torch.float64
        )
        for k, idx in eval_indices_dict.items()
    }

    S_bin_tuple = None
    if compute_bin_single:
        c_bin = scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode="bin_single")
        s_ba = compute_S_MM_tiled(c_bin[anchor_idx], c_bin[anchor_idx], device=device, binary_fast=True).to(
            device=device, dtype=torch.float64
        )
        s_be = {
            k: compute_S_MM_tiled(c_bin[idx], c_bin[anchor_idx], device=device, binary_fast=True).to(
                device=device, dtype=torch.float64
            )
            for k, idx in eval_indices_dict.items()
        }
        S_bin_tuple = (s_ba, s_be)

    y_anc = d["y"][anchor_idx]
    obs_anc = d["observed"][anchor_idx]

    fm_spaces: Dict[str, Dict[Tuple[float, int], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]] = {}
    mtr_lin_preds: Dict[int, Dict[str, np.ndarray]] = {}

    for enc_name, u_all in emb_dict.items():
        enc_map: Dict[Tuple[float, int], Tuple[torch.Tensor, Dict[str, torch.Tensor]]] = {}
        for lam in lam_grid:
            u_res = fit_descriptor_residualizer(p_all, u_all, anchor_idx, ridge_scale=lam)
            for r in (8, 16, -1):
                if r == -1:
                    z_all = u_res
                else:
                    Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[anchor_idx], y_anc, obs_anc, r=r)
                    z_all = u_res @ Q_r
                z_anc_t = torch.tensor(z_all[anchor_idx], dtype=torch.float64, device=device)
                z_eval_t = {
                    k: torch.tensor(z_all[idx], dtype=torch.float64, device=device)
                    for k, idx in eval_indices_dict.items()
                }
                enc_map[(lam, r)] = (z_anc_t, z_eval_t)
        fm_spaces[enc_name] = enc_map

        if enc_name == "mtr":
            u_cent = u_all - u_all[anchor_idx].mean(axis=0, keepdims=True)
            for r in (8, 16):
                _, B_lin, ym_l, ys_l = fit_orthonormal_simpls_basis(u_cent[anchor_idx], y_anc, obs_anc, r=r)
                raw_lp = u_cent @ B_lin
                if d["is_reg"]:
                    mtr_lin_preds[r] = {
                        k: (raw_lp[idx] * ys_l[None, :] + ym_l[None, :]) for k, idx in eval_indices_dict.items()
                    }
                else:
                    logit_b = np.log(np.clip(ym_l, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_l, 1e-4, 1.0 - 1e-4))
                    mtr_lin_preds[r] = {
                        k: 1.0 / (1.0 + np.exp(-np.clip(raw_lp[idx] + logit_b[None, :], -40.0, 40.0)))
                        for k, idx in eval_indices_dict.items()
                    }

    return {
        "anchor_idx": anchor_idx,
        "p_all": p_all,
        "B_anc": B_anc,
        "B_eval": B_eval,
        "S_mv_anc": S_mv_anc,
        "S_mv_eval": S_mv_eval,
        "S_bin": S_bin_tuple,
        "fm_spaces": fm_spaces,
        "mtr_lin": mtr_lin_preds,
    }


def _solve_gram_across_c(
    K_mm: torch.Tensor,
    K_eval: Dict[str, torch.Tensor],
    y_anc: np.ndarray,
    obs_anc: np.ndarray,
    is_reg: bool,
    C_list: Tuple[float, ...],
) -> Dict[float, Dict[str, np.ndarray]]:
    R_proj, lam_pos = spectral_factor_from_gram(K_mm, rel_tol=1e-8)
    Phi_anc = K_mm @ R_proj
    Phi_eval = {k: v @ R_proj for k, v in K_eval.items()}
    preds_by_c: Dict[float, Dict[str, np.ndarray]] = {}

    if is_reg and y_anc.shape[1] == 1 and obs_anc.all():
        ym = float(y_anc[:, 0].mean())
        ys = max(float(y_anc[:, 0].std()), 1e-8)
        y_std_t = torch.tensor((y_anc[:, 0] - ym) / ys, dtype=torch.float64, device=Phi_anc.device)
        for C in C_list:
            w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_anc, lam_pos, y_std_t, C=C)
            preds_by_c[C] = {k: ((Phi_eval[k] @ w_sm + b_sm).cpu().numpy() * ys + ym) for k in Phi_eval}
    else:
        for C in C_list:
            B_eff, b_vec, ym_v, ys_v = solve_kronecker_lbfgs(
                Phi_anc, y_anc, obs_anc, C=C, Omega_np=None, is_reg=is_reg, max_iter=1000
            )
            preds_by_c[C] = {
                k: predict_from_weights(Phi_eval[k], B_eff, b_vec, ym_v, ys_v, is_reg=is_reg) for k in Phi_eval
            }
    return preds_by_c


def _eval_exact_single_config(
    bundle: Dict[str, object],
    d: Dict[str, object],
    mu: float,
    eta: float,
    r: int,
    lam: float,
    C_list: Tuple[float, ...],
    enc_name: str = "mtr",
    t_mode: str = "rawcount_mv",
) -> Dict[float, Dict[str, np.ndarray]]:
    anchor_idx = bundle["anchor_idx"]
    S_a, S_e = (bundle["S_mv_anc"], bundle["S_mv_eval"]) if t_mode == "rawcount_mv" else bundle["S_bin"]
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
        z_a, z_e = bundle["fm_spaces"][enc_name][(lam, r)]
        K_mm = Base_anc * compute_factor_E_FM(z_a, z_a, eta)
        K_eval = {k: Base_eval[k] * compute_factor_E_FM(z_e[k], z_a, eta) for k in Base_eval}

    return _solve_gram_across_c(K_mm, K_eval, d["y"][anchor_idx], d["observed"][anchor_idx], bool(d["is_reg"]), C_list)


def _eval_exact_dual_config(
    bundle: Dict[str, object],
    d: Dict[str, object],
    mu: float,
    eta1: float,
    r1: int,
    lam1: float,
    eta2: float,
    r2: int,
    lam2: float,
    C_list: Tuple[float, ...],
) -> Dict[float, Dict[str, np.ndarray]]:
    anchor_idx = bundle["anchor_idx"]
    S_a, S_e = bundle["S_mv_anc"], bundle["S_mv_eval"]
    Base_anc = bundle["B_anc"] if mu <= 0.0 else bundle["B_anc"] * torch.exp(-mu * (1.0 - S_a))
    Base_eval = (
        dict(bundle["B_eval"])
        if mu <= 0.0
        else {k: bundle["B_eval"][k] * torch.exp(-mu * (1.0 - S_e[k])) for k in S_e}
    )
    z1_a, z1_e = bundle["fm_spaces"]["mtr"][(lam1, r1)]
    z2_a, z2_e = bundle["fm_spaces"]["che"][(lam2, r2)]
    K_mm = Base_anc * fuse_dual_encoder_E_FM(z1_a, z1_a, eta1, z2_a, z2_a, eta2)
    K_eval = {
        k: Base_eval[k] * fuse_dual_encoder_E_FM(z1_e[k], z1_a, eta1, z2_e[k], z2_a, eta2) for k in Base_eval
    }
    return _solve_gram_across_c(K_mm, K_eval, d["y"][anchor_idx], d["observed"][anchor_idx], bool(d["is_reg"]), C_list)


def _hierarchical_parsimony_select(
    profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float, float]],
    s0: float,
    mu0: float,
    c0: float,
    oof0: float,
    val0: float,
    eta_candidates: Tuple[float, ...],
    delta_oof: float = DELTA_OOF,
    delta_dimension: float = DELTA_DIMENSION,
) -> Tuple[Tuple[float, float, float, int, float, float, float, float, str], Tuple[float, float, float, int, float]]:
    """Lambda-profiled adapter for the shared independent-margin policy."""
    selected, top_key = select_residual_profile(
        profiled, s0, eta_candidates, delta_oof, delta_dimension
    )
    top_score, top_mu, top_C, top_lam, _, _ = profiled[top_key]
    top_pos = (top_score, top_mu, top_C, top_key[1], top_key[0], top_lam)
    if selected is None:
        chosen = (mu0, c0, 0.0, -1, 0.01, s0, oof0, val0, "classical_fallback")
    else:
        eta, rank = selected
        score, mu, C, lam, oof, val = profiled[selected]
        chosen = (mu, C, eta, rank, lam, score, oof, val,
                  "full_rank_fm" if rank == -1 else "finite_krylov")
    return chosen, top_pos


def evaluate_exact_dataset(ds: str, device: torch.device) -> Dict[str, object]:
    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    is_reg = bool(d["is_reg"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    emb_dict = {
        "mtr": np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64),
        "mlm": np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64),
        "che": np.load(CACHE_DIR / f"chemeleon_{ds}.npz")["u"].astype(np.float64),
    }

    folds = (
        build_forward_time_folds(len(tr_idx), n_blocks=4)
        if is_reg
        else build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    )

    fold_bundles = [
        _build_exact_anchor_bundle(
            d, tr_idx[f_tr], {"oof_val": tr_idx[f_va], "hold_val": va_idx}, emb_dict, LAMBDA_GRID, device
        )
        for f_tr, f_va in folds
    ]
    full_bundle = _build_exact_anchor_bundle(
        d, tr_idx, {"val": va_idx, "test": te_idx}, emb_dict, LAMBDA_GRID, device
    )

    def score_oof_val(fold_oofs: List[np.ndarray], fold_vals: List[np.ndarray]) -> Tuple[float, float, float]:
        if is_reg:
            return compute_oof_and_val_score_reg(folds, fold_oofs, fold_vals, y_tr, y_va)
        return compute_oof_and_val_score_cls(folds, fold_oofs, fold_vals, y_tr, obs_tr, y_va, obs_va)

    def val_metric(pred_va: np.ndarray) -> float:
        return pearson_r(y_va[:, 0], pred_va[:, 0]) if is_reg else macro_observed_auc(y_va, pred_va, obs_va)

    def test_metric(pred_te: np.ndarray) -> float:
        return pearson_r(y_te[:, 0], pred_te[:, 0]) if is_reg else macro_observed_auc(y_te, pred_te, obs_te)

    # 1. Classical baselines (eta = 0)
    c_grid_b1 = C_GRID if is_reg else (0.1, 1.0, 10.0, 100.0)
    classical_arms: Dict[str, Dict[str, object]] = {}
    for t_mode, arm_name in (("bin_single", "Exact_B_Tbin"), ("rawcount_mv", "Exact_B_TMV")):
        best_sc = -1e9
        best_hp = None
        for mu in MU_GRID:
            fp_list = [
                _eval_exact_single_config(fb, d, mu=mu, eta=0.0, r=-1, lam=0.01, C_list=c_grid_b1, t_mode=t_mode)
                for fb in fold_bundles
            ]
            for C in c_grid_b1:
                sc, m_oof, m_val = score_oof_val(
                    [fp_c[C]["oof_val"] for fp_c in fp_list],
                    [fp_c[C]["hold_val"] for fp_c in fp_list],
                )
                if sc > best_sc + 1e-12:
                    best_sc = sc
                    best_hp = (mu, C, m_oof, m_val)
        mu_s, c_s, m_oof_s, m_val_s = best_hp
        full_p = _eval_exact_single_config(full_bundle, d, mu=mu_s, eta=0.0, r=-1, lam=0.01, C_list=(c_s,), t_mode=t_mode)[c_s]
        classical_arms[arm_name] = {
            "mu": mu_s,
            "C": c_s,
            "score_comb": best_sc,
            "metric_oof": m_oof_s,
            "metric_val": m_val_s,
            "val_refit": val_metric(full_p["val"]),
            "pred_val": full_p["val"],
            "pred_test": full_p["test"],
            "test_score": test_metric(full_p["test"]),
        }

    # Linear MFM-PLS baseline (OOF+Val selected over r in {8, 16})
    best_lin = (-1e9, 8)
    for r in (8, 16):
        sc_l, _, _ = score_oof_val(
            [fb["mtr_lin"][r]["oof_val"] for fb in fold_bundles],
            [fb["mtr_lin"][r]["hold_val"] for fb in fold_bundles],
        )
        if sc_l > best_lin[0]:
            best_lin = (sc_l, r)
    lin_test_pred = full_bundle["mtr_lin"][best_lin[1]]["test"]
    lin_test_score = test_metric(lin_test_pred)

    base_tmv = classical_arms["Exact_B_TMV"]
    mu0, c0, s0, oof0, val0 = (
        float(base_tmv["mu"]),
        float(base_tmv["C"]),
        float(base_tmv["score_comb"]),
        float(base_tmv["metric_oof"]),
        float(base_tmv["metric_val"]),
    )
    val_refit_0 = float(base_tmv["val_refit"])

    mu_cand_fm = (
        tuple(sorted(set([mu0, 0.5, 1.0])))
        if is_reg
        else (tuple(sorted(set([mu0, 0.5]))) if d["y"].shape[1] <= 2 else (mu0,))
    )
    c_cand_fm = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, c0])))
    eta_cand = (0.05, 0.15, 0.3, 0.6)

    # 2. Single-encoder MolResK profiler across LAMBDA_GRID
    def profile_encoder(enc_name: str, lam_subset: Tuple[float, ...]) -> Dict[str, object]:
        profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float, float]] = {}
        for r in (8, 16, -1):
            for eta in eta_cand:
                best_cell = (-1e9, mu0, c0, lam_subset[0], 0.0, 0.0)
                for lam in lam_subset:
                    for mu in mu_cand_fm:
                        fp_list = [
                            _eval_exact_single_config(
                                fb, d, mu=mu, eta=eta, r=r, lam=lam, C_list=c_cand_fm, enc_name=enc_name
                            )
                            for fb in fold_bundles
                        ]
                        for C in c_cand_fm:
                            sc, m_oof, m_val = score_oof_val(
                                [fp_c[C]["oof_val"] for fp_c in fp_list],
                                [fp_c[C]["hold_val"] for fp_c in fp_list],
                            )
                            if sc > best_cell[0] + 1e-12:
                                best_cell = (sc, mu, C, lam, m_oof, m_val)
                profiled[(eta, r)] = best_cell

        chosen, top_pos = _hierarchical_parsimony_select(profiled, s0, mu0, c0, oof0, val0, eta_cand, DELTA_OOF)
        mu_h, c_h, eta_h, r_h, lam_h, sc_h, oof_h, val_h, regime = chosen
        full_p = _eval_exact_single_config(
            full_bundle, d, mu=mu_h, eta=eta_h, r=r_h, lam=lam_h, C_list=(c_h,), enc_name=enc_name
        )[c_h]
        val_rf = val_metric(full_p["val"])
        cfg = {
            "mu": mu_h, "C": c_h, "eta": eta_h, "r": "inf" if r_h == -1 else r_h, "lam": lam_h,
            "regime": regime, "score_comb": sc_h, "metric_oof": oof_h, "metric_val": val_h, "val_refit": val_rf,
        }
        return {
            "chosen": cfg,
            "pred_val": full_p["val"],
            "pred_test": full_p["test"],
            "test_score": test_metric(full_p["test"]),
            "top_pos": top_pos,
        }

    res_mtr_001 = profile_encoder("mtr", (0.01,))
    res_mtr = profile_encoder("mtr", LAMBDA_GRID)
    res_mlm = profile_encoder("mlm", LAMBDA_GRID)
    res_che = profile_encoder("che", LAMBDA_GRID)

    # 3. Dual 1D (MolDeBERTa) + 2D (CheMeleon) Multiplicative Kernel Synergy (OOF + Val Selected)
    single_candidates = [
        ("K_base", s0, val_refit_0, base_tmv["pred_val"], base_tmv["pred_test"], {"mode": "K_base", "mu": mu0, "C": c0}),
        ("1D_MolDeBERTa", float(res_mtr["chosen"]["score_comb"]), float(res_mtr["chosen"]["val_refit"]), res_mtr["pred_val"], res_mtr["pred_test"], res_mtr["chosen"]),
        ("2D_CheMeleon", float(res_che["chosen"]["score_comb"]), float(res_che["chosen"]["val_refit"]), res_che["pred_val"], res_che["pred_test"], res_che["chosen"]),
    ]
    best_single = max(single_candidates, key=lambda x: x[1])

    _, _, _, r1_top, eta1_top, lam1_top = res_mtr["top_pos"]
    _, _, _, r2_top, eta2_top, lam2_top = res_che["top_pos"]

    best_dual_cell = (-1e9, 0.5, 0.5, c0, 0.0, 0.0)
    for w1, w2 in DUAL_WEIGHT_GRID:
        e1, e2 = w1 * eta1_top, w2 * eta2_top
        fp_list = [
            _eval_exact_dual_config(fb, d, mu=mu0, eta1=e1, r1=r1_top, lam1=lam1_top, eta2=e2, r2=r2_top, lam2=lam2_top, C_list=c_cand_fm)
            for fb in fold_bundles
        ]
        for C in c_cand_fm:
            sc, m_oof, m_val = score_oof_val(
                [fp_c[C]["oof_val"] for fp_c in fp_list],
                [fp_c[C]["hold_val"] for fp_c in fp_list],
            )
            if sc > best_dual_cell[0] + 1e-12:
                best_dual_cell = (sc, w1, w2, C, m_oof, m_val)

    sc_d, w1_d, w2_d, c_d, oof_d, val_d = best_dual_cell
    full_d = _eval_exact_dual_config(
        full_bundle, d, mu=mu0, eta1=w1_d * eta1_top, r1=r1_top, lam1=lam1_top,
        eta2=w2_d * eta2_top, r2=r2_top, lam2=lam2_top, C_list=(c_d,),
    )[c_d]
    val_rf_d = val_metric(full_d["val"])

    if sc_d >= best_single[1] + DELTA_OOF:
        dual_pred_val = full_d["val"]
        dual_pred_test = full_d["test"]
        dual_cfg = {
            "regime": "dual_1d_2d_active",
            "mu": mu0, "C": c_d,
            "eta1": round(w1_d * eta1_top, 4), "r1": "inf" if r1_top == -1 else r1_top, "lam1": lam1_top,
            "eta2": round(w2_d * eta2_top, 4), "r2": "inf" if r2_top == -1 else r2_top, "lam2": lam2_top,
            "score_comb": sc_d, "metric_oof": oof_d, "metric_val": val_d, "val_refit": val_rf_d,
        }
    else:
        dual_pred_val = best_single[3]
        dual_pred_test = best_single[4]
        dual_cfg = {
            "regime": f"fallback_to_{best_single[0]}",
            "base_choice": best_single[5],
            "score_comb": best_single[1],
            "val_refit": best_single[2],
        }

    # Save upgraded single-task OOF predictions & config for Stage 3 MolResK-MTL
    ch_win = res_mtr["chosen"]
    r_win_int = -1 if ch_win["r"] == "inf" else int(ch_win["r"])
    oof_full_mat = np.zeros_like(y_tr, dtype=np.float64)
    for (_, f_va_loc), fb in zip(folds, fold_bundles):
        p_f = _eval_exact_single_config(
            fb, d, mu=float(ch_win["mu"]), eta=float(ch_win["eta"]),
            r=r_win_int, lam=float(ch_win["lam"]), C_list=(float(ch_win["C"]),), enc_name="mtr",
        )[float(ch_win["C"])]["oof_val"]
        oof_full_mat[f_va_loc] = standardize_oof_columns(p_f)

    np.savez_compressed(
        CACHE_DIR / f"single_task_oof_v2_{ds}.npz",
        oof_preds=oof_full_mat,
        val_preds=res_mtr["pred_val"],
        test_preds=res_mtr["pred_test"],
        chosen_json=json.dumps(ch_win),
    )

    # Collinearity diagnostics
    _, info_m001 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["mtr"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_m1 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["mtr"], tr_idx, ridge_scale=1.0, return_diagnostics=True)
    _, info_c001 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["che"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_c1 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["che"], tr_idx, ridge_scale=1.0, return_diagnostics=True)

    boot_fn = (
        (lambda pn, pb: paired_bootstrap_reg(y_te[:, 0], pn[:, 0], pb[:, 0]))
        if is_reg
        else (lambda pn, pb: paired_bootstrap_cls(y_te, obs_te, pn, pb))
    )

    out = {
        "dataset": ds,
        "is_reg": is_reg,
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Linear_MFM_PLS": round(lin_test_score, 4),
            "Exact_B_Tbin": round(float(classical_arms["Exact_B_Tbin"]["test_score"]), 4),
            "Exact_B_TMV": round(float(base_tmv["test_score"]), 4),
            "MolResK_1D_MolDeBERTa_lam001": round(float(res_mtr_001["test_score"]), 4),
            "MolResK_1D_MolDeBERTa": round(float(res_mtr["test_score"]), 4),
            "MolResK_1D_DistilBERT": round(float(res_mlm["test_score"]), 4),
            "MolResK_2D_CheMeleon": round(float(res_che["test_score"]), 4),
            "MolResK_Dual_1D_2D": round(test_metric(dual_pred_test), 4),
        },
        "chosen_configs": {
            "Exact_B_TMV": {k: base_tmv[k] for k in ("mu", "C", "score_comb", "metric_oof", "metric_val", "val_refit")},
            "MolResK_1D_MolDeBERTa_lam001": res_mtr_001["chosen"],
            "MolResK_1D_MolDeBERTa": res_mtr["chosen"],
            "MolResK_1D_DistilBERT": res_mlm["chosen"],
            "MolResK_2D_CheMeleon": res_che["chosen"],
            "MolResK_Dual_1D_2D": dual_cfg,
        },
        "collinearity_r2": {
            "MolDeBERTa_lam0.01": round(float(info_m001["r2_collinear"]), 4),
            "MolDeBERTa_lam1.0": round(float(info_m1["r2_collinear"]), 4),
            "CheMeleon_lam0.01": round(float(info_c001["r2_collinear"]), 4),
            "CheMeleon_lam1.0": round(float(info_c1["r2_collinear"]), 4),
        },
        "paired_bootstrap_vs_Exact_B_TMV": {
            "MolDeBERTa_vs_B_TMV": boot_fn(res_mtr["pred_test"], base_tmv["pred_test"]),
            "CheMeleon_vs_B_TMV": boot_fn(res_che["pred_test"], base_tmv["pred_test"]),
            "Dual_vs_B_TMV": boot_fn(dual_pred_test, base_tmv["pred_test"]),
        },
    }
    if not is_reg:
        out["pooled_fillzero_diagnostic"] = {
            "Exact_B_TMV": round(float(pooled_fillzero_auc(y_te, base_tmv["pred_test"], obs_te)), 4),
            "MolResK_1D_MolDeBERTa": round(float(pooled_fillzero_auc(y_te, res_mtr["pred_test"], obs_te)), 4),
            "MolResK_Dual_1D_2D": round(float(pooled_fillzero_auc(y_te, dual_pred_test, obs_te)), 4),
        }
    else:
        out["secondary_metrics_MolDeBERTa"] = reg_secondary_metrics(y_te[:, 0], res_mtr["pred_test"][:, 0])
        out["secondary_metrics_Dual_1D_2D"] = reg_secondary_metrics(y_te[:, 0], dual_pred_test[:, 0])

    sc = out["scores"]
    print(
        f"[Exact {ds:13s}] B_TMV={sc['Exact_B_TMV']:.4f} | mtr(0.01)={sc['MolResK_1D_MolDeBERTa_lam001']:.4f} | "
        f"mtr(val-lam)={sc['MolResK_1D_MolDeBERTa']:.4f} (lam={res_mtr['chosen']['lam']}, {res_mtr['chosen']['regime']}) | "
        f"MLM={sc['MolResK_1D_DistilBERT']:.4f} | Che={sc['MolResK_2D_CheMeleon']:.4f} | Dual={sc['MolResK_Dual_1D_2D']:.4f} [{out['elapsed_s']}s]",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 2B: Stratified-Scaffold Nyström Large Dataset Evaluator (HIV & MUV)
# ---------------------------------------------------------------------------

def evaluate_large_dataset(ds: str, device: torch.device) -> Dict[str, object]:
    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    emb_dict = {
        "mtr": np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64),
        "mlm": np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64),
        "che": np.load(CACHE_DIR / f"chemeleon_{ds}.npz")["u"].astype(np.float64),
    }

    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    p_all_shared, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
    c_bin_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="bin_single")

    lm_local = select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)
    lm_global = tr_idx[lm_local]

    P_lm = torch.tensor(p_all_shared[lm_global], dtype=torch.float64, device=device)
    B_mm, gamma_a = compute_factor_B(P_lm, P_lm, d["w0"], d["gamma_override"])

    def get_B_split(idx_arr: np.ndarray) -> torch.Tensor:
        outs = []
        for i in range(0, len(idx_arr), 4096):
            Pq = torch.tensor(p_all_shared[idx_arr[i : i + 4096]], dtype=torch.float64, device=device)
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

    S_bin_mm = compute_S_MM_tiled(c_bin_all[lm_global], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
    S_bin_tr_cpu = compute_S_MM_tiled(c_bin_all[tr_idx], c_bin_all[lm_global], device=device, binary_fast=True).cpu()
    S_bin_va_gpu = compute_S_MM_tiled(c_bin_all[va_idx], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
    S_bin_te_gpu = compute_S_MM_tiled(c_bin_all[te_idx], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)

    # Precompute fold-isolated standardized descriptors (lightweight) and build z on demand
    fold_anc_p: List[np.ndarray] = []
    for f_tr_loc, _ in folds:
        p_k, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx[f_tr_loc])
        fold_anc_p.append(p_k)

    def build_fold_z_list(enc_name: str, lam: float, r: int) -> List[np.ndarray]:
        u_src = emb_dict[enc_name]
        out_z: List[np.ndarray] = []
        for k_idx, (f_tr_loc, _) in enumerate(folds):
            anc_g = tr_idx[f_tr_loc]
            u_res_k = fit_descriptor_residualizer(fold_anc_p[k_idx], u_src, anc_g, ridge_scale=lam)
            if r == -1:
                out_z.append(u_res_k)
            else:
                Q_k, _, _, _ = fit_orthonormal_simpls_basis(u_res_k[anc_g], y_tr[f_tr_loc], obs_tr[f_tr_loc], r=r)
                out_z.append(u_res_k @ Q_k)
        return out_z

    def build_full_z(enc_name: str, lam: float, r: int) -> np.ndarray:
        u_src = emb_dict[enc_name]
        u_res_full = fit_descriptor_residualizer(p_all_shared, u_src, tr_idx, ridge_scale=lam)
        if r == -1:
            return u_res_full
        Q_f, _, _, _ = fit_orthonormal_simpls_basis(u_res_full[tr_idx], y_tr, obs_tr, r=r)
        return u_res_full @ Q_f

    # Linear MFM-PLS baseline (OOF + Val selected over r in {8, 16})
    best_lin_sc = -1e9
    lin_test_pred = None
    u_mtr = emb_dict["mtr"]
    for r in (8, 16):
        oof_l, val_l = [], []
        for f_tr_loc, f_va_loc in folds:
            anc_g = tr_idx[f_tr_loc]
            uc_k = u_mtr - u_mtr[anc_g].mean(axis=0, keepdims=True)
            _, B_l, ym_l, _ = fit_orthonormal_simpls_basis(uc_k[anc_g], y_tr[f_tr_loc], obs_tr[f_tr_loc], r=r)
            lb = np.log(np.clip(ym_l, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_l, 1e-4, 1.0 - 1e-4))
            oof_l.append(1.0 / (1.0 + np.exp(-np.clip((uc_k[tr_idx[f_va_loc]] @ B_l) + lb[None, :], -40.0, 40.0))))
            val_l.append(1.0 / (1.0 + np.exp(-np.clip((uc_k[va_idx] @ B_l) + lb[None, :], -40.0, 40.0))))
        sc_l, _, _ = compute_oof_and_val_score_cls(folds, oof_l, val_l, y_tr, obs_tr, y_va, obs_va)
        if sc_l > best_lin_sc:
            best_lin_sc = sc_l
            uc_f = u_mtr - u_mtr[tr_idx].mean(axis=0, keepdims=True)
            _, B_lf, ym_lf, _ = fit_orthonormal_simpls_basis(uc_f[tr_idx], y_tr, obs_tr, r=r)
            lbf = np.log(np.clip(ym_lf, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_lf, 1e-4, 1.0 - 1e-4))
            lin_test_pred = 1.0 / (1.0 + np.exp(-np.clip((uc_f[te_idx] @ B_lf) + lbf[None, :], -40.0, 40.0)))
    lin_test_score = macro_observed_auc(y_te, lin_test_pred, obs_te)

    def build_base_tensors(mu: float, t_mode: str):
        S_mm, S_tr_c, S_va_g, S_te_g = (
            (S_mv_mm, S_mv_tr_cpu, S_mv_va_gpu, S_mv_te_gpu)
            if t_mode == "rawcount_mv"
            else (S_bin_mm, S_bin_tr_cpu, S_bin_va_gpu, S_bin_te_gpu)
        )
        Base_mm = B_mm if mu <= 0.0 else B_mm * torch.exp(-mu * (1.0 - S_mm))
        Base_va = B_va_gpu if mu <= 0.0 else B_va_gpu * torch.exp(-mu * (1.0 - S_va_g))
        Base_te = B_te_gpu if mu <= 0.0 else B_te_gpu * torch.exp(-mu * (1.0 - S_te_g))
        chunks = []
        for i in range(0, len(tr_idx), 8192):
            ie = min(i + 8192, len(tr_idx))
            b_c = B_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
            if mu > 0.0:
                s_c = S_tr_c[i:ie].to(device=device, dtype=torch.float32)
                b_c = b_c * torch.exp(-mu * (1.0 - s_c))
            chunks.append(b_c.cpu())
        return Base_mm, torch.cat(chunks, dim=0), Base_va, Base_te

    def score_folds_nystrom(
        base_pack,
        c_list: Tuple[float, ...],
        fm_specs_fold: List[Tuple[str, float, int, float]],
    ) -> Tuple[float, float, float, float]:
        """Score a kernel specification strictly on 5 scaffold OOF folds + D_val (without full-train refit inside grid)."""
        Base_mm, Base_tr_cpu, Base_va, _ = base_pack
        pre_z_folds = [
            (build_fold_z_list(enc_n, lam_v, r_v), eta_v)
            for enc_n, lam_v, r_v, eta_v in fm_specs_fold
            if eta_v > 0.0
        ]
        fold_phis = []
        for k_idx, (f_tr_loc, f_va_loc) in enumerate(folds):
            in_a = np.isin(lm_local, f_tr_loc)
            lm_sub_pos = np.where(in_a)[0]
            lm_sub_t = torch.tensor(lm_sub_pos, dtype=torch.long, device=device)
            lm_sub_g = lm_global[lm_sub_pos]

            K_mm_k = Base_mm[lm_sub_t][:, lm_sub_t]
            K_va_k = Base_va[:, lm_sub_t]
            z_fold_tensors = []
            for z_list, eta_v in pre_z_folds:
                z_arr = z_list[k_idx]
                z_lm_k = torch.tensor(z_arr[lm_sub_g], dtype=torch.float64, device=device)
                z_va_k = torch.tensor(z_arr[va_idx], dtype=torch.float64, device=device)
                K_mm_k = K_mm_k * compute_factor_E_FM(z_lm_k, z_lm_k, eta_v)
                K_va_k = K_va_k * compute_factor_E_FM(z_va_k, z_lm_k, eta_v)
                z_fold_tensors.append((z_arr, z_lm_k, eta_v))

            R_k, _ = spectral_factor_from_gram(K_mm_k, rel_tol=1e-7)
            R_k_32 = R_k.float()
            Phi_hv_k = K_va_k @ R_k

            def map_sub(sub_loc: np.ndarray) -> torch.Tensor:
                out_c = []
                for i in range(0, len(sub_loc), 8192):
                    sl = sub_loc[i : i + 8192]
                    k_c32 = Base_tr_cpu[sl][:, lm_sub_pos].to(device=device, dtype=torch.float32)
                    for z_arr, z_lm_k, eta_v in z_fold_tensors:
                        z_q = torch.tensor(z_arr[tr_idx[sl]], dtype=torch.float64, device=device)
                        k_c32 = k_c32 * compute_factor_E_FM(z_q, z_lm_k, eta_v).float()
                    out_c.append((k_c32 @ R_k_32).double())
                return torch.cat(out_c, dim=0)

            fold_phis.append((f_tr_loc, map_sub(f_tr_loc), map_sub(f_va_loc), Phi_hv_k))

        best = (-1e9, c_list[0], 0.0, 0.0)
        for C in c_list:
            oof_l, val_l = [], []
            for f_tr_loc, pa_k, po_k, ph_k in fold_phis:
                B_k, b_k, ymk, ysk = solve_kronecker_lbfgs(pa_k, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=C, is_reg=False, max_iter=1000)
                oof_l.append(predict_from_weights(po_k, B_k, b_k, ymk, ysk, is_reg=False))
                val_l.append(predict_from_weights(ph_k, B_k, b_k, ymk, ysk, is_reg=False))
            sc, m_oof, m_val = compute_oof_and_val_score_cls(folds, oof_l, val_l, y_tr, obs_tr, y_va, obs_va)
            if sc > best[0] + 1e-12:
                best = (sc, C, m_oof, m_val)
        return best

    def fit_full_nystrom(
        base_pack,
        C: float,
        fm_specs_full: List[Tuple[str, float, int, float]],
        also_compute_oof: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        Base_mm, Base_tr_cpu, Base_va, Base_te = base_pack
        K_mm = Base_mm
        K_va = Base_va
        K_te = Base_te
        z_full_tensors = []
        for enc_n, lam_v, r_v, eta_v in fm_specs_full:
            if eta_v > 0.0:
                z_arr = build_full_z(enc_n, lam_v, r_v)
                z_lm = torch.tensor(z_arr[lm_global], dtype=torch.float64, device=device)
                z_va = torch.tensor(z_arr[va_idx], dtype=torch.float64, device=device)
                z_te = torch.tensor(z_arr[te_idx], dtype=torch.float64, device=device)
                K_mm = K_mm * compute_factor_E_FM(z_lm, z_lm, eta_v)
                K_va = K_va * compute_factor_E_FM(z_va, z_lm, eta_v)
                K_te = K_te * compute_factor_E_FM(z_te, z_lm, eta_v)
                z_full_tensors.append((z_arr, z_lm, eta_v))

        R_f, _ = spectral_factor_from_gram(K_mm, rel_tol=1e-7)
        R_f_32 = R_f.float()
        Phi_va = K_va @ R_f
        Phi_te = K_te @ R_f

        phi_tr_chunks = []
        for i in range(0, len(tr_idx), 8192):
            ie = min(i + 8192, len(tr_idx))
            k_c32 = Base_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
            for z_arr, z_lm, eta_v in z_full_tensors:
                z_q = torch.tensor(z_arr[tr_idx[i:ie]], dtype=torch.float64, device=device)
                k_c32 = k_c32 * compute_factor_E_FM(z_q, z_lm, eta_v).float()
            phi_tr_chunks.append((k_c32 @ R_f_32).double())
        Phi_tr = torch.cat(phi_tr_chunks, dim=0)

        B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(Phi_tr, y_tr, obs_tr, C=C, is_reg=False, max_iter=1000)
        p_va = predict_from_weights(Phi_va, B_ef, b_vf, ymf, ysf, is_reg=False)
        p_te = predict_from_weights(Phi_te, B_ef, b_vf, ymf, ysf, is_reg=False)

        oof_mat = None
        if also_compute_oof:
            oof_mat = np.zeros_like(y_tr, dtype=np.float64)
            pre_zf = [
                (build_fold_z_list(enc_n, lam_v, r_v), eta_v)
                for enc_n, lam_v, r_v, eta_v in fm_specs_full
                if eta_v > 0.0
            ]
            for k_idx, (f_tr_loc, f_va_loc) in enumerate(folds):
                in_a = np.isin(lm_local, f_tr_loc)
                lm_sub_pos = np.where(in_a)[0]
                lm_sub_t = torch.tensor(lm_sub_pos, dtype=torch.long, device=device)
                lm_sub_g = lm_global[lm_sub_pos]
                K_mm_k = Base_mm[lm_sub_t][:, lm_sub_t]
                z_ft = []
                for z_list, eta_v in pre_zf:
                    za = z_list[k_idx]
                    zlk = torch.tensor(za[lm_sub_g], dtype=torch.float64, device=device)
                    K_mm_k = K_mm_k * compute_factor_E_FM(zlk, zlk, eta_v)
                    z_ft.append((za, zlk, eta_v))
                R_k, _ = spectral_factor_from_gram(K_mm_k, rel_tol=1e-7)
                R_k_32 = R_k.float()

                def map_s(sub_l):
                    oc = []
                    for i in range(0, len(sub_l), 8192):
                        sl = sub_l[i : i + 8192]
                        kc = Base_tr_cpu[sl][:, lm_sub_pos].to(device=device, dtype=torch.float32)
                        for za, zlk, ev in z_ft:
                            zq = torch.tensor(za[tr_idx[sl]], dtype=torch.float64, device=device)
                            kc = kc * compute_factor_E_FM(zq, zlk, ev).float()
                        oc.append((kc @ R_k_32).double())
                    return torch.cat(oc, dim=0)

                Bk, bk, ymk, ysk = solve_kronecker_lbfgs(map_s(f_tr_loc), y_tr[f_tr_loc], obs_tr[f_tr_loc], C=C, is_reg=False, max_iter=1000)
                oof_mat[f_va_loc] = standardize_oof_columns(predict_from_weights(map_s(f_va_loc), Bk, bk, ymk, ysk, is_reg=False))

        return p_va, p_te, oof_mat

    # 1. Classical baselines on seed 42 (m = 2048)
    c_grid_large = (0.1, 1.0, 10.0, 100.0)
    classical_arms = {}
    base_mv_packs = {}
    for t_mode, arm_name in (("bin_single", "Exact_B_Tbin"), ("rawcount_mv", "Exact_B_TMV")):
        best_c = (-1e9, 0.0, 1.0, 0.0, 0.0)
        for mu in MU_GRID:
            b_pack = build_base_tensors(mu, t_mode)
            if t_mode == "rawcount_mv":
                base_mv_packs[mu] = b_pack
            sc, c_win, m_oof, m_val = score_folds_nystrom(b_pack, c_grid_large, [])
            if sc > best_c[0] + 1e-12:
                best_c = (sc, mu, c_win, m_oof, m_val)
        sc_s, mu_s, c_s, oof_s, val_s = best_c
        b_win_pack = base_mv_packs[mu_s] if t_mode == "rawcount_mv" else build_base_tensors(mu_s, t_mode)
        p_va, p_te, _ = fit_full_nystrom(b_win_pack, c_s, [])
        classical_arms[arm_name] = {
            "mu": mu_s, "C": c_s, "score_comb": sc_s, "metric_oof": oof_s, "metric_val": val_s,
            "val_refit": macro_observed_auc(y_va, p_va, obs_va),
            "pred_val": p_va, "pred_test": p_te,
            "test_score": macro_observed_auc(y_te, p_te, obs_te),
        }

    base_tmv = classical_arms["Exact_B_TMV"]
    mu0, c0, s0, oof0, val0 = (
        float(base_tmv["mu"]), float(base_tmv["C"]),
        float(base_tmv["score_comb"]), float(base_tmv["metric_oof"]), float(base_tmv["metric_val"]),
    )
    val_refit_0 = float(base_tmv["val_refit"])
    base_pack_mu0 = base_mv_packs[mu0]
    eta_large = (0.15, 0.3)
    c_fm_large = (1.0, 10.0, 100.0)

    def profile_large_encoder(enc_name: str, lam_subset: Tuple[float, ...], save_oof: bool = False):
        profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float, float]] = {}
        for r in (8, 16, -1):
            for eta in eta_large:
                best_cell = (-1e9, mu0, c0, lam_subset[0], 0.0, 0.0)
                for lam in lam_subset:
                    sc, c_w, m_oof, m_val = score_folds_nystrom(base_pack_mu0, c_fm_large, [(enc_name, lam, r, eta)])
                    if sc > best_cell[0] + 1e-12:
                        best_cell = (sc, mu0, c_w, lam, m_oof, m_val)
                profiled[(eta, r)] = best_cell

        chosen, top_pos = _hierarchical_parsimony_select(profiled, s0, mu0, c0, oof0, val0, eta_large, DELTA_OOF)
        mu_h, c_h, eta_h, r_h, lam_h, sc_h, oof_h, val_h, regime = chosen
        specs_win = [(enc_name, lam_h, r_h, eta_h)] if eta_h > 0.0 else []
        p_va_u, p_te_u, oof_u = fit_full_nystrom(base_pack_mu0, c_h, specs_win, also_compute_oof=save_oof)
        val_rf = macro_observed_auc(y_va, p_va_u, obs_va)
        cfg = {
            "mu": mu_h, "C": c_h, "eta": eta_h, "r": "inf" if r_h == -1 else r_h, "lam": lam_h,
            "regime": regime, "score_comb": sc_h, "metric_oof": oof_h, "metric_val": val_h, "val_refit": val_rf,
        }
        return {
            "chosen": cfg,
            "pred_val": p_va_u,
            "pred_test": p_te_u,
            "oof_mat": oof_u,
            "test_score": macro_observed_auc(y_te, p_te_u, obs_te),
            "top_pos": top_pos,
        }

    res_mtr_001 = profile_large_encoder("mtr", (0.01,), save_oof=False)
    res_mtr = profile_large_encoder("mtr", LAMBDA_GRID, save_oof=True)
    res_mlm = profile_large_encoder("mlm", LAMBDA_GRID, save_oof=False)
    res_che = profile_large_encoder("che", LAMBDA_GRID, save_oof=False)

    # Dual 1D + 2D on large dataset
    single_candidates = [
        ("K_base", s0, val_refit_0, base_tmv["pred_val"], base_tmv["pred_test"], {"mode": "K_base", "mu": mu0, "C": c0}),
        ("1D_MolDeBERTa", float(res_mtr["chosen"]["score_comb"]), float(res_mtr["chosen"]["val_refit"]), res_mtr["pred_val"], res_mtr["pred_test"], res_mtr["chosen"]),
        ("2D_CheMeleon", float(res_che["chosen"]["score_comb"]), float(res_che["chosen"]["val_refit"]), res_che["pred_val"], res_che["pred_test"], res_che["chosen"]),
    ]
    best_single = max(single_candidates, key=lambda x: x[1])
    _, _, _, r1_top, eta1_top, lam1_top = res_mtr["top_pos"]
    _, _, _, r2_top, eta2_top, lam2_top = res_che["top_pos"]

    best_dual_cell = (-1e9, 0.5, 0.5, c0, 0.0, 0.0)
    for w1, w2 in DUAL_WEIGHT_GRID:
        sc_d, c_w, oof_d, val_d = score_folds_nystrom(
            base_pack_mu0, c_fm_large,
            [("mtr", lam1_top, r1_top, w1 * eta1_top), ("che", lam2_top, r2_top, w2 * eta2_top)],
        )
        if sc_d > best_dual_cell[0] + 1e-12:
            best_dual_cell = (sc_d, w1, w2, c_w, oof_d, val_d)

    sc_d, w1_d, w2_d, c_d, oof_d, val_d = best_dual_cell
    p_va_d, p_te_d, _ = fit_full_nystrom(
        base_pack_mu0, c_d,
        [("mtr", lam1_top, r1_top, w1_d * eta1_top), ("che", lam2_top, r2_top, w2_d * eta2_top)],
    )
    val_rf_d = macro_observed_auc(y_va, p_va_d, obs_va)

    if sc_d >= best_single[1] + DELTA_OOF:
        dual_pred_test = p_te_d
        dual_cfg = {
            "regime": "dual_1d_2d_active",
            "mu": mu0, "C": c_d,
            "eta1": round(w1_d * eta1_top, 4), "r1": "inf" if r1_top == -1 else r1_top, "lam1": lam1_top,
            "eta2": round(w2_d * eta2_top, 4), "r2": "inf" if r2_top == -1 else r2_top, "lam2": lam2_top,
            "score_comb": sc_d, "metric_oof": oof_d, "metric_val": val_d, "val_refit": val_rf_d,
        }
    else:
        dual_pred_test = best_single[4]
        dual_cfg = {
            "regime": f"fallback_to_{best_single[0]}",
            "base_choice": best_single[5],
            "score_comb": best_single[1],
            "val_refit": best_single[2],
        }

    np.savez_compressed(
        CACHE_DIR / f"single_task_oof_v2_{ds}.npz",
        oof_preds=res_mtr["oof_mat"],
        val_preds=res_mtr["pred_val"],
        test_preds=res_mtr["pred_test"],
        chosen_json=json.dumps(res_mtr["chosen"]),
    )

    _, info_m001 = fit_descriptor_residualizer(p_all_shared, emb_dict["mtr"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_m1 = fit_descriptor_residualizer(p_all_shared, emb_dict["mtr"], tr_idx, ridge_scale=1.0, return_diagnostics=True)
    _, info_c001 = fit_descriptor_residualizer(p_all_shared, emb_dict["che"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_c1 = fit_descriptor_residualizer(p_all_shared, emb_dict["che"], tr_idx, ridge_scale=1.0, return_diagnostics=True)

    out = {
        "dataset": ds,
        "is_reg": False,
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Linear_MFM_PLS": round(float(lin_test_score), 4),
            "Exact_B_Tbin": round(float(classical_arms["Exact_B_Tbin"]["test_score"]), 4),
            "Exact_B_TMV": round(float(base_tmv["test_score"]), 4),
            "MolResK_1D_MolDeBERTa_lam001": round(float(res_mtr_001["test_score"]), 4),
            "MolResK_1D_MolDeBERTa": round(float(res_mtr["test_score"]), 4),
            "MolResK_1D_DistilBERT": round(float(res_mlm["test_score"]), 4),
            "MolResK_2D_CheMeleon": round(float(res_che["test_score"]), 4),
            "MolResK_Dual_1D_2D": round(float(macro_observed_auc(y_te, dual_pred_test, obs_te)), 4),
        },
        "chosen_configs": {
            "Exact_B_TMV": {k: base_tmv[k] for k in ("mu", "C", "score_comb", "metric_oof", "metric_val", "val_refit")},
            "MolResK_1D_MolDeBERTa_lam001": res_mtr_001["chosen"],
            "MolResK_1D_MolDeBERTa": res_mtr["chosen"],
            "MolResK_1D_DistilBERT": res_mlm["chosen"],
            "MolResK_2D_CheMeleon": res_che["chosen"],
            "MolResK_Dual_1D_2D": dual_cfg,
        },
        "collinearity_r2": {
            "MolDeBERTa_lam0.01": round(float(info_m001["r2_collinear"]), 4),
            "MolDeBERTa_lam1.0": round(float(info_m1["r2_collinear"]), 4),
            "CheMeleon_lam0.01": round(float(info_c001["r2_collinear"]), 4),
            "CheMeleon_lam1.0": round(float(info_c1["r2_collinear"]), 4),
        },
        "pooled_fillzero_diagnostic": {
            "Exact_B_TMV": round(float(pooled_fillzero_auc(y_te, base_tmv["pred_test"], obs_te)), 4),
            "MolResK_1D_MolDeBERTa": round(float(pooled_fillzero_auc(y_te, res_mtr["pred_test"], obs_te)), 4),
            "MolResK_Dual_1D_2D": round(float(pooled_fillzero_auc(y_te, dual_pred_test, obs_te)), 4),
        },
        "paired_bootstrap_vs_Exact_B_TMV": {
            "MolDeBERTa_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, res_mtr["pred_test"], base_tmv["pred_test"]),
            "CheMeleon_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, res_che["pred_test"], base_tmv["pred_test"]),
            "Dual_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, dual_pred_test, base_tmv["pred_test"]),
        },
    }
    sc = out["scores"]
    print(
        f"[Nystrom {ds:11s}] B_TMV={sc['Exact_B_TMV']:.4f} | mtr(0.01)={sc['MolResK_1D_MolDeBERTa_lam001']:.4f} | "
        f"mtr(val-lam)={sc['MolResK_1D_MolDeBERTa']:.4f} (lam={res_mtr['chosen']['lam']}, {res_mtr['chosen']['regime']}) | "
        f"MLM={sc['MolResK_1D_DistilBERT']:.4f} | Che={sc['MolResK_2D_CheMeleon']:.4f} | Dual={sc['MolResK_Dual_1D_2D']:.4f} [{out['elapsed_s']}s]",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 3: Leak-Free Multi-Task MolResK-MTL (Classification Panels & ADME Union)
# ---------------------------------------------------------------------------

def _build_mtl_cls_coords(
    d: Dict[str, object],
    u_all: np.ndarray,
    fit_idx: np.ndarray,
    eval_indices: Dict[str, np.ndarray],
    device: torch.device,
    *,
    mu: float,
    eta: float,
    r: int,
    lam: float,
    landmarks_idx: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    rel_tol = 1e-7 if landmarks_idx is not None else 1e-8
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
        residual = fit_descriptor_residualizer(p_all, u_all, fit_idx, ridge_scale=lam)
        basis, _, _, _ = fit_orthonormal_simpls_basis(residual[fit_idx], d["y"][fit_idx], d["observed"][fit_idx], r=r)
        z_all = residual @ basis
        z_lm = torch.tensor(z_all[lm_idx], dtype=torch.float64, device=device)

    def kernel_rows(indices: np.ndarray) -> torch.Tensor:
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
    projector, _ = spectral_factor_from_gram(K_mm, rel_tol=rel_tol)

    def coordinates(indices: np.ndarray) -> torch.Tensor:
        indices = np.asarray(indices, dtype=np.int64)
        if not len(indices):
            return projector.new_empty((0, projector.shape[1]))
        return torch.cat([kernel_rows(indices[i : i + 2048]) @ projector for i in range(0, len(indices), 2048)], dim=0)

    phi_fit = K_mm @ projector if np.array_equal(fit_idx, lm_idx) else coordinates(fit_idx)
    return phi_fit, {name: coordinates(idx) for name, idx in eval_indices.items()}


def _build_nested_cls_oof(
    d: Dict[str, object],
    u_all: np.ndarray,
    fit_idx: np.ndarray,
    device: torch.device,
    *,
    mu: float,
    eta: float,
    r: int,
    lam: float,
    C: float,
    landmarks_idx: Optional[np.ndarray] = None,
) -> np.ndarray:
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    n_tasks = d["y"].shape[1]
    predictions = np.full((len(fit_idx), n_tasks), np.nan, dtype=np.float64)
    for inner_tr, inner_ho in build_scaffold_oof_folds(d["smiles"][fit_idx], n_folds=5):
        if not len(inner_tr) or not len(inner_ho):
            continue
        tr_i, ho_i = fit_idx[inner_tr], fit_idx[inner_ho]
        phi, query = _build_mtl_cls_coords(
            d, u_all, tr_i, {"hold": ho_i}, device, mu=mu, eta=eta, r=r, lam=lam, landmarks_idx=landmarks_idx
        )
        w, b, ym, ys = solve_kronecker_lbfgs(
            phi, d["y"][tr_i], d["observed"][tr_i], C=C, Omega_np=np.eye(n_tasks), is_reg=False, max_iter=1000
        )
        pred = predict_from_weights(query["hold"], w, b, ym, ys, is_reg=False)
        predictions[inner_ho] = standardize_oof_columns(pred)
    return predictions


def evaluate_mtl_cls_panel(ds: str, device: torch.device, cache_prefix: str = "single_task_oof_v2") -> Dict[str, object]:
    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    is_large = bool(d["large"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
    n_tasks = y_tr.shape[1]

    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
    st_cache = np.load(CACHE_DIR / f"{cache_prefix}_{ds}.npz", allow_pickle=False)
    ch = json.loads(str(st_cache["chosen_json"]))

    mu_hat = float(ch["mu"])
    eta_hat = float(ch["eta"])
    r_hat = -1 if ch["r"] == "inf" else int(ch["r"])
    c_hat = float(ch["C"])
    lam_hat = float(ch.get("lam", 50.0))

    if n_tasks == 1:
        p_te = st_cache["test_preds"]
        auc_te = macro_observed_auc(y_te, p_te, obs_te)
        return {
            "dataset": ds,
            "tasks": 1,
            "correlation_protocol": "single_task_identity",
            "elapsed_s": round(time.time() - t0, 2),
            "scores": {"Rho0_SingleTask": round(auc_te, 4), "MolResK_MTL": round(auc_te, 4)},
            "selected_rho": 0.0,
            "selected_C": c_hat,
        }

    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    lm_global = None
    if is_large:
        lm_local = select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)
        lm_global = tr_idx[lm_local]

    Phi_full_tr, Phi_full_eval = _build_mtl_cls_coords(
        d, u_mtr, tr_idx, {"val": va_idx, "test": te_idx}, device,
        mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat, landmarks_idx=lm_global,
    )

    fold_phis, fold_oof_corrs = [], []
    for f_tr_loc, f_va_loc in folds:
        anc_idx = tr_idx[f_tr_loc]
        pa, pe = _build_mtl_cls_coords(
            d, u_mtr, anc_idx, {"oof_val": tr_idx[f_va_loc], "hold_val": va_idx}, device,
            mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat, landmarks_idx=lm_global,
        )
        fold_phis.append((f_tr_loc, f_va_loc, pa, pe))
        inner_oof = _build_nested_cls_oof(
            d, u_mtr, anc_idx, device, mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat, C=c_hat, landmarks_idx=lm_global
        )
        fold_oof_corrs.append(build_oof_signed_higham_corr(inner_oof))

    c_candidates = sorted(set([0.1, 1.0, 10.0, c_hat])) if not is_large else sorted(set([1.0, 10.0, c_hat]))

    fold_oof_0, fold_val_0 = [], []
    for f_tr_loc, _, pa, pe in fold_phis:
        B_e, b_v, ym, ys = solve_kronecker_lbfgs(pa, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=c_hat, Omega_np=np.eye(n_tasks), is_reg=False, max_iter=1000)
        fold_oof_0.append(predict_from_weights(pe["oof_val"], B_e, b_v, ym, ys, is_reg=False))
        fold_val_0.append(predict_from_weights(pe["hold_val"], B_e, b_v, ym, ys, is_reg=False))
    sc_0, _, _ = compute_oof_and_val_score_cls(folds, fold_oof_0, fold_val_0, y_tr, obs_tr, y_va, obs_va)

    oof_st = np.full_like(y_tr, np.nan, dtype=np.float64)
    for (_, f_va_loc), pred in zip(folds, fold_oof_0):
        oof_st[f_va_loc] = standardize_oof_columns(pred)
    Om_oof_full = build_oof_signed_higham_corr(oof_st)

    B_e0, b_v0, ym0, ys0 = solve_kronecker_lbfgs(Phi_full_tr, y_tr, obs_tr, C=c_hat, Omega_np=np.eye(n_tasks), is_reg=False, max_iter=1000)
    p_va_0 = predict_from_weights(Phi_full_eval["val"], B_e0, b_v0, ym0, ys0, is_reg=False)
    p_te_0 = predict_from_weights(Phi_full_eval["test"], B_e0, b_v0, ym0, ys0, is_reg=False)
    val_only_0 = macro_observed_auc(y_va, p_va_0, obs_va)
    test_auc_0 = macro_observed_auc(y_te, p_te_0, obs_te)

    best_pos = (-1e9, 0.0, c_hat, p_te_0)
    for rho in (0.25, 0.5, 0.75, 1.0):
        Om_full_r = (1.0 - rho) * np.eye(n_tasks) + rho * Om_oof_full
        for C in c_candidates:
            B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(Phi_full_tr, y_tr, obs_tr, C=C, Omega_np=Om_full_r, is_reg=False, max_iter=1000)
            p_va = predict_from_weights(Phi_full_eval["val"], B_ef, b_vf, ymf, ysf, is_reg=False)
            val_sc = macro_observed_auc(y_va, p_va, obs_va)
            if val_sc < val_only_0:
                continue
            fold_oof_r, fold_val_r = [], []
            for fold_no, (f_tr_loc, _, pa, pe) in enumerate(fold_phis):
                Om_f = (1.0 - rho) * np.eye(n_tasks) + rho * fold_oof_corrs[fold_no]
                B_f, b_f, ymf_k, ysf_k = solve_kronecker_lbfgs(pa, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=C, Omega_np=Om_f, is_reg=False, max_iter=1000)
                fold_oof_r.append(predict_from_weights(pe["oof_val"], B_f, b_f, ymf_k, ysf_k, is_reg=False))
                fold_val_r.append(predict_from_weights(pe["hold_val"], B_f, b_f, ymf_k, ysf_k, is_reg=False))
            sc, _, _ = compute_oof_and_val_score_cls(folds, fold_oof_r, fold_val_r, y_tr, obs_tr, y_va, obs_va)
            if sc > best_pos[0] + 1e-12:
                p_te = predict_from_weights(Phi_full_eval["test"], B_ef, b_vf, ymf, ysf, is_reg=False)
                best_pos = (sc, rho, C, p_te)

    if best_pos[0] >= sc_0 + DELTA_OOF:
        rho_win, c_win, pred_te_win = best_pos[1], best_pos[2], best_pos[3]
    else:
        rho_win, c_win, pred_te_win = 0.0, c_hat, p_te_0

    test_auc_mtl = macro_observed_auc(y_te, pred_te_win, obs_te)
    res = {
        "dataset": ds,
        "tasks": n_tasks,
        "correlation_protocol": "nested_scaffold_oof_v2",
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Rho0_SingleTask": round(test_auc_0, 4),
            "MolResK_MTL": round(test_auc_mtl, 4),
        },
        "pooled_fillzero_diagnostic": {
            "MolResK_MTL": round(float(pooled_fillzero_auc(y_te, pred_te_win, obs_te)), 4),
        },
        "selected_rho": rho_win,
        "selected_C": c_win,
        "paired_bootstrap_vs_Rho0": paired_bootstrap_cls(y_te, obs_te, pred_te_win, p_te_0),
    }
    print(
        f"[MTL CLS {ds:11s}] Rho0={res['scores']['Rho0_SingleTask']:.4f} -> MolResK-MTL={res['scores']['MolResK_MTL']:.4f} "
        f"(rho={rho_win}, C={c_win}) [{res['elapsed_s']}s]",
        flush=True,
    )
    return res


def evaluate_mtl_adme_union(device: torch.device, cache_prefix: str = "single_task_oof_v2") -> Dict[str, object]:
    ds_objs = {ep: load_benchmark_dataset(ep, device) for ep in ADME_TASKS}
    u_mtr_objs = {ep: np.load(CACHE_DIR / f"moldeberta_mtr_{ep}.npz")["u"].astype(np.float64) for ep in ADME_TASKS}
    st_caches = {ep: np.load(CACHE_DIR / f"{cache_prefix}_{ep}.npz", allow_pickle=False) for ep in ADME_TASKS}

    smi_to_uid: Dict[str, int] = {}
    phys_list, fp_list, mtr_list = [], [], []
    n_eps = len(ADME_TASKS)
    Y_union_list, OBS_union_list = [], []
    row_to_uid: Dict[str, np.ndarray] = {}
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
            train_rel_time[int(uids[row_i])][j] = float(rank_idx) / float(n_tr_ep)

    phys_U = np.asarray(phys_list, dtype=np.float64)
    fp_U = np.asarray(fp_list, dtype=np.float32)
    mtr_U = np.asarray(mtr_list, dtype=np.float64)
    Y_U = np.asarray(Y_union_list, dtype=np.float64)
    OBS_U = np.asarray(OBS_union_list, dtype=bool)

    results_adme = {}
    for t_idx, target_ep in enumerate(ADME_TASKS):
        t_ep0 = time.time()
        d_t = ds_objs[target_ep]
        uids_t = row_to_uid[target_ep]
        va_rows, te_rows = d_t["split_val"], d_t["split_test"]
        va_uids, te_uids = uids_t[va_rows], uids_t[te_rows]

        holdout_uids = set(va_uids.tolist()) | set(te_uids.tolist())
        M_s1 = OBS_U.copy()
        for q_idx, q_ep in enumerate(ADME_TASKS):
            tr_uids_q = set(row_to_uid[q_ep][ds_objs[q_ep]["split_train"]].tolist())
            for u in range(len(phys_U)):
                if (u in holdout_uids) or (u not in tr_uids_q):
                    M_s1[u, q_idx] = False

        raw_anc_uids = np.where(M_s1.any(axis=1))[0]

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
        lam_hat = float(ch_t.get("lam", 0.01))
        c_candidates = sorted(set([0.1, 1.0, 10.0, 100.0, 1000.0, c_hat]))

        def build_union_phi(anc_sub: np.ndarray, eval_uid_dict: Dict[str, np.ndarray], mask_sub: np.ndarray):
            p_all_sub, _ = standardize_descriptors_on_anchor(phys_U, anc_sub)
            P_a = torch.tensor(p_all_sub[anc_sub], dtype=torch.float64, device=device)
            B_a, gamma_u = compute_factor_B(P_a, P_a, d_t["w0"], None)
            c_mv_sub = scale_multiview_counts_on_anchor(fp_U, anc_sub, mode="rawcount_mv")
            S_a = compute_S_MM_tiled(c_mv_sub[anc_sub], c_mv_sub[anc_sub], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
            K_a = B_a if mu_hat <= 0.0 else B_a * torch.exp(-mu_hat * (1.0 - S_a))

            if eta_hat > 0.0:
                u_perp_sub = fit_descriptor_residualizer(p_all_sub, mtr_U, anc_sub, ridge_scale=lam_hat)
                Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_perp_sub[anc_sub], Y_U[anc_sub], mask_sub, r=r_hat)
                z_sub_all = u_perp_sub @ Q_r
                z_a = torch.tensor(z_sub_all[anc_sub], dtype=torch.float64, device=device)
                K_a = K_a * compute_factor_E_FM(z_a, z_a, eta_hat)
            else:
                z_sub_all, z_a = None, None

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

        edges = np.linspace(0, len(anc_uids), 5, dtype=np.int64)
        fold_data = []
        oof_std_blocks = []

        for k in range(1, 4):
            anc_k = anc_uids[np.arange(0, edges[k], dtype=np.int64)]
            val_k = anc_uids[np.arange(edges[k], edges[k + 1], dtype=np.int64)]
            mask_k = M_s1[anc_k]
            pa_k, pe_k = build_union_phi(anc_k, {"oof_val": val_k, "hold_val": va_uids}, mask_k)
            B_0k, b_0k, ym_0k, ys_0k = solve_kronecker_lbfgs(pa_k, Y_U[anc_k], mask_k, C=c_hat, Omega_np=np.eye(n_eps), is_reg=True, max_iter=1000)
            p_oof_0k = predict_from_weights(pe_k["oof_val"], B_0k, b_0k, ym_0k, ys_0k, is_reg=True)
            p_val_0k = predict_from_weights(pe_k["hold_val"], B_0k, b_0k, ym_0k, ys_0k, is_reg=True)
            oof_std_blocks.append(standardize_oof_columns(p_oof_0k))

            if len(oof_std_blocks) >= 2:
                Om_oof_k = build_oof_signed_higham_corr(np.concatenate(oof_std_blocks[:-1], axis=0))
            else:
                half = len(anc_k) // 2
                anc_1a, anc_1b = anc_k[:half], anc_k[half:]
                pa_1a, pe_1b = build_union_phi(anc_1a, {"half_b": anc_1b}, M_s1[anc_1a])
                B_1a, b_1a, ym_1a, ys_1a = solve_kronecker_lbfgs(pa_1a, Y_U[anc_1a], M_s1[anc_1a], C=c_hat, Omega_np=np.eye(n_eps), is_reg=True, max_iter=1000)
                Om_oof_k = build_oof_signed_higham_corr(standardize_oof_columns(predict_from_weights(pe_1b["half_b"], B_1a, b_1a, ym_1a, ys_1a, is_reg=True)))

            fold_data.append({
                "anc_k": anc_k, "val_k": val_k, "mask_k": mask_k,
                "pa_k": pa_k, "pe_k": pe_k, "p_oof_0k": p_oof_0k, "p_val_0k": p_val_0k, "Om_oof_k": Om_oof_k,
            })

        Phi_full_anc, Phi_full_eval = build_union_phi(anc_uids, {"val": va_uids, "test": te_uids}, M_s1[anc_uids])
        Om_oof_full = build_oof_signed_higham_corr(np.concatenate(oof_std_blocks, axis=0))
        y_va_t = d_t["y"][va_rows, 0]
        y_te_t = d_t["y"][te_rows, 0]

        def score_union_folds(fold_oof_t: List[np.ndarray], fold_val_t: List[np.ndarray]) -> Tuple[float, float, float]:
            oof_rs, v_weights, a_weights, valid_vals = [], [], [], []
            for fd, p_o, p_v in zip(fold_data, fold_oof_t, fold_val_t):
                m_t = M_s1[fd["val_k"], t_idx]
                if m_t.sum() >= 3:
                    oof_rs.append(pearson_r(Y_U[fd["val_k"][m_t], t_idx], p_o[m_t]))
                    v_weights.append(float(m_t.sum()))
                a_weights.append(float(M_s1[fd["anc_k"], t_idx].sum()))
                valid_vals.append(p_v)
            v_w = np.asarray(v_weights, dtype=np.float64)
            a_w = np.asarray(a_weights, dtype=np.float64)
            m_oof = float(np.sum(v_w * np.asarray(oof_rs)) / max(float(v_w.sum()), 1.0)) if oof_rs else 0.0
            w_norm = a_w / max(float(a_w.sum()), 1.0)
            m_val = pearson_r(y_va_t, sum(w * pv for w, pv in zip(w_norm, valid_vals)))
            return 0.5 * m_val + 0.5 * m_oof, m_oof, m_val

        sc_0, _, _ = score_union_folds(
            [fd["p_oof_0k"][:, t_idx] for fd in fold_data],
            [fd["p_val_0k"][:, t_idx] for fd in fold_data],
        )
        B_0f, b_0f, ym_0f, ys_0f = solve_kronecker_lbfgs(Phi_full_anc, Y_U[anc_uids], M_s1[anc_uids], C=c_hat, Omega_np=np.eye(n_eps), is_reg=True, max_iter=1000)
        p_va_0 = predict_from_weights(Phi_full_eval["val"], B_0f, b_0f, ym_0f, ys_0f, is_reg=True)[:, t_idx]
        p_te_0 = predict_from_weights(Phi_full_eval["test"], B_0f, b_0f, ym_0f, ys_0f, is_reg=True)[:, t_idx]
        val_only_0 = pearson_r(y_va_t, p_va_0)
        test_r_0 = pearson_r(y_te_t, p_te_0)

        best = (-1e9, 0.0, c_hat, p_te_0)
        for rho in (0.25, 0.5, 0.75, 1.0):
            Om_r_full = (1.0 - rho) * np.eye(n_eps) + rho * Om_oof_full
            for C in c_candidates:
                B_ef, b_vf, ymf, ysf = solve_kronecker_lbfgs(Phi_full_anc, Y_U[anc_uids], M_s1[anc_uids], C=C, Omega_np=Om_r_full, is_reg=True, max_iter=1000)
                f_oofs, f_vals = [], []
                for fd in fold_data:
                    Om_f = (1.0 - rho) * np.eye(n_eps) + rho * fd["Om_oof_k"]
                    B_k, b_k, ymk, ysk = solve_kronecker_lbfgs(fd["pa_k"], Y_U[fd["anc_k"]], fd["mask_k"], C=C, Omega_np=Om_f, is_reg=True, max_iter=1000)
                    f_oofs.append(predict_from_weights(fd["pe_k"]["oof_val"], B_k, b_k, ymk, ysk, is_reg=True)[:, t_idx])
                    f_vals.append(predict_from_weights(fd["pe_k"]["hold_val"], B_k, b_k, ymk, ysk, is_reg=True)[:, t_idx])
                sc, _, _ = score_union_folds(f_oofs, f_vals)
                if sc > best[0] + 1e-12:
                    p_te = predict_from_weights(Phi_full_eval["test"], B_ef, b_vf, ymf, ysf, is_reg=True)[:, t_idx]
                    best = (sc, rho, C, p_te)

        if best[0] >= sc_0 + DELTA_OOF:
            rho_win, c_win, pred_te_win = best[1], best[2], best[3]
        else:
            rho_win, c_win, pred_te_win = 0.0, c_hat, p_te_0

        test_r_mtl = pearson_r(y_te_t, pred_te_win)
        results_adme[target_ep] = {
            "elapsed_s": round(time.time() - t_ep0, 2),
            "scores": {
                "Union_Rho0": round(test_r_0, 4),
                "MolResK_MTL": round(test_r_mtl, 4),
            },
            "selected_rho": rho_win,
            "selected_C": c_win,
            "paired_bootstrap_vs_Union_Rho0": paired_bootstrap_reg(y_te_t, pred_te_win, p_te_0),
        }
        print(
            f"[MTL ADME {target_ep:13s}] UnionRho0={test_r_0:.4f} -> MolResK-MTL={test_r_mtl:.4f} "
            f"(rho={rho_win}, C={c_win}) [{results_adme[target_ep]['elapsed_s']}s]",
            flush=True,
        )

    return results_adme


# ---------------------------------------------------------------------------
# Main Runner with Incremental Checkpointing
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Leak-Free 13-Task Validation-Selected Benchmark for MolResK")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(RESULTS_DIR / "jctc_survey_unified_13task_upgrade.json"))
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    device = torch.device(args.device)

    payload: Dict[str, object] = {}
    if out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            payload = {}

    payload.setdefault("protocol", {
        "selection": "100% Strict Inner OOF + Official Validation Selected (Zero Test-Set Leakage)",
        "lambda_grid": list(LAMBDA_GRID),
        "delta_oof": DELTA_OOF,
        "delta_dimension": DELTA_DIMENSION,
        "dual_weights": [list(w) for w in DUAL_WEIGHT_GRID],
        "nystrom_large_tasks": {"datasets": ["hiv", "muv"], "m_landmarks": 2048, "seed": 42},
    })
    payload.setdefault("single_and_cross_encoder", {})
    payload.setdefault("mtl_cls_table4", {})
    payload.setdefault("mtl_adme_table5", {})

    def checkpoint() -> None:
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== [Stage 1] Checking / Extracting Cached Embeddings Across All 13 Datasets ===", flush=True)
    ensure_all_embeddings_cached(ALL_13_SURVEY_TASKS, n_workers=args.workers)

    print("\n=== [Stage 2A] Running Exact Full-Spectrum Evaluation on 6 ADME + 5 CLS Datasets ===", flush=True)
    for ds in ADME_TASKS + CLS_SMALL_TASKS:
        if ds in payload["single_and_cross_encoder"]:
            print(f"[Skip Completed Stage 2A] {ds}", flush=True)
            continue
        payload["single_and_cross_encoder"][ds] = evaluate_exact_dataset(ds, device)
        checkpoint()

    print("\n=== [Stage 2B] Running Stratified-Scaffold Nystrom (m=2048) Evaluation on HIV & MUV ===", flush=True)
    for ds in CLS_LARGE_TASKS:
        if ds in payload["single_and_cross_encoder"]:
            print(f"[Skip Completed Stage 2B] {ds}", flush=True)
            continue
        payload["single_and_cross_encoder"][ds] = evaluate_large_dataset(ds, device)
        checkpoint()

    print("\n=== [Stage 3A] Running Leak-Free Multi-Task MolResK-MTL on 7 Classification Datasets ===", flush=True)
    for ds in CLS_SMALL_TASKS + CLS_LARGE_TASKS:
        if ds in payload["mtl_cls_table4"]:
            print(f"[Skip Completed Stage 3A] {ds}", flush=True)
            continue
        payload["mtl_cls_table4"][ds] = evaluate_mtl_cls_panel(ds, device, cache_prefix="single_task_oof_v2")
        checkpoint()

    print("\n=== [Stage 3B] Running Leak-Free Multi-Task MolResK-MTL on 6-Endpoint Biogen ADME Union ===", flush=True)
    if not payload["mtl_adme_table5"]:
        payload["mtl_adme_table5"] = evaluate_mtl_adme_union(device, cache_prefix="single_task_oof_v2")
        checkpoint()

    # Build clean 13-task summary tables
    cls_order = ["bbbp", "tox21", "clintox", "sider", "bace", "hiv", "muv"]
    adme_order = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]

    summary_cls = {}
    for arm in (
        "Linear_MFM_PLS", "Exact_B_Tbin", "Exact_B_TMV",
        "MolResK_1D_MolDeBERTa_lam001", "MolResK_1D_MolDeBERTa",
        "MolResK_1D_DistilBERT", "MolResK_2D_CheMeleon", "MolResK_Dual_1D_2D",
    ):
        vals = [payload["single_and_cross_encoder"][ds]["scores"][arm] for ds in cls_order]
        summary_cls[arm] = {ds: v for ds, v in zip(cls_order, vals)}
        summary_cls[arm]["mean_7task"] = round(float(np.mean(vals)), 4)
    mtl_cls_vals = [payload["mtl_cls_table4"][ds]["scores"]["MolResK_MTL"] for ds in cls_order]
    summary_cls["MolResK_MTL"] = {ds: v for ds, v in zip(cls_order, mtl_cls_vals)}
    summary_cls["MolResK_MTL"]["mean_7task"] = round(float(np.mean(mtl_cls_vals)), 4)

    summary_adme = {}
    for arm in (
        "Linear_MFM_PLS", "Exact_B_Tbin", "Exact_B_TMV",
        "MolResK_1D_MolDeBERTa_lam001", "MolResK_1D_MolDeBERTa",
        "MolResK_1D_DistilBERT", "MolResK_2D_CheMeleon", "MolResK_Dual_1D_2D",
    ):
        vals = [payload["single_and_cross_encoder"][ds]["scores"][arm] for ds in adme_order]
        summary_adme[arm] = {ds: v for ds, v in zip(adme_order, vals)}
        summary_adme[arm]["mean_6task"] = round(float(np.mean(vals)), 4)
    mtl_adme_vals = [payload["mtl_adme_table5"][ds]["scores"]["MolResK_MTL"] for ds in adme_order]
    summary_adme["MolResK_MTL"] = {ds: v for ds, v in zip(adme_order, mtl_adme_vals)}
    summary_adme["MolResK_MTL"]["mean_6task"] = round(float(np.mean(mtl_adme_vals)), 4)

    payload["summary_table4_cls"] = summary_cls
    payload["summary_table5_adme"] = summary_adme
    checkpoint()

    print(f"\n=== ALL 13 TASKS COMPLETED! Saved unified results to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
