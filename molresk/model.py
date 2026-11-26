"""
End-to-end MolResK estimator.

Couples descriptor-conditioned ridge-residualized pretrained representations
with multiview substructure count kernels and physicochemical ARD-RBF kernels:
    K(x, x') = B(x, x') * T_MV(x, x'; mu) * E_FM(x, x'; eta, r).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .featurizer import (
    FP_BLOCKS,
    build_forward_time_folds,
    build_scaffold_oof_folds,
    scale_multiview_counts_on_anchor,
    standardize_descriptors_on_anchor,
)
from .kernels import (
    build_molresk_kernel,
    compute_S_MM_tiled,
    compute_factor_B,
)
from .metrics import macro_observed_auc, pearson_r
from .multitask import build_oof_signed_higham_corr, standardize_oof_columns
from .selection import (
    C_GRID,
    DELTA_DIMENSION,
    DELTA_OOF,
    LAMBDA_GRID,
    MU_GRID,
    RHO_GRID,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    select_residual_profile,
)
from .solvers import (
    predict_from_weights,
    solve_kronecker_lbfgs,
    solve_spectral_krr_sherman_morrison,
)
from .spectral import select_stratified_scaffold_landmarks, spectral_factor_from_gram
from .subspace import fit_descriptor_residualizer, fit_orthonormal_simpls_basis


@dataclass
class MolResKArtifacts:
    """Fitted anchor-scoped transformation and predictor state for out-of-sample inference."""
    p_mean_raw: np.ndarray
    p_std_raw: np.ndarray
    p_center_clipped: np.ndarray
    P_eff_anchor: torch.Tensor
    w0: torch.Tensor
    gamma_b: float
    fp_block_scales: List[float]
    C_eff_anchor: np.ndarray
    mu_hat: float
    eta_hat: float
    r_hat: int
    lam_hat: float
    c_hat: float
    rho_hat: float
    regime: str
    u_mean: Optional[np.ndarray]
    p_mean_res: Optional[np.ndarray]
    theta_p: Optional[np.ndarray]
    Q_r: Optional[np.ndarray]
    Z_eff_anchor: Optional[torch.Tensor]
    tau_fm: Optional[float]
    R_proj: torch.Tensor
    B_eff: torch.Tensor
    b_vec: torch.Tensor
    y_means: np.ndarray
    y_stds: np.ndarray


class MolResK:
    """
    Clean MolResK model:
      - Physicochemical descriptor kernel B(x, x')
      - 5-block non-negative count MinMax exponential kernel T_MV(x, x'; mu)
      - Descriptor-conditioned soft ridge residualization (profiled over lambda_grid by default)
        + SIMPLS Euclidean Gaussian kernel E_FM(x, x'; eta, r)
      - Unified 1/C spectral KRR / Kronecker L-BFGS solver + conservative OOF+val fallback gate
      - Optional leak-free nested-OOF Higham multi-task coupling (enable_multitask_coupling=True)
    """

    def __init__(
        self,
        is_regression: bool = True,
        ridge_scale: Optional[float] = None,
        lambda_grid: Tuple[float, ...] = LAMBDA_GRID,
        nystrom_landmarks: Optional[int] = None,
        delta_oof: float = DELTA_OOF,
        enable_multitask_coupling: bool = False,
        rho_grid: Tuple[float, ...] = RHO_GRID,
        device: str | torch.device = "cpu",
        delta_dimension: float = DELTA_DIMENSION,
    ) -> None:
        self.is_regression = bool(is_regression)
        self.ridge_scale = None if ridge_scale is None else float(ridge_scale)
        self.lambda_grid = tuple(float(x) for x in lambda_grid)
        if not self.lambda_grid and self.ridge_scale is None:
            raise ValueError("lambda_grid must be non-empty when ridge_scale is None.")
        self.nystrom_landmarks = nystrom_landmarks
        self.delta_oof = float(delta_oof)
        self.delta_dimension = float(delta_dimension)
        self.enable_multitask_coupling = bool(enable_multitask_coupling)
        self.rho_grid = tuple(float(x) for x in rho_grid)
        self.device = torch.device(device)
        self.state_: Optional[MolResKArtifacts] = None
        self.selected_config_: Dict[str, object] = {}

    def _effective_lambda_candidates(self) -> Tuple[float, ...]:
        if self.ridge_scale is not None:
            return (self.ridge_scale,)
        return self.lambda_grid

    def _fit_single_anchor_bundle(
        self,
        phys_all: np.ndarray,
        fp_all: np.ndarray,
        u_all: np.ndarray,
        y_all: np.ndarray,
        obs_all: np.ndarray,
        anchor_idx: np.ndarray,
        eval_dict: Dict[str, np.ndarray],
        w0: torch.Tensor,
        gamma_override: Optional[float],
        lam_candidates: Tuple[float, ...],
        landmarks_idx: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        eff_anc = anchor_idx if landmarks_idx is None else landmarks_idx
        p_all, _ = standardize_descriptors_on_anchor(phys_all, anchor_idx)
        P_anc_t = torch.tensor(p_all[eff_anc], dtype=torch.float64, device=self.device)
        B_anc, gamma_a = compute_factor_B(P_anc_t, P_anc_t, w0, gamma_override)
        B_eval = {
            k: compute_factor_B(torch.tensor(p_all[idx], dtype=torch.float64, device=self.device), P_anc_t, w0, gamma_a)[0]
            for k, idx in eval_dict.items()
        }

        c_mv = scale_multiview_counts_on_anchor(fp_all, anchor_idx, mode="rawcount_mv")
        S_anc = compute_S_MM_tiled(c_mv[eff_anc], c_mv[eff_anc], device=self.device).to(device=self.device, dtype=torch.float64)
        S_eval = {
            k: compute_S_MM_tiled(c_mv[idx], c_mv[eff_anc], device=self.device).to(device=self.device, dtype=torch.float64)
            for k, idx in eval_dict.items()
        }

        spaces: Dict[Tuple[float, int], Tuple[torch.Tensor, Dict[str, torch.Tensor]]] = {}
        for lam in lam_candidates:
            u_res = fit_descriptor_residualizer(p_all, u_all, anchor_idx, ridge_scale=lam)
            for r in (8, 16, -1):
                Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[anchor_idx], y_all[anchor_idx], obs_all[anchor_idx], r=r)
                z_all = u_res @ Q_r
                z_anc_t = torch.tensor(z_all[eff_anc], dtype=torch.float64, device=self.device)
                z_eval_t = {k: torch.tensor(z_all[idx], dtype=torch.float64, device=self.device) for k, idx in eval_dict.items()}
                spaces[(lam, r)] = (z_anc_t, z_eval_t)

        return {
            "anchor_idx": anchor_idx,
            "eff_anc": eff_anc,
            "B_anc": B_anc,
            "B_eval": B_eval,
            "S_anc": S_anc,
            "S_eval": S_eval,
            "spaces": spaces,
            "y_anc": y_all[anchor_idx],
            "obs_anc": obs_all[anchor_idx],
        }

    def _build_spectral_coords(
        self,
        phys_all: np.ndarray,
        fp_all: np.ndarray,
        u_all: np.ndarray,
        y_all: np.ndarray,
        obs_all: np.ndarray,
        anchor_idx: np.ndarray,
        eval_dict: Dict[str, np.ndarray],
        w0: torch.Tensor,
        gamma_override: Optional[float],
        mu: float,
        eta: float,
        r: int,
        lam: float,
        landmarks_global: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        lm_sub = None
        eval_d = dict(eval_dict)
        if landmarks_global is not None:
            cand = landmarks_global[np.isin(landmarks_global, anchor_idx)]
            if 2 <= len(cand) < len(anchor_idx):
                lm_sub = cand
                eval_d = dict(eval_dict)
                eval_d["_train_full"] = anchor_idx
        eff_anc = anchor_idx if lm_sub is None else lm_sub

        p_all, _ = standardize_descriptors_on_anchor(phys_all, anchor_idx)
        P_anc_t = torch.tensor(p_all[eff_anc], dtype=torch.float64, device=self.device)
        B_anc, gamma_a = compute_factor_B(P_anc_t, P_anc_t, w0, gamma_override)
        B_eval = {
            k: compute_factor_B(torch.tensor(p_all[idx], dtype=torch.float64, device=self.device), P_anc_t, w0, gamma_a)[0]
            for k, idx in eval_d.items()
        }

        c_mv = scale_multiview_counts_on_anchor(fp_all, anchor_idx, mode="rawcount_mv")
        S_anc = compute_S_MM_tiled(c_mv[eff_anc], c_mv[eff_anc], device=self.device).to(device=self.device, dtype=torch.float64)
        S_eval = {
            k: compute_S_MM_tiled(c_mv[idx], c_mv[eff_anc], device=self.device).to(device=self.device, dtype=torch.float64)
            for k, idx in eval_d.items()
        }

        z_a = None
        z_e: Dict[str, torch.Tensor] = {}
        if eta > 0.0:
            u_res = fit_descriptor_residualizer(p_all, u_all, anchor_idx, ridge_scale=lam)
            Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[anchor_idx], y_all[anchor_idx], obs_all[anchor_idx], r=r)
            z_all = u_res @ Q_r
            z_a = torch.tensor(z_all[eff_anc], dtype=torch.float64, device=self.device)
            z_e = {k: torch.tensor(z_all[idx], dtype=torch.float64, device=self.device) for k, idx in eval_d.items()}

        K_mm = build_molresk_kernel(B_anc, S_anc, mu, z_a, z_a, eta)
        K_eval = {
            k: build_molresk_kernel(B_eval[k], S_eval[k], mu, z_e[k] if eta > 0.0 else None, z_a, eta)
            for k in B_eval
        }
        R_proj, _ = spectral_factor_from_gram(K_mm)
        Phi_anc = (K_eval["_train_full"] if lm_sub is not None else K_mm) @ R_proj
        Phi_eval = {k: K_eval[k] @ R_proj for k in K_eval if k != "_train_full"}
        return Phi_anc, Phi_eval

    def _bundle_coords_for_config(
        self,
        bundle: Dict[str, object],
        mu: float,
        eta: float,
        r: int,
        lam: float,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor, bool]:
        anchor_idx = bundle["anchor_idx"]
        eff_anc = bundle["eff_anc"]
        is_nystrom = len(eff_anc) < len(anchor_idx)

        z_a, z_e = (bundle["spaces"][(lam, r)] if eta > 0.0 else (None, {}))
        K_mm = build_molresk_kernel(bundle["B_anc"], bundle["S_anc"], mu, z_a, z_a, eta)
        K_eval = {
            k: build_molresk_kernel(
                bundle["B_eval"][k], bundle["S_eval"][k], mu,
                z_e[k] if eta > 0.0 else None, z_a, eta,
            )
            for k in bundle["B_eval"]
        }

        R_proj, lam_pos = spectral_factor_from_gram(K_mm)
        Phi_anc = (K_eval["train_full"] if is_nystrom else K_mm) @ R_proj
        Phi_eval = {k: K_eval[k] @ R_proj for k in K_eval if k != "train_full"}
        return Phi_anc, Phi_eval, lam_pos, is_nystrom

    def _eval_bundle_grid(
        self,
        bundle: Dict[str, object],
        mu: float,
        eta: float,
        r: int,
        lam: float,
        C_list: Tuple[float, ...],
    ) -> Dict[float, Dict[str, np.ndarray]]:
        Phi_anc, Phi_eval, lam_pos, is_nystrom = self._bundle_coords_for_config(bundle, mu, eta, r, lam)
        y_anc = bundle["y_anc"]
        obs_anc = bundle["obs_anc"]
        out: Dict[float, Dict[str, np.ndarray]] = {}
        if self.is_regression and y_anc.shape[1] == 1 and obs_anc.all():
            ym = float(y_anc[:, 0].mean())
            ys = max(float(y_anc[:, 0].std()), 1e-8)
            y_std_t = torch.tensor((y_anc[:, 0] - ym) / ys, dtype=torch.float64, device=self.device)
            lam_arg = None if is_nystrom else lam_pos
            for C in C_list:
                w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_anc, lam_arg, y_std_t, C=C)
                out[C] = {k: ((Phi_eval[k] @ w_sm + b_sm).cpu().numpy() * ys + ym) for k in Phi_eval}
        else:
            for C in C_list:
                B_eff, b_vec, ym_v, ys_v = solve_kronecker_lbfgs(
                    Phi_anc, y_anc, obs_anc, C=C, Omega_np=None, is_reg=self.is_regression, max_iter=1000
                )
                out[C] = {
                    k: predict_from_weights(Phi_eval[k], B_eff, b_vec, ym_v, ys_v, is_reg=self.is_regression)
                    for k in Phi_eval
                }
        return out

    @staticmethod
    def _score_multi_reg(
        folds: List[Tuple[np.ndarray, np.ndarray]],
        f_oofs: List[np.ndarray],
        f_vals: List[np.ndarray],
        y_tr: np.ndarray,
        obs_tr: np.ndarray,
        y_va: np.ndarray,
        obs_va: np.ndarray,
    ) -> Tuple[float, float, float]:
        if y_tr.shape[1] == 1 and obs_tr.all() and obs_va.all():
            return compute_oof_and_val_score_reg(folds, f_oofs, f_vals, y_tr, y_va)
        n_tasks = y_tr.shape[1]
        combs, oofs, vals = [], [], []
        a_sizes = np.array([len(a_f) for a_f, _ in folds], dtype=np.float64)
        w_a = a_sizes / max(float(a_sizes.sum()), 1.0)
        for t in range(n_tasks):
            oof_rs, v_w = [], []
            for (_, v_f), po in zip(folds, f_oofs):
                m_f = obs_tr[v_f, t].astype(bool)
                if int(m_f.sum()) >= 3:
                    oof_rs.append(pearson_r(y_tr[v_f[m_f], t], po[m_f, t]))
                    v_w.append(float(m_f.sum()))
            m_oof_t = float(np.sum(np.asarray(v_w) * np.asarray(oof_rs)) / max(float(np.sum(v_w)), 1.0)) if oof_rs else 0.0
            ens_va_t = sum(w * pv[:, t] for w, pv in zip(w_a, f_vals))
            m_va_mask = obs_va[:, t].astype(bool)
            m_val_t = pearson_r(y_va[m_va_mask, t], ens_va_t[m_va_mask]) if int(m_va_mask.sum()) >= 3 else 0.0
            combs.append(0.5 * m_val_t + 0.5 * m_oof_t)
            oofs.append(m_oof_t)
            vals.append(m_val_t)
        return float(np.mean(combs)), float(np.mean(oofs)), float(np.mean(vals))

    @staticmethod
    def _holdout_metric(
        y_eval: np.ndarray,
        obs_eval: np.ndarray,
        pred_eval: np.ndarray,
        is_regression: bool,
    ) -> float:
        if not is_regression:
            return macro_observed_auc(y_eval, pred_eval, obs_eval)
        rs = []
        for t in range(y_eval.shape[1]):
            m = obs_eval[:, t].astype(bool)
            if int(m.sum()) >= 3:
                rs.append(pearson_r(y_eval[m, t], pred_eval[m, t]))
        return float(np.mean(rs)) if rs else 0.0

    def fit(
        self,
        phys_all: np.ndarray,
        fp_all: np.ndarray,
        u_all: np.ndarray,
        smiles_all: np.ndarray,
        y_all: np.ndarray,
        obs_all: np.ndarray,
        train_idx: np.ndarray,
        val_idx: np.ndarray,
        w0: Optional[torch.Tensor] = None,
        gamma_override: Optional[float] = None,
        temporal_split: bool = False,
        mu_grid: Tuple[float, ...] = MU_GRID,
        eta_grid: Tuple[float, ...] = (0.05, 0.15, 0.3, 0.6),
        c_grid: Optional[Tuple[float, ...]] = None,
    ) -> "MolResK":
        """Fit MolResK using leak-free OOF + D_val selection and full-training refit."""
        if y_all.ndim == 1:
            y_all = y_all[:, None]
        if obs_all.ndim == 1:
            obs_all = obs_all[:, None]
        d_phys = phys_all.shape[1]
        if w0 is None:
            w0_t = torch.ones(d_phys, dtype=torch.float64, device=self.device) / float(d_phys)
        else:
            w0_t = w0.to(device=self.device, dtype=torch.float64)

        lam_candidates = self._effective_lambda_candidates()
        c_candidates = c_grid if c_grid is not None else (C_GRID if self.is_regression else (0.1, 1.0, 10.0, 100.0))
        folds = (
            build_forward_time_folds(len(train_idx), n_blocks=4)
            if temporal_split
            else build_scaffold_oof_folds(smiles_all[train_idx], n_folds=5)
        )

        use_nystrom = self.nystrom_landmarks is not None and len(train_idx) > self.nystrom_landmarks
        lm_local = (
            select_stratified_scaffold_landmarks(smiles_all[train_idx], m_landmarks=int(self.nystrom_landmarks), seed=42)
            if use_nystrom
            else None
        )
        lm_global = train_idx[lm_local] if lm_local is not None else None

        fold_bundles = []
        for f_tr_loc, f_va_loc in folds:
            anc_g = train_idx[f_tr_loc]
            eval_d: Dict[str, np.ndarray] = {"oof_val": train_idx[f_va_loc], "hold_val": val_idx}
            lm_sub = None
            if lm_local is not None:
                in_a = lm_local[np.isin(lm_local, f_tr_loc)]
                if 2 <= len(in_a) < len(f_tr_loc):
                    lm_sub = train_idx[in_a]
                    eval_d["train_full"] = anc_g
            fold_bundles.append(
                self._fit_single_anchor_bundle(
                    phys_all, fp_all, u_all, y_all, obs_all, anc_g, eval_d,
                    w0_t, gamma_override, lam_candidates, lm_sub,
                )
            )

        y_tr, obs_tr = y_all[train_idx], obs_all[train_idx]
        y_va, obs_va = y_all[val_idx], obs_all[val_idx]

        def score_fn(f_oofs: List[np.ndarray], f_vals: List[np.ndarray]) -> Tuple[float, float, float]:
            if self.is_regression:
                return self._score_multi_reg(folds, f_oofs, f_vals, y_tr, obs_tr, y_va, obs_va)
            return compute_oof_and_val_score_cls(folds, f_oofs, f_vals, y_tr, obs_tr, y_va, obs_va)

        best_base = (-1e9, 0.0, c_candidates[0], 0.0, 0.0)
        for mu in mu_grid:
            fp_by_c = [
                self._eval_bundle_grid(fb, mu=mu, eta=0.0, r=-1, lam=lam_candidates[0], C_list=c_candidates)
                for fb in fold_bundles
            ]
            for C in c_candidates:
                sc, mo, mv = score_fn([x[C]["oof_val"] for x in fp_by_c], [x[C]["hold_val"] for x in fp_by_c])
                if sc > best_base[0] + 1e-12:
                    best_base = (sc, mu, C, mo, mv)
        s0, mu0, c0, oof0, val0 = best_base

        if self.is_regression:
            sub_mu = tuple(sorted(set([mu0]) | ({0.5, 1.0} & set(mu_grid))))
            mu_cand_fm = sub_mu if len(mu_grid) >= 4 else mu_grid
        else:
            mu_cand_fm = tuple(sorted(set([mu0]) | ({0.5} & set(mu_grid)))) if y_all.shape[1] <= 2 else (mu0,)
        c_cand_fm = c_candidates if self.is_regression else tuple(sorted(set([c for c in (1.0, 10.0) if c in c_candidates] + [c0])) or [c0])

        profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float, float]] = {
            (0.0, -1): (s0, mu0, c0, lam_candidates[0], oof0, val0)
        }
        for r in (8, 16, -1):
            for eta in eta_grid:
                best_cell = (-1e9, mu0, c0, lam_candidates[0], 0.0, 0.0)
                for lam in lam_candidates:
                    for mu in mu_cand_fm:
                        fp_by_c = [
                            self._eval_bundle_grid(fb, mu=mu, eta=eta, r=r, lam=lam, C_list=c_cand_fm)
                            for fb in fold_bundles
                        ]
                        for C in c_cand_fm:
                            sc, mo, mv = score_fn([x[C]["oof_val"] for x in fp_by_c], [x[C]["hold_val"] for x in fp_by_c])
                            if sc > best_cell[0] + 1e-12:
                                best_cell = (sc, mu, C, lam, mo, mv)
                profiled[(eta, r)] = best_cell

        selected, _ = select_residual_profile(
            profiled, s0, eta_grid, delta_activation=self.delta_oof, delta_dimension=self.delta_dimension
        )
        if selected is None:
            mu_hat, c_hat, eta_hat, r_hat, lam_hat = mu0, c0, 0.0, -1, lam_candidates[0]
            sc_hat, oof_hat, val_hat, regime = s0, oof0, val0, "classical_fallback"
        else:
            eta_hat, r_hat = selected
            sc_hat, mu_hat, c_hat, lam_hat, oof_hat, val_hat = profiled[selected]
            regime = "full_rank_fm" if r_hat == -1 else "finite_krylov"

        # Final refit on full D_train (plus D_val projection for optional MTL non-degradation screening)
        clipped = np.clip(np.asarray(phys_all, dtype=np.float64), -1e6, 1e6)
        p_mean_raw = clipped[train_idx].mean(axis=0, keepdims=True)
        p_std_raw = clipped[train_idx].std(axis=0, keepdims=True)
        p_std_raw = np.where(p_std_raw > 1e-8, p_std_raw, 1.0)
        z_clip = np.clip((clipped - p_mean_raw) / p_std_raw, -10.0, 10.0)
        p_center = z_clip[train_idx].mean(axis=0, keepdims=True)
        p_full = z_clip - p_center

        eff_tr = train_idx[lm_local] if lm_local is not None else train_idx
        P_eff_t = torch.tensor(p_full[eff_tr], dtype=torch.float64, device=self.device)
        B_mm, gamma_b = compute_factor_B(P_eff_t, P_eff_t, w0_t, gamma_override)

        fp_scales: List[float] = []
        fp_parts = []
        for a, b_col in FP_BLOCKS:
            blk = np.clip(fp_all[:, a:b_col].astype(np.float32), 0.0, None)
            l1_anc = blk[train_idx].sum(axis=1)
            pos = l1_anc > 0
            s_b = max(float(np.median(l1_anc[pos])) if pos.any() else 1.0, 1.0)
            fp_scales.append(s_b)
            fp_parts.append(blk / s_b)
        c_mv_full = np.concatenate(fp_parts, axis=1)
        S_mm = compute_S_MM_tiled(c_mv_full[eff_tr], c_mv_full[eff_tr], device=self.device).to(device=self.device, dtype=torch.float64)

        u_mean = p_mean_res = theta_p = Q_r = Z_eff_t = tau_fm = None
        u_res_full = None
        if eta_hat > 0.0:
            u_res_full, res_info = fit_descriptor_residualizer(
                p_full, u_all, train_idx, ridge_scale=lam_hat, return_diagnostics=True
            )
            u_mean = res_info["u_mean"]
            p_mean_res = res_info["p_mean"]
            theta_p = res_info["theta_p"]
            Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res_full[train_idx], y_tr, obs_tr, r=r_hat)
            z_fm_full = u_res_full @ Q_r
            Z_eff_t = torch.tensor(z_fm_full[eff_tr], dtype=torch.float64, device=self.device)
            z_mean_eff = Z_eff_t.mean(dim=0, keepdim=True)
            tau_fm = float((2.0 * (Z_eff_t - z_mean_eff).square().sum(dim=1).mean()).clamp_min(1e-8).item())

        K_mm = build_molresk_kernel(B_mm, S_mm, mu_hat, Z_eff_t, Z_eff_t, eta_hat, tau_anchor=tau_fm)
        R_proj, lam_pos = spectral_factor_from_gram(K_mm)

        if lm_local is not None:
            P_tr_t = torch.tensor(p_full[train_idx], dtype=torch.float64, device=self.device)
            B_tr, _ = compute_factor_B(P_tr_t, P_eff_t, w0_t, gamma_b)
            S_tr = compute_S_MM_tiled(c_mv_full[train_idx], c_mv_full[eff_tr], device=self.device).to(device=self.device, dtype=torch.float64)
            Z_tr_t = torch.tensor((u_res_full @ Q_r)[train_idx], dtype=torch.float64, device=self.device) if eta_hat > 0.0 else None
            K_tr_mm = build_molresk_kernel(B_tr, S_tr, mu_hat, Z_tr_t, Z_eff_t, eta_hat, tau_anchor=tau_fm)
            Phi_tr = K_tr_mm @ R_proj
        else:
            Phi_tr = K_mm @ R_proj

        P_va_t = torch.tensor(p_full[val_idx], dtype=torch.float64, device=self.device)
        B_va, _ = compute_factor_B(P_va_t, P_eff_t, w0_t, gamma_b)
        S_va = compute_S_MM_tiled(c_mv_full[val_idx], c_mv_full[eff_tr], device=self.device).to(device=self.device, dtype=torch.float64)
        Z_va_t = torch.tensor((u_res_full @ Q_r)[val_idx], dtype=torch.float64, device=self.device) if eta_hat > 0.0 else None
        Phi_va = build_molresk_kernel(B_va, S_va, mu_hat, Z_va_t, Z_eff_t, eta_hat, tau_anchor=tau_fm) @ R_proj

        rho_hat = 0.0
        mtl_protocol = "single_task"
        n_tasks = y_tr.shape[1]

        if self.enable_multitask_coupling and n_tasks > 1:
            mtl_protocol = "nested_temporal_oof_v2" if temporal_split else "nested_scaffold_oof_v2"
            fold_coords = [
                self._bundle_coords_for_config(fb, mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat)
                for fb in fold_bundles
            ]

            # Step 1: Decoupled (rho = 0) outer-fold OOF/val predictions + full-D_train baseline
            fold_oof_0: List[np.ndarray] = []
            fold_val_0: List[np.ndarray] = []
            oof_std_blocks: List[np.ndarray] = []
            oof_st_std = np.zeros_like(y_tr, dtype=np.float64)
            for (f_tr_loc, f_va_loc), (pa_k, pe_k, _, _) in zip(folds, fold_coords):
                B_k0, b_k0, ym_k0, ys_k0 = solve_kronecker_lbfgs(
                    pa_k, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=c_hat, Omega_np=None, is_reg=self.is_regression, max_iter=1000
                )
                po_0 = predict_from_weights(pe_k["oof_val"], B_k0, b_k0, ym_k0, ys_k0, is_reg=self.is_regression)
                pv_0 = predict_from_weights(pe_k["hold_val"], B_k0, b_k0, ym_k0, ys_k0, is_reg=self.is_regression)
                fold_oof_0.append(po_0)
                fold_val_0.append(pv_0)
                std_blk = standardize_oof_columns(po_0)
                oof_std_blocks.append(std_blk)
                oof_st_std[f_va_loc] = std_blk

            sc_mtl_0, _, _ = score_fn(fold_oof_0, fold_val_0)
            Om_oof_full = build_oof_signed_higham_corr(
                np.concatenate(oof_std_blocks, axis=0) if temporal_split else oof_st_std
            )

            B_0, b_0, ym_0, ys_0 = solve_kronecker_lbfgs(
                Phi_tr, y_tr, obs_tr, C=c_hat, Omega_np=None, is_reg=self.is_regression, max_iter=1000
            )
            p_va_0 = predict_from_weights(Phi_va, B_0, b_0, ym_0, ys_0, is_reg=self.is_regression)
            val_only_0 = self._holdout_metric(y_va, obs_va, p_va_0, self.is_regression)

            # Step 2: Leak-free nested correlation per outer fold (strictly inside each outer fold's anchor)
            fold_oof_corrs: List[np.ndarray] = []
            for k_idx, (f_tr_loc, _) in enumerate(folds):
                anc_g = train_idx[f_tr_loc]
                if temporal_split:
                    if k_idx >= 1:
                        fold_oof_corrs.append(build_oof_signed_higham_corr(np.concatenate(oof_std_blocks[:k_idx], axis=0)))
                    else:
                        half = len(anc_g) // 2
                        if half >= 4 and (len(anc_g) - half) >= 4:
                            anc_1a, anc_1b = anc_g[:half], anc_g[half:]
                            pa_1a, pe_1b = self._build_spectral_coords(
                                phys_all, fp_all, u_all, y_all, obs_all, anc_1a, {"half_b": anc_1b},
                                w0_t, gamma_override, mu_hat, eta_hat, r_hat, lam_hat, lm_global,
                            )
                            B_1a, b_1a, ym_1a, ys_1a = solve_kronecker_lbfgs(
                                pa_1a, y_all[anc_1a], obs_all[anc_1a], C=c_hat, Omega_np=None, is_reg=self.is_regression, max_iter=1000
                            )
                            pred_1b = predict_from_weights(pe_1b["half_b"], B_1a, b_1a, ym_1a, ys_1a, is_reg=self.is_regression)
                            fold_oof_corrs.append(build_oof_signed_higham_corr(standardize_oof_columns(pred_1b)))
                        else:
                            fold_oof_corrs.append(np.eye(n_tasks, dtype=np.float64))
                else:
                    nested_oof = np.full((len(anc_g), n_tasks), np.nan, dtype=np.float64)
                    inner_folds = build_scaffold_oof_folds(smiles_all[anc_g], n_folds=5)
                    for in_tr, in_ho in inner_folds:
                        if not len(in_tr) or not len(in_ho):
                            continue
                        tr_i, ho_i = anc_g[in_tr], anc_g[in_ho]
                        phi_in, q_in = self._build_spectral_coords(
                            phys_all, fp_all, u_all, y_all, obs_all, tr_i, {"hold": ho_i},
                            w0_t, gamma_override, mu_hat, eta_hat, r_hat, lam_hat, lm_global,
                        )
                        B_in, b_in, ym_in, ys_in = solve_kronecker_lbfgs(
                            phi_in, y_all[tr_i], obs_all[tr_i], C=c_hat, Omega_np=None, is_reg=self.is_regression, max_iter=1000
                        )
                        pred_ho = predict_from_weights(q_in["hold"], B_in, b_in, ym_in, ys_in, is_reg=self.is_regression)
                        nested_oof[in_ho] = standardize_oof_columns(pred_ho)
                    if np.isfinite(nested_oof).all():
                        fold_oof_corrs.append(build_oof_signed_higham_corr(nested_oof))
                    else:
                        fold_oof_corrs.append(np.eye(n_tasks, dtype=np.float64))

            # Step 3: Screen positive rho x C candidates via validation non-degradation + OOF+val margin gate
            pos_rhos = tuple(sorted(r for r in self.rho_grid if r > 0.0))
            mtl_c_cands = tuple(sorted(set(list(c_candidates) + [c_hat])))
            best_pos = (-1e9, 0.0, c_hat, B_0, b_0, ym_0, ys_0)
            for rho in pos_rhos:
                Om_full_r = (1.0 - rho) * np.eye(n_tasks, dtype=np.float64) + rho * Om_oof_full
                for C_m in mtl_c_cands:
                    B_rc, b_rc, ym_rc, ys_rc = solve_kronecker_lbfgs(
                        Phi_tr, y_tr, obs_tr, C=C_m, Omega_np=Om_full_r, is_reg=self.is_regression, max_iter=1000
                    )
                    p_va_rc = predict_from_weights(Phi_va, B_rc, b_rc, ym_rc, ys_rc, is_reg=self.is_regression)
                    if self._holdout_metric(y_va, obs_va, p_va_rc, self.is_regression) < val_only_0 - 1e-12:
                        continue
                    fold_oof_r: List[np.ndarray] = []
                    fold_val_r: List[np.ndarray] = []
                    for k_idx, ((f_tr_loc, _), (pa_k, pe_k, _, _)) in enumerate(zip(folds, fold_coords)):
                        Om_f = (1.0 - rho) * np.eye(n_tasks, dtype=np.float64) + rho * fold_oof_corrs[k_idx]
                        B_fk, b_fk, ym_fk, ys_fk = solve_kronecker_lbfgs(
                            pa_k, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=C_m, Omega_np=Om_f, is_reg=self.is_regression, max_iter=1000
                        )
                        fold_oof_r.append(predict_from_weights(pe_k["oof_val"], B_fk, b_fk, ym_fk, ys_fk, is_reg=self.is_regression))
                        fold_val_r.append(predict_from_weights(pe_k["hold_val"], B_fk, b_fk, ym_fk, ys_fk, is_reg=self.is_regression))
                    sc_rc, _, _ = score_fn(fold_oof_r, fold_val_r)
                    if sc_rc > best_pos[0] + 1e-12:
                        best_pos = (sc_rc, rho, C_m, B_rc, b_rc, ym_rc, ys_rc)

            if best_pos[0] >= sc_mtl_0 + self.delta_oof - 1e-12:
                _, rho_hat, c_hat, B_eff, b_vec, ym, ys = best_pos
            else:
                rho_hat = 0.0
                B_eff, b_vec, ym, ys = B_0, b_0, ym_0, ys_0
        elif self.is_regression and n_tasks == 1 and obs_tr.all():
            ym = np.array([float(y_tr[:, 0].mean())], dtype=np.float64)
            ys = np.array([max(float(y_tr[:, 0].std()), 1e-8)], dtype=np.float64)
            y_std_t = torch.tensor((y_tr[:, 0] - ym[0]) / ys[0], dtype=torch.float64, device=self.device)
            B_eff, b_vec = solve_spectral_krr_sherman_morrison(
                Phi_tr, None if lm_local is not None else lam_pos, y_std_t, C=c_hat
            )
        else:
            B_eff, b_vec, ym, ys = solve_kronecker_lbfgs(
                Phi_tr, y_tr, obs_tr, C=c_hat, Omega_np=None, is_reg=self.is_regression, max_iter=1000
            )

        self.state_ = MolResKArtifacts(
            p_mean_raw=p_mean_raw,
            p_std_raw=p_std_raw,
            p_center_clipped=p_center,
            P_eff_anchor=P_eff_t,
            w0=w0_t,
            gamma_b=gamma_b,
            fp_block_scales=fp_scales,
            C_eff_anchor=c_mv_full[eff_tr],
            mu_hat=mu_hat,
            eta_hat=eta_hat,
            r_hat=r_hat,
            lam_hat=lam_hat,
            c_hat=c_hat,
            rho_hat=rho_hat,
            regime=regime,
            u_mean=u_mean,
            p_mean_res=p_mean_res,
            theta_p=theta_p,
            Q_r=Q_r,
            Z_eff_anchor=Z_eff_t,
            tau_fm=tau_fm,
            R_proj=R_proj,
            B_eff=B_eff,
            b_vec=b_vec,
            y_means=ym,
            y_stds=ys,
        )
        self.selected_config_ = {
            "mu": mu_hat,
            "eta": eta_hat,
            "r": "inf" if r_hat == -1 else r_hat,
            "lam": "inf" if math.isinf(lam_hat) else lam_hat,
            "C": c_hat,
            "rho": rho_hat,
            "regime": regime,
            "mtl_protocol": mtl_protocol,
            "score_comb": sc_hat,
            "metric_oof": oof_hat,
            "metric_val": val_hat,
            "delta_activation": self.delta_oof,
            "delta_dimension": self.delta_dimension,
        }
        return self

    @torch.no_grad()
    def predict(
        self,
        phys_query: np.ndarray,
        fp_query: np.ndarray,
        u_query: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict out-of-sample regression targets or classification probabilities."""
        if self.state_ is None:
            raise RuntimeError("MolResK must be fitted before calling predict().")
        st = self.state_
        clipped = np.clip(np.asarray(phys_query, dtype=np.float64), -1e6, 1e6)
        z_clip = np.clip((clipped - st.p_mean_raw) / st.p_std_raw, -10.0, 10.0)
        p_q = z_clip - st.p_center_clipped
        P_q_t = torch.tensor(p_q, dtype=torch.float64, device=self.device)
        B_q, _ = compute_factor_B(P_q_t, st.P_eff_anchor, st.w0, st.gamma_b)

        fp_parts = []
        for (a, b_col), s_b in zip(FP_BLOCKS, st.fp_block_scales):
            blk = np.clip(fp_query[:, a:b_col].astype(np.float32), 0.0, None)
            fp_parts.append(blk / s_b)
        c_q = np.concatenate(fp_parts, axis=1)
        S_q = compute_S_MM_tiled(c_q, st.C_eff_anchor, device=self.device).to(device=self.device, dtype=torch.float64)

        Z_q_t = None
        if st.eta_hat > 0.0:
            if u_query is None:
                raise ValueError("u_query embeddings are required when eta_hat > 0.")
            u_res_q = (np.asarray(u_query, dtype=np.float64) - st.u_mean) - (p_q - st.p_mean_res) @ st.theta_p
            Z_q_t = torch.tensor(u_res_q @ st.Q_r, dtype=torch.float64, device=self.device)

        K_q = build_molresk_kernel(B_q, S_q, st.mu_hat, Z_q_t, st.Z_eff_anchor, st.eta_hat, tau_anchor=st.tau_fm)
        Phi_q = K_q @ st.R_proj
        return predict_from_weights(Phi_q, st.B_eff, st.b_vec, st.y_means, st.y_stds, is_reg=self.is_regression)
