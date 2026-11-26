#!/usr/bin/env python3
"""Milestone M4 (Run R010 — Block 5, Fixing B4):
5-Scaffold-Split Statistical Power Sensitivity Table on the 6 small benchmarks
(`bace`, `bbbp`, `clintox`, `sider`, `adme_hppb`, `adme_rppb`) across 5 seed-varied
stratified Bemis-Murcko scaffold splits (seeds 42..46, 80/10/10 train/val/test).
Uses leak-free `build_anchor_bundle` and the exact 3-step `OOF + val` parsimony hierarchy
across all compared arms:
  1. `Exact_B_Tbin`
  2. `Exact_B_TMV`
  3. `Linear_MFM_PLS_ICML26`
  4. `Raw_FM`
  5. `CoBGT_FM_MolDeBERTa_mtr`
  6. `CoBGT_FM_S1_Kronecker` (on multi-task `clintox`/`sider` and `adme_hppb`/`adme_rppb` pair)
"""
from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import wilcoxon

import sys
from pathlib import Path

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
from dataset_io import CACHE_DIR, load_benchmark_dataset
from molresk import (
    DELTA_OOF,
    bemis_murcko_scaffolds,
    build_forward_time_folds,
    build_scaffold_oof_folds,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    macro_observed_auc,
    pearson_r,
    predict_from_weights,
    solve_kronecker_lbfgs,
    spectral_factor_from_gram,
)

EXP_ROOT = _MOLRESK_ROOT

from run_m1_m2_single_task import build_anchor_bundle, eval_single_kernel_config
from run_m3_mtl_and_tabular import build_oof_signed_higham_corr, standardize_oof_columns

SMALL_6_DATASETS = ["bace", "bbbp", "clintox", "sider", "adme_hppb", "adme_rppb"]
SEEDS = (42, 43, 44, 45, 46)


def make_seeded_scaffold_split(smiles: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate an 80/10/10 Bemis-Murcko scaffold split permuting tie-order of scaffold buckets with seed."""
    n = len(smiles)
    n_tr = int(0.8 * n)
    n_va = int(0.1 * n)
    scaffs = bemis_murcko_scaffolds(smiles)
    buckets: Dict[str, List[int]] = {}
    for i, sc in enumerate(scaffs):
        buckets.setdefault(str(sc), []).append(i)
    rng = np.random.RandomState(seed)
    keys = list(buckets.keys())
    rng.shuffle(keys)
    keys.sort(key=lambda k: 0 if len(buckets[k]) >= 8 else 1)
    tr, va, te = [], [], []
    for k in keys:
        grp = buckets[k]
        if len(tr) + len(grp) <= n_tr:
            tr.extend(grp)
        elif len(va) + len(grp) <= n_va:
            va.extend(grp)
        else:
            te.extend(grp)
    return (
        np.sort(np.asarray(tr, dtype=np.int64)),
        np.sort(np.asarray(va, dtype=np.int64)),
        np.sort(np.asarray(te, dtype=np.int64)),
    )


def eval_split_seed(d_orig: Dict[str, object], u_mtr: np.ndarray, u_mlm: np.ndarray, seed: int, device: torch.device) -> Dict[str, float]:
    d = dict(d_orig)
    if seed == 42:
        tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    else:
        tr_idx, va_idx, te_idx = make_seeded_scaffold_split(d["smiles"], seed=seed)
        d["split_train"], d["split_val"], d["split_test"] = tr_idx, va_idx, te_idx

    is_reg = bool(d["is_reg"])
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    # Use forward-time folds on canonical ADME seed 42, scaffold OOF folds on scaffold splits
    folds = (
        build_forward_time_folds(len(tr_idx), n_blocks=4)
        if (is_reg and seed == 42)
        else build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    )

    fold_bundles = [
        build_anchor_bundle(
            d, tr_idx[f_tr_loc], {"oof_val": tr_idx[f_va_loc], "hold_val": va_idx},
            u_mtr, u_mlm, device, landmarks_sub_idx=None, compute_alt_t_modes=True,
        )
        for f_tr_loc, f_va_loc in folds
    ]
    full_bundle = build_anchor_bundle(
        d, tr_idx, {"val": va_idx, "test": te_idx},
        u_mtr, u_mlm, device, landmarks_sub_idx=None, compute_alt_t_modes=True,
    )

    def score_oof_val(fold_oof_list: List[np.ndarray], fold_val_list: List[np.ndarray]) -> float:
        if is_reg:
            return compute_oof_and_val_score_reg(folds, fold_oof_list, fold_val_list, y_tr, y_va)[0]
        return compute_oof_and_val_score_cls(folds, fold_oof_list, fold_val_list, y_tr, obs_tr, y_va, obs_va)[0]

    metric_te = (lambda p: pearson_r(y_te[:, 0], p[:, 0])) if is_reg else (lambda p: macro_observed_auc(y_te, p, obs_te))

    mu_grid = (0.0, 0.25, 0.5, 1.0)
    c_grid = (1.0, 10.0, 100.0)

    # 1. Exact_B_Tbin & Exact_B_TMV selected via OOF + val!
    def select_classical(t_mode_name: str):
        best = (-1e9, 0.0, 1.0)
        for mu in mu_grid:
            f_preds = [eval_single_kernel_config(fb, d, mu=mu, eta=0.0, r=-1, C_list=c_grid, t_mode=t_mode_name) for fb in fold_bundles]
            for C in c_grid:
                sc = score_oof_val([fp[C]["oof_val"] for fp in f_preds], [fp[C]["hold_val"] for fp in f_preds])
                if sc > best[0] + 1e-12:
                    best = (sc, mu, C)
        sc_s, mu_s, c_s = best
        pte = eval_single_kernel_config(full_bundle, d, mu=mu_s, eta=0.0, r=-1, C_list=(c_s,), t_mode=t_mode_name)[c_s]["test"]
        return sc_s, mu_s, c_s, pte

    _, _, _, pte_tbin = select_classical("bin_single")
    s0, mu0, c0, pte_tmv = select_classical("rawcount_mv")

    # 2. Exact 3-step Parsimony Hierarchy for MolResK & Raw-FM (no moving-target ratchet bug!)
    profiled: Dict[Tuple[float, int], Tuple[float, float, float]] = {(0.0, -1): (s0, mu0, c0)}
    eta_candidates = (0.15, 0.3, 0.6)
    mu_cand_m4 = sorted(set([0.0, mu0, 0.5])) if is_reg else (sorted(set([mu0, 0.5])) if y_tr.shape[1] <= 2 else [mu0])
    c_cand_m4 = c_grid if is_reg else sorted(set([1.0, 10.0, c0]))
    for r_val in (8, 16, -1):
        for eta in eta_candidates:
            best_cell = (-1e9, mu0, c0)
            for mu in mu_cand_m4:
                f_preds = [
                    eval_single_kernel_config(fb, d, mu=mu, eta=eta, r=r_val, C_list=c_cand_m4, fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv")
                    for fb in fold_bundles
                ]
                for C in c_cand_m4:
                    sc = score_oof_val([fp[C]["oof_val"] for fp in f_preds], [fp[C]["hold_val"] for fp in f_preds])
                    if sc > best_cell[0] + 1e-12:
                        best_cell = (sc, mu, C)
            profiled[(eta, r_val)] = best_cell

    best_inf_eta = max(eta_candidates, key=lambda e: profiled[(e, -1)][0])
    s_inf, mu_inf, c_inf = profiled[(best_inf_eta, -1)]

    best_r8_eta = max(eta_candidates, key=lambda e: profiled[(e, 8)][0])
    best_r16_eta = max(eta_candidates, key=lambda e: profiled[(e, 16)][0])
    if profiled[(best_r16_eta, 16)][0] >= profiled[(best_r8_eta, 8)][0] + DELTA_OOF:
        r_fin, eta_fin = 16, best_r16_eta
    else:
        r_fin, eta_fin = 8, best_r8_eta
    s_fin, mu_fin, c_fin = profiled[(eta_fin, r_fin)]

    if s_fin >= max(s0, s_inf) + DELTA_OOF:
        mu_hat, c_hat, eta_hat, r_hat = mu_fin, c_fin, eta_fin, r_fin
    elif s_inf >= s0 + DELTA_OOF:
        mu_hat, c_hat, eta_hat, r_hat = mu_inf, c_inf, best_inf_eta, -1
    else:
        mu_hat, c_hat, eta_hat, r_hat = mu0, c0, 0.0, -1

    pte_fm = eval_single_kernel_config(
        full_bundle, d, mu=mu_hat, eta=eta_hat, r=r_hat, C_list=(c_hat,),
        fm_source="mtr", orth_mode="perp", t_mode="rawcount_mv",
    )[c_hat]["test"]

    pte_raw = (
        eval_single_kernel_config(full_bundle, d, mu=mu_inf, eta=best_inf_eta, r=-1, C_list=(c_inf,), fm_source="mtr", orth_mode="noperp", t_mode="rawcount_mv")[c_inf]["test"]
        if s_inf >= s0 + DELTA_OOF
        else pte_tmv
    )

    # 3. Linear MFM-PLS (ICML 2026) selected via OOF + val
    best_lin = (-1e9, None)
    for r_l in (8, 16):
        sc_l = score_oof_val(
            [fb["mtr_lin"][("noperp", r_l)]["oof_val"] for fb in fold_bundles],
            [fb["mtr_lin"][("noperp", r_l)]["hold_val"] for fb in fold_bundles],
        )
        if sc_l > best_lin[0]:
            best_lin = (sc_l, full_bundle["mtr_lin"][("noperp", r_l)]["test"])
    pte_lin = best_lin[1]

    # 4. MolResK (S1-Omega_rho): on multi-task classification (`clintox`, `sider`), apply OOF-gated Kronecker
    n_tasks = y_tr.shape[1]
    if not is_reg and n_tasks > 1:
        oof_mat = np.zeros_like(y_tr, dtype=np.float64)
        for (_, f_va_loc), fb in zip(folds, fold_bundles):
            pf = eval_single_kernel_config(fb, d, mu=mu_hat, eta=eta_hat, r=r_hat, C_list=(c_hat,), fm_source="mtr", orth_mode="perp")[c_hat]["oof_val"]
            oof_mat[f_va_loc] = standardize_oof_columns(pf)
        Om_oof = build_oof_signed_higham_corr(oof_mat)
        sc_rho0 = max(s0, s_inf if eta_hat > 0 else s0, s_fin if r_hat > 0 else s0)

        # Build full & fold Phi at (mu_hat, eta_hat, r_hat)
        def get_phi_from_bundle(b_obj, eval_keys):
            Base_a = b_obj["B_anc"] if mu_hat <= 0 else b_obj["B_anc"] * torch.exp(-mu_hat * (1.0 - b_obj["S_mv_anc"]))
            Base_e = {k: b_obj["B_eval"][k] if mu_hat <= 0 else b_obj["B_eval"][k] * torch.exp(-mu_hat * (1.0 - b_obj["S_mv_eval"][k])) for k in eval_keys}
            if eta_hat > 0:
                za, ze = b_obj["mtr_spaces"][("perp", r_hat)]
                from cobgt_fm_core import compute_factor_E_FM as _efm
                K_a = Base_a * _efm(za, za, eta_hat)
                K_e = {k: Base_e[k] * _efm(ze[k], za, eta_hat) for k in eval_keys}
            else:
                K_a, K_e = Base_a, Base_e
            R_p, _ = spectral_factor_from_gram(K_a)
            return K_a @ R_p, {k: K_e[k] @ R_p for k in eval_keys}

        Phi_f_tr, Phi_f_ev = get_phi_from_bundle(full_bundle, ("val", "test"))
        fold_phis = [get_phi_from_bundle(fb, ("oof_val", "hold_val")) for fb in fold_bundles]

        best_mtl = (sc_rho0, pte_fm)
        for rho in (0.25, 0.5, 0.75):
            f_oofs, f_vals = [], []
            for (f_tr_loc, _), (pa_k, pe_k) in zip(folds, fold_phis):
                Om_k = (1.0 - rho) * np.eye(n_tasks) + rho * build_oof_signed_higham_corr(oof_mat[f_tr_loc])
                Bk, bk, ymk, ysk = solve_kronecker_lbfgs(pa_k, y_tr[f_tr_loc], obs_tr[f_tr_loc], C=c_hat, Omega_np=Om_k, is_reg=False, max_iter=60)
                f_oofs.append(predict_from_weights(pe_k["oof_val"], Bk, bk, ymk, ysk, is_reg=False))
                f_vals.append(predict_from_weights(pe_k["hold_val"], Bk, bk, ymk, ysk, is_reg=False))
            sc_r = score_oof_val(f_oofs, f_vals)
            if sc_r >= best_mtl[0] + DELTA_OOF:
                Om_f = (1.0 - rho) * np.eye(n_tasks) + rho * Om_oof
                Bf, bf, ymf, ysf = solve_kronecker_lbfgs(Phi_f_tr, y_tr, obs_tr, C=c_hat, Omega_np=Om_f, is_reg=False, max_iter=75)
                best_mtl = (sc_r, predict_from_weights(Phi_f_ev["test"], Bf, bf, ymf, ysf, is_reg=False))
        pte_s1_mtl = best_mtl[1]
    else:
        pte_s1_mtl = pte_fm

    return {
        "Exact_B_Tbin": round(metric_te(pte_tbin), 4),
        "Exact_B_TMV": round(metric_te(pte_tmv), 4),
        "Linear_MFM_PLS_ICML26": round(metric_te(pte_lin), 4),
        "Raw_FM": round(metric_te(pte_raw), 4),
        "CoBGT_FM_MolDeBERTa_mtr": round(metric_te(pte_fm), 4),
        "CoBGT_FM_S1_Kronecker": round(metric_te(pte_s1_mtl), 4),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    print("=== Running M4: R010 (5-Scaffold-Split Statistical Power Sensitivity on 6 Small Datasets) ===", flush=True)
    summary = {}
    all_pairs_fm_vs_tbin = []
    all_pairs_fm_vs_linpls = []

    for ds in SMALL_6_DATASETS:
        t_ds = time.time()
        d_orig = load_benchmark_dataset(ds, device)
        u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
        u_mlm = np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64)
        per_seed = {}
        for s in SEEDS:
            per_seed[str(s)] = eval_split_seed(d_orig, u_mtr, u_mlm, seed=s, device=device)
            all_pairs_fm_vs_tbin.append((per_seed[str(s)]["CoBGT_FM_MolDeBERTa_mtr"], per_seed[str(s)]["Exact_B_Tbin"]))
            all_pairs_fm_vs_linpls.append((per_seed[str(s)]["CoBGT_FM_MolDeBERTa_mtr"], per_seed[str(s)]["Linear_MFM_PLS_ICML26"]))

        arms = list(per_seed["42"].keys())
        agg = {}
        for a in arms:
            vals = [per_seed[str(s)][a] for s in SEEDS]
            agg[a] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals)), 4),
                "per_seed": vals,
            }
        summary[ds] = {"elapsed_s": round(time.time() - t_ds, 2), "summary_5split": agg}
        print(
            f"[R010 5-Split {ds:10s}] B_Tbin={agg['Exact_B_Tbin']['mean']:.4f}±{agg['Exact_B_Tbin']['sd']:.4f} | "
            f"B_TMV={agg['Exact_B_TMV']['mean']:.4f}±{agg['Exact_B_TMV']['sd']:.4f} | "
            f"LinPLS={agg['Linear_MFM_PLS_ICML26']['mean']:.4f}±{agg['Linear_MFM_PLS_ICML26']['sd']:.4f} | "
            f"RawFM={agg['Raw_FM']['mean']:.4f}±{agg['Raw_FM']['sd']:.4f} | "
            f"CoBGT_FM={agg['CoBGT_FM_MolDeBERTa_mtr']['mean']:.4f}±{agg['CoBGT_FM_MolDeBERTa_mtr']['sd']:.4f} | "
            f"S1_MTL={agg['CoBGT_FM_S1_Kronecker']['mean']:.4f}±{agg['CoBGT_FM_S1_Kronecker']['sd']:.4f} "
            f"[{summary[ds]['elapsed_s']}s]",
            flush=True,
        )

    diffs_tbin = np.array([a - b for a, b in all_pairs_fm_vs_tbin])
    diffs_lin = np.array([a - b for a, b in all_pairs_fm_vs_linpls])
    p_tbin = float(wilcoxon(diffs_tbin, zero_method="zsplit", alternative="greater").pvalue)
    p_lin = float(wilcoxon(diffs_lin, zero_method="zsplit", alternative="greater").pvalue)

    out = {
        "milestone": "M4",
        "run": "R010",
        "total_elapsed_s": round(time.time() - t0, 2),
        "wilcoxon_30_split_evaluations": {
            "CoBGT_FM_vs_Exact_B_Tbin_mean_delta": round(float(diffs_tbin.mean()), 4),
            "CoBGT_FM_vs_Exact_B_Tbin_p_one_sided": p_tbin,
            "CoBGT_FM_vs_Linear_MFM_PLS_mean_delta": round(float(diffs_lin.mean()), 4),
            "CoBGT_FM_vs_Linear_MFM_PLS_p_one_sided": p_lin,
        },
        "datasets": summary,
    }
    out_path = EXP_ROOT / "results" / "jctc_survey_m4_multisplit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== M4 COMPLETE in {out['total_elapsed_s']}s (Wilcoxon p_vs_Tbin={p_tbin:.2e}, p_vs_LinPLS={p_lin:.2e}) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
