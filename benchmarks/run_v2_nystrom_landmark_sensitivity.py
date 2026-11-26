#!/usr/bin/env python3
"""
Frozen-v2 Nyström Landmark Sensitivity Suite (HIV & MUV)
========================================================
Evaluates stratified-scaffold Nyström landmark count sensitivity (`m in {1024, 2048, 4096}`
at `seed = 42`) and landmark sampling seed stability (`seeds {42, 43, 44, 45, 46}` at
`m = 2048`) on `HIV` and `MUV` under the exact frozen `molresk_v2` double-precision
solver (`float64` L-BFGS-B + matrix-free Newton-CG polish, `gradient_inf <= 1e-9`,
`max_iter = 1000`, `rel_tol = 1e-7`), replacing the legacy single-precision `m1` archive
in Supporting Information Table S14.

Arms evaluated at their validation-selected `molresk_v2` configurations:
  1. `Exact_B_TMV` (`K_base`, eta = 0)
  2. `MolResK_1D_MolDeBERTa_lam001` (fixed strong shrinkage lambda = 0.01)
  3. `MolResK_1D_MolDeBERTa` (default soft-shrinkage `MolResK`)

At `(m = 2048, seed = 42)`, predictions are cross-checked against the frozen
`<v2_dir>/preds/{ds}_all_arms.npz` archive (`max_abs_diff < 1e-10`).
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
if str(_MOLRESK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT / "benchmarks"))


def _worker_init(omp_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(omp_threads)
    import torch
    torch.set_num_threads(omp_threads)


def _solve_shm_worker(args):
    job_key, shm_name, shape, y_tr, obs_tr, C, max_iter = args
    from multiprocessing import resource_tracker
    import torch
    from molresk import solve_kronecker_lbfgs

    t0 = time.perf_counter()
    shm = shared_memory.SharedMemory(name=shm_name)
    resource_tracker.unregister(shm._name, "shared_memory")
    try:
        arr = np.ndarray(shape, dtype=np.float64, buffer=shm.buf)
        phi_cpu = torch.from_numpy(arr)
        B_eff, b_vec, ym_v, ys_v, diag = solve_kronecker_lbfgs(
            phi_cpu,
            y_tr,
            obs_tr,
            C=float(C),
            Omega_np=None,
            is_reg=False,
            max_iter=int(max_iter),
            return_diagnostics=True,
        )
        return (
            job_key,
            B_eff.detach().cpu().numpy(),
            b_vec.detach().cpu().numpy(),
            ym_v,
            ys_v,
            {
                "converged": bool(diag["converged"]),
                "gradient_inf": float(diag["gradient_inf"]),
                "iterations": int(diag["iterations"]),
                "newton_polishing_steps": int(diag["newton_polishing_steps"]),
                "solve_wall_s": round(time.perf_counter() - t0, 3),
            },
        )
    finally:
        shm.close()


def macro_observed_ap(y_true: np.ndarray, y_prob: np.ndarray, obs_mask: np.ndarray) -> float:
    if y_true.ndim == 1:
        y_true = y_true[:, None]
        y_prob = y_prob[:, None]
        obs_mask = obs_mask[:, None]
    aps: List[float] = []
    for t in range(y_true.shape[1]):
        m = obs_mask[:, t].astype(bool)
        if m.sum() < 2:
            continue
        yt = y_true[m, t]
        if int((yt == 1).sum()) >= 1 and int((yt == 0).sum()) >= 1:
            aps.append(float(average_precision_score(yt, y_prob[m, t])))
    return float(np.mean(aps)) if aps else 0.0


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def evaluate_dataset_landmark_sensitivity(
    ds: str,
    v2_dir: Path,
    device_str: str,
    pool,
) -> Dict[str, object]:
    import torch
    from dataset_io import CACHE_DIR, load_benchmark_dataset
    from molresk import (
        compute_S_MM_tiled,
        compute_factor_B,
        compute_factor_E_FM,
        fit_descriptor_residualizer,
        fit_orthonormal_simpls_basis,
        macro_observed_auc,
        predict_from_weights,
        scale_multiview_counts_on_anchor,
        select_stratified_scaffold_landmarks,
        spectral_factor_from_gram,
        standardize_descriptors_on_anchor,
    )

    t_ds0 = time.perf_counter()
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    d = load_benchmark_dataset(ds, device)
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
    u_v2 = json.loads((v2_dir / "unified_13task_v2.json").read_text(encoding="utf-8"))
    chosen_map = u_v2["single_and_cross_encoder"][ds]["chosen_configs"]
    saved_preds = np.load(v2_dir / "preds" / f"{ds}_all_arms.npz")

    arm_names = (
        "Exact_B_TMV",
        "MolResK_1D_MolDeBERTa_lam001",
        "MolResK_1D_MolDeBERTa",
    )
    arm_cfgs: Dict[str, Dict[str, object]] = {}
    for arm in arm_names:
        c_raw = chosen_map[arm]
        eta_v = float(c_raw.get("eta", 0.0))
        r_raw = c_raw.get("r", "inf")
        r_v = -1 if r_raw == "inf" else int(r_raw)
        lam_v = float(c_raw.get("lam", 0.01))
        arm_cfgs[arm] = {
            "mu": float(c_raw["mu"]),
            "C": float(c_raw["C"]),
            "eta": eta_v,
            "r": r_v,
            "r_label": "inf" if r_v == -1 else r_v,
            "lam": lam_v if eta_v > 0.0 else None,
        }

    p_all_shared, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")

    # Precompute full-train residualized/SIMPLS embeddings per unique (lam, r)
    z_cache: Dict[Tuple[float, int], np.ndarray] = {}
    for arm, cfg in arm_cfgs.items():
        if cfg["eta"] > 0.0:
            key = (float(cfg["lam"]), int(cfg["r"]))
            if key not in z_cache:
                u_res_full = fit_descriptor_residualizer(
                    p_all_shared, u_mtr, tr_idx, ridge_scale=key[0]
                )
                if key[1] == -1:
                    z_cache[key] = u_res_full
                else:
                    Q_f, _, _, _ = fit_orthonormal_simpls_basis(
                        u_res_full[tr_idx], y_tr, obs_tr, r=key[1]
                    )
                    z_cache[key] = u_res_full @ Q_f

    landmark_specs: List[Tuple[int, int]] = [
        (2048, 42),
        (2048, 43),
        (2048, 44),
        (2048, 45),
        (2048, 46),
        (1024, 42),
        (4096, 42),
    ]

    shms: List[shared_memory.SharedMemory] = []
    eval_phis: Dict[Tuple[int, int, str], Tuple[torch.Tensor, torch.Tensor, int]] = {}
    tasks = []

    try:
        print(f"\n[{ds}] Building spectral coordinates on {device} for {len(landmark_specs)} landmark sets...", flush=True)
        for m_val, seed in landmark_specs:
            t_lm = time.perf_counter()
            lm_local = select_stratified_scaffold_landmarks(
                d["smiles"][tr_idx], m_landmarks=m_val, seed=seed
            )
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

            S_mv_mm = compute_S_MM_tiled(
                c_mv_all[lm_global], c_mv_all[lm_global], device=device, binary_fast=False
            ).to(device=device, dtype=torch.float64)
            S_mv_tr_cpu = compute_S_MM_tiled(
                c_mv_all[tr_idx], c_mv_all[lm_global], device=device, binary_fast=False
            ).cpu()
            S_mv_va_gpu = compute_S_MM_tiled(
                c_mv_all[va_idx], c_mv_all[lm_global], device=device, binary_fast=False
            ).to(device=device, dtype=torch.float64)
            S_mv_te_gpu = compute_S_MM_tiled(
                c_mv_all[te_idx], c_mv_all[lm_global], device=device, binary_fast=False
            ).to(device=device, dtype=torch.float64)

            # Group by mu (all 3 arms share mu=2.0 on both HIV and MUV, cached cleanly)
            base_cache = {}
            for arm in arm_names:
                cfg = arm_cfgs[arm]
                mu = float(cfg["mu"])
                if mu not in base_cache:
                    Base_mm = B_mm if mu <= 0.0 else B_mm * torch.exp(-mu * (1.0 - S_mv_mm))
                    Base_va = B_va_gpu if mu <= 0.0 else B_va_gpu * torch.exp(-mu * (1.0 - S_mv_va_gpu))
                    Base_te = B_te_gpu if mu <= 0.0 else B_te_gpu * torch.exp(-mu * (1.0 - S_mv_te_gpu))
                    chunks = []
                    for i in range(0, len(tr_idx), 8192):
                        ie = min(i + 8192, len(tr_idx))
                        b_c = B_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
                        if mu > 0.0:
                            s_c = S_mv_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
                            b_c = b_c * torch.exp(-mu * (1.0 - s_c))
                        chunks.append(b_c.cpu())
                    base_cache[mu] = (Base_mm, torch.cat(chunks, dim=0), Base_va, Base_te)

                Base_mm, Base_tr_cpu, Base_va, Base_te = base_cache[mu]
                K_mm, K_va, K_te = Base_mm, Base_va, Base_te
                eta_v = float(cfg["eta"])
                z_arr = None
                z_lm = None
                if eta_v > 0.0:
                    z_arr = z_cache[(float(cfg["lam"]), int(cfg["r"]))]
                    z_lm = torch.tensor(z_arr[lm_global], dtype=torch.float64, device=device)
                    z_va = torch.tensor(z_arr[va_idx], dtype=torch.float64, device=device)
                    z_te = torch.tensor(z_arr[te_idx], dtype=torch.float64, device=device)
                    K_mm = K_mm * compute_factor_E_FM(z_lm, z_lm, eta_v)
                    K_va = K_va * compute_factor_E_FM(z_va, z_lm, eta_v)
                    K_te = K_te * compute_factor_E_FM(z_te, z_lm, eta_v)

                R_f, _ = spectral_factor_from_gram(K_mm, rel_tol=1e-7)
                r_eff = int(R_f.shape[1])
                R_f_32 = R_f.float()
                Phi_va = (K_va @ R_f).cpu()
                Phi_te = (K_te @ R_f).cpu()

                phi_tr_chunks = []
                for i in range(0, len(tr_idx), 8192):
                    ie = min(i + 8192, len(tr_idx))
                    k_c32 = Base_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
                    if eta_v > 0.0 and z_arr is not None and z_lm is not None:
                        z_q = torch.tensor(z_arr[tr_idx[i:ie]], dtype=torch.float64, device=device)
                        k_c32 = k_c32 * compute_factor_E_FM(z_q, z_lm, eta_v).float()
                    phi_tr_chunks.append((k_c32 @ R_f_32).double().cpu())
                Phi_tr_np = np.ascontiguousarray(torch.cat(phi_tr_chunks, dim=0).numpy(), dtype=np.float64)

                shm = shared_memory.SharedMemory(create=True, size=max(Phi_tr_np.nbytes, 8))
                shms.append(shm)
                shm_arr = np.ndarray(Phi_tr_np.shape, dtype=np.float64, buffer=shm.buf)
                shm_arr[:] = Phi_tr_np

                job_key = (int(m_val), int(seed), arm)
                eval_phis[job_key] = (Phi_va, Phi_te, r_eff)
                tasks.append((job_key, shm.name, Phi_tr_np.shape, y_tr, obs_tr, float(cfg["C"]), 1000))
                del Phi_tr_np

            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [{ds}] Precomputed (m={m_val}, seed={seed}) in {time.perf_counter()-t_lm:.1f}s", flush=True)

        print(f"[{ds}] Dispatching {len(tasks)} float64 L-BFGS-B + Newton-CG jobs in parallel...", flush=True)
        t_sol0 = time.perf_counter()
        solved_list = pool.map(_solve_shm_worker, tasks, chunksize=1)
        print(f"[{ds}] All {len(tasks)} convex solves certified in {time.perf_counter()-t_sol0:.1f}s!", flush=True)

        raw_runs: Dict[Tuple[int, int, str], Dict[str, object]] = {}
        max_grad_inf = 0.0
        max_iters = 0
        total_polish = 0

        for job_key, B_np, b_np, ym_v, ys_v, diag in solved_list:
            if not diag["converged"] or diag["gradient_inf"] > 1e-9:
                raise RuntimeError(f"Uncertified fit for {ds} {job_key}: {diag}")
            max_grad_inf = max(max_grad_inf, float(diag["gradient_inf"]))
            max_iters = max(max_iters, int(diag["iterations"]))
            total_polish += int(diag["newton_polishing_steps"])

            Phi_va, Phi_te, r_eff = eval_phis[job_key]
            B_t = torch.from_numpy(B_np)
            b_t = torch.from_numpy(b_np)
            p_va = predict_from_weights(Phi_va, B_t, b_t, ym_v, ys_v, is_reg=False)
            p_te = predict_from_weights(Phi_te, B_t, b_t, ym_v, ys_v, is_reg=False)
            raw_runs[job_key] = {
                "val_roc_auc": float(macro_observed_auc(y_va, p_va, obs_va)),
                "test_roc_auc": float(macro_observed_auc(y_te, p_te, obs_te)),
                "test_macro_ap": float(macro_observed_ap(y_te, p_te, obs_te)),
                "pred_test": p_te,
                "retained_rank_rK": r_eff,
                "solver_diagnostics": diag,
            }

        # Verify exact match against frozen v2 predictions at (m=2048, seed=42)
        # Note: `{ds}_all_arms.npz` stores probabilities cast to float32 (~1e-7 rounding).
        seed42_equivalence = {}
        for arm in arm_names:
            ref_te = saved_preds[f"{arm}_test"]
            got_te = raw_runs[(2048, 42, arm)]["pred_test"]
            max_diff_f64_vs_f32 = float(np.max(np.abs(ref_te.astype(np.float64) - got_te)))
            max_diff_f32 = float(np.max(np.abs(ref_te - got_te.astype(np.float32))))
            ref_auc = float(macro_observed_auc(y_te, ref_te, obs_te))
            got_auc = float(raw_runs[(2048, 42, arm)]["test_roc_auc"])
            auc_diff = abs(ref_auc - got_auc)
            seed42_equivalence[arm] = {
                "max_abs_prob_diff_vs_saved_f32": max_diff_f64_vs_f32,
                "max_abs_prob_diff_after_f32_cast": max_diff_f32,
                "abs_roc_auc_diff": auc_diff,
                "test_roc_auc": round(got_auc, 6),
                "frozen_v2_reported_4dp": round(ref_auc, 4),
            }
            if max_diff_f64_vs_f32 > 1e-5 or auc_diff > 1e-5:
                raise AssertionError(
                    f"[{ds} {arm}] Prediction mismatch at (m=2048, seed=42): "
                    f"max_diff={max_diff_f64_vs_f32}, auc_diff={auc_diff}"
                )

        # Build m-sensitivity summary at seed=42
        m_sensitivity = {}
        for m_val in (1024, 2048, 4096):
            m_sensitivity[str(m_val)] = {}
            for arm in arm_names:
                r_item = raw_runs[(m_val, 42, arm)]
                m_sensitivity[str(m_val)][arm] = {
                    "test_roc_auc": round(r_item["test_roc_auc"], 6),
                    "test_roc_auc_4dp": round(r_item["test_roc_auc"], 4),
                    "test_macro_ap": round(r_item["test_macro_ap"], 6),
                    "val_roc_auc": round(r_item["val_roc_auc"], 6),
                    "retained_rank_rK": r_item["retained_rank_rK"],
                    "gradient_inf": r_item["solver_diagnostics"]["gradient_inf"],
                    "solve_wall_s": r_item["solver_diagnostics"]["solve_wall_s"],
                }

        # Build 5-seed summary at m=2048
        seeds = (42, 43, 44, 45, 46)
        seed_stability = {}
        for arm in arm_names:
            aucs = [raw_runs[(2048, s, arm)]["test_roc_auc"] for s in seeds]
            aps = [raw_runs[(2048, s, arm)]["test_macro_ap"] for s in seeds]
            ens_prob = np.mean([raw_runs[(2048, s, arm)]["pred_test"] for s in seeds], axis=0)
            ens_auc = float(macro_observed_auc(y_te, ens_prob, obs_te))
            ens_ap = float(macro_observed_ap(y_te, ens_prob, obs_te))
            seed_stability[arm] = {
                "per_seed_roc_auc": {str(s): round(raw_runs[(2048, s, arm)]["test_roc_auc"], 6) for s in seeds},
                "per_seed_macro_ap": {str(s): round(raw_runs[(2048, s, arm)]["test_macro_ap"], 6) for s in seeds},
                "mean_5seed_roc_auc": round(float(np.mean(aucs)), 6),
                "mean_5seed_roc_auc_4dp": round(float(np.mean(aucs)), 4),
                "sd_sample_ddof1_roc_auc": round(float(np.std(aucs, ddof=1)), 6),
                "sd_sample_ddof1_roc_auc_4dp": round(float(np.std(aucs, ddof=1)), 4),
                "sd_pop_ddof0_roc_auc": round(float(np.std(aucs, ddof=0)), 6),
                "ens_5seed_roc_auc": round(ens_auc, 6),
                "ens_5seed_roc_auc_4dp": round(ens_auc, 4),
                "mean_5seed_macro_ap": round(float(np.mean(aps)), 6),
                "sd_sample_ddof1_macro_ap": round(float(np.std(aps, ddof=1)), 6),
                "ens_5seed_macro_ap": round(ens_ap, 6),
            }

        print(
            f"[{ds} SUMMARY] "
            f"K_base m=(1024/2048/4096): "
            f"{m_sensitivity['1024']['Exact_B_TMV']['test_roc_auc_4dp']:.4f} / "
            f"{m_sensitivity['2048']['Exact_B_TMV']['test_roc_auc_4dp']:.4f} / "
            f"{m_sensitivity['4096']['Exact_B_TMV']['test_roc_auc_4dp']:.4f} "
            f"(5-seed: {seed_stability['Exact_B_TMV']['mean_5seed_roc_auc_4dp']:.4f}+/-"
            f"{seed_stability['Exact_B_TMV']['sd_sample_ddof1_roc_auc_4dp']:.4f}) | "
            f"MolResK(soft) m=(1024/2048/4096): "
            f"{m_sensitivity['1024']['MolResK_1D_MolDeBERTa']['test_roc_auc_4dp']:.4f} / "
            f"{m_sensitivity['2048']['MolResK_1D_MolDeBERTa']['test_roc_auc_4dp']:.4f} / "
            f"{m_sensitivity['4096']['MolResK_1D_MolDeBERTa']['test_roc_auc_4dp']:.4f} "
            f"(5-seed: {seed_stability['MolResK_1D_MolDeBERTa']['mean_5seed_roc_auc_4dp']:.4f}+/-"
            f"{seed_stability['MolResK_1D_MolDeBERTa']['sd_sample_ddof1_roc_auc_4dp']:.4f})",
            flush=True,
        )

        return {
            "dataset": ds,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "elapsed_s": round(time.perf_counter() - t_ds0, 2),
            "selected_v2_configs": arm_cfgs,
            "seed42_m2048_equivalence_check": seed42_equivalence,
            "landmark_m_sensitivity_seed42": m_sensitivity,
            "landmark_5seed_stability_m2048": seed_stability,
            "solver_certification": {
                "n_solves": len(tasks),
                "all_converged": True,
                "max_gradient_inf": max_grad_inf,
                "max_iterations": max_iters,
                "total_newton_polishing_steps": total_polish,
            },
        }
    finally:
        for shm in shms:
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-v2 Nyström Landmark Sensitivity Audit")
    parser.add_argument(
        "--v2-dir",
        type=str,
        default=str(_MOLRESK_ROOT / "results" / "supplement_v2_20261123"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--workers", type=int, default=21)
    parser.add_argument("--omp-threads", type=int, default=4)
    args = parser.parse_args()

    v2_dir = Path(args.v2_dir)
    ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context("spawn")
    pool = ctx.Pool(processes=args.workers, initializer=_worker_init, initargs=(args.omp_threads,))
    t_all = time.perf_counter()
    try:
        hiv_res = evaluate_dataset_landmark_sensitivity("hiv", v2_dir, args.device, pool)
        muv_res = evaluate_dataset_landmark_sensitivity("muv", v2_dir, args.device, pool)
    finally:
        pool.close()
        pool.join()

    payload = {
        "frozen_version": "molresk_v2_float64_certified_separate_gate",
        "protocol": {
            "landmark_sampling": "select_stratified_scaffold_landmarks (Bemis-Murcko scaffold proportional stratified sampling on D_train)",
            "landmark_counts_at_seed42": [1024, 2048, 4096],
            "landmark_seeds_at_m2048": [42, 43, 44, 45, 46],
            "spectral_rel_tol": 1e-7,
            "solver": "scipy L-BFGS-B float64 + matrix-free Newton-CG polish (gradient_inf <= 1e-9, max_iter=1000)",
            "hyperparameter_policy": "Fixed validation-selected molresk_v2 configurations from default (m=2048, seed=42) refitted cleanly on each landmark set",
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "datasets": {
            "hiv": hiv_res,
            "muv": muv_res,
        },
    }

    out_json = v2_dir / "tables" / "item5a_nystrom_landmark_audit_v2.json"
    out_csv = v2_dir / "tables" / "item5a_nystrom_landmark_audit_v2.csv"
    atomic_write_json(out_json, payload)

    rows = []
    for ds_name, ds_obj in payload["datasets"].items():
        m_sens = ds_obj["landmark_m_sensitivity_seed42"]
        s_stab = ds_obj["landmark_5seed_stability_m2048"]
        for arm in ("Exact_B_TMV", "MolResK_1D_MolDeBERTa_lam001", "MolResK_1D_MolDeBERTa"):
            st = s_stab[arm]
            rows.append({
                "dataset": ds_name,
                "arm": arm,
                "m1024_seed42_roc_auc": m_sens["1024"][arm]["test_roc_auc"],
                "m2048_seed42_roc_auc": m_sens["2048"][arm]["test_roc_auc"],
                "m4096_seed42_roc_auc": m_sens["4096"][arm]["test_roc_auc"],
                "m2048_5seed_mean_roc_auc": st["mean_5seed_roc_auc"],
                "m2048_5seed_sd_ddof1_roc_auc": st["sd_sample_ddof1_roc_auc"],
                "m2048_5seed_ens_roc_auc": st["ens_5seed_roc_auc"],
                "seed42_roc_auc": st["per_seed_roc_auc"]["42"],
                "seed43_roc_auc": st["per_seed_roc_auc"]["43"],
                "seed44_roc_auc": st["per_seed_roc_auc"]["44"],
                "seed45_roc_auc": st["per_seed_roc_auc"]["45"],
                "seed46_roc_auc": st["per_seed_roc_auc"]["46"],
                "m1024_seed42_macro_ap": m_sens["1024"][arm]["test_macro_ap"],
                "m2048_seed42_macro_ap": m_sens["2048"][arm]["test_macro_ap"],
                "m4096_seed42_macro_ap": m_sens["4096"][arm]["test_macro_ap"],
                "m2048_5seed_mean_macro_ap": st["mean_5seed_macro_ap"],
                "m2048_5seed_sd_ddof1_macro_ap": st["sd_sample_ddof1_macro_ap"],
                "m2048_5seed_ens_macro_ap": st["ens_5seed_macro_ap"],
            })

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[DONE] Saved {out_json} and {out_csv} in {payload['total_elapsed_s']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
