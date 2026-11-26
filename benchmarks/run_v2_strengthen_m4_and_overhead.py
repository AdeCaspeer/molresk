#!/usr/bin/env python3
"""
Strengthen M4 30-Split Suite & Full-Grid Stage-2 Runtime/Memory Profiling (Frozen v2)
=====================================================================================
Runs sequentially on dedicated `cuda:0` (`CUDA_VISIBLE_DEVICES=0`):
  Part 1 (~20 min):
    Evaluates all 6 M4 datasets (`bace`, `bbbp`, `clintox`, `sider`, `adme_hppb`, `adme_rppb`)
    across all 5 pure seeded Bemis-Murcko 8:1:1 scaffold splits (`seeds = 42..46`, 30 paired
    instances) with:
      - `Ridge_LogReg_Full` (exact same full-feature float64 Ridge / L2-LogReg protocol as Table 5)
      - `HistGBM_Compressed` (exact same compressed-feature HistGBM protocol as Table 5)
      - `Linear_MFM_PLS` (pretrained linear PLS probe, r in {8, 16})
      - `Exact_B_Tbin` (classical binary kernel, full main-benchmark mu & C grid)
      - `Exact_B_TMV` (classical 5-view count kernel K_base, full main-benchmark mu & C grid)
      - `MolResK_SoftLam` (single-task default MolResK, full main-benchmark mu, C, eta in
        {0.05, 0.15, 0.3, 0.6}, r in {8, 16, inf}, lambda in {0.01, 0.1, 1, 10, 50})
      - `MolResK_MTL_SoftLam` (leak-free 5x5 nested-scaffold OOF Higham coupling on multi-endpoint
        panels `clintox` and `sider` over rho in {0.25, 0.5, 0.75, 1.0})
    Computes both N=30 instance-level and N=6 dataset-level paired Wilcoxon signed-rank tests.

  Part 2 (~100 min, strictly uncontended isolated subprocesses after Part 1 closes its pool):
    Re-runs `stage2_selection` in isolated subprocesses (`workers=18`) with the FULL 5-lambda
    grid (`LAMBDA_GRID = (0.01, 0.1, 1.0, 10.0, 50.0)`) on `tox21` (65 candidates) and `muv`
    (35 candidates), updating `item5b_computational_overhead.json` and `.csv` so all 6 datasets
    report 100% directly measured wall-clock times (`wall_s`), eliminating all extrapolated `*`
    and `†` entries.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

BENCH_DIR = Path(__file__).resolve().parent
PKG_ROOT = BENCH_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import benchmarks.run_v2_core_ablation_and_13tasks as core_v2
from benchmarks.dataset_io import CACHE_DIR, load_benchmark_dataset
from benchmarks.run_m4_multisplit import SEEDS, SMALL_6_DATASETS, make_seeded_scaffold_split
from benchmarks.run_v2_core_ablation_and_13tasks import (
    AUDIT_TRACKER,
    LAMBDA_GRID,
    _lbfgs_worker_init,
    atomic_write_json,
    build_rich_anchor_bundle,
    eval_bundles_across_c,
    select_from_grid_table,
    solve_batch_lbfgs_parallel,
)
from benchmarks.run_v2_patch_m4_nested_mtl import eval_nested_mtl_m4_panel
from benchmarks.run_v2_runtime_memory_and_nystrom_audit import write_csv_rows
from molresk import C_GRID, DELTA_OOF, MU_GRID
from molresk.featurizer import (
    build_scaffold_oof_folds,
    scale_multiview_counts_on_anchor,
    standardize_descriptors_on_anchor,
)
from molresk.metrics import macro_observed_auc, pearson_r
from molresk.selection import compute_oof_and_val_score_cls, compute_oof_and_val_score_reg
from molresk.solvers import predict_from_weights

OUT_DIR = PKG_ROOT / "results" / "supplement_v2_20261123"


def eval_tabular_on_split(
    d: Dict[str, object],
    u_mtr: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    device: "torch.device",
) -> Tuple[float, float]:
    """Evaluate exact same Ridge/L2-LogReg and compressed HistGBM baselines as Stage 4A (Table 5)."""
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    is_reg = bool(d["is_reg"])
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
    c_mv_rich = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
    X_full = np.concatenate([p_all.astype(np.float32), c_mv_rich, u_mtr.astype(np.float32)], axis=1)

    if is_reg:
        Xtr_t = torch.tensor(X_full[tr_idx], dtype=torch.float64, device=device)
        Xva_t = torch.tensor(X_full[va_idx], dtype=torch.float64, device=device)
        Xte_t = torch.tensor(X_full[te_idx], dtype=torch.float64, device=device)
        xm = Xtr_t.mean(dim=0, keepdim=True)
        Xc = Xtr_t - xm
        ym = float(y_tr[:, 0].mean())
        yc = torch.tensor(y_tr[:, 0] - ym, dtype=torch.float64, device=device)
        K_lin = Xc @ Xc.T
        eye_n = torch.eye(K_lin.shape[0], dtype=torch.float64, device=device)
        best_lin = (-1e9, None)
        for alpha in (1.0, 10.0, 100.0, 1000.0, 5000.0):
            dual_a = torch.linalg.solve(K_lin + alpha * eye_n, yc)
            w_lin = Xc.T @ dual_a
            pv = ((Xva_t - xm) @ w_lin + ym).cpu().numpy()
            rv = pearson_r(y_va[:, 0], pv)
            if rv > best_lin[0]:
                best_lin = (rv, ((Xte_t - xm) @ w_lin + ym).cpu().numpy()[:, None])
        p_lin_full = best_lin[1]
    else:
        Xtr_c = torch.tensor(X_full[tr_idx], dtype=torch.float64)
        Xva_c = torch.tensor(X_full[va_idx], dtype=torch.float64)
        Xte_c = torch.tensor(X_full[te_idx], dtype=torch.float64)
        c_vals = (0.01, 0.1, 1.0, 10.0)
        solved_l = solve_batch_lbfgs_parallel([(0, Xtr_c, y_tr, obs_tr, c_vals, None, False)], max_iter=1000)
        best_lin = (-1e9, None)
        for C_val in c_vals:
            B_ef, b_vf, ymf, ysf = solved_l[(0, float(C_val))]
            p_va_c = predict_from_weights(Xva_c, B_ef, b_vf, ymf, ysf, is_reg=False)
            av = macro_observed_auc(y_va, p_va_c, obs_va)
            if av > best_lin[0]:
                best_lin = (av, predict_from_weights(Xte_c, B_ef, b_vf, ymf, ysf, is_reg=False))
        p_lin_full = best_lin[1]

    fp_end = X_full.shape[1] - 768
    var_fp = X_full[tr_idx, 210:fp_end].var(axis=0)
    top_fp = 210 + np.argsort(var_fp)[-384:]
    tail_tr = X_full[tr_idx, fp_end:]
    tm = tail_tr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(tail_tr - tm, full_matrices=False)
    tail_64 = ((X_full[:, fp_end:] - tm) @ vt[:64].T).astype(np.float32)
    X_use = np.concatenate([X_full[:, :210], X_full[:, top_fp], tail_64], axis=1)
    Xtr, Xte = X_use[tr_idx], X_use[te_idx]

    if is_reg:
        gbm = HistGradientBoostingRegressor(
            learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            max_iter=100, l2_regularization=1.0, random_state=42,
        )
        gbm.fit(Xtr, y_tr[:, 0])
        p_gbm_full = gbm.predict(Xte)[:, None]
    else:
        n_t = y_tr.shape[1]
        p_gbm_full = np.full((len(te_idx), n_t), 0.5, dtype=np.float64)
        for t in range(n_t):
            m = obs_tr[:, t].astype(bool)
            if m.sum() < 4 or len(np.unique(y_tr[m, t])) < 2:
                continue
            gbm = HistGradientBoostingClassifier(
                learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
                max_iter=90, l2_regularization=1.0, random_state=42,
            )
            gbm.fit(Xtr[m], y_tr[m, t].astype(int))
            p_gbm_full[:, t] = gbm.predict_proba(Xte)[:, 1]

    m_te = (lambda p: pearson_r(y_te[:, 0], p[:, 0])) if is_reg else (lambda p: macro_observed_auc(y_te, p, obs_te))
    return round(float(m_te(p_lin_full)), 4), round(float(m_te(p_gbm_full)), 4)


def run_part1_m4_fullgrid_and_tabular(workers: int = 18) -> None:
    print("=== [PART 1] Running 30-Split Full-Grid + Tabular Benchmark on cuda:0 ===", flush=True)
    m4_orig_path = OUT_DIR / "m4_multisplit_30_pure_scaffold_v2.json"
    backup_path = OUT_DIR / "m4_multisplit_30_compact_grid_backup.json"
    if m4_orig_path.exists() and not backup_path.exists():
        shutil.copy2(m4_orig_path, backup_path)
        print(f"  Backed up compact-grid M4 archive -> {backup_path}", flush=True)

    out_path = OUT_DIR / "m4_multisplit_30_fullgrid_v2.json"
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {"datasets": {}}
    ds_summary: Dict[str, dict] = dict(existing.get("datasets", {}))

    ctx = mp.get_context("fork")
    core_v2._GLOBAL_POOL = ctx.Pool(processes=workers, initializer=_lbfgs_worker_init, initargs=(2,))
    try:
        import torch
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        t_part1 = time.time()

        eta_cands = (0.05, 0.15, 0.3, 0.6)
        rho_cands = (0.25, 0.5, 0.75, 1.0)
        arm_names = (
            "Ridge_LogReg_Full",
            "HistGBM_Compressed",
            "Linear_MFM_PLS",
            "Exact_B_Tbin",
            "Exact_B_TMV",
            "MolResK_SoftLam",
            "MolResK_MTL_SoftLam",
        )

        for ds in SMALL_6_DATASETS:
            if ds in ds_summary and len(ds_summary[ds].get("per_seed_detail", {})) == 5:
                print(f"  [Skip Completed Dataset] {ds}", flush=True)
                continue

            t_ds = time.time()
            d_orig = load_benchmark_dataset(ds, device)
            u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
            emb_mtr = {"mtr": u_mtr}
            per_seed: Dict[str, dict] = {}

            for s in SEEDS:
                t_s = time.time()
                d = dict(d_orig)
                tr_i, va_i, te_i = make_seeded_scaffold_split(d["smiles"], seed=s)
                d["split_train"], d["split_val"], d["split_test"] = tr_i, va_i, te_i
                tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
                is_reg = bool(d["is_reg"])
                y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
                y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
                y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

                folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
                fbs = [
                    build_rich_anchor_bundle(d, tr_idx[ft], {"oof_val": tr_idx[fv], "hold_val": va_idx}, emb_mtr, device)
                    for ft, fv in folds
                ]
                full_b = build_rich_anchor_bundle(d, tr_idx, {"val": va_idx, "test": te_idx}, emb_mtr, device)

                def sc_fn(fo, fv):
                    if is_reg:
                        return compute_oof_and_val_score_reg(folds, fo, fv, y_tr, y_va)
                    return compute_oof_and_val_score_cls(folds, fo, fv, y_tr, obs_tr, y_va, obs_va)

                m_te = (lambda p: pearson_r(y_te[:, 0], p[:, 0])) if is_reg else (lambda p: macro_observed_auc(y_te, p, obs_te))
                c_grid_b1 = C_GRID if is_reg else (0.1, 1.0, 10.0, 100.0)

                def sel_cls_mode(s_mode_name: str):
                    best = (-1e9, 0.0, c_grid_b1[0], 0.0, 0.0)
                    for mu in MU_GRID:
                        fps = eval_bundles_across_c(
                            fbs, d, c_grid_b1,
                            {"s_mode": s_mode_name, "mu": mu, "use_B": True, "use_T": (mu > 0.0)},
                        )
                        for C in c_grid_b1:
                            sc, mo, mv = sc_fn([fp[C]["oof_val"] for fp in fps], [fp[C]["hold_val"] for fp in fps])
                            if sc > best[0] + 1e-12:
                                best = (sc, mu, C, mo, mv)
                    pte = eval_bundles_across_c(
                        [full_b], d, (best[2],),
                        {"s_mode": s_mode_name, "mu": best[1], "use_B": True, "use_T": (best[1] > 0.0)},
                    )[0][best[2]]["test"]
                    return best, pte

                _, pte_tbin = sel_cls_mode("bin_single")
                base_best, pte_tmv = sel_cls_mode("rawcount_mv")
                s0, mu0, c0, oof0, val0 = base_best

                # Pretrained linear PLS probe
                best_lin = (-1e9, 8)
                for rl in (8, 16):
                    scl, _, _ = sc_fn([fb["mtr_lin"][rl]["oof_val"] for fb in fbs], [fb["mtr_lin"][rl]["hold_val"] for fb in fbs])
                    if scl > best_lin[0]:
                        best_lin = (scl, rl)
                pte_lin = full_b["mtr_lin"][best_lin[1]]["test"]

                # Feature-matched Ridge/LogReg & HistGBM
                s_ridge_lr, s_gbm = eval_tabular_on_split(d, u_mtr, tr_idx, va_idx, te_idx, device)

                # Main-benchmark representation grid
                mu_c = tuple(sorted(set([mu0, 0.5, 1.0]))) if is_reg else (tuple(sorted(set([mu0, 0.5]))) if y_tr.shape[1] <= 2 else (mu0,))
                c_c = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, c0])))

                tbl = {}
                for lam in LAMBDA_GRID:
                    for rv in (8, 16, -1):
                        for eta in eta_cands:
                            bcell = (-1e9, mu0, c0, 0.0, 0.0)
                            for mu in mu_c:
                                fps = eval_bundles_across_c(
                                    fbs, d, c_c,
                                    {"s_mode": "rawcount_mv", "mu": mu, "enc_name": "mtr", "eta": eta, "r": rv, "lam": lam},
                                )
                                for C in c_c:
                                    sc, mo, mv = sc_fn([fp[C]["oof_val"] for fp in fps], [fp[C]["hold_val"] for fp in fps])
                                    if sc > bcell[0] + 1e-12:
                                        bcell = (sc, mu, C, mo, mv)
                            tbl[(lam, rv, eta)] = bcell

                cfg_soft, top_pos = select_from_grid_table(
                    tbl, LAMBDA_GRID, (8, 16, -1), eta_cands, s0, mu0, c0, oof0, val0, DELTA_OOF, False
                )
                r_int = -1 if cfg_soft["r"] == "inf" else int(cfg_soft["r"])
                gkw = {
                    "s_mode": "rawcount_mv",
                    "mu": float(cfg_soft["mu"]),
                    "enc_name": "mtr",
                    "eta": float(cfg_soft["eta"]),
                    "r": r_int,
                    "lam": float(cfg_soft["lam"]),
                }
                pte_soft = eval_bundles_across_c([full_b], d, (float(cfg_soft["C"]),), gkw)[0][float(cfg_soft["C"])]["test"]
                s_soft = round(float(m_te(pte_soft)), 4)

                if (not is_reg) and y_tr.shape[1] > 1:
                    pte_mtl, mtl_meta = eval_nested_mtl_m4_panel(
                        d, u_mtr, tr_idx, va_idx, te_idx, folds, cfg_soft, device, rho_candidates=rho_cands
                    )
                    s_mtl = round(float(m_te(pte_mtl)), 4)
                    sel_rho = float(mtl_meta["selected_rho"])
                else:
                    s_mtl = s_soft
                    sel_rho = 0.0

                per_seed[str(s)] = {
                    "Ridge_LogReg_Full": s_ridge_lr,
                    "HistGBM_Compressed": s_gbm,
                    "Linear_MFM_PLS": round(float(m_te(pte_lin)), 4),
                    "Exact_B_Tbin": round(float(m_te(pte_tbin)), 4),
                    "Exact_B_TMV": round(float(m_te(pte_tmv)), 4),
                    "MolResK_SoftLam": s_soft,
                    "MolResK_MTL_SoftLam": s_mtl,
                    "regime_softlam": cfg_soft["regime"],
                    "chosen_config": {
                        "mu": float(cfg_soft["mu"]),
                        "C": float(cfg_soft["C"]),
                        "eta": float(cfg_soft["eta"]),
                        "r": cfg_soft["r"],
                        "lam": float(cfg_soft["lam"]),
                        "rho_mtl": sel_rho,
                        "best_pos_delta_S": round(float(top_pos[0] - s0), 6),
                    },
                }
                print(
                    f"  [{ds:10s} seed={s}] Lin={s_ridge_lr:.4f} | GBM={s_gbm:.4f} | Tbin={per_seed[str(s)]['Exact_B_Tbin']:.4f} | "
                    f"Kbase={per_seed[str(s)]['Exact_B_TMV']:.4f} | MolResK={s_soft:.4f} ({cfg_soft['regime']}) | MTL={s_mtl:.4f} "
                    f"[{time.time()-t_s:.1f}s]",
                    flush=True,
                )

            agg = {}
            for k_arm in arm_names:
                vals = [per_seed[str(x)][k_arm] for x in SEEDS]
                agg[k_arm] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "sd_pop": round(float(np.std(vals, ddof=0)), 4),
                    "sd_sample": round(float(np.std(vals, ddof=1)), 4),
                    "per_seed": vals,
                }
            ds_summary[ds] = {
                "elapsed_s": round(time.time() - t_ds, 2),
                "summary_5split": agg,
                "per_seed_detail": per_seed,
            }
            atomic_write_json(out_path, {"datasets": ds_summary})
            print(
                f"== [Dataset {ds:10s} DONE in {ds_summary[ds]['elapsed_s']}s] "
                f"Lin={agg['Ridge_LogReg_Full']['mean']:.4f} | GBM={agg['HistGBM_Compressed']['mean']:.4f} | "
                f"Kbase={agg['Exact_B_TMV']['mean']:.4f} | MolResK={agg['MolResK_SoftLam']['mean']:.4f} | "
                f"MTL={agg['MolResK_MTL_SoftLam']['mean']:.4f} ==",
                flush=True,
            )

        # Compute full 30-instance & 6-dataset Wilcoxon statistics
        vecs_30 = {k: np.array([ds_summary[ds]["per_seed_detail"][str(s)][k] for ds in SMALL_6_DATASETS for s in SEEDS], dtype=float) for k in arm_names}
        vecs_6 = {k: np.array([np.mean([ds_summary[ds]["per_seed_detail"][str(s)][k] for s in SEEDS]) for ds in SMALL_6_DATASETS], dtype=float) for k in arm_names}

        def paired_stats(num_key: str, den_key: str) -> dict:
            d30 = vecs_30[num_key] - vecs_30[den_key]
            d6 = vecs_6[num_key] - vecs_6[den_key]
            p30 = float(wilcoxon(d30, zero_method="zsplit", alternative="greater").pvalue) if np.any(np.abs(d30) > 1e-12) else 0.5
            p6 = float(wilcoxon(d6, zero_method="zsplit", alternative="greater").pvalue) if np.any(np.abs(d6) > 1e-12) else 0.5
            return {
                "mean_delta_30": round(float(d30.mean()), 4),
                "wins_30": int(np.sum(d30 > 1e-12)),
                "ties_30": int(np.sum(np.abs(d30) <= 1e-12)),
                "losses_30": int(np.sum(d30 < -1e-12)),
                "wilcoxon_p_one_sided_30": p30,
                "wins_6_datasets": int(np.sum(d6 > 1e-12)),
                "ties_6_datasets": int(np.sum(np.abs(d6) <= 1e-12)),
                "losses_6_datasets": int(np.sum(d6 < -1e-12)),
                "wilcoxon_p_one_sided_6": p6,
            }

        comparisons = {
            "K_base_vs_Exact_B_Tbin": paired_stats("Exact_B_TMV", "Exact_B_Tbin"),
            "K_base_vs_Linear_MFM_PLS": paired_stats("Exact_B_TMV", "Linear_MFM_PLS"),
            "K_base_vs_Ridge_LogReg_Full": paired_stats("Exact_B_TMV", "Ridge_LogReg_Full"),
            "K_base_vs_HistGBM_Compressed": paired_stats("Exact_B_TMV", "HistGBM_Compressed"),
            "MolResK_vs_Exact_B_Tbin": paired_stats("MolResK_SoftLam", "Exact_B_Tbin"),
            "MolResK_vs_Exact_B_TMV": paired_stats("MolResK_SoftLam", "Exact_B_TMV"),
            "MolResK_vs_Linear_MFM_PLS": paired_stats("MolResK_SoftLam", "Linear_MFM_PLS"),
            "MolResK_vs_Ridge_LogReg_Full": paired_stats("MolResK_SoftLam", "Ridge_LogReg_Full"),
            "MolResK_vs_HistGBM_Compressed": paired_stats("MolResK_SoftLam", "HistGBM_Compressed"),
            "MolResK_MTL_vs_Exact_B_Tbin": paired_stats("MolResK_MTL_SoftLam", "Exact_B_Tbin"),
            "MolResK_MTL_vs_Exact_B_TMV": paired_stats("MolResK_MTL_SoftLam", "Exact_B_TMV"),
            "MolResK_MTL_vs_Ridge_LogReg_Full": paired_stats("MolResK_MTL_SoftLam", "Ridge_LogReg_Full"),
            "MolResK_MTL_vs_HistGBM_Compressed": paired_stats("MolResK_MTL_SoftLam", "HistGBM_Compressed"),
        }

        final_payload = {
            "protocol": (
                "100% pure seeded Bemis-Murcko 8:1:1 scaffold splits (make_seeded_scaffold_split for all 5 seeds 42..46) "
                "+ uniform 5-fold scaffold inner CV + unified main-benchmark hyperparameter grid (mu in {0,0.25,0.5,1,2}, "
                "eta in {0.05,0.15,0.3,0.6}, r in {8,16,inf}, lambda in {0.01,0.1,1,10,50}, rho in {0,0.25,0.5,0.75,1.0}) "
                "+ strict 5x5 nested-scaffold OOF Higham correlation for multi-endpoint MTL + feature-matched Ridge/LogReg & HistGBM"
            ),
            "seeds_used": list(SEEDS),
            "overall_30_means": {k: round(float(vecs_30[k].mean()), 4) for k in arm_names},
            "paired_wilcoxon_comparisons": comparisons,
            "solver_audit": AUDIT_TRACKER.to_dict(),
            "elapsed_s": round(time.time() - t_part1, 2),
            "datasets": ds_summary,
        }
        atomic_write_json(out_path, final_payload)
        atomic_write_json(m4_orig_path, final_payload)
        print(f"=== [PART 1 COMPLETE in {final_payload['elapsed_s']}s] ===", flush=True)
        print(f"Overall 30-instance means: {final_payload['overall_30_means']}", flush=True)
    finally:
        if core_v2._GLOBAL_POOL is not None:
            core_v2._GLOBAL_POOL.close()
            core_v2._GLOBAL_POOL.join()
            core_v2._GLOBAL_POOL = None


def run_part2_full5lambda_stage2_overhead(workers: int = 18) -> None:
    print("\n=== [PART 2] Running Isolated Full 5-Lambda Stage-2 Profiling on Tox21 & MUV (workers=18) ===", flush=True)
    tables_dir = OUT_DIR / "tables"
    ovh_path = tables_dir / "item5b_computational_overhead.json"
    backup_ovh = tables_dir / "item5b_computational_overhead_extrap_backup.json"
    if ovh_path.exists() and not backup_ovh.exists():
        shutil.copy2(ovh_path, backup_ovh)
        print(f"  Backed up previous item5b archive -> {backup_ovh}", flush=True)

    existing = json.loads(ovh_path.read_text(encoding="utf-8"))
    done_map = {(r["dataset"], r["stage"]): r for r in existing["records"]}

    # Unify HIV's `full_5lambda_single_encoder_wall_s` to its directly measured `wall_s`
    if ("hiv", "stage2_selection") in done_map:
        done_map[("hiv", "stage2_selection")]["full_5lambda_single_encoder_wall_s"] = done_map[("hiv", "stage2_selection")]["wall_s"]

    profiler_script = BENCH_DIR / "run_v2_runtime_memory_and_nystrom_audit.py"
    for ds in ("tox21", "muv"):
        rec_cur = done_map.get((ds, "stage2_selection"))
        expected_cands = 65 if ds == "tox21" else 35
        if rec_cur is not None and int(rec_cur.get("candidates_measured", 0)) >= expected_cands:
            print(f"  [Skip Already Full-Grid Measured] {ds} (candidates={rec_cur['candidates_measured']}, wall_s={rec_cur['wall_s']})", flush=True)
            continue

        print(f"  [Launching Isolated Subprocess] {ds} | stage2_selection | workers={workers} | expected_cands={expected_cands} ...", flush=True)
        t_sub = time.time()
        cmd = [
            sys.executable,
            str(profiler_script),
            "--isolated-probe",
            "--v2-dir", str(OUT_DIR),
            "--device", "cuda:0",
            "--workers", str(workers),
            "--dataset", ds,
            "--stage", "stage2_selection",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Stage-2 full-grid probe failed ({ds}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        rec = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROBE_JSON_RESULT:"):
                rec = json.loads(line.split("PROBE_JSON_RESULT:", 1)[1])
        if rec is None:
            raise RuntimeError(f"No PROBE_JSON_RESULT from ({ds}):\n{proc.stdout}")
        done_map[(ds, "stage2_selection")] = rec
        existing["records"] = list(done_map.values())
        atomic_write_json(ovh_path, existing)
        print(
            f"  [MEASURED FULL 5-LAMBDA {ds:6s}] cands={rec['candidates_measured']} | wall={rec['wall_s']}s | "
            f"RAM(Pss)={rec['peak_tree_ram_gb']} GB | VRAM(alloc/resv)={rec['peak_gpu_alloc_gb']}/{rec['peak_gpu_reserved_gb']} GB "
            f"[{round(time.time()-t_sub, 1)}s]",
            flush=True,
        )

    # Rebuild summary_by_dataset using 100% measured wall_s across all 6 datasets
    target_datasets = ["bace", "sider", "adme_hlm", "tox21", "hiv", "muv"]
    summary_rows = []
    for ds in target_datasets:
        s1a = done_map[(ds, "stage1a_rdkit_features")]
        s1b = done_map[(ds, "stage1b_moldeberta_emb")]
        s2 = done_map[(ds, "stage2_selection")]
        s3 = done_map[(ds, "stage3_final_fit")]
        s4 = done_map[(ds, "stage4_test_inference")]
        peak_ram_all = max(x["peak_tree_ram_gb"] for x in (s1a, s1b, s2, s3, s4))
        peak_vram_alloc_all = max(x["peak_gpu_alloc_gb"] for x in (s1a, s1b, s2, s3, s4))
        peak_vram_resv_all = max(x["peak_gpu_reserved_gb"] for x in (s1a, s1b, s2, s3, s4))
        sel_full_s = float(s2["wall_s"])
        s2["full_5lambda_single_encoder_wall_s"] = sel_full_s
        summary_rows.append({
            "dataset": ds,
            "total_molecules": s1a["n_molecules"],
            "train_molecules": s3["n_molecules"],
            "test_molecules": s4["n_molecules"],
            "rdkit_extract_s": s1a["wall_s"],
            "rdkit_workers": s1a["cpu_workers"],
            "moldeberta_extract_s": s1b["wall_s"],
            "selection_single_enc_s": sel_full_s,
            "selection_cpu_workers": s2["cpu_workers"],
            "final_fit_s": s3["wall_s"],
            "test_inference_s": s4["wall_s"],
            "test_ms_per_mol": s4["ms_per_test_mol"],
            "end_to_end_cold_start_s": round(s1a["wall_s"] + s1b["wall_s"] + sel_full_s + s3["wall_s"] + s4["wall_s"], 2),
            "end_to_end_cached_feat_s": round(sel_full_s + s3["wall_s"] + s4["wall_s"], 2),
            "peak_cpu_ram_pss_gb": round(peak_ram_all, 3),
            "selection_peak_ram_gb": s2["peak_tree_ram_gb"],
            "fit_peak_ram_gb": s3["peak_tree_ram_gb"],
            "peak_gpu_vram_alloc_gb": round(peak_vram_alloc_all, 3),
            "peak_gpu_vram_reserved_gb": round(peak_vram_resv_all, 3),
            "emb_peak_vram_alloc_gb": s1b["peak_gpu_alloc_gb"],
            "kernel_peak_vram_alloc_gb": max(s2["peak_gpu_alloc_gb"], s3["peak_gpu_alloc_gb"], s4["peak_gpu_alloc_gb"]),
        })

    existing["records"] = list(done_map.values())
    existing["summary_by_dataset"] = summary_rows
    atomic_write_json(ovh_path, existing)
    write_csv_rows(tables_dir / "item5b_computational_overhead_summary.csv", list(summary_rows[0].keys()), summary_rows)
    print("=== [PART 2 COMPLETE: ALL 6 DATASETS 100% MEASURED] ===", flush=True)


def main() -> None:
    t_start = time.time()
    run_part1_m4_fullgrid_and_tabular(workers=18)
    run_part2_full5lambda_stage2_overhead(workers=18)
    print(f"\n[ALL JOBS FINISHED CLEANLY in {round(time.time() - t_start, 1)}s]", flush=True)


if __name__ == "__main__":
    main()
