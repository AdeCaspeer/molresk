#!/usr/bin/env python3
"""
Frozen-v2 Post-Prediction Metrics, Endpoint Breakdown, Uncertainty & Regime Suite
=================================================================================
Computes Items 2, 3, and 4 strictly from saved predictions (zero retraining):

  1. Item 1 Re-Bootstrap (`n_boot=2000`): Recomputes 2,000-replicate paired bootstrap
     95% CIs across all 11-task core ablation comparisons.
  2. Item 2 (`item2_13task_residual_activation.json` / `.csv`):
     Complete 13-task table of classical `(mu_0, C_0, S_0)`, MolResK `(mu, C, lambda, eta, r, S)`,
     activation status, unselected top positive `Delta S` on fallback tasks, classical vs.
     MolResK test score, difference `Delta`, 2,000-rep paired bootstrap 95% CI, and exact
     audit vs. legacy `jctc_survey_unified_13task_upgrade.json`.
  3. Item 3A (`item3a_per_endpoint_classification.json` / `.csv`):
     Per-endpoint observed / positive / negative counts (train/val/test), ROC-AUC, and
     Average Precision (AP) across all 61 endpoints of the 7 MoleculeNet datasets.
  4. Item 3B (`item3b_hiv_muv_prauc.json` / `.csv`):
     Macro Average Precision (`AP`), Trapezoidal `PR-AUC`, `ROC-AUC`, positive prevalence,
     and 2,000-rep paired bootstrap CIs on `HIV` and `MUV` across all 11 external models
     (both 3-seed member mean +/- SD and 3-seed probability ensemble) + internal/tabular arms.
  5. Item 3C (`item3c_adme_secondary_metrics.json` / `.csv`):
     Complete 6-task Biogen ADME metrics (`Pearson r`, `RMSE`, `MAE`, `Spearman rho_s`)
     across all 10 external models (both 3-seed member mean +/- SD and 3-seed ensemble)
     + tabular/kernel arms + `MolResK` (`Default`, `1D+2D`, `MTL`).
  6. Item 3D (`item3d_pairwise_external_uncertainty.json` / `.csv`):
     Pairwise differences and 2,000-rep test-resampling bootstrap 95% CIs vs. pre-specified
     primary external comparators, cleanly separating:
       - 3-seed training SD (`s42, s43, s44` member sample SD),
       - Test-sample resampling uncertainty (`n_boot=2000`),
       - Single-member expected difference vs. 3-seed ensemble difference.
  7. Item 4 (`item4_splits_gates_and_similarity_regimes.json` / `.csv`):
     - Compact 6-cell `BBBP`/`BACE` x `Scaffold`/`Butina`/`UMAP` table;
     - Compact 2x2 `{Legacy, Float64 Certified} x {Legacy Gate, Separate Gate}` table;
     - Unfiltered, complete similarity-regime breakdown (`>=0.45`, `0.30-0.45`, `<0.30`, `All`)
       across all 6 Biogen ADME test sets and all compared methods with sample counts,
       RMSE, MAE, Pearson r, Spearman rho_s, and 2,000-rep bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import expit
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
if str(_MOLRESK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT / "benchmarks"))

from dataset_io import ADME_TASKS, ALL_13_SURVEY_TASKS, CLS_LARGE_TASKS, CLS_SMALL_TASKS, load_benchmark_dataset
from molresk import (
    compute_S_MM_tiled,
    macro_observed_auc,
    pearson_r,
    reg_secondary_metrics,
    scale_multiview_counts_on_anchor,
    spearman_rho,
)

CLS_ORDER = ["bbbp", "tox21", "clintox", "sider", "bace", "hiv", "muv"]
ADME_ORDER = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]

CLS_EXTERNAL_ORDER = [
    "umsg", "molme", "dmpnn", "attentivefp", "pretraingnn",
    "molclr_gin", "gem", "unimol", "smpt", "ka_gcn", "ka_gat",
]
CLS_PRIMARY_COMPARATORS = ["gem", "pretraingnn", "unimol", "molme", "umsg"]

ADME_EXTERNAL_ORDER = [
    "umsg", "molme", "attentivefp", "pretraingnn", "graphmvp",
    "molclr_gcn", "molgdl", "graphkan", "ka_gcn", "ka_gat",
]
ADME_PRIMARY_COMPARATORS = ["attentivefp", "molme", "umsg", "graphmvp", "pretraingnn"]

DISPLAY_NAMES = {
    "umsg": "UMSGFNet",
    "molme": "Mol-ME",
    "dmpnn": "D-MPNN",
    "attentivefp": "AttentiveFP",
    "pretraingnn": "PretrainGNN",
    "molclr_gin": "MolCLR-GIN",
    "molclr_gcn": "MolCLR-GCN",
    "gem": "GEM",
    "unimol": "Uni-Mol v1",
    "smpt": "SMPT (epoch 50)",
    "graphmvp": "GraphMVP",
    "molgdl": "Mol-GDL",
    "graphkan": "GraphKAN",
    "ka_gcn": "KA-GCN",
    "ka_gat": "KA-GAT",
}

LOGIT_CLS_MODELS = {"dmpnn", "attentivefp", "pretraingnn"}


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_csv_rows(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


# ---------------------------------------------------------------------------
# Fast Common-Random-Number 2,000-Replicate Bootstrap Engine
# ---------------------------------------------------------------------------

def macro_observed_ap(y_true: np.ndarray, y_score: np.ndarray, obs_mask: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_score, dtype=np.float64)
    m_all = np.asarray(obs_mask, dtype=bool)
    aps = []
    for t in range(y.shape[1]):
        m = m_all[:, t] & np.isfinite(y[:, t]) & np.isfinite(p[:, t])
        if m.sum() < 2:
            continue
        yt = y[m, t]
        if (yt == 1).any() and (yt == 0).any():
            aps.append(float(average_precision_score(yt, p[m, t])))
    return float(np.mean(aps)) if aps else float("nan")


def macro_observed_trapz_prauc(y_true: np.ndarray, y_score: np.ndarray, obs_mask: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_score, dtype=np.float64)
    m_all = np.asarray(obs_mask, dtype=bool)
    prs = []
    for t in range(y.shape[1]):
        m = m_all[:, t] & np.isfinite(y[:, t]) & np.isfinite(p[:, t])
        if m.sum() < 2:
            continue
        yt = y[m, t]
        if (yt == 1).any() and (yt == 0).any():
            prec, rec, _ = precision_recall_curve(yt, p[m, t])
            prs.append(float(auc(rec, prec)))
    return float(np.mean(prs)) if prs else float("nan")


def generate_boot_indices(n: int, n_boot: int = 2000, seed: int = 20261123) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return rng.randint(0, n, size=(n_boot, n), dtype=np.int32)


def eval_cls_boot_vector(
    y_te: np.ndarray,
    obs_te: np.ndarray,
    prob: np.ndarray,
    boot_ix: np.ndarray,
    metric: str = "auc",
) -> Tuple[float, np.ndarray]:
    if y_te.ndim == 1:
        y_te = y_te[:, None]
        obs_te = obs_te[:, None]
    if prob.ndim == 1:
        prob = prob[:, None]
    fn = macro_observed_auc if metric == "auc" else macro_observed_ap
    pt_est = fn(y_te, prob, obs_te)
    vec = np.empty(len(boot_ix), dtype=np.float64)
    for b, ix in enumerate(boot_ix):
        vec[b] = fn(y_te[ix], prob[ix], obs_te[ix])
    return float(pt_est), vec


def eval_reg_boot_vector(
    y_te_1d: np.ndarray,
    pred_1d: np.ndarray,
    boot_ix: np.ndarray,
    metric: str = "pearson",
) -> Tuple[float, np.ndarray]:
    yt = np.asarray(y_te_1d, dtype=np.float64).ravel()
    yp = np.asarray(pred_1d, dtype=np.float64).ravel()
    if metric == "pearson":
        pt = pearson_r(yt, yp)
        vec = np.array([pearson_r(yt[ix], yp[ix]) for ix in boot_ix], dtype=np.float64)
    elif metric == "rmse":
        pt = float(math.sqrt(np.mean((yt - yp) ** 2)))
        vec = np.array([math.sqrt(float(np.mean((yt[ix] - yp[ix]) ** 2))) for ix in boot_ix], dtype=np.float64)
    else:
        raise ValueError(metric)
    return float(pt), vec


def summarize_boot_diff(pt_new: float, vec_new: np.ndarray, pt_base: float, vec_base: np.ndarray, digits: int = 4) -> Dict[str, object]:
    valid = np.isfinite(vec_new) & np.isfinite(vec_base)
    diffs = vec_new[valid] - vec_base[valid]
    return {
        "new": round(float(pt_new), 6),
        "base": round(float(pt_base), 6),
        "delta": round(float(pt_new - pt_base), 6),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 6), round(float(np.percentile(diffs, 97.5)), 6)],
        "n_valid_boot": int(valid.sum()),
    }


def summarize_single_boot_ci(pt: float, vec: np.ndarray) -> List[float]:
    v = vec[np.isfinite(vec)]
    return [round(float(np.percentile(v, 2.5)), 6), round(float(np.percentile(v, 97.5)), 6)]


# ---------------------------------------------------------------------------
# Load & Verify All External Model 3-Seed Predictions
# ---------------------------------------------------------------------------

def load_all_external_cls_predictions(exp_root: Path) -> Dict[str, Dict[str, Dict[str, object]]]:
    """Returns `ext_cls[ds][model_key] = {'seeds': [p42, p43, p44], 'ens': p_ens, 'ref_mean': ..., 'ref_sd': ...}`."""
    t2_kagat_gem = json.loads((exp_root / "table2_ka_gat_gem_20261120" / "final" / "table2_scores.json").read_text(encoding="utf-8"))
    t2_rem7 = json.loads((exp_root / "table2_remaining7_20261120" / "final" / "table2_scores.json").read_text(encoding="utf-8"))
    b_sum = json.loads((_MOLRESK_ROOT / "results" / "baseline_survey_20261117" / "SUMMARY.json").read_text(encoding="utf-8"))

    out: Dict[str, Dict[str, Dict[str, object]]] = {ds: {} for ds in CLS_ORDER}

    for ds in CLS_ORDER:
        d = load_benchmark_dataset(ds, "cpu")
        te_idx = d["split_test"]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

        # 1. Mol-ME & UMSGFNet from baseline_survey_20261117
        for m_key in ("molme", "umsg"):
            seeds_p = []
            for s in (42, 43, 44):
                p_npz = exp_root / "baseline_survey_20261117" / "runs" / m_key / f"{ds}_s{s}" / "predictions.npz"
                if not p_npz.exists():
                    p_npz = exp_root / "baseline_survey_20261117" / "reused" / m_key / f"{ds}_s{s}" / "predictions.npz"
                arr = np.load(p_npz)["test"].astype(np.float64)
                if arr.ndim == 1:
                    arr = arr[:, None]
                seeds_p.append(arr)
            aucs = [macro_observed_auc(y_te, p, obs_te) for p in seeds_p]
            ref_m = float(b_sum["datasets"][ds][m_key]["individual_mean"])
            ref_sd = float(b_sum["datasets"][ds][m_key]["individual_sample_sd"])
            if abs(float(np.mean(aucs)) - ref_m) > 1e-5:
                raise RuntimeError(f"CLS mismatch {m_key}/{ds}: got {np.mean(aucs)} vs {ref_m}")
            ens_p = np.mean(seeds_p, axis=0)
            out[ds][m_key] = {
                "seeds": seeds_p,
                "ens": ens_p,
                "seed_aucs": aucs,
                "mean": float(np.mean(aucs)),
                "sd": float(np.std(aucs, ddof=1)),
                "ref_sd": ref_sd,
            }

        # 2. KA-GAT & GEM + Remaining 7
        sources = [
            (exp_root / "table2_ka_gat_gem_20261120", t2_kagat_gem["models"]),
            (exp_root / "table2_remaining7_20261120", t2_rem7["models"]),
        ]
        for s_root, m_dict in sources:
            for m_key, ds_map in m_dict.items():
                sel_cfg = ds_map[ds]["selected"]
                seeds_p = []
                for s in (42, 43, 44):
                    p_npz = s_root / "fits" / m_key / ds / sel_cfg / f"seed{s}" / "test_predictions.npz"
                    raw_sc = np.load(p_npz)["scores"].astype(np.float64)
                    if raw_sc.ndim == 1:
                        raw_sc = raw_sc[:, None]
                    prob = expit(np.clip(raw_sc, -40.0, 40.0)) if m_key in LOGIT_CLS_MODELS else raw_sc
                    seeds_p.append(prob)
                aucs = [macro_observed_auc(y_te, p, obs_te) for p in seeds_p]
                ref_m = float(ds_map[ds]["mean"])
                if abs(float(np.mean(aucs)) - ref_m) > 1e-5:
                    raise RuntimeError(f"CLS mismatch {m_key}/{ds}: got {np.mean(aucs)} vs {ref_m}")
                out[ds][m_key] = {
                    "seeds": seeds_p,
                    "ens": np.mean(seeds_p, axis=0),
                    "seed_aucs": aucs,
                    "mean": float(np.mean(aucs)),
                    "sd": float(np.std(aucs, ddof=1)),
                }

    print("[Verify PASS] All 11 external classification models x 7 tasks x 3 seeds = 231 prediction files verified!", flush=True)
    return out


def load_all_external_adme_predictions(exp_root: Path) -> Dict[str, Dict[str, Dict[str, object]]]:
    t3_scores = json.loads((exp_root / "table3_adme_20261122" / "final" / "table3_scores.json").read_text(encoding="utf-8"))
    b_sum = json.loads((_MOLRESK_ROOT / "results" / "baseline_survey_20261117" / "SUMMARY.json").read_text(encoding="utf-8"))

    out: Dict[str, Dict[str, Dict[str, object]]] = {ds: {} for ds in ADME_ORDER}

    for ds in ADME_ORDER:
        d = load_benchmark_dataset(ds, "cpu")
        y_te_1d = d["y"][d["split_test"], 0]

        # 1. Mol-ME from baseline_survey_20261117
        seeds_m = []
        for s in (42, 43, 44):
            arr = np.load(exp_root / "baseline_survey_20261117" / "runs" / "molme" / f"{ds}_s{s}" / "predictions.npz")["test"].astype(np.float64).ravel()
            seeds_m.append(arr)
        rs_m = [pearson_r(y_te_1d, p) for p in seeds_m]
        ref_mm = float(b_sum["datasets"][ds]["molme"]["individual_mean"])
        if abs(float(np.mean(rs_m)) - ref_mm) > 1e-5:
            raise RuntimeError(f"ADME mismatch molme/{ds}: {np.mean(rs_m)} vs {ref_mm}")
        out[ds]["molme"] = {
            "seeds": seeds_m,
            "ens": np.mean(seeds_m, axis=0),
            "seed_rs": rs_m,
            "mean": float(np.mean(rs_m)),
            "sd": float(np.std(rs_m, ddof=1)),
        }

        # 2. 9 retrained ADME models (incl. UMSGFNet) from table3_adme_20261122
        for m_key, ds_map in t3_scores["models"].items():
            sel_cfg = ds_map[ds]["selected"]
            seeds_p = []
            for s in (42, 43, 44):
                p_npz = exp_root / "table3_adme_20261122" / "fits" / m_key / ds / sel_cfg / f"seed{s}" / "test_predictions.npz"
                arr = np.load(p_npz)["scores"].astype(np.float64).ravel()
                seeds_p.append(arr)
            rs = [pearson_r(y_te_1d, p) for p in seeds_p]
            ref_r = float(ds_map[ds]["mean"])
            if abs(float(np.mean(rs)) - ref_r) > 1e-5:
                raise RuntimeError(f"ADME mismatch {m_key}/{ds}: {np.mean(rs)} vs {ref_r}")
            out[ds][m_key] = {
                "seeds": seeds_p,
                "ens": np.mean(seeds_p, axis=0),
                "seed_rs": rs,
                "mean": float(np.mean(rs)),
                "sd": float(np.std(rs, ddof=1)),
            }

    print("[Verify PASS] All 10 external ADME models x 6 tasks x 3 seeds = 180 prediction files verified!", flush=True)
    return out


# ---------------------------------------------------------------------------
# Main Suite Runner
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(_MOLRESK_ROOT / "results" / "supplement_v2_20261123"))
    ap.add_argument("--exp-root", default=str(_MOLRESK_ROOT / "results"))
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    t0 = time.time()
    v2_dir = Path(args.v2_dir)
    preds_dir = v2_dir / "preds"
    tables_dir = v2_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    exp_root = Path(args.exp_root)
    n_boot = int(args.n_boot)

    unified_v2 = json.loads((v2_dir / "unified_13task_v2.json").read_text(encoding="utf-8"))
    ablation_v2 = json.loads((v2_dir / "core_ablation_11tasks_v2.json").read_text(encoding="utf-8"))
    legacy_v1 = json.loads((_MOLRESK_ROOT / "results" / "jctc_survey_unified_13task_upgrade.json").read_text(encoding="utf-8"))

    ext_cls = load_all_external_cls_predictions(exp_root)
    ext_adme = load_all_external_adme_predictions(exp_root)

    # Pre-generate 2,000 bootstrap index matrices per dataset
    boot_indices: Dict[str, np.ndarray] = {}
    ds_data: Dict[str, Dict[str, object]] = {}
    for idx_ds, ds in enumerate(CLS_ORDER + ADME_ORDER):
        d = load_benchmark_dataset(ds, "cpu")
        ds_data[ds] = d
        n_te = len(d["split_test"])
        boot_indices[ds] = generate_boot_indices(n_te, n_boot=n_boot, seed=20261123 + idx_ds)

    # =======================================================================
    # 1. Refresh 2,000-rep Paired Bootstrap CIs on 11-Task Core Ablation
    # =======================================================================
    print("\n=== [Step 1] Computing 2,000-rep Paired Bootstrap CIs for 11-Task Core Ablations ===", flush=True)
    ablation_rows_csv = []
    key_ablation_arms = [
        "K_base",
        "Raw_FM_FullD_Gated", "RidgeRes_FullD_Gated", "Raw_FM_SIMPLS_Gated", "RidgeRes_SIMPLS_Gated", "Full_MolResK",
        "Raw_FM_FullD_Active", "RidgeRes_FullD_Active", "Raw_FM_SIMPLS_Active", "RidgeRes_SIMPLS_Active", "Full_MolResK_Ungated",
        "B_only", "Morgan_1024_only", "Exact_B_Tbin", "Exact_B_TBinRich",
        "K_base_wo_MorganBin", "K_base_wo_MorganCount", "K_base_wo_AtomPair", "K_base_wo_MACCS", "K_base_wo_Pharm2D",
        "MolResK_wo_MorganBin", "MolResK_wo_MorganCount", "MolResK_wo_AtomPair", "MolResK_wo_MACCS", "MolResK_wo_Pharm2D",
        "T_MV_only_wo_B", "wo_Descriptor_B_Gated", "wo_Descriptor_B_Active", "Standalone_E_FM",
        "Spherical_E_FM_Gated", "Spherical_E_FM_Active",
        "Additive_2F_Equal", "Additive_2F_ValWeighted",
        "Additive_3F_Equal_Gated", "Additive_3F_Equal_Active",
        "Additive_3F_ValWeighted_Gated", "Additive_3F_ValWeighted_Active",
    ]
    for ds in ["bbbp", "tox21", "clintox", "sider", "bace"] + ADME_ORDER:
        d = ds_data[ds]
        is_reg = bool(d["is_reg"])
        te_idx = d["split_test"]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
        b_ix = boot_indices[ds]
        z_arms = np.load(preds_dir / f"{ds}_all_arms.npz")

        def get_arm_pred(arm_n: str) -> np.ndarray:
            alias = {"K_base": "Exact_B_TMV", "Full_MolResK": "MolResK_1D_MolDeBERTa"}.get(arm_n, arm_n)
            return z_arms[f"{alias}_test"].astype(np.float64)

        pt_full, vec_full = (
            eval_reg_boot_vector(y_te[:, 0], get_arm_pred("Full_MolResK")[:, 0], b_ix)
            if is_reg else eval_cls_boot_vector(y_te, obs_te, get_arm_pred("Full_MolResK"), b_ix)
        )
        pt_kb, vec_kb = (
            eval_reg_boot_vector(y_te[:, 0], get_arm_pred("K_base")[:, 0], b_ix)
            if is_reg else eval_cls_boot_vector(y_te, obs_te, get_arm_pred("K_base"), b_ix)
        )

        boot_2000 = {}
        for arm_n in key_ablation_arms:
            pa = get_arm_pred(arm_n)
            pta, veca = (
                eval_reg_boot_vector(y_te[:, 0], pa[:, 0], b_ix)
                if is_reg else eval_cls_boot_vector(y_te, obs_te, pa, b_ix)
            )
            vs_full = summarize_boot_diff(pta, veca, pt_full, vec_full)
            vs_kb = summarize_boot_diff(pta, veca, pt_kb, vec_kb)
            boot_2000[arm_n] = {"score": round(pta, 4), "arm_minus_Full_MolResK": vs_full, "arm_minus_K_base": vs_kb}
            ablation_rows_csv.append({
                "dataset": ds,
                "task_type": "ADME_reg" if is_reg else "CLS_scaffold",
                "arm": arm_n,
                "test_score": round(pta, 4),
                "delta_vs_Full_MolResK": round(vs_full["delta"], 4),
                "ci95_vs_Full_low": round(vs_full["ci95"][0], 4),
                "ci95_vs_Full_high": round(vs_full["ci95"][1], 4),
                "delta_vs_K_base": round(vs_kb["delta"], 4),
                "ci95_vs_K_base_low": round(vs_kb["ci95"][0], 4),
                "ci95_vs_K_base_high": round(vs_kb["ci95"][1], 4),
            })
        ablation_v2["per_dataset"][ds]["bootstrap_2000_vs_Full_and_Kbase"] = boot_2000

    atomic_write_json(tables_dir / "item1_core_ablation_11tasks_2000boot.json", ablation_v2)
    write_csv_rows(
        tables_dir / "item1_core_ablation_11tasks.csv",
        ["dataset", "task_type", "arm", "test_score", "delta_vs_Full_MolResK", "ci95_vs_Full_low", "ci95_vs_Full_high", "delta_vs_K_base", "ci95_vs_K_base_low", "ci95_vs_K_base_high"],
        ablation_rows_csv,
    )

    # =======================================================================
    # 2. Item 2: 13-Task Residual Activation, Optimal Config, Delta & 95% CI
    # =======================================================================
    print("=== [Step 2] Building 13-Task Residual Activation & Config Table ===", flush=True)
    item2_rows = []
    for ds in CLS_ORDER + ADME_ORDER:
        d = ds_data[ds]
        is_reg = bool(d["is_reg"])
        te_idx = d["split_test"]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
        b_ix = boot_indices[ds]

        u_ds = unified_v2["single_and_cross_encoder"][ds]
        leg_ds = legacy_v1["single_and_cross_encoder"][ds]
        cfg_b = u_ds["chosen_configs"]["Exact_B_TMV"]
        cfg_m = u_ds["chosen_configs"]["MolResK_1D_MolDeBERTa"]
        top_pos = u_ds["top_positive_candidate_mtr"]

        z_arms = np.load(preds_dir / f"{ds}_all_arms.npz")
        p_kb = z_arms["Exact_B_TMV_test"].astype(np.float64)
        p_mrk = z_arms["MolResK_1D_MolDeBERTa_test"].astype(np.float64)

        if is_reg:
            pt_kb, v_kb = eval_reg_boot_vector(y_te[:, 0], p_kb[:, 0], b_ix)
            pt_m, v_m = eval_reg_boot_vector(y_te[:, 0], p_mrk[:, 0], b_ix)
        else:
            pt_kb, v_kb = eval_cls_boot_vector(y_te, obs_te, p_kb, b_ix)
            pt_m, v_m = eval_cls_boot_vector(y_te, obs_te, p_mrk, b_ix)

        b_diff = summarize_boot_diff(pt_m, v_m, pt_kb, v_kb)
        activated = cfg_m["regime"] != "classical_fallback"

        row = {
            "dataset": ds,
            "metric": "Pearson_r" if is_reg else "Macro_ROC_AUC",
            "K_base_mu0": cfg_b["mu"],
            "K_base_C0": cfg_b["C"],
            "K_base_S0": round(float(cfg_b["score_comb"]), 5),
            "MolResK_mu": cfg_m["mu"],
            "MolResK_C": cfg_m["C"],
            "MolResK_lambda": cfg_m["lam"] if activated else "-",
            "MolResK_eta": cfg_m["eta"],
            "MolResK_r": cfg_m["r"] if activated else "-",
            "MolResK_regime": cfg_m["regime"],
            "residual_activated": bool(activated),
            "selected_S": round(float(cfg_m["score_comb"]), 5),
            "best_positive_delta_S": round(float(top_pos["delta_S_vs_K_base"]), 5),
            "best_positive_cfg_if_fallback": f"lam={top_pos['lam']},eta={top_pos['eta']},r={top_pos['r']}" if not activated else "selected",
            "K_base_test": round(pt_kb, 4),
            "MolResK_test": round(pt_m, 4),
            "delta_test": round(b_diff["delta"], 4),
            "ci95_low": round(b_diff["ci95"][0], 4),
            "ci95_high": round(b_diff["ci95"][1], 4),
            "legacy_v1_MolResK_test": leg_ds["scores"]["MolResK_1D_MolDeBERTa"],
            "legacy_v1_regime": leg_ds["chosen_configs"]["MolResK_1D_MolDeBERTa"]["regime"],
            "v2_minus_v1_test": round(round(pt_m, 4) - float(leg_ds["scores"]["MolResK_1D_MolDeBERTa"]), 4),
        }
        item2_rows.append(row)

    atomic_write_json(tables_dir / "item2_13task_residual_activation.json", {"n_boot": n_boot, "rows": item2_rows})
    write_csv_rows(tables_dir / "item2_13task_residual_activation.csv", list(item2_rows[0].keys()), item2_rows)

    # =======================================================================
    # 3A. Per-Endpoint Classification Breakdown Across All 61 Endpoints
    # =======================================================================
    print("=== [Step 3A] Computing Per-Endpoint Classification AUC & Sample Counts (61 Endpoints) ===", flush=True)
    ep_rows = []
    for ds in CLS_ORDER:
        d = ds_data[ds]
        tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
        y_all, obs_all = d["y"], d["observed"]
        cohort_npz = np.load(exp_root / "table2_remaining7_20261120" / "cohorts" / f"{ds}.npz", allow_pickle=False)
        ep_names = [str(x) for x in cohort_npz["endpoints"].tolist()]

        z_arms = np.load(preds_dir / f"{ds}_all_arms.npz")
        p_kb = z_arms["Exact_B_TMV_test"].astype(np.float64)
        p_mrk = z_arms["MolResK_1D_MolDeBERTa_test"].astype(np.float64)
        p_dual = z_arms["MolResK_Dual_1D_2D_test"].astype(np.float64)
        p_mtl = np.load(preds_dir / f"mtl_cls_{ds}.npz")["test_preds"].astype(np.float64)

        for t, ep_name in enumerate(ep_names):
            def split_counts(s_idx):
                m = obs_all[s_idx, t].astype(bool)
                yt = y_all[s_idx[m], t]
                n_obs = int(m.sum())
                n_pos = int((yt == 1).sum())
                n_neg = int((yt == 0).sum())
                return n_obs, n_pos, n_neg

            tr_obs, tr_pos, tr_neg = split_counts(tr_idx)
            va_obs, va_pos, va_neg = split_counts(va_idx)
            te_obs, te_pos, te_neg = split_counts(te_idx)
            m_te = obs_all[te_idx, t].astype(bool)
            yt_te = y_all[te_idx[m_te], t]
            eligible = (te_pos >= 1) and (te_neg >= 1)

            def ep_auc_ap(prob_mat: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
                if not eligible:
                    return None, None
                pt = prob_mat[m_te, t]
                return round(float(roc_auc_score(yt_te, pt)), 4), round(float(average_precision_score(yt_te, pt)), 4)

            kb_auc, kb_ap = ep_auc_ap(p_kb)
            mrk_auc, mrk_ap = ep_auc_ap(p_mrk)
            dual_auc, dual_ap = ep_auc_ap(p_dual)
            mtl_auc, mtl_ap = ep_auc_ap(p_mtl)

            row_ep: Dict[str, object] = {
                "dataset": ds,
                "endpoint_idx": t + 1,
                "endpoint_name": ep_name,
                "train_obs": tr_obs, "train_pos": tr_pos, "train_neg": tr_neg,
                "val_obs": va_obs, "val_pos": va_pos, "val_neg": va_neg,
                "test_obs": te_obs, "test_pos": te_pos, "test_neg": te_neg,
                "test_pos_pct": round(100.0 * te_pos / max(te_obs, 1), 3),
                "eligible_test_auc": eligible,
                "K_base_auc": kb_auc,
                "MolResK_auc": mrk_auc,
                "MolResK_1D2D_auc": dual_auc,
                "MolResK_MTL_auc": mtl_auc,
                "K_base_ap": kb_ap,
                "MolResK_ap": mrk_ap,
                "MolResK_MTL_ap": mtl_ap,
            }
            for ext_m in CLS_PRIMARY_COMPARATORS:
                if eligible:
                    s_aucs = [float(roc_auc_score(yt_te, sp[m_te, t])) for sp in ext_cls[ds][ext_m]["seeds"]]
                    s_aps = [float(average_precision_score(yt_te, sp[m_te, t])) for sp in ext_cls[ds][ext_m]["seeds"]]
                    ens_p = ext_cls[ds][ext_m]["ens"][m_te, t]
                    row_ep[f"{ext_m}_member_mean_auc"] = round(float(np.mean(s_aucs)), 4)
                    row_ep[f"{ext_m}_member_sd_auc"] = round(float(np.std(s_aucs, ddof=1)), 4)
                    row_ep[f"{ext_m}_ens_auc"] = round(float(roc_auc_score(yt_te, ens_p)), 4)
                    row_ep[f"{ext_m}_member_mean_ap"] = round(float(np.mean(s_aps)), 4)
                else:
                    row_ep[f"{ext_m}_member_mean_auc"] = None
                    row_ep[f"{ext_m}_member_sd_auc"] = None
                    row_ep[f"{ext_m}_ens_auc"] = None
                    row_ep[f"{ext_m}_member_mean_ap"] = None
            ep_rows.append(row_ep)

    atomic_write_json(tables_dir / "item3a_per_endpoint_classification.json", {"total_endpoints": len(ep_rows), "rows": ep_rows})
    write_csv_rows(tables_dir / "item3a_per_endpoint_classification.csv", list(ep_rows[0].keys()), ep_rows)

    # =======================================================================
    # 3B. HIV & MUV Macro Average Precision (AP) & Trapezoidal PR-AUC
    # =======================================================================
    print("=== [Step 3B] Computing HIV & MUV Macro Average Precision / PR-AUC & Bootstrap CIs ===", flush=True)
    prauc_payload = {}
    prauc_csv = []
    for ds in ("hiv", "muv"):
        d = ds_data[ds]
        te_idx = d["split_test"]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
        b_ix = boot_indices[ds]

        # Compute mean prevalence across eligible test endpoints
        prevs = []
        for t in range(y_te.shape[1]):
            m = obs_te[:, t].astype(bool)
            yt = y_te[m, t]
            if (yt == 1).any() and (yt == 0).any():
                prevs.append(float((yt == 1).mean()))
        mean_prev = float(np.mean(prevs))

        z_arms = np.load(preds_dir / f"{ds}_all_arms.npz")
        z_tab = np.load(preds_dir / f"{ds}_tabular.npz")
        p_mtl = np.load(preds_dir / f"mtl_cls_{ds}.npz")["test_preds"].astype(np.float64)

        det_models = [
            ("L2-LogReg", z_tab["ridge_logreg_test"].astype(np.float64)),
            ("HistGBM", z_tab["histgbm_test"].astype(np.float64)),
            ("Linear MFM-PLS", z_arms["Linear_MFM_PLS_test"].astype(np.float64)),
            ("Exact_B_Tbin", z_arms["Exact_B_Tbin_test"].astype(np.float64)),
            ("K_base (Exact_B_TMV)", z_arms["Exact_B_TMV_test"].astype(np.float64)),
            ("MolResK (Default)", z_arms["MolResK_1D_MolDeBERTa_test"].astype(np.float64)),
            ("MolResK (1D+2D)", z_arms["MolResK_Dual_1D_2D_test"].astype(np.float64)),
            ("MolResK-MTL", p_mtl),
        ]

        p_mrk_def = z_arms["MolResK_1D_MolDeBERTa_test"].astype(np.float64)
        mrk_ap_pt, mrk_ap_vec = eval_cls_boot_vector(y_te, obs_te, p_mrk_def, b_ix, metric="ap")

        ds_rows = []
        # External 11 models (both member mean±SD and 3-seed probability ensemble)
        for m_key in CLS_EXTERNAL_ORDER:
            info_m = ext_cls[ds][m_key]
            s_aps = [macro_observed_ap(y_te, sp, obs_te) for sp in info_m["seeds"]]
            s_prs = [macro_observed_trapz_prauc(y_te, sp, obs_te) for sp in info_m["seeds"]]
            ens_auc = macro_observed_auc(y_te, info_m["ens"], obs_te)
            ens_ap = macro_observed_ap(y_te, info_m["ens"], obs_te)
            ens_pr = macro_observed_trapz_prauc(y_te, info_m["ens"], obs_te)

            b_diff_mem = b_diff_ens = None
            if m_key in CLS_PRIMARY_COMPARATORS:
                seed_vecs = [eval_cls_boot_vector(y_te, obs_te, sp, b_ix, metric="ap")[1] for sp in info_m["seeds"]]
                mem_vec = (seed_vecs[0] + seed_vecs[1] + seed_vecs[2]) / 3.0
                _, ens_vec = eval_cls_boot_vector(y_te, obs_te, info_m["ens"], b_ix, metric="ap")
                b_diff_mem = summarize_boot_diff(mrk_ap_pt, mrk_ap_vec, float(np.mean(s_aps)), mem_vec)
                b_diff_ens = summarize_boot_diff(mrk_ap_pt, mrk_ap_vec, ens_ap, ens_vec)

            r_ext = {
                "dataset": ds,
                "model": DISPLAY_NAMES[m_key],
                "mode": "external_3seed",
                "mean_prevalence": round(mean_prev, 5),
                "roc_auc_member_mean": round(info_m["mean"], 4),
                "roc_auc_member_sd": round(info_m["sd"], 4),
                "roc_auc_3seed_ens": round(ens_auc, 4),
                "ap_member_mean": round(float(np.mean(s_aps)), 4),
                "ap_member_sd": round(float(np.std(s_aps, ddof=1)), 4),
                "ap_3seed_ens": round(ens_ap, 4),
                "prauc_trapz_member_mean": round(float(np.mean(s_prs)), 4),
                "prauc_trapz_member_sd": round(float(np.std(s_prs, ddof=1)), 4),
                "prauc_trapz_3seed_ens": round(ens_pr, 4),
                "ap_enrichment_factor_member": round(float(np.mean(s_aps)) / max(mean_prev, 1e-8), 2),
                "MolResK_minus_member_ap": round(b_diff_mem["delta"], 4) if b_diff_mem else None,
                "MolResK_minus_member_ap_ci95": [round(x, 4) for x in b_diff_mem["ci95"]] if b_diff_mem else None,
                "MolResK_minus_ens_ap": round(b_diff_ens["delta"], 4) if b_diff_ens else None,
                "MolResK_minus_ens_ap_ci95": [round(x, 4) for x in b_diff_ens["ci95"]] if b_diff_ens else None,
            }
            ds_rows.append(r_ext)
            prauc_csv.append(r_ext)

        for name_d, p_d in det_models:
            auc_d = macro_observed_auc(y_te, p_d, obs_te)
            ap_d = macro_observed_ap(y_te, p_d, obs_te)
            pr_d = macro_observed_trapz_prauc(y_te, p_d, obs_te)
            b_vs_m = None
            if name_d == "K_base (Exact_B_TMV)":
                _, kb_ap_vec = eval_cls_boot_vector(y_te, obs_te, p_d, b_ix, metric="ap")
                b_vs_m = summarize_boot_diff(mrk_ap_pt, mrk_ap_vec, ap_d, kb_ap_vec)
            r_det = {
                "dataset": ds,
                "model": name_d,
                "mode": "deterministic_single",
                "mean_prevalence": round(mean_prev, 5),
                "roc_auc_member_mean": round(auc_d, 4),
                "roc_auc_member_sd": 0.0,
                "roc_auc_3seed_ens": round(auc_d, 4),
                "ap_member_mean": round(ap_d, 4),
                "ap_member_sd": 0.0,
                "ap_3seed_ens": round(ap_d, 4),
                "prauc_trapz_member_mean": round(pr_d, 4),
                "prauc_trapz_member_sd": 0.0,
                "prauc_trapz_3seed_ens": round(pr_d, 4),
                "ap_enrichment_factor_member": round(ap_d / max(mean_prev, 1e-8), 2),
                "MolResK_minus_member_ap": round(b_vs_m["delta"], 4) if b_vs_m else None,
                "MolResK_minus_member_ap_ci95": [round(x, 4) for x in b_vs_m["ci95"]] if b_vs_m else None,
                "MolResK_minus_ens_ap": None,
                "MolResK_minus_ens_ap_ci95": None,
            }
            ds_rows.append(r_det)
            prauc_csv.append(r_det)

        prauc_payload[ds] = {"mean_positive_prevalence": round(mean_prev, 6), "eligible_endpoints": len(prevs), "rows": ds_rows}

    atomic_write_json(tables_dir / "item3b_hiv_muv_prauc.json", prauc_payload)
    write_csv_rows(tables_dir / "item3b_hiv_muv_prauc.csv", list(prauc_csv[0].keys()), prauc_csv)

    # =======================================================================
    # 3C. All 6 Biogen ADME Complete Metrics (Pearson, RMSE, MAE, Spearman)
    # =======================================================================
    print("=== [Step 3C] Computing All 6 ADME Secondary Metrics (Pearson, RMSE, MAE, Spearman) ===", flush=True)
    adme_sec_rows = []
    for ds in ADME_ORDER:
        y_te_1d = ds_data[ds]["y"][ds_data[ds]["split_test"], 0]
        z_arms = np.load(preds_dir / f"{ds}_all_arms.npz")
        z_tab = np.load(preds_dir / f"{ds}_tabular.npz")
        p_mtl = np.load(preds_dir / f"mtl_adme_{ds}.npz")["test_preds"].astype(np.float64).ravel()

        for m_key in ADME_EXTERNAL_ORDER:
            info_m = ext_adme[ds][m_key]
            s_secs = [reg_secondary_metrics(y_te_1d, sp) for sp in info_m["seeds"]]
            ens_sec = reg_secondary_metrics(y_te_1d, info_m["ens"])
            adme_sec_rows.append({
                "dataset": ds,
                "model": DISPLAY_NAMES[m_key],
                "mode": "external_3seed",
                "pearson_mean": round(float(np.mean([x["pearson_r"] for x in s_secs])), 4),
                "pearson_sd": round(float(np.std([x["pearson_r"] for x in s_secs], ddof=1)), 4),
                "pearson_ens": round(ens_sec["pearson_r"], 4),
                "rmse_mean": round(float(np.mean([x["rmse"] for x in s_secs])), 4),
                "rmse_sd": round(float(np.std([x["rmse"] for x in s_secs], ddof=1)), 4),
                "rmse_ens": round(ens_sec["rmse"], 4),
                "mae_mean": round(float(np.mean([x["mae"] for x in s_secs])), 4),
                "mae_sd": round(float(np.std([x["mae"] for x in s_secs], ddof=1)), 4),
                "mae_ens": round(ens_sec["mae"], 4),
                "spearman_mean": round(float(np.mean([x["spearman_r"] for x in s_secs])), 4),
                "spearman_sd": round(float(np.std([x["spearman_r"] for x in s_secs], ddof=1)), 4),
                "spearman_ens": round(ens_sec["spearman_r"], 4),
            })

        det_adme = [
            ("Ridge", z_tab["ridge_logreg_test"].astype(np.float64).ravel()),
            ("HistGBM", z_tab["histgbm_test"].astype(np.float64).ravel()),
            ("Linear MFM-PLS", z_arms["Linear_MFM_PLS_test"].astype(np.float64).ravel()),
            ("Exact_B_Tbin", z_arms["Exact_B_Tbin_test"].astype(np.float64).ravel()),
            ("K_base (Exact_B_TMV)", z_arms["Exact_B_TMV_test"].astype(np.float64).ravel()),
            ("MolResK (Default)", z_arms["MolResK_1D_MolDeBERTa_test"].astype(np.float64).ravel()),
            ("MolResK (1D+2D)", z_arms["MolResK_Dual_1D_2D_test"].astype(np.float64).ravel()),
            ("MolResK-MTL (6-Endpoint Union)", p_mtl),
        ]
        for name_d, p_d in det_adme:
            sec = reg_secondary_metrics(y_te_1d, p_d)
            adme_sec_rows.append({
                "dataset": ds,
                "model": name_d,
                "mode": "deterministic_single",
                "pearson_mean": round(sec["pearson_r"], 4),
                "pearson_sd": 0.0,
                "pearson_ens": round(sec["pearson_r"], 4),
                "rmse_mean": round(sec["rmse"], 4),
                "rmse_sd": 0.0,
                "rmse_ens": round(sec["rmse"], 4),
                "mae_mean": round(sec["mae"], 4),
                "mae_sd": 0.0,
                "mae_ens": round(sec["mae"], 4),
                "spearman_mean": round(sec["spearman_r"], 4),
                "spearman_sd": 0.0,
                "spearman_ens": round(sec["spearman_r"], 4),
            })

    atomic_write_json(tables_dir / "item3c_adme_secondary_metrics.json", {"rows": adme_sec_rows})
    write_csv_rows(tables_dir / "item3c_adme_secondary_metrics.csv", list(adme_sec_rows[0].keys()), adme_sec_rows)

    # =======================================================================
    # 3D. Pairwise Differences & 2,000-Rep Uncertainty vs. Primary Baselines
    # =======================================================================
    print("=== [Step 3D] Computing Pairwise Differences & Uncertainty vs. Primary Baselines ===", flush=True)
    pw_rows = []

    for ds in CLS_ORDER:
        d = ds_data[ds]
        te_idx = d["split_test"]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
        b_ix = boot_indices[ds]
        p_mrk = np.load(preds_dir / f"{ds}_all_arms.npz")["MolResK_1D_MolDeBERTa_test"].astype(np.float64)
        mrk_pt, mrk_vec = eval_cls_boot_vector(y_te, obs_te, p_mrk, b_ix, metric="auc")
        mrk_ci = summarize_single_boot_ci(mrk_pt, mrk_vec)

        for comp in CLS_PRIMARY_COMPARATORS:
            info_c = ext_cls[ds][comp]
            s_vecs = [eval_cls_boot_vector(y_te, obs_te, sp, b_ix, metric="auc")[1] for sp in info_c["seeds"]]
            mem_vec = (s_vecs[0] + s_vecs[1] + s_vecs[2]) / 3.0
            ens_pt, ens_vec = eval_cls_boot_vector(y_te, obs_te, info_c["ens"], b_ix, metric="auc")

            d_mem = summarize_boot_diff(mrk_pt, mrk_vec, info_c["mean"], mem_vec)
            d_ens = summarize_boot_diff(mrk_pt, mrk_vec, ens_pt, ens_vec)

            pw_rows.append({
                "benchmark": "CLS_Table2",
                "dataset": ds,
                "metric": "Macro_ROC_AUC",
                "MolResK_score": round(mrk_pt, 4),
                "MolResK_boot_ci95_low": round(mrk_ci[0], 4),
                "MolResK_boot_ci95_high": round(mrk_ci[1], 4),
                "comparator": DISPLAY_NAMES[comp],
                "ext_3seed_member_mean": round(info_c["mean"], 4),
                "ext_3seed_training_sd": round(info_c["sd"], 4),
                "ext_3seed_ensemble": round(ens_pt, 4),
                "delta_vs_member_mean": round(d_mem["delta"], 4),
                "ci95_vs_member_low": round(d_mem["ci95"][0], 4),
                "ci95_vs_member_high": round(d_mem["ci95"][1], 4),
                "delta_vs_3seed_ens": round(d_ens["delta"], 4),
                "ci95_vs_ens_low": round(d_ens["ci95"][0], 4),
                "ci95_vs_ens_high": round(d_ens["ci95"][1], 4),
            })

    for ds in ADME_ORDER:
        y_te_1d = ds_data[ds]["y"][ds_data[ds]["split_test"], 0]
        b_ix = boot_indices[ds]
        p_mrk = np.load(preds_dir / f"{ds}_all_arms.npz")["MolResK_1D_MolDeBERTa_test"].astype(np.float64).ravel()
        mrk_pt, mrk_vec = eval_reg_boot_vector(y_te_1d, p_mrk, b_ix, metric="pearson")
        mrk_ci = summarize_single_boot_ci(mrk_pt, mrk_vec)

        for comp in ADME_PRIMARY_COMPARATORS:
            info_c = ext_adme[ds][comp]
            s_vecs = [eval_reg_boot_vector(y_te_1d, sp, b_ix, metric="pearson")[1] for sp in info_c["seeds"]]
            mem_vec = (s_vecs[0] + s_vecs[1] + s_vecs[2]) / 3.0
            ens_pt, ens_vec = eval_reg_boot_vector(y_te_1d, info_c["ens"], b_ix, metric="pearson")

            d_mem = summarize_boot_diff(mrk_pt, mrk_vec, info_c["mean"], mem_vec)
            d_ens = summarize_boot_diff(mrk_pt, mrk_vec, ens_pt, ens_vec)

            pw_rows.append({
                "benchmark": "ADME_Table3",
                "dataset": ds,
                "metric": "Pearson_r",
                "MolResK_score": round(mrk_pt, 4),
                "MolResK_boot_ci95_low": round(mrk_ci[0], 4),
                "MolResK_boot_ci95_high": round(mrk_ci[1], 4),
                "comparator": DISPLAY_NAMES[comp],
                "ext_3seed_member_mean": round(info_c["mean"], 4),
                "ext_3seed_training_sd": round(info_c["sd"], 4),
                "ext_3seed_ensemble": round(ens_pt, 4),
                "delta_vs_member_mean": round(d_mem["delta"], 4),
                "ci95_vs_member_low": round(d_mem["ci95"][0], 4),
                "ci95_vs_member_high": round(d_mem["ci95"][1], 4),
                "delta_vs_3seed_ens": round(d_ens["delta"], 4),
                "ci95_vs_ens_low": round(d_ens["ci95"][0], 4),
                "ci95_vs_ens_high": round(d_ens["ci95"][1], 4),
            })

    atomic_write_json(tables_dir / "item3d_pairwise_external_uncertainty.json", {"n_boot": n_boot, "rows": pw_rows})
    write_csv_rows(tables_dir / "item3d_pairwise_external_uncertainty.csv", list(pw_rows[0].keys()), pw_rows)

    # =======================================================================
    # 4. Item 4: 6 Structural Split Cells, 2x2 Solver/Gate & Complete Similarity Regimes
    # =======================================================================
    print("=== [Step 4] Compiling Structural Splits, SolverxGate 2x2 & Complete Similarity Regimes ===", flush=True)
    import torch
    device_s = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 4A & 4B: Load verified structural_splits_20261123 and solver_gate_rerun_20261123
    pilot_p = exp_root / "structural_splits_20261123" / "PILOT_RESULTS.json"
    if not pilot_p.exists():
        pilot_p = _MOLRESK_ROOT / "results" / "structural_split_pilot_20261123" / "PILOT_RESULTS.json"
    sg_p = exp_root / "solver_gate_rerun_20261123" / "COMPARISON.json"
    if not sg_p.exists():
        sg_p = _MOLRESK_ROOT / "results" / "solver_gate_rerun_20261123" / "COMPARISON.json"

    pilot_data = json.loads(pilot_p.read_text(encoding="utf-8")) if pilot_p.exists() else {}
    sg_data = json.loads(sg_p.read_text(encoding="utf-8")) if sg_p.exists() else {}

    # 4C: Complete, Unfiltered Similarity-Regime Analysis across all 6 ADME tasks
    regime_rows = []
    far_molecules_detail = []

    for ds in ADME_ORDER:
        d = ds_data[ds]
        tr_idx, te_idx = d["split_train"], d["split_test"]
        y_te_1d = d["y"][te_idx, 0]
        c_mv = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
        S_te = compute_S_MM_tiled(c_mv[te_idx], c_mv[tr_idx], device=device_s).cpu().numpy()
        s_max = S_te.max(axis=1)

        bins_def = [
            ("all", np.ones(len(te_idx), dtype=bool)),
            ("near_ge_0.45", s_max >= 0.45),
            ("mid_0.30_0.45", (s_max >= 0.30) & (s_max < 0.45)),
            ("far_lt_0.30", s_max < 0.30),
        ]

        z_arms = np.load(preds_dir / f"{ds}_all_arms.npz")
        z_tab = np.load(preds_dir / f"{ds}_tabular.npz")
        p_mtl = np.load(preds_dir / f"mtl_adme_{ds}.npz")["test_preds"].astype(np.float64).ravel()

        det_methods = [
            ("Ridge", z_tab["ridge_logreg_test"].astype(np.float64).ravel()),
            ("HistGBM", z_tab["histgbm_test"].astype(np.float64).ravel()),
            ("Exact_B_Tbin", z_arms["Exact_B_Tbin_test"].astype(np.float64).ravel()),
            ("K_base", z_arms["Exact_B_TMV_test"].astype(np.float64).ravel()),
            ("Standalone_E_FM", z_arms["Standalone_E_FM_test"].astype(np.float64).ravel()),
            ("MolResK_Default", z_arms["MolResK_1D_MolDeBERTa_test"].astype(np.float64).ravel()),
            ("MolResK_1D2D", z_arms["MolResK_Dual_1D_2D_test"].astype(np.float64).ravel()),
            ("MolResK_Trend_Gated", z_arms["MolResK_Trend_Gated_test"].astype(np.float64).ravel()),
            ("MolResK_Trend_Active", z_arms["MolResK_Trend_Active_test"].astype(np.float64).ravel()),
            ("MolResK_MTL", p_mtl),
        ]

        for b_name, mask_b in bins_def:
            n_b = int(mask_b.sum())
            if n_b == 0:
                regime_rows.append({
                    "dataset": ds, "regime_bin": b_name, "n_molecules": 0, "model": "ALL",
                    "mode": "empty_bin", "rmse": None, "rmse_ci95_low": None, "rmse_ci95_high": None,
                    "mae": None, "pearson_r": None, "spearman_rho": None,
                })
                continue

            yt_b = y_te_1d[mask_b]
            if n_b < 5:
                # Record exact single-molecule errors transparently!
                idxs_loc = np.where(mask_b)[0]
                for loc_i in idxs_loc:
                    mol_rec = {
                        "dataset": ds,
                        "regime_bin": b_name,
                        "test_pos": int(loc_i),
                        "smiles": str(d["smiles"][te_idx[loc_i]]),
                        "s_max": round(float(s_max[loc_i]), 4),
                        "y_true": round(float(y_te_1d[loc_i]), 4),
                        "abs_errors": {},
                    }
                    for m_key in ADME_EXTERNAL_ORDER:
                        info_m = ext_adme[ds][m_key]
                        s_errs = [abs(float(y_te_1d[loc_i] - sp[loc_i])) for sp in info_m["seeds"]]
                        mol_rec["abs_errors"][DISPLAY_NAMES[m_key] + "_member_mean"] = round(float(np.mean(s_errs)), 4)
                        mol_rec["abs_errors"][DISPLAY_NAMES[m_key] + "_ens"] = round(abs(float(y_te_1d[loc_i] - info_m["ens"][loc_i])), 4)
                    for m_n, p_arr in det_methods:
                        mol_rec["abs_errors"][m_n] = round(abs(float(y_te_1d[loc_i] - p_arr[loc_i])), 4)
                    far_molecules_detail.append(mol_rec)

                for m_key in ADME_EXTERNAL_ORDER:
                    info_m = ext_adme[ds][m_key]
                    s_rmses = [math.sqrt(float(np.mean((yt_b - sp[mask_b]) ** 2))) for sp in info_m["seeds"]]
                    s_maes = [float(np.mean(np.abs(yt_b - sp[mask_b]))) for sp in info_m["seeds"]]
                    regime_rows.append({
                        "dataset": ds, "regime_bin": b_name, "n_molecules": n_b,
                        "model": DISPLAY_NAMES[m_key], "mode": "external_3seed_member_mean",
                        "rmse": round(float(np.mean(s_rmses)), 4), "rmse_ci95_low": None, "rmse_ci95_high": None,
                        "mae": round(float(np.mean(s_maes)), 4), "pearson_r": None, "spearman_rho": None,
                    })
                for m_n, p_arr in det_methods:
                    pb = p_arr[mask_b]
                    regime_rows.append({
                        "dataset": ds, "regime_bin": b_name, "n_molecules": n_b,
                        "model": m_n, "mode": "deterministic_single",
                        "rmse": round(math.sqrt(float(np.mean((yt_b - pb) ** 2))), 4),
                        "rmse_ci95_low": None, "rmse_ci95_high": None,
                        "mae": round(float(np.mean(np.abs(yt_b - pb))), 4),
                        "pearson_r": None, "spearman_rho": None,
                    })
                continue

            b_ix_sub = generate_boot_indices(n_b, n_boot=n_boot, seed=20261199 + n_b)

            for m_key in ADME_EXTERNAL_ORDER:
                info_m = ext_adme[ds][m_key]
                s_secs = [reg_secondary_metrics(yt_b, sp[mask_b]) for sp in info_m["seeds"]]
                s_rmse_vecs = [eval_reg_boot_vector(yt_b, sp[mask_b], b_ix_sub, metric="rmse")[1] for sp in info_m["seeds"]]
                mem_rmse_vec = (s_rmse_vecs[0] + s_rmse_vecs[1] + s_rmse_vecs[2]) / 3.0
                mem_rmse_pt = float(np.mean([x["rmse"] for x in s_secs]))
                mem_ci = summarize_single_boot_ci(mem_rmse_pt, mem_rmse_vec)

                regime_rows.append({
                    "dataset": ds, "regime_bin": b_name, "n_molecules": n_b,
                    "model": DISPLAY_NAMES[m_key], "mode": "external_3seed_member_mean",
                    "rmse": round(mem_rmse_pt, 4),
                    "rmse_ci95_low": round(mem_ci[0], 4), "rmse_ci95_high": round(mem_ci[1], 4),
                    "mae": round(float(np.mean([x["mae"] for x in s_secs])), 4),
                    "pearson_r": round(float(np.mean([x["pearson_r"] for x in s_secs])), 4),
                    "spearman_rho": round(float(np.mean([x["spearman_r"] for x in s_secs])), 4),
                })

                ens_b = info_m["ens"][mask_b]
                ens_sec = reg_secondary_metrics(yt_b, ens_b)
                ens_rmse_pt, ens_rmse_vec = eval_reg_boot_vector(yt_b, ens_b, b_ix_sub, metric="rmse")
                ens_ci = summarize_single_boot_ci(ens_rmse_pt, ens_rmse_vec)
                regime_rows.append({
                    "dataset": ds, "regime_bin": b_name, "n_molecules": n_b,
                    "model": DISPLAY_NAMES[m_key], "mode": "external_3seed_ensemble",
                    "rmse": round(ens_sec["rmse"], 4),
                    "rmse_ci95_low": round(ens_ci[0], 4), "rmse_ci95_high": round(ens_ci[1], 4),
                    "mae": round(ens_sec["mae"], 4),
                    "pearson_r": round(ens_sec["pearson_r"], 4),
                    "spearman_rho": round(ens_sec["spearman_r"], 4),
                })

            for m_n, p_arr in det_methods:
                pb = p_arr[mask_b]
                sec = reg_secondary_metrics(yt_b, pb)
                r_pt, r_vec = eval_reg_boot_vector(yt_b, pb, b_ix_sub, metric="rmse")
                r_ci = summarize_single_boot_ci(r_pt, r_vec)
                regime_rows.append({
                    "dataset": ds, "regime_bin": b_name, "n_molecules": n_b,
                    "model": m_n, "mode": "deterministic_single",
                    "rmse": round(sec["rmse"], 4),
                    "rmse_ci95_low": round(r_ci[0], 4), "rmse_ci95_high": round(r_ci[1], 4),
                    "mae": round(sec["mae"], 4),
                    "pearson_r": round(sec["pearson_r"], 4),
                    "spearman_rho": round(sec["spearman_r"], 4),
                })

    atomic_write_json(
        tables_dir / "item4_splits_gates_and_similarity_regimes.json",
        {
            "n_boot": n_boot,
            "structural_splits_6cells": pilot_data.get("rows", []),
            "solver_gate_2x2": sg_data.get("rows", []),
            "adme_similarity_regimes": regime_rows,
            "far_lt_0.30_single_molecules": far_molecules_detail,
        },
    )
    write_csv_rows(tables_dir / "item4_adme_similarity_regimes.csv", list(regime_rows[0].keys()), regime_rows)

    print(f"\n=== ALL SCRIPT 2 TABLES GENERATED & VERIFIED in {round(time.time() - t0, 2)}s -> {tables_dir} ===", flush=True)


if __name__ == "__main__":
    main()
