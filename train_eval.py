#!/usr/bin/env python3
"""
Unified Preparation, Training, Evaluation & Summary CLI for MolResK
===================================================================
Accompanies:
  "MolResK: Coupling Residualized Pretrained Representations with Multiview
   Kernels for Molecular Property Prediction" (J. Chem. Theory Comput.)

Supported Stages:
  1. `summary` (default):
     Print the manuscript benchmark tables (7 MoleculeNet scaffold-split
     classification benchmarks + 6 Biogen ADME chronological regression
     benchmarks + 30-split repeated scaffold tests) from `results/`.
  2. `prepare`:
     Build RDKit 210-D descriptors + 4290-D five-view structural features
     (`data/processed/`) and extract frozen pretrained embeddings
     (`data/cache/`) directly from the archived raw CSVs (`data/raw/`) and
     fixed canonical split indices (`data/splits/`).
  3. `fit_eval`:
     Fit and evaluate default `MolResK` (or `MolResK-MTL` via `--multitask`)
     under strict leak-free out-of-fold + validation model selection across
     selected benchmark datasets.
  4. `unified_13task` / `ablation` / `multisplit`:
     Run the full 13-task cross-encoder & multitask suite, 36-branch ablation
     suite, or 30-split repeated Bemis-Murcko scaffold benchmark.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

from benchmarks.dataset_io import (
    ADME_TASKS,
    ALL_13_SURVEY_TASKS,
    CACHE_DIR,
    CLS_LARGE_TASKS,
    CLS_SMALL_TASKS,
    load_benchmark_dataset,
)
from molresk import (
    MolResK,
    macro_observed_auc,
    pearson_r,
    reg_secondary_metrics,
)

RESULTS_DIR = ROOT / "results"
BENCH_DIR = ROOT / "benchmarks"

CLS_ORDER = ["bbbp", "tox21", "clintox", "sider", "bace", "hiv", "muv"]
REG_ORDER = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]


def print_manuscript_summary() -> None:
    """Print exact benchmark summary tables from `results/supplement_v2_20261123/`."""
    u_path = RESULTS_DIR / "supplement_v2_20261123" / "unified_13task_v2.json"
    tab_path = RESULTS_DIR / "supplement_v2_20261123" / "tabular_and_shrinkage_v2.json"
    m4_path = RESULTS_DIR / "supplement_v2_20261123" / "m4_multisplit_30_pure_scaffold_v2.json"
    base_path = RESULTS_DIR / "baseline_survey_20261117" / "FINAL_COMPARISON.json"

    if not u_path.exists():
        raise FileNotFoundError(f"Missing summary JSON: {u_path}")

    u = json.loads(u_path.read_text(encoding="utf-8"))
    tab = json.loads(tab_path.read_text(encoding="utf-8")) if tab_path.exists() else {}
    m4 = json.loads(m4_path.read_text(encoding="utf-8")) if m4_path.exists() else {}
    base = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {"rows": []}
    base_by_ds = {r["dataset"]: r for r in base.get("rows", [])}

    st = u["single_and_cross_encoder"]
    mtl_cls = u["mtl_cls_table4"]
    mtl_reg = u["mtl_adme_table5"]
    tab_13 = tab.get("tabular_13tasks", {})

    def fmt_row(label: str, vals: List[float]) -> str:
        mean_v = float(np.mean(vals))
        return f"| {label:42s} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | **{mean_v:.4f}** |"

    print("\n=== Table 2: MoleculeNet Scaffold-Split Classification (Observed Macro ROC-AUC ↑) ===")
    print("| Method                                     | " + " | ".join(f"{d:6s}" for d in CLS_ORDER) + " | 7-Task Mean |")
    print("|" + "-" * 44 + "|" + "|".join(["--------"] * 7) + "|-------------|")
    if all(d in base_by_ds for d in CLS_ORDER):
        print(fmt_row("UMSGFNet (3-seed single-member mean)", [base_by_ds[d]["umsg_individual_mean"] for d in CLS_ORDER]))
        print(fmt_row("Mol-ME (3-seed single-member mean)", [base_by_ds[d]["molme_individual_mean"] for d in CLS_ORDER]))
    if all(d in tab_13 for d in CLS_ORDER):
        print(fmt_row("L2-LogReg (Desc + 5-View FP + MFM)", [tab_13[d]["scores"]["Ridge_LogReg_Full"] for d in CLS_ORDER]))
        print(fmt_row("HistGBM (Desc + 5-View FP + MFM)", [tab_13[d]["scores"]["HistGBM_Compressed"] for d in CLS_ORDER]))
    print(fmt_row("Linear MFM-PLS", [st[d]["scores"]["Linear_MFM_PLS"] for d in CLS_ORDER]))
    print(fmt_row("Classical binary B * T_bin", [st[d]["scores"]["Exact_B_Tbin"] for d in CLS_ORDER]))
    print(fmt_row("Classical multiview K_base (eta=0)", [st[d]["scores"]["Exact_B_TMV"] for d in CLS_ORDER]))
    print(fmt_row("MolResK (Default, 1D MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in CLS_ORDER]))
    print(fmt_row("MolResK (1D DistilBERT-MLM)", [st[d]["scores"]["MolResK_1D_DistilBERT"] for d in CLS_ORDER]))
    print(fmt_row("MolResK (2D CheMeleon)", [st[d]["scores"]["MolResK_2D_CheMeleon"] for d in CLS_ORDER]))
    print(fmt_row("MolResK (1D + 2D Dual-Encoder)", [st[d]["scores"]["MolResK_Dual_1D_2D"] for d in CLS_ORDER]))
    print(fmt_row("MolResK-MTL (Nested OOF Coupled)", [mtl_cls[d]["scores"]["MolResK_MTL"] for d in CLS_ORDER]))

    print("\n=== Table 3: Biogen ADME Time-Split Regression (Pearson r ↑) ===")
    print("| Method                                     | " + " | ".join(f"{d.replace('adme_', ''):6s}" for d in REG_ORDER) + " | 6-Task Mean |")
    print("|" + "-" * 44 + "|" + "|".join(["--------"] * 6) + "|-------------|")
    if all(d in base_by_ds for d in REG_ORDER):
        print(fmt_row("UMSGFNet (3-seed single-member mean)", [base_by_ds[d]["umsg_individual_mean"] for d in REG_ORDER]))
        print(fmt_row("Mol-ME (3-seed single-member mean)", [base_by_ds[d]["molme_individual_mean"] for d in REG_ORDER]))
    if all(d in tab_13 for d in REG_ORDER):
        print(fmt_row("Ridge (Desc + 5-View FP + MFM)", [tab_13[d]["scores"]["Ridge_LogReg_Full"] for d in REG_ORDER]))
        print(fmt_row("HistGBM (Desc + 5-View FP + MFM)", [tab_13[d]["scores"]["HistGBM_Compressed"] for d in REG_ORDER]))
    print(fmt_row("Linear MFM-PLS", [st[d]["scores"]["Linear_MFM_PLS"] for d in REG_ORDER]))
    print(fmt_row("Classical binary B * T_bin", [st[d]["scores"]["Exact_B_Tbin"] for d in REG_ORDER]))
    print(fmt_row("Classical multiview K_base (eta=0)", [st[d]["scores"]["Exact_B_TMV"] for d in REG_ORDER]))
    print(fmt_row("MolResK (Default, 1D MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in REG_ORDER]))
    print(fmt_row("MolResK (1D DistilBERT-MLM)", [st[d]["scores"]["MolResK_1D_DistilBERT"] for d in REG_ORDER]))
    print(fmt_row("MolResK (2D CheMeleon)", [st[d]["scores"]["MolResK_2D_CheMeleon"] for d in REG_ORDER]))
    print(fmt_row("MolResK (1D + 2D Dual-Encoder)", [st[d]["scores"]["MolResK_Dual_1D_2D"] for d in REG_ORDER]))
    print(fmt_row("MolResK-MTL (6-Endpoint Time-Forward)", [mtl_reg[d]["scores"]["MolResK_MTL"] for d in REG_ORDER]))

    if "paired_wilcoxon_comparisons" in m4:
        w = m4["paired_wilcoxon_comparisons"]
        print("\n=== Table 4: 30 Repeated Bemis-Murcko Scaffold Splits (6 Datasets × 5 Independent Resplits) ===")
        for k, v in w.items():
            if isinstance(v, dict) and "mean_delta_30" in v:
                print(
                    f"  {k:30s}: mean delta = {v['mean_delta_30']:+.4f} "
                    f"(W/T/L = {v['wins_30']}/{v['ties_30']}/{v['losses_30']}), "
                    f"one-sided Wilcoxon p = {v.get('wilcoxon_p_one_sided_30', float('nan')):.2e}"
                )


def run_fit_eval(datasets: List[str], device_str: str, enable_multitask: bool = False) -> None:
    """Fit and evaluate MolResK under strict leak-free OOF + validation selection."""
    device = torch.device(device_str)
    print(f"=== MolResK Leak-Free Training & Evaluation (device={device}, multitask={enable_multitask}) ===", flush=True)
    for ds in datasets:
        t0 = time.time()
        is_reg = ds.startswith("adme_")
        d = load_benchmark_dataset(ds, device)
        tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
        emb_path = CACHE_DIR / f"moldeberta_mtr_{ds}.npz"
        if not emb_path.exists():
            raise FileNotFoundError(
                f"Cached embedding not found: {emb_path}. "
                f"Run `python train_eval.py --stage prepare --datasets {ds}` first."
            )
        u_mtr = np.load(emb_path)["u"].astype(np.float64)

        model = MolResK(
            is_regression=is_reg,
            ridge_scale=None,  # Default soft shrinkage grid lambda in {0.01, 0.1, 1, 10, 50}
            nystrom_landmarks=2048 if d["large"] else None,
            enable_multitask_coupling=enable_multitask,
            device=device,
        )
        model.fit(
            phys_all=d["phys_raw"],
            fp_all=d["fp"],
            u_all=u_mtr,
            smiles_all=d["smiles"],
            y_all=d["y"],
            obs_all=d["observed"],
            train_idx=tr_idx,
            val_idx=va_idx,
            w0=d["w0"],
            gamma_override=d["gamma_override"],
            temporal_split=is_reg,
        )
        pred_te = model.predict(
            phys_query=d["phys_raw"][te_idx],
            fp_query=d["fp"][te_idx],
            u_query=u_mtr[te_idx],
        )
        elapsed = round(time.time() - t0, 2)
        cfg = model.selected_config_
        if is_reg:
            y_te = d["y"][te_idx, 0]
            p_te = pred_te[:, 0]
            r_val = pearson_r(y_te, p_te)
            sec = reg_secondary_metrics(y_te, p_te)
            print(
                f"  [{ds:13s}] Test Pearson r = {r_val:.4f} | RMSE = {sec['rmse']:.4f} | MAE = {sec['mae']:.4f} | "
                f"Spearman = {sec['spearman_r']:.4f} | Selected: mu={cfg['mu']}, lam={cfg.get('lam')}, "
                f"eta={cfg['eta']}, r={cfg['r']}, C={cfg['C']} ({cfg['regime']}) [{elapsed}s]",
                flush=True,
            )
        else:
            y_te = d["y"][te_idx]
            obs_te = d["observed"][te_idx]
            auc_val = macro_observed_auc(y_te, pred_te, obs_te)
            print(
                f"  [{ds:13s}] Test Observed Macro ROC-AUC = {auc_val:.4f} | Selected: mu={cfg['mu']}, "
                f"lam={cfg.get('lam')}, eta={cfg['eta']}, r={cfg['r']}, C={cfg['C']}, "
                f"rho={cfg.get('rho', 0.0)} ({cfg['regime']}) [{elapsed}s]",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="MolResK Unified CLI (JCTC Manuscript Protocol)")
    ap.add_argument(
        "--stage",
        choices=["summary", "prepare", "fit_eval", "unified_13task", "ablation", "multisplit"],
        default="summary",
        help="Execution stage.",
    )
    ap.add_argument(
        "--suite",
        choices=["all", "cls", "reg"],
        default="all",
        help="Dataset suite ('cls' = 7 MoleculeNet classification, 'reg' = 6 Biogen ADME regression, 'all' = all 13).",
    )
    ap.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Explicit dataset names (e.g. --datasets bace adme_rppb). Overrides --suite.",
    )
    ap.add_argument(
        "--multitask",
        action="store_true",
        help="Enable leak-free out-of-fold Higham PSD multitask coupling (MolResK-MTL) in fit_eval.",
    )
    ap.add_argument(
        "--moldeberta-model",
        default="SaeedLab/MolDeBERTa-base-123M-mtr",
        help="Hugging Face model ID or local path for MolDeBERTa embeddings in `--stage prepare`.",
    )
    ap.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="In `--stage prepare`, extract only RDKit descriptors and 5-view fingerprints (`data/processed/`).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=4,
        help="CPU worker processes for RDKit feature extraction in `--stage prepare`.",
    )
    ap.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Compute device (default: cuda:0 if available else cpu).",
    )
    args = ap.parse_args()

    if args.datasets:
        target_datasets = args.datasets
    elif args.suite == "cls":
        target_datasets = CLS_SMALL_TASKS + CLS_LARGE_TASKS
    elif args.suite == "reg":
        target_datasets = ADME_TASKS
    else:
        target_datasets = ALL_13_SURVEY_TASKS

    if args.stage == "summary":
        print_manuscript_summary()
        return

    if args.stage == "prepare":
        cmd = [
            sys.executable,
            str(BENCH_DIR / "prepare_data.py"),
            "--datasets",
            *target_datasets,
            "--moldeberta-model",
            args.moldeberta_model,
            "--device",
            args.device,
            "--workers",
            str(args.workers),
        ]
        if args.skip_embeddings:
            cmd.append("--skip-embeddings")
        subprocess.run(cmd, check=True)
        return

    if args.stage == "fit_eval":
        run_fit_eval(target_datasets, args.device, enable_multitask=args.multitask)
        return

    script_map = {
        "unified_13task": "run_unified_13task_val_upgrade.py",
        "ablation": "run_v2_core_ablation_and_13tasks.py",
        "multisplit": "run_v2_strengthen_m4_and_overhead.py",
    }
    subprocess.run([sys.executable, str(BENCH_DIR / script_map[args.stage])], check=True)


if __name__ == "__main__":
    main()
