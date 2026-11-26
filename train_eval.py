#!/usr/bin/env python3
"""
Unified Preparation, Training, Evaluation & Summary CLI for MolResK
===================================================================
Accompanies:
  "MolResK: Coupling Residualized Pretrained Representations with Multiview
   Kernels for Molecular Property Prediction" (J. Chem. Theory Comput.)

Supported Stages:
  1. `summary` (default):
     Print Main Text Tables 2, 3, 4, and 5 together with the Section 3.4
     cross-encoder & multitask summary directly from `results/`.
  2. `prepare`:
     Build RDKit 210-D descriptors + 4290-D five-view structural features
     (`data/processed/`) and extract frozen pretrained embeddings
     (`data/cache/`: MolDeBERTa max_length=128, DistilBERT max_length=512,
     2D CheMeleon) directly from `data/raw/` and `data/splits/`.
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
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
M4_ORDER = ["bace", "bbbp", "clintox", "sider", "adme_hppb", "adme_rppb"]


def _load_external_csv(csv_path: Path) -> Dict[Tuple[str, str], Tuple[float, float]]:
    out: Dict[Tuple[str, str], Tuple[float, float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["model"], row["dataset"])] = (float(row["mean"]), float(row["sd"]))
    return out


def _load_molme_umsg_csv(csv_path: Path) -> Dict[Tuple[str, str], Tuple[float, float]]:
    out: Dict[Tuple[str, str], Tuple[float, float]] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[(row["model"], row["dataset"])] = (
                float(row["individual_mean"]),
                float(row["individual_sample_sd"]),
            )
    return out


def print_manuscript_summary() -> None:
    """Print Main Text Tables 2, 3, 4, and 5 + Cross-Encoder/MTL summary from `results/`."""
    sup_dir = RESULTS_DIR / "supplement_v2_20261123"
    u = json.loads((sup_dir / "unified_13task_v2.json").read_text(encoding="utf-8"))
    tab = json.loads((sup_dir / "tabular_and_shrinkage_v2.json").read_text(encoding="utf-8"))
    m4 = json.loads((sup_dir / "m4_multisplit_30_pure_scaffold_v2.json").read_text(encoding="utf-8"))

    ext_cls: Dict[Tuple[str, str], Tuple[float, float]] = {}
    ext_cls.update(_load_external_csv(RESULTS_DIR / "table2_remaining7_20261120" / "table2_scores.csv"))
    ext_cls.update(_load_external_csv(RESULTS_DIR / "table2_ka_gat_gem_20261120" / "table2_scores.csv"))
    molme_umsg = _load_molme_umsg_csv(RESULTS_DIR / "baseline_survey_20261117" / "SCORES.csv")
    for m_key in ("umsg", "molme"):
        for d in CLS_ORDER:
            ext_cls[(m_key, d)] = molme_umsg[(m_key, d)]

    ext_reg = _load_external_csv(RESULTS_DIR / "table3_adme_20261122" / "table3_scores.csv")
    for d in REG_ORDER:
        ext_reg[("molme", d)] = molme_umsg[("molme", d)]

    st = u["single_and_cross_encoder"]
    mtl_cls = u["mtl_cls_table4"]
    mtl_reg = u["mtl_adme_table5"]
    tab_13 = tab["tabular_13tasks"]

    def fmt_ext(label: str, pairs: List[Tuple[float, float]]) -> str:
        mean_v = float(np.mean([p[0] for p in pairs]))
        cells = " | ".join(f"{m:.4f}±{s:.4f}" for m, s in pairs)
        return f"| {label:36s} | {cells} | **{mean_v:.4f}** |"

    def fmt_det(label: str, vals: List[float], width_cell: int = 13) -> str:
        mean_v = float(np.mean(vals))
        cells = " | ".join(f"{v:.4f}".rjust(width_cell) for v in vals)
        return f"| {label:36s} | {cells} | **{mean_v:.4f}** |"

    # --- Main Text Table 2 ---
    print("\n=== Table 2: MoleculeNet Classification Performance (Test Observed Macro ROC-AUC ↑) ===")
    print("| Method                               | " + " | ".join(f"{d.upper():>13s}" for d in CLS_ORDER) + " | 7-Task Mean |")
    print("|" + "-" * 38 + "|" + "|".join(["-" * 15] * 7) + "|-------------|")
    cls_ext_rows = [
        ("D-MPNN", "dmpnn"),
        ("AttentiveFP", "attentivefp"),
        ("PretrainGNN", "pretraingnn"),
        ("GEM", "gem"),
        ("MolCLR-GIN", "molclr_gin"),
        ("Uni-Mol v1", "unimol"),
        ("SMPT (Epoch 50)", "smpt"),
        ("KA-GCN", "ka_gcn"),
        ("KA-GAT", "ka_gat"),
        ("UMSGFNet", "umsg"),
        ("Mol-ME", "molme"),
    ]
    for disp, key in cls_ext_rows:
        print(fmt_ext(disp, [ext_cls[(key, d)] for d in CLS_ORDER]))
    print(fmt_det("MolResK (Default, MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in CLS_ORDER]))
    print(fmt_det("MolResK (1D+2D Dual-Encoder)", [st[d]["scores"]["MolResK_Dual_1D_2D"] for d in CLS_ORDER]))

    # --- Main Text Table 3 ---
    print("\n=== Table 3: Biogen ADME Time-Split Regression Performance (Test Pearson r ↑) ===")
    print("| Method                               | " + " | ".join(f"{d.replace('adme_', '').upper():>13s}" for d in REG_ORDER) + " | 6-Task Mean |")
    print("|" + "-" * 38 + "|" + "|".join(["-" * 15] * 6) + "|-------------|")
    reg_ext_rows = [
        ("AttentiveFP", "attentivefp"),
        ("PretrainGNN", "pretraingnn"),
        ("MolCLR-GCN", "molclr_gcn"),
        ("GraphMVP", "graphmvp"),
        ("Mol-GDL", "molgdl"),
        ("GraphKAN", "graphkan"),
        ("KA-GCN", "ka_gcn"),
        ("KA-GAT", "ka_gat"),
        ("UMSGFNet", "umsg"),
        ("Mol-ME", "molme"),
    ]
    for disp, key in reg_ext_rows:
        print(fmt_ext(disp, [ext_reg[(key, d)] for d in REG_ORDER]))
    print(fmt_det("MolResK (Default, MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in REG_ORDER]))
    print(fmt_det("MolResK (1D+2D Dual-Encoder)", [st[d]["scores"]["MolResK_Dual_1D_2D"] for d in REG_ORDER]))

    # --- Main Text Table 4 ---
    print("\n=== Table 4: Predictive Performance Across 30 Repeated Bemis-Murcko Scaffold Splits ===")
    print("| Method                               | " + " | ".join(f"{d:>13s}" for d in M4_ORDER) + " | 30-Split Mean |")
    print("|" + "-" * 38 + "|" + "|".join(["-" * 15] * 6) + "|---------------|")
    m4_rows = [
        ("Linear MFM-PLS (Pretrained Probe)", "Linear_MFM_PLS"),
        ("Ridge / L2-LogReg (Matched Full)", "Ridge_LogReg_Full"),
        ("HistGBM (Compressed Features)", "HistGBM_Compressed"),
        ("Classical Binary Kernel B * T_bin", "Exact_B_Tbin"),
        ("Classical Multiview K_base", "Exact_B_TMV"),
        ("MolResK (Default Single-Task)", "MolResK_SoftLam"),
        ("MolResK-MTL (Multitask)", "MolResK_MTL_SoftLam"),
    ]
    for disp, key in m4_rows:
        pairs = [
            (m4["datasets"][d]["summary_5split"][key]["mean"], m4["datasets"][d]["summary_5split"][key]["sd_sample"])
            for d in M4_ORDER
        ]
        mean_30 = float(m4["overall_30_means"][key])
        cells = " | ".join(f"{mv:.4f}±{sv:.4f}" for mv, sv in pairs)
        print(f"| {disp:36s} | {cells} | **{mean_30:.4f}**    |")

    # --- Main Text Table 5 ---
    print("\n=== Table 5: Feature-Matched Tabular Baselines and Classical Kernel Controls ===")
    print("[Top Panel: MoleculeNet Classification (ROC-AUC ↑)]")
    print("| Method                               | " + " | ".join(f"{d.upper():>7s}" for d in CLS_ORDER) + " | 7-Task Mean |")
    print("|" + "-" * 38 + "|" + "|".join(["-" * 9] * 7) + "|-------------|")
    print(fmt_det("L2-LogReg (Matched Full Features)", [tab_13[d]["scores"]["Ridge_LogReg_Full"] for d in CLS_ORDER], 7))
    print(fmt_det("HistGBM (Compressed Features)", [tab_13[d]["scores"]["HistGBM_Compressed"] for d in CLS_ORDER], 7))
    print(fmt_det("Linear MFM-PLS (Pretrained Probe)", [st[d]["scores"]["Linear_MFM_PLS"] for d in CLS_ORDER], 7))
    print(fmt_det("Classical Binary Kernel B * T_bin", [st[d]["scores"]["Exact_B_Tbin"] for d in CLS_ORDER], 7))
    print(fmt_det("Classical Multiview K_base (eta=0)", [st[d]["scores"]["Exact_B_TMV"] for d in CLS_ORDER], 7))
    print(fmt_det("MolResK (Default, MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in CLS_ORDER], 7))

    print("\n[Bottom Panel: Biogen ADME Regression (Pearson r ↑)]")
    print("| Method                               | " + " | ".join(f"{d.replace('adme_', '').upper():>7s}" for d in REG_ORDER) + " | 6-Task Mean |")
    print("|" + "-" * 38 + "|" + "|".join(["-" * 9] * 6) + "|-------------|")
    print(fmt_det("Ridge (Matched Full Features)", [tab_13[d]["scores"]["Ridge_LogReg_Full"] for d in REG_ORDER], 7))
    print(fmt_det("HistGBM (Compressed Features)", [tab_13[d]["scores"]["HistGBM_Compressed"] for d in REG_ORDER], 7))
    print(fmt_det("Linear MFM-PLS (Pretrained Probe)", [st[d]["scores"]["Linear_MFM_PLS"] for d in REG_ORDER], 7))
    print(fmt_det("Classical Binary Kernel B * T_bin", [st[d]["scores"]["Exact_B_Tbin"] for d in REG_ORDER], 7))
    print(fmt_det("Classical Multiview K_base (eta=0)", [st[d]["scores"]["Exact_B_TMV"] for d in REG_ORDER], 7))
    print(fmt_det("MolResK (Default, MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in REG_ORDER], 7))

    # --- Section 3.4 Cross-Encoder & Multitask Summary ---
    print("\n=== Section 3.4: Cross-Encoder & Multitask Extensions (CLS-7 & ADME-6) ===")
    for label, cls_vals, reg_vals in [
        ("MolResK (Default, 1D MolDeBERTa-mtr)", [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in CLS_ORDER], [st[d]["scores"]["MolResK_1D_MolDeBERTa"] for d in REG_ORDER]),
        ("MolResK (1D DistilBERT-MLM)", [st[d]["scores"]["MolResK_1D_DistilBERT"] for d in CLS_ORDER], [st[d]["scores"]["MolResK_1D_DistilBERT"] for d in REG_ORDER]),
        ("MolResK (2D CheMeleon)", [st[d]["scores"]["MolResK_2D_CheMeleon"] for d in CLS_ORDER], [st[d]["scores"]["MolResK_2D_CheMeleon"] for d in REG_ORDER]),
        ("MolResK (1D+2D Dual-Encoder)", [st[d]["scores"]["MolResK_Dual_1D_2D"] for d in CLS_ORDER], [st[d]["scores"]["MolResK_Dual_1D_2D"] for d in REG_ORDER]),
        ("MolResK-MTL (Out-of-Fold Coupled)", [mtl_cls[d]["scores"]["MolResK_MTL"] for d in CLS_ORDER], [mtl_reg[d]["scores"]["MolResK_MTL"] for d in REG_ORDER]),
    ]:
        print(f"  {label:38s}: CLS-7 Mean = {float(np.mean(cls_vals)):.4f} | ADME-6 Mean = {float(np.mean(reg_vals)):.4f}")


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
        help="Hugging Face model ID or local path for MolDeBERTa embeddings (max_length=128) in `--stage prepare`.",
    )
    ap.add_argument(
        "--distilbert-model",
        default=None,
        help="Optional Hugging Face model ID (e.g. distilbert-base-uncased) or local path for DistilBERT-MLM (max_length=512).",
    )
    ap.add_argument(
        "--chemeleon-ckpt",
        default=None,
        help="Optional local path to chemeleon_mp.pt for 2D CheMeleon embeddings.",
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
        if args.distilbert_model:
            cmd.extend(["--distilbert-model", args.distilbert_model])
        if args.chemeleon_ckpt:
            cmd.extend(["--chemeleon-ckpt", args.chemeleon_ckpt])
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
