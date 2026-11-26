"""
Self-contained dataset loader for the unified JCTC 2026 Survey 13-task benchmark
(6 Biogen ADME temporal regression endpoints + 7 MoleculeNet scaffold classification tasks).

Reads directly from `<MolResK>/data/` (`processed/`, `raw/`, `splits/`, `cache/`)
with zero external path dependencies.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from molresk import bemis_murcko_scaffolds, canonicalize_smiles

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("MOLRESK_DATA_DIR", str(REPO_ROOT / "data")))
RAW_DIR = DATA_ROOT / "raw"
SPLITS_DIR = DATA_ROOT / "splits"
PROC_DIR = DATA_ROOT / "processed"
CACHE_DIR = Path(os.environ.get("MOLRESK_CACHE_DIR", str(DATA_ROOT / "cache")))

# Optional pretrained encoder root (used only if re-extracting embeddings from scratch)
ENCODER_ROOT = Path(os.environ.get("MOLRESK_ENCODER_ROOT", str(REPO_ROOT / "models")))

ADME_TASKS = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]
CLS_SMALL_TASKS = ["bace", "bbbp", "clintox", "sider", "tox21"]
CLS_LARGE_TASKS = ["hiv", "muv"]
ALL_13_SURVEY_TASKS = ADME_TASKS + CLS_SMALL_TASKS + CLS_LARGE_TASKS


def _load_cls_smiles(dataset: str, raw_ids: np.ndarray) -> np.ndarray:
    csv_path = RAW_DIR / f"{dataset}.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    key = [k for k in rows[0] if k.lower() == "smiles"][0]
    return np.asarray([canonicalize_smiles(rows[int(rid)][key]) for rid in raw_ids], dtype=object)


def _load_or_cache_smiles(dataset: str, raw_loader_fn) -> np.ndarray:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE_DIR / f"smiles_scaffolds_{dataset}.npz"
    if cache_p.exists():
        zc = np.load(cache_p, allow_pickle=True)
        return zc["smiles"].astype(object)
    smiles = raw_loader_fn()
    scaffs = bemis_murcko_scaffolds(smiles)
    np.savez_compressed(cache_p, smiles=smiles, scaffolds=scaffs)
    return smiles


def load_benchmark_dataset(dataset: str, device: torch.device | str = "cpu") -> Dict[str, object]:
    """Load one of the 13 JCTC Survey benchmark datasets from `<MolResK>/data/processed/<dataset>`."""
    dev = torch.device(device)
    ds_dir = PROC_DIR / dataset
    if not ds_dir.exists():
        raise FileNotFoundError(
            f"Processed dataset directory not found: {ds_dir}. "
            f"Run `python train_eval.py --stage prepare --datasets {dataset}` or verify `MOLRESK_DATA_DIR`."
        )

    z = np.load(ds_dir / "data.npz", allow_pickle=False)
    fp = np.load(ds_dir / "fingerprints.npy")
    w0 = torch.tensor(z["w0"].astype(np.float64), dtype=torch.float64, device=dev)
    gamma_val = float(z["gamma_override"]) if "gamma_override" in z.files else float("nan")
    gamma_override = None if np.isnan(gamma_val) else gamma_val

    is_reg = dataset.startswith("adme_")
    if is_reg:
        smiles = _load_or_cache_smiles(
            dataset, lambda: np.asarray([canonicalize_smiles(s) for s in z["canonical"]], dtype=object)
        )
        phys_raw = z["phys_raw"].astype(np.float64) if "phys_raw" in z.files else z["physical32"].astype(np.float64)
        return {
            "dataset": dataset,
            "is_reg": True,
            "large": False,
            "phys_raw": phys_raw,
            "fp": fp[:, :4290].astype(np.float32),
            "y": z["y"].astype(np.float64),
            "observed": z["observed"].astype(bool),
            "split_train": z["split_train"].astype(np.int64),
            "split_val": z["split_val"].astype(np.int64),
            "split_test": z["split_test"].astype(np.int64),
            "smiles": smiles,
            "w0": w0,
            "gamma_override": None,
        }

    smiles = _load_or_cache_smiles(dataset, lambda: _load_cls_smiles(dataset, z["ids"]))
    return {
        "dataset": dataset,
        "is_reg": False,
        "large": dataset in ("hiv", "muv"),
        "phys_raw": z["physical32"].astype(np.float64),
        "fp": fp[:, :4290].astype(np.float32),
        "y": z["y"].astype(np.float64),
        "observed": z["observed"].astype(bool),
        "split_train": z["split_train"].astype(np.int64),
        "split_val": z["split_val"].astype(np.int64),
        "split_test": z["split_test"].astype(np.int64),
        "smiles": smiles,
        "w0": w0,
        "gamma_override": gamma_override,
    }
