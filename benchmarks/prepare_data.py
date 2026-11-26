#!/usr/bin/env python3
"""
Deterministic Dataset Feature & Frozen Embedding Preparation for MolResK
========================================================================
Reconstructs `<MolResK>/data/processed/<dataset>/` (`data.npz` + `fingerprints.npy`)
and `<MolResK>/data/cache/` directly from the archived raw CSVs (`data/raw/`)
and locked canonical split indices (`data/splits/`).
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from molresk import (
    bemis_murcko_scaffolds,
    extract_chemeleon_graph_embeddings,
    extract_foundation_embeddings,
    extract_rdkit_descriptors_and_fingerprints,
)

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
PROC_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"


def _resolve_columns(dataset: str, header: List[str]) -> Tuple[int, List[int]]:
    hdr_low = [h.strip().lower() for h in header]
    if dataset.startswith("adme_"):
        smi_col = hdr_low.index("canonical_smiles") if "canonical_smiles" in hdr_low else hdr_low.index("smiles")
        tgt_cols = [hdr_low.index("activity")]
    elif dataset in ("bace", "bbbp", "hiv"):
        smi_col = hdr_low.index("smiles")
        tgt_cols = [hdr_low.index("label")]
    elif dataset == "clintox":
        smi_col = hdr_low.index("smiles")
        tgt_cols = [header.index("FDA_APPROVED"), header.index("CT_TOX")]
    elif dataset == "sider":
        smi_col = hdr_low.index("smiles")
        tgt_cols = list(range(2, 29))
    elif dataset == "tox21":
        smi_col = hdr_low.index("smiles")
        tgt_cols = list(range(0, 12))
    elif dataset == "muv":
        smi_col = hdr_low.index("smiles")
        tgt_cols = list(range(0, 17))
    else:
        raise ValueError(f"Unknown benchmark dataset: {dataset!r}")
    return smi_col, tgt_cols


def _rdkit_chunk_worker(args: Tuple[List[str], List[str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    smiles_chunk, desc_names = args
    res = extract_rdkit_descriptors_and_fingerprints(smiles_chunk, descriptor_names=desc_names)
    return res["phys_raw"], res["fp"], res["canonical"]


def prepare_single_dataset(
    dataset: str,
    constants: Dict[str, object],
    n_workers: int = 4,
    force: bool = False,
) -> np.ndarray:
    """Build `data/processed/<dataset>/data.npz` and `fingerprints.npy`, returning canonical SMILES."""
    out_dir = PROC_DIR / dataset
    npz_path = out_dir / "data.npz"
    fp_path = out_dir / "fingerprints.npy"

    if npz_path.exists() and fp_path.exists() and not force:
        z = np.load(npz_path, allow_pickle=False)
        print(f"  [{dataset:13s}] Reusing existing processed features ({len(z['canonical'])} molecules).", flush=True)
        return z["canonical"].astype(object)

    t0 = time.time()
    split_info = json.loads((SPLITS_DIR / f"{dataset}_split.json").read_text(encoding="utf-8"))
    raw_ids = np.asarray(split_info["raw_ids"], dtype=np.int64)

    with open(RAW_DIR / f"{dataset}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    smi_col, tgt_cols = _resolve_columns(dataset, header)

    n = len(raw_ids)
    t_dim = len(tgt_cols)
    smiles_raw: List[str] = []
    y = np.zeros((n, t_dim), dtype=np.float64)
    raw_y = np.full((n, t_dim), np.nan, dtype=np.float64)
    observed = np.zeros((n, t_dim), dtype=bool)

    for i, rid in enumerate(raw_ids):
        row = body[int(rid)]
        smiles_raw.append(row[smi_col].strip())
        for j, c_idx in enumerate(tgt_cols):
            val_str = row[c_idx].strip() if c_idx < len(row) else ""
            if val_str != "":
                val = float(val_str)
                y[i, j] = val
                raw_y[i, j] = val
                observed[i, j] = True

    target_desc_names = [str(x) for x in constants["descriptor_names"]]
    if n_workers > 1 and n >= 512:
        step = (n + n_workers - 1) // n_workers
        chunks = [(smiles_raw[s : s + step], target_desc_names) for s in range(0, n, step)]
        with mp.Pool(processes=min(n_workers, len(chunks))) as pool:
            parts = pool.map(_rdkit_chunk_worker, chunks)
        phys_raw = np.concatenate([p[0] for p in parts], axis=0)
        fp = np.concatenate([p[1] for p in parts], axis=0)
        canonical = np.concatenate([p[2] for p in parts], axis=0)
    else:
        res = extract_rdkit_descriptors_and_fingerprints(smiles_raw, descriptor_names=target_desc_names)
        phys_raw, fp, canonical = res["phys_raw"], res["fp"], res["canonical"]

    w0 = np.asarray(constants["w0"], dtype=np.float64)
    desc_names = np.asarray(constants["descriptor_names"], dtype=str)
    ds_meta = constants["datasets"][dataset]
    gv = ds_meta["gamma_override"]
    gamma_override = np.float64(np.nan if gv is None else float(gv))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(fp_path, fp.astype(np.float32))
    np.savez_compressed(
        npz_path,
        ids=raw_ids,
        smiles=np.asarray(smiles_raw, dtype=str),
        canonical=np.asarray(canonical, dtype=str),
        phys_raw=phys_raw.astype(np.float32),
        physical32=phys_raw.astype(np.float32),
        descriptor_names=desc_names,
        y=y,
        observed=observed,
        raw_y=raw_y,
        split_train=np.asarray(split_info["split_train"], dtype=np.int64),
        split_val=np.asarray(split_info["split_val"], dtype=np.int64),
        split_test=np.asarray(split_info["split_test"], dtype=np.int64),
        w0=w0,
        gamma_override=gamma_override,
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    scaff_path = CACHE_DIR / f"smiles_scaffolds_{dataset}.npz"
    if not scaff_path.exists() or force:
        scaffs = bemis_murcko_scaffolds(canonical)
        np.savez_compressed(scaff_path, smiles=canonical.astype(object), scaffolds=scaffs)

    print(
        f"  [{dataset:13s}] Extracted 210-D descriptors & 4290-D 5-view fingerprints for {n} molecules [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return canonical.astype(object)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare MolResK processed RDKit features and pretrained embeddings.")
    ap.add_argument("--datasets", nargs="+", required=True, help="Dataset names to prepare.")
    ap.add_argument("--moldeberta-model", default="SaeedLab/MolDeBERTa-base-123M-mtr", help="HF repo ID or local path.")
    ap.add_argument("--distilbert-model", default=None, help="Optional HF repo ID or local path for DistilBERT-MLM.")
    ap.add_argument("--chemeleon-ckpt", default=None, help="Optional local path to chemeleon_mp.pt for 2D CheMeleon.")
    ap.add_argument("--skip-embeddings", action="store_true", help="Only compute RDKit descriptors & fingerprints.")
    ap.add_argument("--device", default="cpu", help="Torch device for pretrained encoder extraction.")
    ap.add_argument("--workers", type=int, default=4, help="CPU worker processes for RDKit extraction.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing cached files.")
    args = ap.parse_args()

    constants = json.loads((SPLITS_DIR / "kernel_constants.json").read_text(encoding="utf-8"))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        canonical = prepare_single_dataset(ds, constants, n_workers=max(1, args.workers), force=args.force)
        if args.skip_embeddings:
            continue

        mtr_out = CACHE_DIR / f"moldeberta_mtr_{ds}.npz"
        if not mtr_out.exists() or args.force:
            t0 = time.time()
            emb = extract_foundation_embeddings(
                canonical, model_dir=args.moldeberta_model, max_length=128, device=args.device, is_distilbert=False
            )
            np.savez_compressed(mtr_out, u=emb["u"])
            print(f"  [{ds:13s}] Cached MolDeBERTa embeddings {emb['u'].shape} [{time.time()-t0:.1f}s]", flush=True)

        if args.distilbert_model:
            mlm_out = CACHE_DIR / f"distilbert_mlm_{ds}.npz"
            if not mlm_out.exists() or args.force:
                t1 = time.time()
                emb_d = extract_foundation_embeddings(
                    canonical, model_dir=args.distilbert_model, max_length=512, device=args.device, is_distilbert=True
                )
                np.savez_compressed(mlm_out, u=emb_d["u"], pct_truncated=emb_d["pct_truncated"])
                print(f"  [{ds:13s}] Cached DistilBERT-MLM embeddings {emb_d['u'].shape} (max_length=512) [{time.time()-t1:.1f}s]", flush=True)

        if args.chemeleon_ckpt:
            che_out = CACHE_DIR / f"chemeleon_{ds}.npz"
            if not che_out.exists() or args.force:
                emb_c = extract_chemeleon_graph_embeddings(canonical, ckpt_path=args.chemeleon_ckpt)
                np.savez_compressed(che_out, u=emb_c["u"])


if __name__ == "__main__":
    main()
