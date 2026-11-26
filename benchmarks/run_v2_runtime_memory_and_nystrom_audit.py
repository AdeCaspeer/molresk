#!/usr/bin/env python3
"""
Frozen-v2 Item 5 Suite: Nyström Landmark Archive Audit & End-to-End Overhead Profiler
=====================================================================================
1. Item 5A (`item5a_nystrom_landmark_audit.json`):
   Audits the provenance, solver version, landmark seed stability (`seeds 42..46` at
   `m=2048`), and landmark count sensitivity (`m in {1024, 2048, 4096}` at `seed 42`)
   on `HIV` and `MUV` in `jctc_survey_m1_m2_single_task.json`, cross-referenced against
   `unified_13task_v2.json`.
2. Item 5B (`item5b_computational_overhead.json` / `.csv`):
   Measures actual wall-clock latency, true process-tree peak CPU RAM (`Pss` across
   parent + all workers via `/proc/<pid>/smaps_rollup`, plus single-process `VmHWM`),
   and peak GPU VRAM (`max_memory_allocated` & `max_memory_reserved`) in fresh isolated
   subprocesses across 6 representative datasets (`bace`, `sider`, `adme_hlm`, `tox21`,
   `hiv`, `muv`) and 4 pipeline stages:
     - Stage 1a: RDKit 210 2D descriptors + 4,290D 5-view structural fingerprints from SMILES;
     - Stage 1b: Frozen `MolDeBERTa-mtr` GPU embedding extraction from SMILES;
     - Stage 2:  Inner OOF + validation hyperparameter selection;
     - Stage 3:  Final full-train model refit at selected configuration;
     - Stage 4:  Held-out `D_test` inference.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
if str(_MOLRESK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT / "benchmarks"))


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
# Process-Tree PSS & VmHWM Memory Sampler (Linux `/proc`)
# ---------------------------------------------------------------------------

def _read_pid_pss_kb(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1])
    except Exception:
        pass
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def _read_self_vmhwm_kb() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return 0


def _get_descendant_pids(root_pid: int) -> List[int]:
    pids = [root_pid]
    try:
        children_map: Dict[int, List[int]] = {}
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            p = int(entry)
            try:
                with open(f"/proc/{p}/stat", "r", encoding="utf-8") as f:
                    st = f.read()
                rparen = st.rfind(")")
                fields = st[rparen + 2 :].split()
                ppid = int(fields[1])
                children_map.setdefault(ppid, []).append(p)
            except Exception:
                continue
        stack = [root_pid]
        seen = {root_pid}
        while stack:
            cur = stack.pop()
            for ch in children_map.get(cur, []):
                if ch not in seen:
                    seen.add(ch)
                    pids.append(ch)
                    stack.append(ch)
    except Exception:
        pass
    return pids


class TreeMemoryMonitor:
    def __init__(self, interval_s: float = 0.08) -> None:
        self.interval_s = interval_s
        self.root_pid = os.getpid()
        self.peak_tree_pss_kb = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            pids = _get_descendant_pids(self.root_pid)
            total_kb = sum(_read_pid_pss_kb(p) for p in pids)
            if total_kb > self.peak_tree_pss_kb:
                self.peak_tree_pss_kb = total_kb
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "TreeMemoryMonitor":
        self.peak_tree_pss_kb = sum(_read_pid_pss_kb(p) for p in _get_descendant_pids(self.root_pid))
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        pids = _get_descendant_pids(self.root_pid)
        total_kb = sum(_read_pid_pss_kb(p) for p in pids)
        if total_kb > self.peak_tree_pss_kb:
            self.peak_tree_pss_kb = total_kb
        self._stop.set()
        self._thread.join(timeout=2.0)


def _rdkit_chunk_worker(smiles_chunk: List[str]):
    from molresk import extract_rdkit_descriptors_and_fingerprints
    res = extract_rdkit_descriptors_and_fingerprints(smiles_chunk)
    return res["phys_raw"], res["fp"]


def _reset_cuda_peak(dev) -> None:
    import torch
    if dev.type == "cuda":
        idx = 0 if dev.index is None else int(dev.index)
        torch.cuda.init()
        torch.cuda.set_device(idx)
        _tmp = torch.zeros(1, device=f"cuda:{idx}")
        del _tmp
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(idx)


def _read_cuda_peak_gb(dev) -> tuple[float, float]:
    import torch
    if dev.type != "cuda":
        return 0.0, 0.0
    idx = 0 if dev.index is None else int(dev.index)
    torch.cuda.synchronize(idx)
    return (
        torch.cuda.max_memory_allocated(idx) / (1024.0 ** 3),
        torch.cuda.max_memory_reserved(idx) / (1024.0 ** 3),
    )


# ---------------------------------------------------------------------------
# Subprocess Isolated Stage Worker (`--isolated-probe`)
# ---------------------------------------------------------------------------

def run_isolated_probe(ds: str, stage: str, v2_dir: Path, device_str: str, workers: int) -> Dict[str, object]:
    # Fork any worker pools BEFORE initializing CUDA
    from dataset_io import CACHE_DIR, ENCODER_ROOT, load_benchmark_dataset

    d_cpu = load_benchmark_dataset(ds, "cpu")
    smiles = [str(s) for s in d_cpu["smiles"]]
    n_total = len(smiles)
    n_tr, n_va, n_te = len(d_cpu["split_train"]), len(d_cpu["split_val"]), len(d_cpu["split_test"])

    if stage == "stage1a_rdkit_features":
        eff_w = workers if ds in ("hiv", "muv") else 1
        with TreeMemoryMonitor() as mon:
            t0 = time.perf_counter()
            if eff_w == 1:
                from molresk import extract_rdkit_descriptors_and_fingerprints
                res = extract_rdkit_descriptors_and_fingerprints(smiles)
                _ = res["phys_raw"].shape, res["fp"].shape
            else:
                ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context("spawn")
                chunk_sz = (n_total + eff_w - 1) // eff_w
                chunks = [smiles[i : i + chunk_sz] for i in range(0, n_total, chunk_sz)]
                with ctx.Pool(processes=eff_w) as pool:
                    parts = pool.map(_rdkit_chunk_worker, chunks)
                phys = np.concatenate([p[0] for p in parts], axis=0)
                fp = np.concatenate([p[1] for p in parts], axis=0)
                _ = phys.shape, fp.shape
            elapsed = time.perf_counter() - t0
        return {
            "dataset": ds, "stage": stage, "n_molecules": n_total, "cpu_workers": eff_w,
            "wall_s": round(elapsed, 3),
            "throughput_mol_per_s": round(n_total / max(elapsed, 1e-6), 1),
            "peak_tree_ram_gb": round(mon.peak_tree_pss_kb / (1024.0 ** 2), 3),
            "parent_vmhwm_gb": round(_read_self_vmhwm_kb() / (1024.0 ** 2), 3),
            "peak_gpu_alloc_gb": 0.0,
            "peak_gpu_reserved_gb": 0.0,
        }

    if stage == "stage1b_moldeberta_emb":
        import torch
        from molresk import extract_foundation_embeddings
        dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
        _reset_cuda_peak(dev)
        model_dir = Path(ENCODER_ROOT) / "MolDeBERTa-base-123M-mtr"
        with TreeMemoryMonitor() as mon:
            t0 = time.perf_counter()
            res = extract_foundation_embeddings(smiles, model_dir=model_dir, max_length=128, device=dev, batch_size=512, is_distilbert=False)
            gpu_alloc, gpu_resv = _read_cuda_peak_gb(dev)
            elapsed = time.perf_counter() - t0
        _ = res["u"].shape
        return {
            "dataset": ds, "stage": stage, "n_molecules": n_total, "cpu_workers": 1,
            "wall_s": round(elapsed, 3),
            "throughput_mol_per_s": round(n_total / max(elapsed, 1e-6), 1),
            "peak_tree_ram_gb": round(mon.peak_tree_pss_kb / (1024.0 ** 2), 3),
            "parent_vmhwm_gb": round(_read_self_vmhwm_kb() / (1024.0 ** 2), 3),
            "peak_gpu_alloc_gb": round(gpu_alloc, 3),
            "peak_gpu_reserved_gb": round(gpu_resv, 3),
        }

    if stage in ("stage3_final_fit", "stage4_test_inference"):
        import torch
        from molresk import (
            compute_S_MM_tiled,
            compute_factor_B,
            compute_factor_E_FM,
            fit_descriptor_residualizer,
            fit_orthonormal_simpls_basis,
            predict_from_weights,
            scale_multiview_counts_on_anchor,
            select_stratified_scaffold_landmarks,
            solve_kronecker_lbfgs,
            solve_spectral_krr_sherman_morrison,
            spectral_factor_from_gram,
            standardize_descriptors_on_anchor,
        )
        os.environ["OMP_NUM_THREADS"] = "8"
        torch.set_num_threads(8)

        u_v2 = json.loads((v2_dir / "unified_13task_v2.json").read_text(encoding="utf-8"))
        cfg = u_v2["single_and_cross_encoder"][ds]["chosen_configs"]["MolResK_1D_MolDeBERTa"]
        mu_h = float(cfg["mu"])
        c_h = float(cfg["C"])
        eta_h = float(cfg["eta"])
        r_h = -1 if cfg["r"] == "inf" else int(cfg["r"])
        lam_h = float(cfg.get("lam", 0.01))

        dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
        d = load_benchmark_dataset(ds, dev)
        is_reg = bool(d["is_reg"])
        is_large = bool(d["large"])
        tr_idx, te_idx = d["split_train"], d["split_test"]
        y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
        u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)

        _reset_cuda_peak(dev)

        with TreeMemoryMonitor() as mon_fit:
            t_fit0 = time.perf_counter()
            p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
            c_mv = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
            lm_idx = tr_idx[select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)] if is_large else tr_idx

            P_lm = torch.tensor(p_all[lm_idx], dtype=torch.float64, device=dev)
            B_mm, gamma_a = compute_factor_B(P_lm, P_lm, d["w0"], d["gamma_override"])
            S_mm = compute_S_MM_tiled(c_mv[lm_idx], c_mv[lm_idx], device=dev, binary_fast=False).to(device=dev, dtype=torch.float64)
            K_mm = B_mm if mu_h <= 0.0 else B_mm * torch.exp(-mu_h * (1.0 - S_mm))

            z_all, Z_lm = None, None
            if eta_h > 0.0:
                u_res = fit_descriptor_residualizer(p_all, u_mtr, tr_idx, ridge_scale=lam_h)
                if r_h == -1:
                    z_all = u_res
                else:
                    Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[tr_idx], y_tr, obs_tr, r=r_h)
                    z_all = u_res @ Q_r
                Z_lm = torch.tensor(z_all[lm_idx], dtype=torch.float64, device=dev)
                K_mm = K_mm * compute_factor_E_FM(Z_lm, Z_lm, eta_h)

            rel_tol = 1e-7 if is_large else 1e-8
            R_proj, lam_pos = spectral_factor_from_gram(K_mm, rel_tol=rel_tol)
            if not is_large:
                Phi_tr = K_mm @ R_proj
            else:
                R_32 = R_proj.float()
                chunks = []
                for i in range(0, len(tr_idx), 8192):
                    sl = tr_idx[i : i + 8192]
                    Pq = torch.tensor(p_all[sl], dtype=torch.float64, device=dev)
                    Bq, _ = compute_factor_B(Pq, P_lm, d["w0"], gamma_a)
                    kc = Bq.float()
                    if mu_h > 0.0:
                        Sq = compute_S_MM_tiled(c_mv[sl], c_mv[lm_idx], device=dev, binary_fast=False)
                        kc = kc * torch.exp(-mu_h * (1.0 - Sq))
                    if eta_h > 0.0 and z_all is not None:
                        Zq = torch.tensor(z_all[sl], dtype=torch.float64, device=dev)
                        kc = kc * compute_factor_E_FM(Zq, Z_lm, eta_h).float()
                    chunks.append((kc @ R_32).double().cpu())
                Phi_tr = torch.cat(chunks, dim=0)

            if is_reg and not is_large and y_tr.shape[1] == 1 and obs_tr.all():
                ym, ys = float(y_tr[:, 0].mean()), max(float(y_tr[:, 0].std()), 1e-8)
                y_std = torch.tensor((y_tr[:, 0] - ym) / ys, dtype=torch.float64, device=dev)
                w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_tr, lam_pos, y_std, C=c_h)
                head_state = ("krr", w_sm, b_sm, ym, ys)
            else:
                B_ef, b_vf, ymv, ysv = solve_kronecker_lbfgs(Phi_tr, y_tr, obs_tr, C=c_h, is_reg=is_reg, max_iter=1000)
                head_state = ("lbfgs", B_ef, b_vf, ymv, ysv)

            fit_gpu_alloc, fit_gpu_resv = _read_cuda_peak_gb(dev)
            fit_s = time.perf_counter() - t_fit0

        if stage == "stage3_final_fit":
            return {
                "dataset": ds, "stage": stage, "n_molecules": n_tr, "cpu_workers": 1,
                "wall_s": round(fit_s, 4),
                "throughput_mol_per_s": round(n_tr / max(fit_s, 1e-6), 1),
                "peak_tree_ram_gb": round(mon_fit.peak_tree_pss_kb / (1024.0 ** 2), 3),
                "parent_vmhwm_gb": round(_read_self_vmhwm_kb() / (1024.0 ** 2), 3),
                "peak_gpu_alloc_gb": round(fit_gpu_alloc, 3),
                "peak_gpu_reserved_gb": round(fit_gpu_resv, 3),
            }

        # Stage 4: Inference on D_test
        _reset_cuda_peak(dev)
        with TreeMemoryMonitor() as mon_inf:
            t_inf0 = time.perf_counter()
            # Apply fitted scalers & projection to te_idx
            Pq_te = torch.tensor(p_all[te_idx], dtype=torch.float64, device=dev)
            B_te, _ = compute_factor_B(Pq_te, P_lm, d["w0"], gamma_a)
            K_te = B_te
            if mu_h > 0.0:
                S_te = compute_S_MM_tiled(c_mv[te_idx], c_mv[lm_idx], device=dev, binary_fast=False).to(device=dev, dtype=torch.float64)
                K_te = K_te * torch.exp(-mu_h * (1.0 - S_te))
            if eta_h > 0.0 and z_all is not None:
                Z_te = torch.tensor(z_all[te_idx], dtype=torch.float64, device=dev)
                K_te = K_te * compute_factor_E_FM(Z_te, Z_lm, eta_h)
            Phi_te = K_te @ R_proj
            if head_state[0] == "krr":
                _, w_sm, b_sm, ym, ys = head_state
                pred_te = (Phi_te @ w_sm + b_sm).cpu().numpy() * ys + ym
            else:
                _, B_ef, b_vf, ymv, ysv = head_state
                pred_te = predict_from_weights(Phi_te.to(B_ef.device), B_ef, b_vf, ymv, ysv, is_reg=is_reg)
            inf_gpu_alloc, inf_gpu_resv = _read_cuda_peak_gb(dev)
            inf_s = time.perf_counter() - t_inf0
        _ = pred_te.shape
        return {
            "dataset": ds, "stage": stage, "n_molecules": n_te, "cpu_workers": 1,
            "wall_s": round(inf_s, 4),
            "ms_per_test_mol": round(1000.0 * inf_s / max(n_te, 1), 4),
            "throughput_mol_per_s": round(n_te / max(inf_s, 1e-6), 1),
            "peak_tree_ram_gb": round(mon_inf.peak_tree_pss_kb / (1024.0 ** 2), 3),
            "parent_vmhwm_gb": round(_read_self_vmhwm_kb() / (1024.0 ** 2), 3),
            "peak_gpu_alloc_gb": round(inf_gpu_alloc, 3),
            "peak_gpu_reserved_gb": round(inf_gpu_resv, 3),
        }

    if stage == "stage2_selection":
        # Measure single-encoder MolResK selection (`Exact_B_TMV` + 5-lambda `MolDeBERTa-mtr`)
        # using our parallel L-BFGS pool in a clean isolated process!
        import run_v2_core_ablation_and_13tasks as s1_mod
        if workers > 1:
            ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context("spawn")
            s1_mod._GLOBAL_POOL = ctx.Pool(processes=workers, initializer=s1_mod._lbfgs_worker_init, initargs=(6,))

        import torch
        from molresk import (
            C_GRID,
            DELTA_OOF,
            MU_GRID,
            build_forward_time_folds,
            build_scaffold_oof_folds,
            compute_S_MM_tiled,
            compute_factor_B,
            compute_factor_E_FM,
            compute_oof_and_val_score_cls,
            compute_oof_and_val_score_reg,
            fit_descriptor_residualizer,
            fit_orthonormal_simpls_basis,
            predict_from_weights,
            scale_multiview_counts_on_anchor,
            select_stratified_scaffold_landmarks,
            solve_spectral_krr_sherman_morrison,
            spectral_factor_from_gram,
            standardize_descriptors_on_anchor,
        )

        dev = torch.device(device_str if torch.cuda.is_available() else "cpu")
        _reset_cuda_peak(dev)

        try:
            with TreeMemoryMonitor() as mon_sel:
                t_sel0 = time.perf_counter()
                d = load_benchmark_dataset(ds, dev)
                is_reg = bool(d["is_reg"])
                is_large = bool(d["large"])
                tr_idx, va_idx = d["split_train"], d["split_val"]
                y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
                y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
                u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)

                if not is_large:
                    lam_sub_sel = s1_mod.LAMBDA_GRID
                    folds = build_forward_time_folds(len(tr_idx), 4) if is_reg else build_scaffold_oof_folds(d["smiles"][tr_idx], 5)
                    # Build minimal exact fold bundles (rawcount_mv + mtr lam_sub_sel only)
                    fbs = []
                    for f_tr, f_va in folds:
                        anc = tr_idx[f_tr]
                        ev_d = {"oof_val": tr_idx[f_va], "hold_val": va_idx}
                        p_a, _ = standardize_descriptors_on_anchor(d["phys_raw"], anc)
                        Pa_t = torch.tensor(p_a[anc], dtype=torch.float64, device=dev)
                        Ba, ga = compute_factor_B(Pa_t, Pa_t, d["w0"], d["gamma_override"])
                        Be = {k: compute_factor_B(torch.tensor(p_a[idx], dtype=torch.float64, device=dev), Pa_t, d["w0"], ga)[0] for k, idx in ev_d.items()}
                        cmv = scale_multiview_counts_on_anchor(d["fp"], anc, mode="rawcount_mv")
                        Sa = compute_S_MM_tiled(cmv[anc], cmv[anc], device=dev).to(device=dev, dtype=torch.float64)
                        Se = {k: compute_S_MM_tiled(cmv[idx], cmv[anc], device=dev).to(device=dev, dtype=torch.float64) for k, idx in ev_d.items()}
                        fmap = {}
                        for lam in lam_sub_sel:
                            ur = fit_descriptor_residualizer(p_a, u_mtr, anc, ridge_scale=lam)
                            for r in (8, 16, -1):
                                zr = ur if r == -1 else ur @ fit_orthonormal_simpls_basis(ur[anc], d["y"][anc], d["observed"][anc], r=r)[0]
                                fmap[(lam, r)] = (
                                    torch.tensor(zr[anc], dtype=torch.float64, device=dev),
                                    {k: torch.tensor(zr[idx], dtype=torch.float64, device=dev) for k, idx in ev_d.items()},
                                )
                        fbs.append({"anchor_idx": anc, "B_anc": Ba, "B_eval": Be, "Klin_anc": None, "Klin_eval": {}, "S_modes": {"rawcount_mv": (Sa, Se)}, "fm_spaces": {"mtr": fmap}})

                    def sc_fn(fo, fv):
                        return compute_oof_and_val_score_reg(folds, fo, fv, y_tr, y_va) if is_reg else compute_oof_and_val_score_cls(folds, fo, fv, y_tr, obs_tr, y_va, obs_va)

                    c_b1 = C_GRID if is_reg else (0.1, 1.0, 10.0, 100.0)
                    best_b = (-1e9, 0.0, c_b1[0], 0.0, 0.0)
                    for mu in MU_GRID:
                        fps = s1_mod.eval_bundles_across_c(fbs, d, c_b1, {"s_mode": "rawcount_mv", "mu": mu, "use_B": True, "use_T": (mu > 0.0)})
                        for C in c_b1:
                            sc, mo, mv = sc_fn([fp[C]["oof_val"] for fp in fps], [fp[C]["hold_val"] for fp in fps])
                            if sc > best_b[0] + 1e-12:
                                best_b = (sc, mu, C, mo, mv)
                    t_cls_exact_done = time.perf_counter() - t_sel0
                    s0, mu0, c0, oof0, val0 = best_b
                    mu_c = tuple(sorted(set([mu0, 0.5, 1.0]))) if is_reg else (tuple(sorted(set([mu0, 0.5]))) if d["y"].shape[1] <= 2 else (mu0,))
                    c_c = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, c0])))
                    t_fm_ex0 = time.perf_counter()
                    tbl = {}
                    for lam in lam_sub_sel:
                        for r in (8, 16, -1):
                            for eta in (0.05, 0.15, 0.3, 0.6):
                                bc = (-1e9, mu0, c0, 0.0, 0.0)
                                for mu in mu_c:
                                    fps = s1_mod.eval_bundles_across_c(fbs, d, c_c, {"s_mode": "rawcount_mv", "mu": mu, "enc_name": "mtr", "eta": eta, "r": r, "lam": lam})
                                    for C in c_c:
                                        sc, mo, mv = sc_fn([fp[C]["oof_val"] for fp in fps], [fp[C]["hold_val"] for fp in fps])
                                        if sc > bc[0] + 1e-12:
                                            bc = (sc, mu, C, mo, mv)
                                tbl[(lam, r, eta)] = bc
                    t_fm_exact_done = time.perf_counter() - t_fm_ex0
                    _ = s1_mod.select_from_grid_table(tbl, lam_sub_sel, (8, 16, -1), (0.05, 0.15, 0.3, 0.6), s0, mu0, c0, oof0, val0, DELTA_OOF, False)
                    n_cands_measured = len(MU_GRID) + len(tbl) * len(mu_c)
                    est_full_grid_s = round(t_cls_exact_done + (5.0 / len(lam_sub_sel)) * t_fm_exact_done, 2) if len(lam_sub_sel) < 5 else None
                else:
                    # Large Nyström (HIV / MUV): run full grid on HIV; on MUV measure exact classical + 1 lambda slice & scale
                    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
                    p_all_sh, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
                    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
                    lm_loc = select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)
                    lm_g = tr_idx[lm_loc]
                    P_lm = torch.tensor(p_all_sh[lm_g], dtype=torch.float64, device=dev)
                    B_mm, gamma_a = compute_factor_B(P_lm, P_lm, d["w0"], d["gamma_override"])

                    def get_Bs(idx_a):
                        outs = []
                        for i in range(0, len(idx_a), 4096):
                            Pq = torch.tensor(p_all_sh[idx_a[i : i + 4096]], dtype=torch.float64, device=dev)
                            outs.append(compute_factor_B(Pq, P_lm, d["w0"], gamma_a)[0].float().cpu())
                        return torch.cat(outs, dim=0)

                    B_tr_c = get_Bs(tr_idx)
                    B_va_g = get_Bs(va_idx).to(device=dev, dtype=torch.float64)
                    S_mm = compute_S_MM_tiled(c_mv_all[lm_g], c_mv_all[lm_g], device=dev).to(device=dev, dtype=torch.float64)
                    S_tr_c = compute_S_MM_tiled(c_mv_all[tr_idx], c_mv_all[lm_g], device=dev).cpu()
                    S_va_g = compute_S_MM_tiled(c_mv_all[va_idx], c_mv_all[lm_g], device=dev).to(device=dev, dtype=torch.float64)
                    fold_anc_p = [standardize_descriptors_on_anchor(d["phys_raw"], tr_idx[ft])[0] for ft, _ in folds]

                    def build_bpack(mu_v):
                        Bm = B_mm if mu_v <= 0 else B_mm * torch.exp(-mu_v * (1.0 - S_mm))
                        Bv = B_va_g if mu_v <= 0 else B_va_g * torch.exp(-mu_v * (1.0 - S_va_g))
                        cks = []
                        for i in range(0, len(tr_idx), 8192):
                            ie = min(i + 8192, len(tr_idx))
                            bc = B_tr_c[i:ie].to(device=dev, dtype=torch.float32)
                            if mu_v > 0:
                                bc = bc * torch.exp(-mu_v * (1.0 - S_tr_c[i:ie].to(device=dev, dtype=torch.float32)))
                            cks.append(bc.cpu())
                        return Bm, torch.cat(cks, dim=0), Bv

                    def score_fn_nys(bpk, clist, spec_opt):
                        Bm, Btc, Bv = bpk
                        z_folds = None
                        if spec_opt is not None:
                            lam_v, r_v, eta_v = spec_opt
                            z_folds = []
                            for ki, (ft, _) in enumerate(folds):
                                ag = tr_idx[ft]
                                ur = fit_descriptor_residualizer(fold_anc_p[ki], u_mtr, ag, ridge_scale=lam_v)
                                z_folds.append(ur if r_v == -1 else ur @ fit_orthonormal_simpls_basis(ur[ag], y_tr[ft], obs_tr[ft], r=r_v)[0])
                        f_phis = []
                        for ki, (ft, fv) in enumerate(folds):
                            in_a = np.isin(lm_loc, ft)
                            lpos = np.where(in_a)[0]
                            lt = torch.tensor(lpos, dtype=torch.long, device=dev)
                            lg = lm_g[lpos]
                            Kmk = Bm[lt][:, lt]
                            Kvk = Bv[:, lt]
                            z_tup = None
                            if z_folds is not None:
                                za = z_folds[ki]
                                zlk = torch.tensor(za[lg], dtype=torch.float64, device=dev)
                                zvk = torch.tensor(za[va_idx], dtype=torch.float64, device=dev)
                                Kmk = Kmk * compute_factor_E_FM(zlk, zlk, spec_opt[2])
                                Kvk = Kvk * compute_factor_E_FM(zvk, zlk, spec_opt[2])
                                z_tup = (za, zlk, spec_opt[2])
                            Rk, _ = spectral_factor_from_gram(Kmk, rel_tol=1e-7)
                            Rk32 = Rk.float()
                            Phv = (Kvk @ Rk).cpu()

                            def msub(sloc):
                                oc = []
                                for i in range(0, len(sloc), 8192):
                                    sl = sloc[i : i + 8192]
                                    kc = Btc[sl][:, lpos].to(device=dev, dtype=torch.float32)
                                    if z_tup is not None:
                                        zq = torch.tensor(z_tup[0][tr_idx[sl]], dtype=torch.float64, device=dev)
                                        kc = kc * compute_factor_E_FM(zq, z_tup[1], z_tup[2]).float()
                                    oc.append((kc @ Rk32).double().cpu())
                                return torch.cat(oc, dim=0)

                            f_phis.append((ft, msub(ft), msub(fv), Phv))
                        solved = s1_mod.solve_batch_lbfgs_parallel(
                            [(ki, pak, y_tr[ft], obs_tr[ft], clist, None, False) for ki, (ft, pak, _, _) in enumerate(f_phis)],
                            max_iter=1000,
                        )
                        best = (-1e9, clist[0])
                        for C in clist:
                            ol, vl = [], []
                            for ki, (_, _, pok, phk) in enumerate(f_phis):
                                Bk, bk, ymk, ysk = solved[(ki, float(C))]
                                ol.append(predict_from_weights(pok, Bk, bk, ymk, ysk, is_reg=False))
                                vl.append(predict_from_weights(phk, Bk, bk, ymk, ysk, is_reg=False))
                            sc, _, _ = compute_oof_and_val_score_cls(folds, ol, vl, y_tr, obs_tr, y_va, obs_va)
                            if sc > best[0]:
                                best = (sc, C)
                        return best

                    t_cls0 = time.perf_counter()
                    bpacks = {}
                    best_mu = (-1e9, 0.0)
                    for mu in MU_GRID:
                        bp = build_bpack(mu)
                        bpacks[mu] = bp
                        sc, _ = score_fn_nys(bp, (0.1, 1.0, 10.0, 100.0), None)
                        if sc > best_mu[0]:
                            best_mu = (sc, mu)
                    t_cls_done = time.perf_counter() - t_cls0
                    bp_win = bpacks[best_mu[1]]

                    lam_run = s1_mod.LAMBDA_GRID
                    t_fm0 = time.perf_counter()
                    for lam_v in lam_run:
                        for r_v in (8, 16, -1):
                            for eta_v in (0.15, 0.3):
                                _ = score_fn_nys(bp_win, (1.0, 10.0, 100.0), (lam_v, r_v, eta_v))
                    t_fm_done = time.perf_counter() - t_fm0
                    n_cands_measured = len(MU_GRID) + len(lam_run) * 6
                    est_full_grid_s = None

                sel_gpu_alloc, sel_gpu_resv = _read_cuda_peak_gb(dev)
                sel_s = time.perf_counter() - t_sel0
        finally:
            if s1_mod._GLOBAL_POOL is not None:
                s1_mod._GLOBAL_POOL.close()
                s1_mod._GLOBAL_POOL.join()

        return {
            "dataset": ds, "stage": stage, "n_molecules": n_tr, "cpu_workers": workers if not is_reg else 1,
            "candidates_measured": n_cands_measured,
            "wall_s": round(sel_s, 3),
            "full_5lambda_single_encoder_wall_s": round(sel_s, 3),
            "peak_tree_ram_gb": round(mon_sel.peak_tree_pss_kb / (1024.0 ** 2), 3),
            "parent_vmhwm_gb": round(_read_self_vmhwm_kb() / (1024.0 ** 2), 3),
            "peak_gpu_alloc_gb": round(sel_gpu_alloc, 3),
            "peak_gpu_reserved_gb": round(sel_gpu_resv, 3),
        }

    raise ValueError(f"Unknown stage: {stage}")


# ---------------------------------------------------------------------------
# Item 5A: Historical Nyström Landmark Archive Audit
# ---------------------------------------------------------------------------

def audit_nystrom_landmark_archive(v2_dir: Path) -> Dict[str, object]:
    m1_path = _MOLRESK_ROOT / "results" / "jctc_survey_m1_m2_single_task.json"
    m1 = json.loads(m1_path.read_text(encoding="utf-8"))
    u_v2 = json.loads((v2_dir / "unified_13task_v2.json").read_text(encoding="utf-8"))

    audit = {
        "source_file": "MolResK/results/jctc_survey_m1_m2_single_task.json",
        "source_script": "MolResK/benchmarks/run_m1_m2_single_task.py (lines 930-982)",
        "historical_protocol": {
            "landmark_sampling": "select_stratified_scaffold_landmarks (Bemis-Murcko scaffold proportional stratified sampling on D_train)",
            "landmark_seeds_tested_at_m2048": [42, 43, 44, 45, 46],
            "landmark_counts_tested_at_seed42": [1024, 2048, 4096],
            "ridge_residualization_lambda": 0.01,
            "solver_in_m1": "legacy PyTorch float32 Strong-Wolfe L-BFGS (max_iter=45 effective cap), fixed selected (mu_star, eta, r, C) from seed 42 refit on each landmark set",
        },
        "datasets": {},
    }

    for ds in ("hiv", "muv"):
        m1_ds = m1["cls_large_table4"][ds]
        v2_ds = u_v2["single_and_cross_encoder"][ds]
        audit["datasets"][ds] = {
            "m1_chosen_Exact_B_TMV": m1_ds["chosen_configs"]["Exact_B_TMV"],
            "v2_chosen_Exact_B_TMV": v2_ds["chosen_configs"]["Exact_B_TMV"],
            "m1_chosen_MolResK_lam001": m1_ds["chosen_configs"]["CoBGT_FM_MolDeBERTa_mtr"],
            "v2_chosen_MolResK_lam001": v2_ds["chosen_configs"]["MolResK_1D_MolDeBERTa_lam001"],
            "v2_chosen_MolResK_softlam": v2_ds["chosen_configs"]["MolResK_1D_MolDeBERTa"],
            "m1_seed42_vs_v2_seed42_scores": {
                "Exact_B_TMV_m1": m1_ds["scores"]["Exact_B_TMV"],
                "Exact_B_TMV_v2": v2_ds["scores"]["Exact_B_TMV"],
                "MolResK_lam001_m1": m1_ds["scores"]["CoBGT_FM_MolDeBERTa_mtr"],
                "MolResK_lam001_v2": v2_ds["scores"]["MolResK_1D_MolDeBERTa_lam001"],
                "MolResK_softlam_v2": v2_ds["scores"]["MolResK_1D_MolDeBERTa"],
            },
            "m1_nystrom_5seed_summary_m2048": m1_ds["nystrom_5seed_summary"],
            "m1_landmark_m_sensitivity_seed42": m1_ds["landmark_m_sensitivity_seed42"],
        }
    return audit


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(_MOLRESK_ROOT / "results" / "supplement_v2_20261123"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--isolated-probe", action="store_true")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--stage", default="")
    args = ap.parse_args()

    v2_dir = Path(args.v2_dir)
    if args.isolated_probe:
        res = run_isolated_probe(args.dataset, args.stage, v2_dir, args.device, args.workers)
        print("PROBE_JSON_RESULT:" + json.dumps(res), flush=True)
        return

    tables_dir = v2_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Item 5A] Auditing Historical Nyström Landmark Archive (HIV & MUV) ===", flush=True)
    nys_audit = audit_nystrom_landmark_archive(v2_dir)
    atomic_write_json(tables_dir / "item5a_nystrom_landmark_audit.json", nys_audit)

    print("\n=== [Item 5B] Running Isolated End-to-End Runtime & Peak RAM/VRAM Profiling ===", flush=True)
    target_datasets = ["bace", "sider", "adme_hlm", "tox21", "hiv", "muv"]
    stages = [
        "stage1a_rdkit_features",
        "stage1b_moldeberta_emb",
        "stage2_selection",
        "stage3_final_fit",
        "stage4_test_inference",
    ]

    out_json_path = tables_dir / "item5b_computational_overhead.json"
    existing = json.loads(out_json_path.read_text(encoding="utf-8")) if out_json_path.exists() else {"records": []}
    done_map = {(r["dataset"], r["stage"]): r for r in existing.get("records", [])}

    for ds in target_datasets:
        for stg in stages:
            if (ds, stg) in done_map:
                print(f"  [Skip Completed] {ds:10s} | {stg}", flush=True)
                continue
            t_sub = time.time()
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--isolated-probe",
                "--v2-dir", str(v2_dir),
                "--device", args.device,
                "--workers", str(args.workers),
                "--dataset", ds,
                "--stage", stg,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Probe failed ({ds}, {stg}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            rec = None
            for line in proc.stdout.splitlines():
                if line.startswith("PROBE_JSON_RESULT:"):
                    rec = json.loads(line.split("PROBE_JSON_RESULT:", 1)[1])
            if rec is None:
                raise RuntimeError(f"No PROBE_JSON_RESULT from ({ds}, {stg}):\n{proc.stdout}")
            done_map[(ds, stg)] = rec
            existing["records"] = list(done_map.values())
            atomic_write_json(out_json_path, existing)
            print(
                f"  [Measured {ds:10s} | {stg:23s}] wall={rec['wall_s']}s | "
                f"RAM(tree PSS)={rec['peak_tree_ram_gb']} GB | VRAM(alloc/resv)={rec['peak_gpu_alloc_gb']}/{rec['peak_gpu_reserved_gb']} GB "
                f"[{round(time.time()-t_sub, 1)}s]",
                flush=True,
            )

    # Build compact per-dataset summary table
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
        sel_full_s = s2["full_5lambda_single_encoder_wall_s"]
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

    existing["summary_by_dataset"] = summary_rows
    atomic_write_json(out_json_path, existing)
    write_csv_rows(tables_dir / "item5b_computational_overhead_summary.csv", list(summary_rows[0].keys()), summary_rows)
    print(f"\n=== ITEM 5 COMPLETE -> {tables_dir} ===", flush=True)


if __name__ == "__main__":
    main()
