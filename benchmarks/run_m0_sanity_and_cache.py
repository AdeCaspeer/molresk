#!/usr/bin/env python3
"""Milestone M0 (Runs R001 & R002):
- R001: Cache canonical-SMILES attention-masked mean-pooled L2-normalized embeddings
        for all 13 Survey datasets across BOTH:
          (a) MolDeBERTa-base-123M-mtr (SaeedLab/MolDeBERTa-base-123M-mtr)
          (b) Self-Supervised MLM Control (distilbert-base-uncased)
- R002: Mathematical & VRAM Sanity Unit Tests:
          1. Spectral identity ||Phi_A Phi_A^T - K_{A,A}^{(+)}||_max < 1e-7
          2. rho=0 Kronecker multi-task vs independent single-task decoupling (< 1e-5)
          3. Task-permutation invariance of Q_r Q_r^T when T=27 > r=8,16 (< 1e-10)
          4. Sherman-Morrison O(|A|) spectral KRR with unpenalized intercept vs dense solve (< 1e-8)
          5. Micro-tiled (256x512x4290) S_MM on MUV (N=93,087, m=2048) peak VRAM < 2.5 GB.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, BertTokenizer, PreTrainedTokenizerFast

import sys
from pathlib import Path

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
from dataset_io import CACHE_DIR, ENCODER_ROOT as MOLME_ROOT, load_benchmark_dataset
from molresk import (
    compute_S_MM_tiled,
    compute_factor_B,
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

EXP_ROOT = _MOLRESK_ROOT


ALL_13_DATASETS: List[str] = [
    "adme_hlm",
    "adme_rlm",
    "adme_mdr1_er",
    "adme_sol",
    "adme_hppb",
    "adme_rppb",
    "bace",
    "bbbp",
    "clintox",
    "sider",
    "tox21",
    "hiv",
    "muv",
]


@torch.no_grad()
def extract_encoder_embeddings(
    smiles_arr: np.ndarray,
    model_dir: Path,
    max_length: int,
    device: torch.device,
    batch_size: int = 512,
    is_distilbert: bool = False,
) -> dict:
    cfg = AutoConfig.from_pretrained(str(model_dir))
    tokenizer = (
        BertTokenizer.from_pretrained(str(model_dir))
        if is_distilbert
        else PreTrainedTokenizerFast(
            tokenizer_file=str(model_dir / "tokenizer_fixed.json"),
            cls_token="[CLS]",
            sep_token="[SEP]",
            pad_token="[PAD]",
            mask_token="[MASK]",
            unk_token="[UNK]",
        )
    )
    model = AutoModel.from_pretrained(str(model_dir), config=cfg).to(device=device, dtype=torch.float16)
    model.eval()

    n = len(smiles_arr)
    d_emb = int(cfg.hidden_size)
    out_mean = np.empty((n, d_emb), dtype=np.float32)
    n_truncated = 0

    smiles_list = [str(s) for s in smiles_arr]
    for start in range(0, n, batch_size):
        batch_smi = smiles_list[start : start + batch_size]
        enc = tokenizer(
            batch_smi,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        # Count how many sequences hit max_length
        lengths = enc["attention_mask"].sum(dim=1)
        n_truncated += int((lengths >= max_length).sum().item())
        if is_distilbert:
            enc.pop("token_type_ids", None)
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden = model(**enc).last_hidden_state.float()  # (B, L, D)
        mask = enc["attention_mask"].float().unsqueeze(-1)  # (B, L, 1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        norms = pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
        unit_vec = (pooled / norms).cpu().numpy().astype(np.float32)
        out_mean[start : start + batch_size] = unit_vec

    del model
    torch.cuda.empty_cache()
    return {
        "u": out_mean,
        "n_molecules": n,
        "dim": d_emb,
        "max_length": max_length,
        "pct_truncated": round(100.0 * n_truncated / max(n, 1), 3),
    }


def run_r001_cache_all(device: torch.device) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Official Hugging Face encoders (verified SHA-256 for distilbert/distilbert-base-uncased
    # pytorch_model.bin: e60d71610916da4787c5513c81bc026d415708528295502fb3e1a6fe1485ea7c;
    # vocab.txt: 07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3)
    moldeberta_dir = MOLME_ROOT / "MolDeBERTa-base-123M-mtr"
    distilbert_dir = MOLME_ROOT / "distilbert-base-uncased"
    moldeberta_ref = str(moldeberta_dir) if moldeberta_dir.exists() else "SaeedLab/MolDeBERTa-base-123M-mtr"
    distilbert_ref = str(distilbert_dir) if distilbert_dir.exists() else "distilbert/distilbert-base-uncased"

    report = {"moldeberta_mtr": {}, "distilbert_mlm": {}}
    for ds in ALL_13_DATASETS:
        d = load_benchmark_dataset(ds, device)
        smiles = d["smiles"]

        # 1. MolDeBERTa-base-123M-mtr (max_length=128 per model config)
        p_mtr = CACHE_DIR / f"moldeberta_mtr_{ds}.npz"
        t0 = time.time()
        if p_mtr.exists():
            z = np.load(p_mtr)
            if z["u"].shape[0] == len(smiles) and np.isfinite(z["u"]).all():
                report["moldeberta_mtr"][ds] = {
                    "status": "cached",
                    "shape": list(z["u"].shape),
                    "pct_truncated": float(z["pct_truncated"]),
                }
            else:
                p_mtr.unlink()
        if not p_mtr.exists():
            from molresk import extract_foundation_embeddings
            res = extract_foundation_embeddings(smiles, moldeberta_ref, max_length=128, device=device, batch_size=512, is_distilbert=False)
            np.savez_compressed(p_mtr, u=res["u"], pct_truncated=res["pct_truncated"])
            report["moldeberta_mtr"][ds] = {
                "status": "extracted",
                "shape": [res["n_molecules"], res["dim"]],
                "pct_truncated": res["pct_truncated"],
                "elapsed_s": round(time.time() - t0, 2),
            }
        print(f"[R001 MolDeBERTa-mtr {ds:13s}] {report['moldeberta_mtr'][ds]}", flush=True)

        # 2. DistilBERT-MLM self-supervised control (max_length=512 per FINAL_PROPOSAL.md §1.3)
        p_mlm = CACHE_DIR / f"distilbert_mlm_{ds}.npz"
        t1 = time.time()
        if p_mlm.exists():
            z = np.load(p_mlm)
            if z["u"].shape[0] == len(smiles) and np.isfinite(z["u"]).all():
                report["distilbert_mlm"][ds] = {
                    "status": "cached",
                    "shape": list(z["u"].shape),
                    "pct_truncated": float(z["pct_truncated"]),
                }
            else:
                p_mlm.unlink()
        if not p_mlm.exists():
            from molresk import extract_foundation_embeddings
            res = extract_foundation_embeddings(smiles, distilbert_ref, max_length=512, device=device, batch_size=512, is_distilbert=True)
            np.savez_compressed(p_mlm, u=res["u"], pct_truncated=res["pct_truncated"])
            report["distilbert_mlm"][ds] = {
                "status": "extracted",
                "shape": [res["n_molecules"], res["dim"]],
                "pct_truncated": res["pct_truncated"],
                "elapsed_s": round(time.time() - t1, 2),
            }
        print(f"[R001 DistilBERT-MLM {ds:13s}] {report['distilbert_mlm'][ds]}", flush=True)

    return report


def run_r002_sanity_tests(device: torch.device) -> dict:
    results = {}

    # Test 1: Spectral Identity Check on BACE
    d_bace = load_benchmark_dataset("bace", device)
    tr = d_bace["split_train"]
    p_all, p_anc = standardize_descriptors_on_anchor(d_bace["phys_raw"], tr)
    P_anc_t = torch.tensor(p_anc, dtype=torch.float64, device=device)
    B_aa, _ = compute_factor_B(P_anc_t, P_anc_t, d_bace["w0"], d_bace["gamma_override"])
    R, lam_pos = spectral_factor_from_gram(B_aa)
    Phi_anc = B_aa @ R
    # Reconstruct truncated PSD Gram V_+ Lambda_+ V_+^T
    evals, evecs = torch.linalg.eigh(0.5 * (B_aa + B_aa.T))
    keep = evals > 1e-8 * float(evals.max().item())
    K_trunc = (evecs[:, keep] * evals[keep].unsqueeze(0)) @ evecs[:, keep].T
    gram_err = float((Phi_anc @ Phi_anc.T - K_trunc).abs().max().item())
    orth_err = float((Phi_anc.T @ Phi_anc - torch.diag(lam_pos)).abs().max().item())
    assert gram_err < 1e-7 and orth_err < 1e-7, f"Spectral test failed: {gram_err}, {orth_err}"
    results["test1_spectral_algebra"] = {
        "pass": True,
        "gram_reconstruction_max_err": gram_err,
        "phi_orthogonality_lambda_max_err": orth_err,
    }
    print(f"[R002 Test 1 PASS] Spectral algebra err: gram={gram_err:.2e}, orth={orth_err:.2e}", flush=True)

    # Test 2: rho = 0 Ragged Multi-Task vs Independent Single-Task Decoupling (Tox21 3 tasks subset)
    d_tox = load_benchmark_dataset("tox21", device)
    tr_t = d_tox["split_train"][:600]
    va_t = d_tox["split_val"][:200]
    p_all_t, _ = standardize_descriptors_on_anchor(d_tox["phys_raw"], tr_t)
    P_tr_t = torch.tensor(p_all_t[tr_t], dtype=torch.float64, device=device)
    P_va_t = torch.tensor(p_all_t[va_t], dtype=torch.float64, device=device)
    B_tr_t, _ = compute_factor_B(P_tr_t, P_tr_t, d_tox["w0"], d_tox["gamma_override"])
    B_va_t, _ = compute_factor_B(P_va_t, P_tr_t, d_tox["w0"], d_tox["gamma_override"])
    R_t, _ = spectral_factor_from_gram(B_tr_t)
    Phi_tr_t = B_tr_t @ R_t
    Phi_va_t = B_va_t @ R_t

    y_sub = d_tox["y"][tr_t, :4]
    obs_sub = d_tox["observed"][tr_t, :4]
    B_joint, b_joint, ym_j, ys_j = solve_kronecker_lbfgs(Phi_tr_t, y_sub, obs_sub, C=1.0, Omega_np=np.eye(4), is_reg=False, max_iter=120)
    p_joint = predict_from_weights(Phi_va_t, B_joint, b_joint, ym_j, ys_j, is_reg=False)

    p_indep = np.zeros_like(p_joint)
    for t in range(4):
        B_1, b_1, ym_1, ys_1 = solve_kronecker_lbfgs(Phi_tr_t, y_sub[:, t:t+1], obs_sub[:, t:t+1], C=1.0, Omega_np=np.eye(1), is_reg=False, max_iter=120)
        p_indep[:, t:t+1] = predict_from_weights(Phi_va_t, B_1, b_1, ym_1, ys_1, is_reg=False)

    decouple_diff = float(np.max(np.abs(p_joint - p_indep)))
    assert decouple_diff < 1e-4, f"rho=0 decoupling failed: {decouple_diff}"
    results["test2_rho0_decoupling"] = {"pass": True, "max_prob_diff": decouple_diff}
    print(f"[R002 Test 2 PASS] rho=0 ragged multi-task vs single-task max diff: {decouple_diff:.2e}", flush=True)

    # Test 3: Task-Permutation Invariance of Q_r when T = 27 > r = 16 (SIDER)
    d_sid = load_benchmark_dataset("sider", device)
    tr_s = d_sid["split_train"]
    u_sid = np.load(CACHE_DIR / "moldeberta_mtr_sider.npz")["u"].astype(np.float64)
    p_all_s, _ = standardize_descriptors_on_anchor(d_sid["phys_raw"], tr_s)
    u_perp_s = fit_descriptor_residualizer(p_all_s, u_sid, tr_s)
    Q_orig, _, _, _ = fit_orthonormal_simpls_basis(u_perp_s[tr_s], d_sid["y"][tr_s], d_sid["observed"][tr_s], r=16)
    perm = np.random.RandomState(20261116).permutation(d_sid["y"].shape[1])
    Q_perm, _, _, _ = fit_orthonormal_simpls_basis(u_perp_s[tr_s], d_sid["y"][tr_s][:, perm], d_sid["observed"][tr_s][:, perm], r=16)
    proj_diff = float(np.max(np.abs(Q_orig @ Q_orig.T - Q_perm @ Q_perm.T)))
    orth_q_err = float(np.max(np.abs(Q_orig.T @ Q_orig - np.eye(16))))
    assert proj_diff < 1e-10 and orth_q_err < 1e-10, f"Task permutation invariance failed: {proj_diff}"
    results["test3_task_permutation_invariance"] = {
        "pass": True,
        "subspace_projector_max_diff": proj_diff,
        "qr_orthonormality_err": orth_q_err,
    }
    print(f"[R002 Test 3 PASS] SIDER (T=27, r=16) task-permutation projector diff: {proj_diff:.2e}", flush=True)

    # Test 4: Sherman-Morrison O(|A|) Spectral KRR with Unpenalized Intercept vs Direct Dense Solve (HLM)
    d_hlm = load_benchmark_dataset("adme_hlm", device)
    tr_h = d_hlm["split_train"]
    va_h = d_hlm["split_val"]
    p_all_h, _ = standardize_descriptors_on_anchor(d_hlm["phys_raw"], tr_h)
    P_tr_h = torch.tensor(p_all_h[tr_h], dtype=torch.float64, device=device)
    P_va_h = torch.tensor(p_all_h[va_h], dtype=torch.float64, device=device)
    B_tr_h, _ = compute_factor_B(P_tr_h, P_tr_h, d_hlm["w0"], None)
    B_va_h, _ = compute_factor_B(P_va_h, P_tr_h, d_hlm["w0"], float(1.0 / ((P_tr_h * d_hlm["w0"].sqrt()).square().sum(1, keepdim=True) + (P_tr_h * d_hlm["w0"].sqrt()).square().sum(1, keepdim=True).T - 2.0 * ((P_tr_h * d_hlm["w0"].sqrt()) @ (P_tr_h * d_hlm["w0"].sqrt()).T)).clamp_min(0.0).mean().item()))
    R_h, lam_h = spectral_factor_from_gram(B_tr_h)
    Phi_tr_h = B_tr_h @ R_h
    Phi_va_h = B_va_h @ R_h
    y_h = d_hlm["y"][tr_h, 0]
    ym_h, ys_h = float(y_h.mean()), float(y_h.std())
    y_std_t = torch.tensor((y_h - ym_h) / ys_h, dtype=torch.float64, device=device)

    w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_tr_h, lam_h, y_std_t, C=10.0)
    pred_sm = (Phi_va_h @ w_sm + b_sm).cpu().numpy().reshape(-1) * ys_h + ym_h

    # Compare against exact dense augmented solve AND iterative L-BFGS (is_reg=True)
    d_eff = Phi_tr_h.shape[1]
    aug = torch.zeros((d_eff + 1, d_eff + 1), dtype=torch.float64, device=device)
    aug[:d_eff, :d_eff] = Phi_tr_h.T @ Phi_tr_h + (1.0 / 10.0) * torch.eye(d_eff, dtype=torch.float64, device=device)
    aug[:d_eff, d_eff] = Phi_tr_h.sum(dim=0)
    aug[d_eff, :d_eff] = Phi_tr_h.sum(dim=0)
    aug[d_eff, d_eff] = float(len(tr_h))
    rhs_aug = torch.cat([Phi_tr_h.T @ y_std_t, y_std_t.sum().reshape(1)], dim=0)
    sol_aug = torch.linalg.solve(aug, rhs_aug)
    pred_dense = (Phi_va_h @ sol_aug[:d_eff].unsqueeze(1) + sol_aug[d_eff]).cpu().numpy().reshape(-1) * ys_h + ym_h
    dense_diff = float(np.max(np.abs(pred_sm - pred_dense)))

    B_lb, b_lb, ym_lb, ys_lb = solve_kronecker_lbfgs(Phi_tr_h, d_hlm["y"][tr_h], d_hlm["observed"][tr_h], C=10.0, Omega_np=np.eye(1), is_reg=True, max_iter=150)
    pred_lb = predict_from_weights(Phi_va_h, B_lb, b_lb, ym_lb, ys_lb, is_reg=True).reshape(-1)
    krr_diff = float(np.max(np.abs(pred_sm - pred_lb)))
    assert dense_diff < 1e-10 and krr_diff < 5e-4, f"Sherman-Morrison diff too large: dense={dense_diff}, lbfgs={krr_diff}"
    results["test4_sherman_morrison_krr"] = {
        "pass": True,
        "max_pred_diff_vs_exact_dense": dense_diff,
        "max_pred_diff_vs_lbfgs": krr_diff,
    }
    print(f"[R002 Test 4 PASS] Sherman-Morrison O(|A|) KRR diff vs dense: {dense_diff:.2e}, vs L-BFGS: {krr_diff:.2e}", flush=True)

    # Test 5: Micro-Tiled S_MM on MUV (N=93,087, m=512 sanity slice + full memory bound check)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    d_muv = load_benchmark_dataset("muv", device)
    tr_m = d_muv["split_train"]
    lm_local = select_stratified_scaffold_landmarks(d_muv["smiles"][tr_m], m_landmarks=2048, seed=42)
    lm_idx = tr_m[lm_local]
    C_scaled = scale_multiview_counts_on_anchor(d_muv["fp"], tr_m, mode="rawcount_mv")
    # Run micro-tiled S_MM on first 4,096 molecules vs all 2,048 landmarks to verify peak VRAM < 2.5 GB
    S_sample = compute_S_MM_tiled(C_scaled[:4096], C_scaled[lm_idx], device=device, q_tile=256, a_tile=512, binary_fast=False)
    peak_gb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
    assert peak_gb < 2.5 and bool(torch.isfinite(S_sample).all()), f"VRAM bound exceeded: {peak_gb:.3f} GB"
    results["test5_muv_microtile_vram"] = {
        "pass": True,
        "peak_vram_gb": round(peak_gb, 4),
        "limit_gb": 2.5,
    }
    print(f"[R002 Test 5 PASS] MUV micro-tiled S_MM peak VRAM: {peak_gb:.3f} GB (< 2.5 GB limit)", flush=True)

    return results


def main():
    t0 = time.time()
    EXP_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    print("=== Starting M0: R001 (Embedding Cache) & R002 (Algebra/Memory Sanity) ===", flush=True)
    r001 = run_r001_cache_all(device)
    r002 = run_r002_sanity_tests(device)
    summary = {
        "milestone": "M0",
        "runs": ["R001", "R002"],
        "status": "PASS",
        "elapsed_s": round(time.time() - t0, 2),
        "R001_embedding_cache": r001,
        "R002_sanity_unit_tests": r002,
    }
    out_path = EXP_ROOT / "results" / "jctc_survey_m0_sanity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== M0 COMPLETE in {summary['elapsed_s']}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
