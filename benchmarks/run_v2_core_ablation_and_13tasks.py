#!/usr/bin/env python3
"""
Frozen-v2 Unified Core Component Ablation (11 Tasks) & Full 13-Task Verification Suite
======================================================================================
Executes under the frozen `MolResK` v2 implementation (`float64` gradient-certified
SciPy L-BFGS-B + Newton-CG polish with `gradient_inf <= 1e-9` and `max_iter=1000`,
exact `float64` Schur-complement KRR for single-task complete regression, and
separated activation/dimension margins `delta_oof=1e-3, delta_dimension=0.0`):

  - Stage 0: Record SHA-256 manifest of `molresk/` & run unit test suite.
  - Stage 1: Exact Full-Spectrum Evaluation & Strict Validation-Selected Component
             Ablations across all 11 small/medium tasks (6 Biogen ADME + 5 MoleculeNet CLS),
             cleanly separating Ridge Residualization vs. SIMPLS Subspace (both gated
             and forced-active), Product vs. Validation-Weighted Additive MKL,
             Spherical vs. Dispersion-Scaled Euclidean E_FM, Descriptor-B removal,
             and 5-View Leave-One-Out (on both K_base and Full MolResK).
  - Stage 2: Stratified-Scaffold Nyström (m=2048) v2 Verification on HIV & MUV.
  - Stage 3: Leak-Free Multi-Task `MolResK-MTL` v2 Verification (7 CLS + 6 ADME Union).
  - Stage 4: Feature-Matched Tabular (`Ridge/L2-LogReg` & `HistGBM`), 11-Task Lambda
             Shrinkage Curves, and 30-Split Multi-Scaffold (`M4`) v2 Verification.

Saves all JSON artifacts and per-molecule `.npz` validation/test predictions under
`<MolResK>/results/supplement_v2_20261123/` without overwriting historical files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_MOLRESK_ROOT = Path(__file__).resolve().parents[1]
if str(_MOLRESK_ROOT) not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT))
if str(_MOLRESK_ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_MOLRESK_ROOT / "benchmarks"))

# ---------------------------------------------------------------------------
# Multiprocess Shared-Memory L-BFGS Worker Pool (Forked BEFORE CUDA Init!)
# ---------------------------------------------------------------------------

_GLOBAL_POOL = None


def _lbfgs_worker_init(omp_threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(omp_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(omp_threads)
    os.environ["MKL_NUM_THREADS"] = str(omp_threads)
    import torch
    torch.set_num_threads(omp_threads)


def _lbfgs_shm_task(args) -> Tuple[int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Worker task: attaches to zero-copy shared memory `Phi_anc`, invokes the
    exact unmodified `molresk.solve_kronecker_lbfgs` on CPU, and returns
    `(slot_id, C, B_eff_np, b_vec_np, ym_v, ys_v, diag)`.
    """
    slot_id, shm_name, shape, y_anc, obs_anc, C, Omega_np, is_reg, max_iter = args
    import torch
    from molresk import solve_kronecker_lbfgs

    shm = shared_memory.SharedMemory(name=shm_name)
    try:
        arr = np.ndarray(shape, dtype=np.float64, buffer=shm.buf)
        phi_cpu = torch.from_numpy(arr)
        B_eff, b_vec, ym_v, ys_v, diag = solve_kronecker_lbfgs(
            phi_cpu,
            y_anc,
            obs_anc,
            C=float(C),
            Omega_np=Omega_np,
            is_reg=bool(is_reg),
            max_iter=int(max_iter),
            return_diagnostics=True,
        )
        return (
            int(slot_id),
            float(C),
            B_eff.detach().cpu().numpy(),
            b_vec.detach().cpu().numpy(),
            ym_v,
            ys_v,
            {
                "converged": bool(diag["converged"]),
                "gradient_inf": float(diag["gradient_inf"]),
                "iterations": int(diag["iterations"]),
                "newton_polishing_steps": int(diag["newton_polishing_steps"]),
            },
        )
    finally:
        shm.close()


class SolverAuditTracker:
    def __init__(self) -> None:
        self.total_lbfgs_solves: int = 0
        self.max_gradient_inf: float = 0.0
        self.max_iterations: int = 0
        self.total_polishing_steps: int = 0
        self.all_converged: bool = True

    def record(self, diag: Dict[str, object]) -> None:
        self.total_lbfgs_solves += 1
        self.max_gradient_inf = max(self.max_gradient_inf, float(diag["gradient_inf"]))
        self.max_iterations = max(self.max_iterations, int(diag["iterations"]))
        self.total_polishing_steps += int(diag["newton_polishing_steps"])
        if not bool(diag["converged"]):
            self.all_converged = False

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_lbfgs_solves": self.total_lbfgs_solves,
            "all_converged": self.all_converged,
            "max_gradient_inf": self.max_gradient_inf,
            "max_iterations": self.max_iterations,
            "total_polishing_steps": self.total_polishing_steps,
        }


AUDIT_TRACKER = SolverAuditTracker()


def solve_batch_lbfgs_parallel(
    items: List[Tuple[int, "torch.Tensor", np.ndarray, np.ndarray, Tuple[float, ...], Optional[np.ndarray], bool]],
    max_iter: int = 1000,
) -> Dict[Tuple[int, float], Tuple["torch.Tensor", "torch.Tensor", np.ndarray, np.ndarray]]:
    """
    Solve multiple `(slot_id, Phi_anc, y_anc, obs_anc, C_list, Omega_np, is_reg)` groups.
    Uses shared memory when `_GLOBAL_POOL` is active and problem size warrants parallel dispatch;
    otherwise executes inline via `molresk.solve_kronecker_lbfgs`.
    """
    import torch
    from molresk import solve_kronecker_lbfgs

    total_jobs = sum(len(it[4]) for it in items)
    max_elems = max((it[1].shape[0] * it[1].shape[1] * it[2].shape[1] for it in items), default=0)
    out: Dict[Tuple[int, float], Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]] = {}

    if _GLOBAL_POOL is None or total_jobs <= 1 or max_elems < 150_000:
        for slot_id, Phi_anc, y_anc, obs_anc, C_list, Omega_np, is_reg in items:
            for C in C_list:
                B_e, b_v, ym_v, ys_v, diag = solve_kronecker_lbfgs(
                    Phi_anc, y_anc, obs_anc, C=float(C), Omega_np=Omega_np,
                    is_reg=is_reg, max_iter=max_iter, return_diagnostics=True,
                )
                AUDIT_TRACKER.record(diag)
                out[(int(slot_id), float(C))] = (B_e, b_v, ym_v, ys_v)
        return out

    shms: List[shared_memory.SharedMemory] = []
    dev_map: Dict[int, torch.device] = {}
    tasks = []
    try:
        for slot_id, Phi_anc, y_anc, obs_anc, C_list, Omega_np, is_reg in items:
            dev_map[int(slot_id)] = Phi_anc.device
            arr = np.ascontiguousarray(Phi_anc.detach().cpu().numpy(), dtype=np.float64)
            shm = shared_memory.SharedMemory(create=True, size=max(arr.nbytes, 8))
            shms.append(shm)
            buf_arr = np.ndarray(arr.shape, dtype=np.float64, buffer=shm.buf)
            buf_arr[:] = arr
            for C in C_list:
                tasks.append((int(slot_id), shm.name, arr.shape, y_anc, obs_anc, float(C), Omega_np, bool(is_reg), int(max_iter)))

        results = _GLOBAL_POOL.map(_lbfgs_shm_task, tasks, chunksize=1)
        for slot_id, C, B_np, b_np, ym_v, ys_v, diag in results:
            AUDIT_TRACKER.record(diag)
            dev = dev_map[slot_id]
            out[(slot_id, C)] = (
                torch.tensor(B_np, dtype=torch.float64, device=dev),
                torch.tensor(b_np, dtype=torch.float64, device=dev),
                ym_v,
                ys_v,
            )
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
    return out


# ---------------------------------------------------------------------------
# Constants & Grids
# ---------------------------------------------------------------------------

LAMBDA_GRID: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 50.0)
LAMBDA_WITH_RAW: Tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 50.0, math.inf)
DUAL_WEIGHT_GRID: Tuple[Tuple[float, float], ...] = (
    (0.5, 0.5),
    (0.7, 0.3),
    (0.3, 0.7),
    (1.0, 0.5),
    (0.5, 1.0),
)
ADD2_WEIGHT_GRID: Tuple[float, ...] = (0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0)
ADD3_SIMPLEX_GRID: Tuple[Tuple[float, float, float], ...] = (
    (0.5, 0.4, 0.1),
    (0.4, 0.5, 0.1),
    (0.6, 0.3, 0.1),
    (0.3, 0.6, 0.1),
    (0.4, 0.4, 0.2),
    (0.5, 0.3, 0.2),
    (0.3, 0.5, 0.2),
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.5, 0.2, 0.3),
    (0.2, 0.5, 0.3),
    (0.3, 0.3, 0.4),
    (0.2, 0.3, 0.5),
)
VIEW_NAMES: Tuple[str, ...] = ("MorganBin", "MorganCount", "AtomPair", "MACCS", "Pharm2D")


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Stage 0: Frozen Codebase Manifest & Unit Test Verification
# ---------------------------------------------------------------------------

def run_stage0_manifest_and_tests(out_dir: Path) -> Dict[str, object]:
    manifest_path = out_dir / "FROZEN_VERSION_MANIFEST.json"
    if manifest_path.exists():
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        if loaded.get("unit_tests_passed") is True:
            print("[Stage 0] Verified existing FROZEN_VERSION_MANIFEST.json", flush=True)
            return loaded

    print("=== [Stage 0] Auditing Frozen `molresk/` Source Hashes & Running Unit Tests ===", flush=True)
    pkg_dir = _MOLRESK_ROOT / "molresk"
    file_hashes = {
        p.name: sha256_file(p)
        for p in sorted(pkg_dir.glob("*.py"))
    }
    test_runner_code = """
import contextlib, importlib.util, re, sys, types, unittest
from pathlib import Path

if "pytest" not in sys.modules:
    @contextlib.contextmanager
    def _raises(exc_type, match=None):
        try:
            yield
        except exc_type as e:
            if match is not None and not re.search(match, str(e)):
                raise AssertionError(f"Expected {match!r} in {str(e)!r}")
            return
        raise AssertionError(f"Did not raise {exc_type}")
    sys.modules["pytest"] = types.SimpleNamespace(raises=_raises)

root = Path.cwd()
sys.path.insert(0, str(root))

# 1. Run test_molresk_invariants.py
spec1 = importlib.util.spec_from_file_location("t_inv", root / "tests" / "test_molresk_invariants.py")
m1 = importlib.util.module_from_spec(spec1)
spec1.loader.exec_module(m1)
for fn_name in [k for k in dir(m1) if k.startswith("test_") and callable(getattr(m1, k))]:
    getattr(m1, fn_name)()

# 2. Run test_nested_oof.py
suite = unittest.defaultTestLoader.discover(str(root / "tests"), pattern="test_nested_oof.py")
res = unittest.TextTestRunner(verbosity=2).run(suite)
assert res.wasSuccessful(), "test_nested_oof failed"

# 3. Run test_solver_and_separate_gates.py
spec3 = importlib.util.spec_from_file_location("t_sg", root / "tests" / "test_solver_and_separate_gates.py")
m3 = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(m3)
for fn_name in [k for k in dir(m3) if k.startswith("test_") and callable(getattr(m3, k))]:
    getattr(m3, fn_name)()
    print(f"[PASS] {fn_name}")
print("ALL 3 TEST SUITES PASSED!")
"""
    proc = subprocess.run(
        [sys.executable, "-c", test_runner_code],
        cwd=str(_MOLRESK_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Unit tests failed!\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    from molresk import DELTA_DIMENSION, DELTA_OOF
    manifest = {
        "frozen_version": "molresk_v2_float64_certified_separate_gate",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "delta_oof_activation": DELTA_OOF,
        "delta_dimension": DELTA_DIMENSION,
        "solver": {
            "classification_and_mtl": "scipy-L-BFGS-B float64 + matrix-free Newton-CG polish (grad_inf <= 1e-9, max_iter=1000)",
            "single_task_complete_regression": "exact float64 Schur-complement Sherman-Morrison KRR",
        },
        "molresk_file_sha256": file_hashes,
        "unit_tests_passed": True,
        "test_stdout_tail": proc.stdout.strip().splitlines()[-12:],
    }
    atomic_write_json(manifest_path, manifest)
    print(f"[Stage 0 PASS] {len(file_hashes)} source files hashed; all unit tests passed.", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Stage 1 Helpers: Exact Anchor Bundle & Parallel Fold Evaluator
# ---------------------------------------------------------------------------

def scale_multiview_subset_on_anchor(fp_all: np.ndarray, anchor_idx: np.ndarray, drop_block: Optional[int] = None, morgan1024_only: bool = False) -> np.ndarray:
    from molresk import FP_BLOCKS
    if morgan1024_only:
        return (fp_all[:, 0:1024] > 0).astype(np.float32)
    parts = []
    for idx, (a, b) in enumerate(FP_BLOCKS):
        if drop_block is not None and idx == drop_block:
            continue
        blk = np.clip(fp_all[:, a:b].astype(np.float32), 0.0, None)
        l1_anc = blk[anchor_idx].sum(axis=1)
        pos = l1_anc > 0
        s_b = float(np.median(l1_anc[pos])) if pos.any() else 1.0
        s_b = max(s_b, 1.0)
        parts.append(blk / s_b)
    return np.concatenate(parts, axis=1)


def build_rich_anchor_bundle(
    d: Dict[str, object],
    anchor_idx: np.ndarray,
    eval_indices_dict: Dict[str, np.ndarray],
    emb_dict: Dict[str, np.ndarray],
    device: "torch.device",
) -> Dict[str, object]:
    import torch
    from molresk import (
        compute_S_MM_tiled,
        compute_descriptor_linear_kernel,
        compute_factor_B,
        fit_descriptor_residualizer,
        fit_orthonormal_simpls_basis,
        scale_multiview_counts_on_anchor,
        standardize_descriptors_on_anchor,
    )

    p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], anchor_idx)
    P_anc_t = torch.tensor(p_all[anchor_idx], dtype=torch.float64, device=device)
    B_anc, gamma_a = compute_factor_B(P_anc_t, P_anc_t, d["w0"], d["gamma_override"])
    B_eval = {}
    Klin_anc = compute_descriptor_linear_kernel(P_anc_t, P_anc_t) if d["is_reg"] else None
    Klin_eval = {}
    for k, idx in eval_indices_dict.items():
        Pq = torch.tensor(p_all[idx], dtype=torch.float64, device=device)
        B_eval[k] = compute_factor_B(Pq, P_anc_t, d["w0"], gamma_a)[0]
        if d["is_reg"]:
            Klin_eval[k] = compute_descriptor_linear_kernel(Pq, P_anc_t)

    def build_S_pair(c_arr: np.ndarray, bin_fast: bool = False):
        sa = compute_S_MM_tiled(c_arr[anchor_idx], c_arr[anchor_idx], device=device, binary_fast=bin_fast).to(device=device, dtype=torch.float64)
        se = {
            k: compute_S_MM_tiled(c_arr[idx], c_arr[anchor_idx], device=device, binary_fast=bin_fast).to(device=device, dtype=torch.float64)
            for k, idx in eval_indices_dict.items()
        }
        return sa, se

    S_modes: Dict[str, Tuple[torch.Tensor, Dict[str, torch.Tensor]]] = {
        "rawcount_mv": build_S_pair(scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode="rawcount_mv"), False),
        "bin_single": build_S_pair(scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode="bin_single"), True),
        "bin_rich": build_S_pair(scale_multiview_counts_on_anchor(d["fp"], anchor_idx, mode="bin_rich"), True),
        "morgan1024": build_S_pair(scale_multiview_subset_on_anchor(d["fp"], anchor_idx, morgan1024_only=True), True),
    }
    for b_idx, vname in enumerate(VIEW_NAMES):
        S_modes[f"wo_{vname}"] = build_S_pair(scale_multiview_subset_on_anchor(d["fp"], anchor_idx, drop_block=b_idx), False)

    y_anc = d["y"][anchor_idx]
    obs_anc = d["observed"][anchor_idx]

    fm_spaces: Dict[str, Dict[Tuple[float, int], Tuple[torch.Tensor, Dict[str, torch.Tensor]]]] = {}
    mtr_lin_preds: Dict[int, Dict[str, np.ndarray]] = {}

    for enc_name, u_all in emb_dict.items():
        lam_list = LAMBDA_WITH_RAW if enc_name == "mtr" else LAMBDA_GRID
        enc_map: Dict[Tuple[float, int], Tuple[torch.Tensor, Dict[str, torch.Tensor]]] = {}
        for lam in lam_list:
            u_res = fit_descriptor_residualizer(p_all, u_all, anchor_idx, ridge_scale=lam)
            for r in (8, 16, -1):
                if r == -1:
                    z_all = u_res
                else:
                    Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[anchor_idx], y_anc, obs_anc, r=r)
                    z_all = u_res @ Q_r
                z_anc_t = torch.tensor(z_all[anchor_idx], dtype=torch.float64, device=device)
                z_eval_t = {
                    k: torch.tensor(z_all[idx], dtype=torch.float64, device=device)
                    for k, idx in eval_indices_dict.items()
                }
                enc_map[(lam, r)] = (z_anc_t, z_eval_t)
        fm_spaces[enc_name] = enc_map

        if enc_name == "mtr":
            u_cent = u_all - u_all[anchor_idx].mean(axis=0, keepdims=True)
            for r in (8, 16):
                _, B_lin, ym_l, ys_l = fit_orthonormal_simpls_basis(u_cent[anchor_idx], y_anc, obs_anc, r=r)
                raw_lp = u_cent @ B_lin
                if d["is_reg"]:
                    mtr_lin_preds[r] = {k: (raw_lp[idx] * ys_l[None, :] + ym_l[None, :]) for k, idx in eval_indices_dict.items()}
                else:
                    logit_b = np.log(np.clip(ym_l, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_l, 1e-4, 1.0 - 1e-4))
                    mtr_lin_preds[r] = {
                        k: 1.0 / (1.0 + np.exp(-np.clip(raw_lp[idx] + logit_b[None, :], -40.0, 40.0)))
                        for k, idx in eval_indices_dict.items()
                    }

    return {
        "anchor_idx": anchor_idx,
        "p_all": p_all,
        "B_anc": B_anc,
        "B_eval": B_eval,
        "Klin_anc": Klin_anc,
        "Klin_eval": Klin_eval,
        "S_modes": S_modes,
        "fm_spaces": fm_spaces,
        "mtr_lin": mtr_lin_preds,
    }


def build_gram_triplet(
    bundle: Dict[str, object],
    *,
    s_mode: str = "rawcount_mv",
    mu: float = 0.5,
    use_B: bool = True,
    use_T: bool = True,
    enc_name: str = "mtr",
    eta: float = 0.0,
    r: int = -1,
    lam: float = 0.01,
    spherical_fm: bool = False,
    dual_spec: Optional[Tuple[float, int, float, float, int, float]] = None,
    additive_weights: Optional[Tuple[float, float, float]] = None,
    beta_lin: float = 0.0,
) -> Tuple["torch.Tensor", Dict[str, "torch.Tensor"]]:
    import torch
    from molresk import compute_factor_E_FM, compute_spherical_E_FM, fuse_dual_encoder_E_FM

    S_a, S_e = bundle["S_modes"][s_mode]
    B_a, B_e = bundle["B_anc"], bundle["B_eval"]

    if use_T and mu > 0.0:
        T_a = torch.exp(-mu * (1.0 - S_a))
        T_e = {k: torch.exp(-mu * (1.0 - S_e[k])) for k in S_e}
    else:
        T_a = torch.ones_like(B_a)
        T_e = {k: torch.ones_like(B_e[k]) for k in B_e}

    if additive_weights is not None:
        wB, wT, wE = additive_weights
        K_mm = wB * B_a + wT * T_a
        K_ev = {k: wB * B_e[k] + wT * T_e[k] for k in B_e}
        if wE > 0.0 and eta > 0.0:
            z_a, z_e = bundle["fm_spaces"][enc_name][(lam, r)]
            E_fn = compute_spherical_E_FM if spherical_fm else compute_factor_E_FM
            K_mm = K_mm + wE * E_fn(z_a, z_a, eta)
            K_ev = {k: K_ev[k] + wE * E_fn(z_e[k], z_a, eta) for k in K_ev}
        return K_mm, K_ev

    if use_B and use_T:
        K_mm = B_a if mu <= 0.0 else B_a * T_a
        K_ev = dict(B_e) if mu <= 0.0 else {k: B_e[k] * T_e[k] for k in B_e}
    elif use_B and not use_T:
        K_mm = B_a
        K_ev = dict(B_e)
    elif (not use_B) and use_T:
        K_mm = T_a
        K_ev = T_e
    else:
        K_mm = torch.ones_like(B_a)
        K_ev = {k: torch.ones_like(B_e[k]) for k in B_e}

    if dual_spec is not None:
        e1, r1, l1, e2, r2, l2 = dual_spec
        z1_a, z1_e = bundle["fm_spaces"]["mtr"][(l1, r1)]
        z2_a, z2_e = bundle["fm_spaces"]["che"][(l2, r2)]
        K_mm = K_mm * fuse_dual_encoder_E_FM(z1_a, z1_a, e1, z2_a, z2_a, e2)
        K_ev = {k: K_ev[k] * fuse_dual_encoder_E_FM(z1_e[k], z1_a, e1, z2_e[k], z2_a, e2) for k in K_ev}
    elif eta > 0.0:
        z_a, z_e = bundle["fm_spaces"][enc_name][(lam, r)]
        E_fn = compute_spherical_E_FM if spherical_fm else compute_factor_E_FM
        E_a = E_fn(z_a, z_a, eta)
        K_mm = E_a if (not use_B and not use_T) else (K_mm * E_a)
        K_ev = {
            k: E_fn(z_e[k], z_a, eta) if (not use_B and not use_T) else (K_ev[k] * E_fn(z_e[k], z_a, eta))
            for k in K_ev
        }

    if beta_lin > 0.0 and bundle["Klin_anc"] is not None:
        K_mm = K_mm + beta_lin * bundle["Klin_anc"]
        K_ev = {k: K_ev[k] + beta_lin * bundle["Klin_eval"][k] for k in K_ev}

    return K_mm, K_ev


def eval_bundles_across_c(
    bundles: List[Dict[str, object]],
    d: Dict[str, object],
    C_list: Tuple[float, ...],
    gram_kwargs: Dict[str, object],
) -> List[Dict[float, Dict[str, np.ndarray]]]:
    """
    Evaluate `C_list` across a list of bundles (either `fold_bundles` or `[full_bundle]`).
    Regression uses closed-form GPU Sherman-Morrison; classification dispatches all
    `len(bundles) * len(C_list)` float64 L-BFGS solves in parallel via shared memory!
    """
    import torch
    from molresk import predict_from_weights, solve_spectral_krr_sherman_morrison, spectral_factor_from_gram

    is_reg = bool(d["is_reg"])
    phis = []
    for b in bundles:
        K_mm, K_ev = build_gram_triplet(b, **gram_kwargs)
        R_proj, lam_pos = spectral_factor_from_gram(K_mm, rel_tol=1e-8)
        Phi_anc = K_mm @ R_proj
        Phi_eval = {k: v @ R_proj for k, v in K_ev.items()}
        anc_idx = b["anchor_idx"]
        phis.append((Phi_anc, Phi_eval, lam_pos, d["y"][anc_idx], d["observed"][anc_idx]))

    out_list: List[Dict[float, Dict[str, np.ndarray]]] = [{} for _ in bundles]
    if is_reg and d["y"].shape[1] == 1 and d["observed"].all():
        for b_i, (Phi_anc, Phi_eval, lam_pos, y_anc, _) in enumerate(phis):
            ym = float(y_anc[:, 0].mean())
            ys = max(float(y_anc[:, 0].std()), 1e-8)
            y_std_t = torch.tensor((y_anc[:, 0] - ym) / ys, dtype=torch.float64, device=Phi_anc.device)
            for C in C_list:
                w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_anc, lam_pos, y_std_t, C=C)
                out_list[b_i][C] = {k: ((Phi_eval[k] @ w_sm + b_sm).cpu().numpy() * ys + ym) for k in Phi_eval}
        return out_list

    batch_items = [
        (b_i, Phi_anc, y_anc, obs_anc, C_list, None, is_reg)
        for b_i, (Phi_anc, _, _, y_anc, obs_anc) in enumerate(phis)
    ]
    solved = solve_batch_lbfgs_parallel(batch_items, max_iter=1000)
    for b_i, (_, Phi_eval, _, _, _) in enumerate(phis):
        for C in C_list:
            B_eff, b_vec, ym_v, ys_v = solved[(b_i, float(C))]
            out_list[b_i][C] = {
                k: predict_from_weights(Phi_eval[k], B_eff, b_vec, ym_v, ys_v, is_reg=is_reg) for k in Phi_eval
            }
    return out_list


def select_from_grid_table(
    cell_table: Dict[Tuple[float, int, float], Tuple[float, float, float, float, float]],
    lam_allowed: Tuple[float, ...],
    r_allowed: Tuple[int, ...],
    eta_candidates: Tuple[float, ...],
    s0: float,
    mu0: float,
    c0: float,
    oof0: float,
    val0: float,
    delta_oof: float,
    forced_active: bool = False,
) -> Tuple[Dict[str, object], Tuple[float, float, float, int, float, float]]:
    """
    Aggregate `cell_table[(lam, r, eta)] = (score_comb, mu, C, m_oof, m_val)` over
    `lam_allowed` and `r_allowed`, then apply `select_residual_profile`!
    If `forced_active=True`, selects the best positive-eta candidate (`top_key`) without fallback.
    """
    from molresk import DELTA_DIMENSION, select_residual_profile

    profiled: Dict[Tuple[float, int], Tuple[float, float, float, float, float, float]] = {}
    for r in r_allowed:
        for eta in eta_candidates:
            best_c = (-1e9, mu0, c0, lam_allowed[0], 0.0, 0.0)
            for lam in lam_allowed:
                sc, mu, C, mo, mv = cell_table[(lam, r, eta)]
                if sc > best_c[0] + 1e-12:
                    best_c = (sc, mu, C, lam, mo, mv)
            profiled[(eta, r)] = best_c

    selected, top_key = select_residual_profile(
        profiled, s0, eta_candidates,
        delta_activation=(0.0 if forced_active else delta_oof),
        delta_dimension=DELTA_DIMENSION,
    )
    if forced_active:
        use_key = top_key
    else:
        use_key = selected

    ts, tmu, tC, tlam, _, _ = profiled[top_key]
    top_pos = (ts, tmu, tC, top_key[1], top_key[0], tlam)

    if use_key is None:
        lam_repr = "inf" if math.isinf(lam_allowed[0]) else float(lam_allowed[0])
        return {
            "mu": mu0, "C": c0, "eta": 0.0, "r": "inf", "lam": lam_repr,
            "regime": "classical_fallback", "score_comb": s0, "metric_oof": oof0, "metric_val": val0,
        }, top_pos

    eta_w, r_w = use_key
    sc_w, mu_w, c_w, lam_w, oof_w, val_w = profiled[use_key]
    return {
        "mu": mu_w,
        "C": c_w,
        "eta": eta_w,
        "r": "inf" if r_w == -1 else int(r_w),
        "lam": "inf" if math.isinf(lam_w) else float(lam_w),
        "regime": "full_rank_fm" if r_w == -1 else "finite_krylov",
        "score_comb": sc_w,
        "metric_oof": oof_w,
        "metric_val": val_w,
    }, top_pos


# ---------------------------------------------------------------------------
# Stage 1: Full Exact Dataset Evaluation + Core Ablations (11 Tasks)
# ---------------------------------------------------------------------------

def evaluate_exact_dataset_and_ablations(
    ds: str,
    device: "torch.device",
    preds_dir: Path,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    import torch
    from dataset_io import CACHE_DIR, load_benchmark_dataset
    from molresk import (
        C_GRID,
        DELTA_OOF,
        MU_GRID,
        build_forward_time_folds,
        build_scaffold_oof_folds,
        compute_oof_and_val_score_cls,
        compute_oof_and_val_score_reg,
        fit_descriptor_residualizer,
        macro_observed_auc,
        paired_bootstrap_cls,
        paired_bootstrap_reg,
        pearson_r,
        pooled_fillzero_auc,
        reg_secondary_metrics,
        standardize_oof_columns,
    )

    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    is_reg = bool(d["is_reg"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    emb_dict = {
        "mtr": np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64),
        "mlm": np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64),
        "che": np.load(CACHE_DIR / f"chemeleon_{ds}.npz")["u"].astype(np.float64),
    }

    folds = (
        build_forward_time_folds(len(tr_idx), n_blocks=4)
        if is_reg
        else build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    )

    print(f"\n[Stage 1 {ds}] Building {len(folds)} fold bundles + full bundle...", flush=True)
    fold_bundles = [
        build_rich_anchor_bundle(d, tr_idx[f_tr], {"oof_val": tr_idx[f_va], "hold_val": va_idx}, emb_dict, device)
        for f_tr, f_va in folds
    ]
    full_bundle = build_rich_anchor_bundle(d, tr_idx, {"val": va_idx, "test": te_idx}, emb_dict, device)

    def score_oof_val(fold_oofs: List[np.ndarray], fold_vals: List[np.ndarray]) -> Tuple[float, float, float]:
        if is_reg:
            return compute_oof_and_val_score_reg(folds, fold_oofs, fold_vals, y_tr, y_va)
        return compute_oof_and_val_score_cls(folds, fold_oofs, fold_vals, y_tr, obs_tr, y_va, obs_va)

    def val_metric(pred_va: np.ndarray) -> float:
        return pearson_r(y_va[:, 0], pred_va[:, 0]) if is_reg else macro_observed_auc(y_va, pred_va, obs_va)

    def test_metric(pred_te: np.ndarray) -> float:
        return pearson_r(y_te[:, 0], pred_te[:, 0]) if is_reg else macro_observed_auc(y_te, pred_te, obs_te)

    boot_fn = (
        (lambda pn, pb: paired_bootstrap_reg(y_te[:, 0], pn[:, 0], pb[:, 0]))
        if is_reg
        else (lambda pn, pb: paired_bootstrap_cls(y_te, obs_te, pn, pb))
    )

    saved_preds: Dict[str, np.ndarray] = {}
    ablation_configs: Dict[str, Dict[str, object]] = {}
    ablation_scores: Dict[str, float] = {}

    def refit_and_record(arm_key: str, cfg_meta: Dict[str, object], gram_kwargs: Dict[str, object], c_val: float) -> Dict[str, np.ndarray]:
        p_dict = eval_bundles_across_c([full_bundle], d, (float(c_val),), gram_kwargs)[0][float(c_val)]
        cfg_copy = dict(cfg_meta)
        cfg_copy["val_refit"] = round(float(val_metric(p_dict["val"])), 6)
        ts = float(test_metric(p_dict["test"]))
        cfg_copy["test_score"] = round(ts, 6)
        ablation_configs[arm_key] = cfg_copy
        ablation_scores[arm_key] = round(ts, 4)
        saved_preds[f"{arm_key}_val"] = p_dict["val"].astype(np.float32)
        saved_preds[f"{arm_key}_test"] = p_dict["test"].astype(np.float32)
        return p_dict

    c_grid_b1 = C_GRID if is_reg else (0.1, 1.0, 10.0, 100.0)

    # --- 1A. B_only (mu = 0) & Classical View Modes (eta = 0) ---
    best_b_only = (-1e9, c_grid_b1[0], 0.0, 0.0)
    fp_b0 = eval_bundles_across_c(fold_bundles, d, c_grid_b1, {"s_mode": "rawcount_mv", "mu": 0.0, "use_B": True, "use_T": False})
    for C in c_grid_b1:
        sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_b0], [fp[C]["hold_val"] for fp in fp_b0])
        if sc > best_b_only[0] + 1e-12:
            best_b_only = (sc, C, mo, mv)
    refit_and_record(
        "B_only",
        {"mu": 0.0, "C": best_b_only[1], "score_comb": best_b_only[0], "metric_oof": best_b_only[2], "metric_val": best_b_only[3]},
        {"s_mode": "rawcount_mv", "mu": 0.0, "use_B": True, "use_T": False},
        best_b_only[1],
    )

    classical_modes = [
        ("morgan1024", "Morgan_1024_only"),
        ("bin_single", "Exact_B_Tbin"),
        ("bin_rich", "Exact_B_TBinRich"),
        ("rawcount_mv", "Exact_B_TMV"),
    ] + [(f"wo_{vn}", f"K_base_wo_{vn}") for vn in VIEW_NAMES]

    classical_best: Dict[str, Tuple[float, float, float, float, float]] = {}
    for s_mode, arm_name in classical_modes:
        # mu = 0 coincides identically with B_only
        best_hp = (best_b_only[0], 0.0, best_b_only[1], best_b_only[2], best_b_only[3])
        for mu in (0.25, 0.5, 1.0, 2.0):
            fp_list = eval_bundles_across_c(fold_bundles, d, c_grid_b1, {"s_mode": s_mode, "mu": mu, "use_B": True, "use_T": True})
            for C in c_grid_b1:
                sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                if sc > best_hp[0] + 1e-12:
                    best_hp = (sc, mu, C, mo, mv)
        classical_best[arm_name] = best_hp
        refit_and_record(
            arm_name,
            {"mu": best_hp[1], "C": best_hp[2], "score_comb": best_hp[0], "metric_oof": best_hp[3], "metric_val": best_hp[4]},
            {"s_mode": s_mode, "mu": best_hp[1], "use_B": True, "use_T": True},
            best_hp[2],
        )

    # Alias K_base = Exact_B_TMV
    ablation_scores["K_base"] = ablation_scores["Exact_B_TMV"]
    ablation_configs["K_base"] = dict(ablation_configs["Exact_B_TMV"])
    s0, mu0, c0, oof0, val0 = classical_best["Exact_B_TMV"]
    val_refit_0 = float(ablation_configs["Exact_B_TMV"]["val_refit"])

    # Linear MFM-PLS (OOF + Val selected over r in {8, 16})
    best_lin = (-1e9, 8)
    for r in (8, 16):
        sc_l, _, _ = score_oof_val(
            [fb["mtr_lin"][r]["oof_val"] for fb in fold_bundles],
            [fb["mtr_lin"][r]["hold_val"] for fb in fold_bundles],
        )
        if sc_l > best_lin[0]:
            best_lin = (sc_l, r)
    lin_va_pred = full_bundle["mtr_lin"][best_lin[1]]["val"]
    lin_te_pred = full_bundle["mtr_lin"][best_lin[1]]["test"]
    lin_test_score = float(test_metric(lin_te_pred))
    ablation_scores["Linear_MFM_PLS"] = round(lin_test_score, 4)
    ablation_configs["Linear_MFM_PLS"] = {"r": best_lin[1], "score_comb": best_lin[0], "test_score": round(lin_test_score, 6)}
    saved_preds["Linear_MFM_PLS_val"] = lin_va_pred.astype(np.float32)
    saved_preds["Linear_MFM_PLS_test"] = lin_te_pred.astype(np.float32)

    # --- 1B. Unified Encoder Grid Profiling & 2x2 Residualization x SIMPLS Decomposition ---
    mu_cand_fm = (
        tuple(sorted(set([mu0, 0.5, 1.0])))
        if is_reg
        else (tuple(sorted(set([mu0, 0.5]))) if d["y"].shape[1] <= 2 else (mu0,))
    )
    c_cand_fm = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, c0])))
    eta_cand = (0.05, 0.15, 0.3, 0.6)

    def build_encoder_cell_table(enc_name: str, lam_list: Tuple[float, ...], s_mode: str = "rawcount_mv", mu_cands: Tuple[float, ...] = mu_cand_fm, c_cands: Tuple[float, ...] = c_cand_fm, use_B: bool = True, spherical_fm: bool = False):
        table: Dict[Tuple[float, int, float], Tuple[float, float, float, float, float]] = {}
        for lam in lam_list:
            for r in (8, 16, -1):
                for eta in eta_cand:
                    best_cell = (-1e9, mu_cands[0], c_cands[0], 0.0, 0.0)
                    for mu in mu_cands:
                        fp_list = eval_bundles_across_c(
                            fold_bundles, d, c_cands,
                            {
                                "s_mode": s_mode, "mu": mu, "use_B": use_B, "use_T": True,
                                "enc_name": enc_name, "eta": eta, "r": r, "lam": lam, "spherical_fm": spherical_fm,
                            },
                        )
                        for C in c_cands:
                            sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                            if sc > best_cell[0] + 1e-12:
                                best_cell = (sc, mu, C, mo, mv)
                    table[(lam, r, eta)] = best_cell
        return table

    print(f"  [{ds}] Profiling MolDeBERTa-mtr (incl. Raw-FM lambda=inf) + DistilBERT + CheMeleon...", flush=True)
    mtr_table = build_encoder_cell_table("mtr", LAMBDA_WITH_RAW)
    mlm_table = build_encoder_cell_table("mlm", LAMBDA_GRID)
    che_table = build_encoder_cell_table("che", LAMBDA_GRID)

    def materialize_from_table(arm_name: str, table, enc_name: str, lam_sub: Tuple[float, ...], r_sub: Tuple[int, ...], forced_active: bool = False, s_mode: str = "rawcount_mv", base_tuple: Tuple[float, float, float, float, float] = (s0, mu0, c0, oof0, val0), use_B: bool = True, spherical_fm: bool = False):
        bs, bmu, bc, boof, bval = base_tuple
        cfg, top_pos = select_from_grid_table(
            table, lam_sub, r_sub, eta_cand, bs, bmu, bc, boof, bval, DELTA_OOF, forced_active=forced_active
        )
        lam_num = math.inf if cfg["lam"] == "inf" else float(cfg["lam"])
        r_num = -1 if cfg["r"] == "inf" else int(cfg["r"])
        p_dict = refit_and_record(
            arm_name, cfg,
            {
                "s_mode": s_mode, "mu": float(cfg["mu"]), "use_B": use_B, "use_T": True,
                "enc_name": enc_name, "eta": float(cfg["eta"]), "r": r_num, "lam": lam_num, "spherical_fm": spherical_fm,
            },
            float(cfg["C"]),
        )
        return ablation_configs[arm_name], p_dict, top_pos

    # Main 13-task benchmark single-encoder arms
    cfg_mtr001, p_mtr001, _ = materialize_from_table("MolResK_1D_MolDeBERTa_lam001", mtr_table, "mtr", (0.01,), (8, 16, -1), False)
    cfg_mtr, p_mtr, top_mtr = materialize_from_table("MolResK_1D_MolDeBERTa", mtr_table, "mtr", LAMBDA_GRID, (8, 16, -1), False)
    cfg_mlm, p_mlm, _ = materialize_from_table("MolResK_1D_DistilBERT", mlm_table, "mlm", LAMBDA_GRID, (8, 16, -1), False)
    cfg_che, p_che, top_che = materialize_from_table("MolResK_2D_CheMeleon", che_table, "che", LAMBDA_GRID, (8, 16, -1), False)

    # Alias Full_MolResK = MolResK_1D_MolDeBERTa
    ablation_scores["Full_MolResK"] = ablation_scores["MolResK_1D_MolDeBERTa"]
    ablation_configs["Full_MolResK"] = dict(cfg_mtr)

    # Core 2x2 Residualization x SIMPLS Factorial (Gated & Forced-Active!)
    materialize_from_table("Full_MolResK_Ungated", mtr_table, "mtr", LAMBDA_GRID, (8, 16, -1), True)
    materialize_from_table("Raw_FM_FullD_Gated", mtr_table, "mtr", (math.inf,), (-1,), False)
    materialize_from_table("Raw_FM_FullD_Active", mtr_table, "mtr", (math.inf,), (-1,), True)
    materialize_from_table("RidgeRes_FullD_Gated", mtr_table, "mtr", LAMBDA_GRID, (-1,), False)
    materialize_from_table("RidgeRes_FullD_Active", mtr_table, "mtr", LAMBDA_GRID, (-1,), True)
    materialize_from_table("Raw_FM_SIMPLS_Gated", mtr_table, "mtr", (math.inf,), (8, 16), False)
    materialize_from_table("Raw_FM_SIMPLS_Active", mtr_table, "mtr", (math.inf,), (8, 16), True)
    materialize_from_table("RidgeRes_SIMPLS_Gated", mtr_table, "mtr", LAMBDA_GRID, (8, 16), False)
    materialize_from_table("RidgeRes_SIMPLS_Active", mtr_table, "mtr", LAMBDA_GRID, (8, 16), True)

    # Dual 1D + 2D Kernel Synergy
    single_cands = [
        ("K_base", s0, val_refit_0, saved_preds["Exact_B_TMV_val"], saved_preds["Exact_B_TMV_test"], {"mode": "K_base", "mu": mu0, "C": c0}),
        ("1D_MolDeBERTa", float(cfg_mtr["score_comb"]), float(cfg_mtr["val_refit"]), p_mtr["val"], p_mtr["test"], cfg_mtr),
        ("2D_CheMeleon", float(cfg_che["score_comb"]), float(cfg_che["val_refit"]), p_che["val"], p_che["test"], cfg_che),
    ]
    best_single = max(single_cands, key=lambda x: x[1])
    _, _, _, r1_top, eta1_top, lam1_top = top_mtr
    _, _, _, r2_top, eta2_top, lam2_top = top_che

    best_dual_cell = (-1e9, 0.5, 0.5, c0, 0.0, 0.0)
    for w1, w2 in DUAL_WEIGHT_GRID:
        dspec = (w1 * eta1_top, r1_top, lam1_top, w2 * eta2_top, r2_top, lam2_top)
        fp_list = eval_bundles_across_c(fold_bundles, d, c_cand_fm, {"s_mode": "rawcount_mv", "mu": mu0, "dual_spec": dspec})
        for C in c_cand_fm:
            sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
            if sc > best_dual_cell[0] + 1e-12:
                best_dual_cell = (sc, w1, w2, C, mo, mv)

    sc_d, w1_d, w2_d, c_d, oof_d, val_d = best_dual_cell
    dspec_win = (w1_d * eta1_top, r1_top, lam1_top, w2_d * eta2_top, r2_top, lam2_top)
    full_d = eval_bundles_across_c([full_bundle], d, (float(c_d),), {"s_mode": "rawcount_mv", "mu": mu0, "dual_spec": dspec_win})[0][float(c_d)]
    val_rf_d = float(val_metric(full_d["val"]))

    if sc_d >= best_single[1] + DELTA_OOF:
        dual_pred_val = full_d["val"]
        dual_pred_test = full_d["test"]
        dual_cfg = {
            "regime": "dual_1d_2d_active",
            "mu": mu0, "C": c_d,
            "eta1": round(w1_d * eta1_top, 4), "r1": "inf" if r1_top == -1 else r1_top, "lam1": lam1_top,
            "eta2": round(w2_d * eta2_top, 4), "r2": "inf" if r2_top == -1 else r2_top, "lam2": lam2_top,
            "score_comb": sc_d, "metric_oof": oof_d, "metric_val": val_d, "val_refit": val_rf_d,
        }
    else:
        dual_pred_val = best_single[3].astype(np.float64)
        dual_pred_test = best_single[4].astype(np.float64)
        dual_cfg = {
            "regime": f"fallback_to_{best_single[0]}",
            "base_choice": best_single[5],
            "score_comb": best_single[1],
            "val_refit": best_single[2],
        }
    saved_preds["MolResK_Dual_1D_2D_val"] = dual_pred_val.astype(np.float32)
    saved_preds["MolResK_Dual_1D_2D_test"] = dual_pred_test.astype(np.float32)
    ablation_scores["MolResK_Dual_1D_2D"] = round(float(test_metric(dual_pred_test)), 4)
    ablation_configs["MolResK_Dual_1D_2D"] = dual_cfg

    # --- 1C. Operator Ablations: Spherical E_FM, w/o Descriptor B, Standalone E_FM ---
    print(f"  [{ds}] Running Spherical E_FM, w/o Descriptor B, Standalone E_FM, and Additive MKL...", flush=True)
    sph_table = build_encoder_cell_table("mtr", LAMBDA_GRID, spherical_fm=True)
    materialize_from_table("Spherical_E_FM_Gated", sph_table, "mtr", LAMBDA_GRID, (8, 16, -1), False, spherical_fm=True)
    materialize_from_table("Spherical_E_FM_Active", sph_table, "mtr", LAMBDA_GRID, (8, 16, -1), True, spherical_fm=True)

    # w/o Descriptor B: first classical T_MV_only (mu > 0), then T_MV * E_FM
    best_tmv_only = (-1e9, 0.5, c_grid_b1[0], 0.0, 0.0)
    for mu in (0.25, 0.5, 1.0, 2.0):
        fp_list = eval_bundles_across_c(fold_bundles, d, c_grid_b1, {"s_mode": "rawcount_mv", "mu": mu, "use_B": False, "use_T": True})
        for C in c_grid_b1:
            sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
            if sc > best_tmv_only[0] + 1e-12:
                best_tmv_only = (sc, mu, C, mo, mv)
    refit_and_record(
        "T_MV_only_wo_B",
        {"mu": best_tmv_only[1], "C": best_tmv_only[2], "score_comb": best_tmv_only[0], "metric_oof": best_tmv_only[3], "metric_val": best_tmv_only[4]},
        {"s_mode": "rawcount_mv", "mu": best_tmv_only[1], "use_B": False, "use_T": True},
        best_tmv_only[2],
    )
    mu_wob = (tuple(sorted(set([best_tmv_only[1], 0.5, 1.0]))) if is_reg else (tuple(sorted(set([best_tmv_only[1], 0.5]))) if d["y"].shape[1] <= 2 else (best_tmv_only[1],)))
    c_wob = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, best_tmv_only[2]])))
    wob_table = build_encoder_cell_table("mtr", LAMBDA_GRID, mu_cands=mu_wob, c_cands=c_wob, use_B=False)
    materialize_from_table("wo_Descriptor_B_Gated", wob_table, "mtr", LAMBDA_GRID, (8, 16, -1), False, base_tuple=best_tmv_only, use_B=False)
    materialize_from_table("wo_Descriptor_B_Active", wob_table, "mtr", LAMBDA_GRID, (8, 16, -1), True, base_tuple=best_tmv_only, use_B=False)

    # Standalone E_FM (use_B=False, use_T=False)
    best_sefm = (-1e9, 1.0, 0.15, 16, 10.0, 0.0, 0.0)
    for lam in LAMBDA_WITH_RAW:
        for r in (8, 16, -1):
            for eta in eta_cand:
                fp_list = eval_bundles_across_c(
                    fold_bundles, d, c_cand_fm,
                    {"use_B": False, "use_T": False, "enc_name": "mtr", "eta": eta, "r": r, "lam": lam},
                )
                for C in c_cand_fm:
                    sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                    if sc > best_sefm[0] + 1e-12:
                        best_sefm = (sc, lam, eta, r, C, mo, mv)
    refit_and_record(
        "Standalone_E_FM",
        {
            "lam": "inf" if math.isinf(best_sefm[1]) else best_sefm[1],
            "eta": best_sefm[2], "r": "inf" if best_sefm[3] == -1 else best_sefm[3],
            "C": best_sefm[4], "score_comb": best_sefm[0], "metric_oof": best_sefm[5], "metric_val": best_sefm[6],
        },
        {"use_B": False, "use_T": False, "enc_name": "mtr", "eta": best_sefm[2], "r": best_sefm[3], "lam": best_sefm[1]},
        best_sefm[4],
    )

    # --- 1D. Additive MKL (2-Factor & 3-Factor, Equal-Weight & Validation-Selected Simplex Weights!) ---
    best_add2_eq = (-1e9, 0.5, c_grid_b1[0], 0.0, 0.0)
    for mu in (0.25, 0.5, 1.0, 2.0):
        fp_list = eval_bundles_across_c(fold_bundles, d, c_grid_b1, {"mu": mu, "additive_weights": (0.5, 0.5, 0.0)})
        for C in c_grid_b1:
            sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
            if sc > best_add2_eq[0] + 1e-12:
                best_add2_eq = (sc, mu, C, mo, mv)
    refit_and_record(
        "Additive_2F_Equal",
        {"wB": 0.5, "wT": 0.5, "mu": best_add2_eq[1], "C": best_add2_eq[2], "score_comb": best_add2_eq[0]},
        {"mu": best_add2_eq[1], "additive_weights": (0.5, 0.5, 0.0)},
        best_add2_eq[2],
    )

    best_add2_wt = (-1e9, 0.5, 0.5, c_grid_b1[0], 0.0, 0.0)
    for wB in ADD2_WEIGHT_GRID:
        wT = round(1.0 - wB, 6)
        mu_iter = (0.5,) if wT == 0.0 else (0.25, 0.5, 1.0, 2.0)
        for mu in mu_iter:
            fp_list = eval_bundles_across_c(fold_bundles, d, c_grid_b1, {"mu": mu, "additive_weights": (wB, wT, 0.0)})
            for C in c_grid_b1:
                sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                if sc > best_add2_wt[0] + 1e-12:
                    best_add2_wt = (sc, wB, mu, C, mo, mv)
    refit_and_record(
        "Additive_2F_ValWeighted",
        {"wB": best_add2_wt[1], "wT": round(1.0 - best_add2_wt[1], 4), "mu": best_add2_wt[2], "C": best_add2_wt[3], "score_comb": best_add2_wt[0]},
        {"mu": best_add2_wt[2], "additive_weights": (best_add2_wt[1], round(1.0 - best_add2_wt[1], 6), 0.0)},
        best_add2_wt[3],
    )

    # 3-Factor Equal Additive: (B + T_MV + E_FM)/3
    mu_add0 = best_add2_eq[1]
    c_add_fm = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, best_add2_eq[2]])))
    best_add3_eq = (-1e9, 0.1, 0.15, -1, c_add_fm[0], 0.0, 0.0)
    for lam in LAMBDA_GRID:
        for r in (8, 16, -1):
            for eta in eta_cand:
                fp_list = eval_bundles_across_c(
                    fold_bundles, d, c_add_fm,
                    {"mu": mu_add0, "enc_name": "mtr", "eta": eta, "r": r, "lam": lam, "additive_weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)},
                )
                for C in c_add_fm:
                    sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                    if sc > best_add3_eq[0] + 1e-12:
                        best_add3_eq = (sc, lam, eta, r, C, mo, mv)

    refit_and_record(
        "Additive_3F_Equal_Active",
        {"mu": mu_add0, "lam": best_add3_eq[1], "eta": best_add3_eq[2], "r": "inf" if best_add3_eq[3] == -1 else best_add3_eq[3], "C": best_add3_eq[4], "score_comb": best_add3_eq[0]},
        {"mu": mu_add0, "enc_name": "mtr", "eta": best_add3_eq[2], "r": best_add3_eq[3], "lam": best_add3_eq[1], "additive_weights": (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)},
        best_add3_eq[4],
    )
    if best_add3_eq[0] >= best_add2_eq[0] + DELTA_OOF:
        ablation_scores["Additive_3F_Equal_Gated"] = ablation_scores["Additive_3F_Equal_Active"]
        ablation_configs["Additive_3F_Equal_Gated"] = dict(ablation_configs["Additive_3F_Equal_Active"], regime="active_3f")
        saved_preds["Additive_3F_Equal_Gated_val"] = saved_preds["Additive_3F_Equal_Active_val"]
        saved_preds["Additive_3F_Equal_Gated_test"] = saved_preds["Additive_3F_Equal_Active_test"]
    else:
        ablation_scores["Additive_3F_Equal_Gated"] = ablation_scores["Additive_2F_Equal"]
        ablation_configs["Additive_3F_Equal_Gated"] = dict(ablation_configs["Additive_2F_Equal"], regime="fallback_2f_equal")
        saved_preds["Additive_3F_Equal_Gated_val"] = saved_preds["Additive_2F_Equal_val"]
        saved_preds["Additive_3F_Equal_Gated_test"] = saved_preds["Additive_2F_Equal_test"]

    # 3-Factor Validation-Weighted Additive over Simplex Grid
    mu_wt0 = best_add2_wt[2]
    c_wt_fm = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, best_add2_wt[3]])))
    # Candidate representations: top from equal-additive + top from product MolResK + full-rank
    rep_cands = list({
        (best_add3_eq[1], best_add3_eq[3], best_add3_eq[2]),
        (lam1_top, r1_top, eta1_top),
        (lam1_top, -1, 0.3),
    })
    best_add3_wt = (-1e9, (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), lam1_top, r1_top, eta1_top, c_wt_fm[0], 0.0, 0.0)
    for lam_c, r_c, eta_c in rep_cands:
        for w_trip in ADD3_SIMPLEX_GRID:
            fp_list = eval_bundles_across_c(
                fold_bundles, d, c_wt_fm,
                {"mu": mu_wt0, "enc_name": "mtr", "eta": eta_c, "r": r_c, "lam": lam_c, "additive_weights": w_trip},
            )
            for C in c_wt_fm:
                sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                if sc > best_add3_wt[0] + 1e-12:
                    best_add3_wt = (sc, w_trip, lam_c, r_c, eta_c, C, mo, mv)

    wt_trip = best_add3_wt[1]
    refit_and_record(
        "Additive_3F_ValWeighted_Active",
        {
            "weights": [round(x, 4) for x in wt_trip], "mu": mu_wt0,
            "lam": best_add3_wt[2], "r": "inf" if best_add3_wt[3] == -1 else best_add3_wt[3],
            "eta": best_add3_wt[4], "C": best_add3_wt[5], "score_comb": best_add3_wt[0],
        },
        {"mu": mu_wt0, "enc_name": "mtr", "eta": best_add3_wt[4], "r": best_add3_wt[3], "lam": best_add3_wt[2], "additive_weights": wt_trip},
        best_add3_wt[5],
    )
    if best_add3_wt[0] >= best_add2_wt[0] + DELTA_OOF:
        ablation_scores["Additive_3F_ValWeighted_Gated"] = ablation_scores["Additive_3F_ValWeighted_Active"]
        ablation_configs["Additive_3F_ValWeighted_Gated"] = dict(ablation_configs["Additive_3F_ValWeighted_Active"], regime="active_3f_weighted")
        saved_preds["Additive_3F_ValWeighted_Gated_val"] = saved_preds["Additive_3F_ValWeighted_Active_val"]
        saved_preds["Additive_3F_ValWeighted_Gated_test"] = saved_preds["Additive_3F_ValWeighted_Active_test"]
    else:
        ablation_scores["Additive_3F_ValWeighted_Gated"] = ablation_scores["Additive_2F_ValWeighted"]
        ablation_configs["Additive_3F_ValWeighted_Gated"] = dict(ablation_configs["Additive_2F_ValWeighted"], regime="fallback_2f_weighted")
        saved_preds["Additive_3F_ValWeighted_Gated_val"] = saved_preds["Additive_2F_ValWeighted_val"]
        saved_preds["Additive_3F_ValWeighted_Gated_test"] = saved_preds["Additive_2F_ValWeighted_test"]

    # Bounded Linear Trend Extension for ADME Regression (OOF + Val selected!)
    if is_reg:
        r_mtr_num = -1 if cfg_mtr["r"] == "inf" else int(cfg_mtr["r"])
        lam_mtr_num = float(cfg_mtr["lam"])
        eta_mtr_num = float(cfg_mtr["eta"])
        mu_mtr_num = float(cfg_mtr["mu"])
        best_tr_pos = (-1e9, 0.05, float(cfg_mtr["C"]), 0.0, 0.0)
        for beta_lin in (0.05, 0.15, 0.35):
            fp_list = eval_bundles_across_c(
                fold_bundles, d, C_GRID,
                {"mu": mu_mtr_num, "enc_name": "mtr", "eta": eta_mtr_num, "r": r_mtr_num, "lam": lam_mtr_num, "beta_lin": beta_lin},
            )
            for C in C_GRID:
                sc, mo, mv = score_oof_val([fp[C]["oof_val"] for fp in fp_list], [fp[C]["hold_val"] for fp in fp_list])
                if sc > best_tr_pos[0] + 1e-12:
                    best_tr_pos = (sc, beta_lin, C, mo, mv)
        refit_and_record(
            "MolResK_Trend_Active",
            {"beta_lin": best_tr_pos[1], "C": best_tr_pos[2], "score_comb": best_tr_pos[0]},
            {"mu": mu_mtr_num, "enc_name": "mtr", "eta": eta_mtr_num, "r": r_mtr_num, "lam": lam_mtr_num, "beta_lin": best_tr_pos[1]},
            best_tr_pos[2],
        )
        if best_tr_pos[0] >= float(cfg_mtr["score_comb"]) + DELTA_OOF:
            ablation_scores["MolResK_Trend_Gated"] = ablation_scores["MolResK_Trend_Active"]
            ablation_configs["MolResK_Trend_Gated"] = dict(ablation_configs["MolResK_Trend_Active"], regime="trend_active")
            saved_preds["MolResK_Trend_Gated_val"] = saved_preds["MolResK_Trend_Active_val"]
            saved_preds["MolResK_Trend_Gated_test"] = saved_preds["MolResK_Trend_Active_test"]
        else:
            ablation_scores["MolResK_Trend_Gated"] = ablation_scores["Full_MolResK"]
            ablation_configs["MolResK_Trend_Gated"] = dict(cfg_mtr, beta_lin=0.0, regime="fallback_to_MolResK")
            saved_preds["MolResK_Trend_Gated_val"] = saved_preds["MolResK_1D_MolDeBERTa_val"]
            saved_preds["MolResK_Trend_Gated_test"] = saved_preds["MolResK_1D_MolDeBERTa_test"]

    # --- 1E. Leave-One-View-Out on Full MolResK (100% Strict OOF + Val Selected!) ---
    print(f"  [{ds}] Running 5-View Leave-One-Out on Full MolResK...", flush=True)
    for vn in VIEW_NAMES:
        s_mode_v = f"wo_{vn}"
        base_v = classical_best[f"K_base_wo_{vn}"]
        mu_v0, c_v0 = base_v[1], base_v[2]
        mu_c_v = (
            tuple(sorted(set([mu_v0, 0.5, 1.0])))
            if is_reg
            else (tuple(sorted(set([mu_v0, 0.5]))) if d["y"].shape[1] <= 2 else (mu_v0,))
        )
        c_c_v = C_GRID if is_reg else tuple(sorted(set([1.0, 10.0, c_v0])))
        tbl_v = build_encoder_cell_table("mtr", LAMBDA_GRID, s_mode=s_mode_v, mu_cands=mu_c_v, c_cands=c_c_v)
        materialize_from_table(f"MolResK_wo_{vn}", tbl_v, "mtr", LAMBDA_GRID, (8, 16, -1), False, s_mode=s_mode_v, base_tuple=base_v)

    # Save single-task OOF predictions for Stage 3 MolResK-MTL (using isolated v2_frozen prefix!)
    r_win_int = -1 if cfg_mtr["r"] == "inf" else int(cfg_mtr["r"])
    fp_win_folds = eval_bundles_across_c(
        fold_bundles, d, (float(cfg_mtr["C"]),),
        {"s_mode": "rawcount_mv", "mu": float(cfg_mtr["mu"]), "enc_name": "mtr", "eta": float(cfg_mtr["eta"]), "r": r_win_int, "lam": float(cfg_mtr["lam"])},
    )
    oof_full_mat = np.zeros_like(y_tr, dtype=np.float64)
    for (_, f_va_loc), fp_d in zip(folds, fp_win_folds):
        oof_full_mat[f_va_loc] = standardize_oof_columns(fp_d[float(cfg_mtr["C"])]["oof_val"])

    np.savez_compressed(
        preds_dir / f"oof_st_v2_{ds}.npz",
        oof_preds=oof_full_mat,
        val_preds=p_mtr["val"],
        test_preds=p_mtr["test"],
        chosen_json=json.dumps(cfg_mtr),
    )
    np.savez_compressed(preds_dir / f"{ds}_all_arms.npz", **saved_preds)

    # Collinearity diagnostics
    _, info_m001 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["mtr"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_m1 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["mtr"], tr_idx, ridge_scale=1.0, return_diagnostics=True)
    _, info_c001 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["che"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_c1 = fit_descriptor_residualizer(full_bundle["p_all"], emb_dict["che"], tr_idx, ridge_scale=1.0, return_diagnostics=True)

    p_b_tmv = saved_preds["Exact_B_TMV_test"].astype(np.float64)
    p_full = saved_preds["MolResK_1D_MolDeBERTa_test"].astype(np.float64)

    # Paired bootstrap CIs for key ablation comparisons
    ablation_boot = {
        "Full_MolResK_vs_K_base": boot_fn(p_full, p_b_tmv),
        "K_base_vs_Exact_B_Tbin": boot_fn(p_b_tmv, saved_preds["Exact_B_Tbin_test"].astype(np.float64)),
        "K_base_vs_Exact_B_TBinRich": boot_fn(p_b_tmv, saved_preds["Exact_B_TBinRich_test"].astype(np.float64)),
        "Full_MolResK_vs_Raw_FM_FullD_Gated": boot_fn(p_full, saved_preds["Raw_FM_FullD_Gated_test"].astype(np.float64)),
        "Full_MolResK_vs_Raw_FM_FullD_Active": boot_fn(p_full, saved_preds["Raw_FM_FullD_Active_test"].astype(np.float64)),
        "Full_MolResK_vs_RidgeRes_FullD_Gated": boot_fn(p_full, saved_preds["RidgeRes_FullD_Gated_test"].astype(np.float64)),
        "Full_MolResK_vs_Raw_FM_SIMPLS_Gated": boot_fn(p_full, saved_preds["Raw_FM_SIMPLS_Gated_test"].astype(np.float64)),
        "Full_MolResK_vs_Additive_3F_Equal_Gated": boot_fn(p_full, saved_preds["Additive_3F_Equal_Gated_test"].astype(np.float64)),
        "Full_MolResK_vs_Additive_3F_ValWeighted_Gated": boot_fn(p_full, saved_preds["Additive_3F_ValWeighted_Gated_test"].astype(np.float64)),
        "K_base_vs_Additive_2F_ValWeighted": boot_fn(p_b_tmv, saved_preds["Additive_2F_ValWeighted_test"].astype(np.float64)),
        "Full_MolResK_vs_Spherical_Gated": boot_fn(p_full, saved_preds["Spherical_E_FM_Gated_test"].astype(np.float64)),
        "Full_MolResK_vs_wo_Descriptor_B_Gated": boot_fn(p_full, saved_preds["wo_Descriptor_B_Gated_test"].astype(np.float64)),
    }

    elapsed = round(time.time() - t0, 2)
    unified_entry: Dict[str, object] = {
        "dataset": ds,
        "is_reg": is_reg,
        "elapsed_s": elapsed,
        "scores": {
            k: ablation_scores[k]
            for k in (
                "Linear_MFM_PLS", "Exact_B_Tbin", "Exact_B_TMV",
                "MolResK_1D_MolDeBERTa_lam001", "MolResK_1D_MolDeBERTa",
                "MolResK_1D_DistilBERT", "MolResK_2D_CheMeleon", "MolResK_Dual_1D_2D",
            )
        },
        "chosen_configs": {
            "Exact_B_TMV": ablation_configs["Exact_B_TMV"],
            "MolResK_1D_MolDeBERTa_lam001": cfg_mtr001,
            "MolResK_1D_MolDeBERTa": cfg_mtr,
            "MolResK_1D_DistilBERT": cfg_mlm,
            "MolResK_2D_CheMeleon": cfg_che,
            "MolResK_Dual_1D_2D": dual_cfg,
        },
        "top_positive_candidate_mtr": {
            "score_comb": top_mtr[0], "mu": top_mtr[1], "C": top_mtr[2],
            "r": "inf" if top_mtr[3] == -1 else top_mtr[3], "eta": top_mtr[4], "lam": top_mtr[5],
            "delta_S_vs_K_base": round(float(top_mtr[0] - s0), 6),
        },
        "collinearity_r2": {
            "MolDeBERTa_lam0.01": round(float(info_m001["r2_collinear"]), 4),
            "MolDeBERTa_lam1.0": round(float(info_m1["r2_collinear"]), 4),
            "CheMeleon_lam0.01": round(float(info_c001["r2_collinear"]), 4),
            "CheMeleon_lam1.0": round(float(info_c1["r2_collinear"]), 4),
        },
        "paired_bootstrap_vs_Exact_B_TMV": {
            "MolDeBERTa_vs_B_TMV": ablation_boot["Full_MolResK_vs_K_base"],
            "CheMeleon_vs_B_TMV": boot_fn(p_che["test"], p_b_tmv),
            "Dual_vs_B_TMV": boot_fn(dual_pred_test, p_b_tmv),
        },
    }
    if not is_reg:
        unified_entry["pooled_fillzero_diagnostic"] = {
            "Exact_B_TMV": round(float(pooled_fillzero_auc(y_te, p_b_tmv, obs_te)), 4),
            "MolResK_1D_MolDeBERTa": round(float(pooled_fillzero_auc(y_te, p_full, obs_te)), 4),
            "MolResK_Dual_1D_2D": round(float(pooled_fillzero_auc(y_te, dual_pred_test, obs_te)), 4),
        }
    else:
        unified_entry["secondary_metrics_Exact_B_TMV"] = reg_secondary_metrics(y_te[:, 0], p_b_tmv[:, 0])
        unified_entry["secondary_metrics_MolDeBERTa"] = reg_secondary_metrics(y_te[:, 0], p_full[:, 0])
        unified_entry["secondary_metrics_Dual_1D_2D"] = reg_secondary_metrics(y_te[:, 0], dual_pred_test[:, 0])

    ablation_entry = {
        "dataset": ds,
        "is_reg": is_reg,
        "elapsed_s": elapsed,
        "scores": ablation_scores,
        "configs": ablation_configs,
        "paired_bootstrap": ablation_boot,
    }
    print(
        f"[Stage 1 DONE {ds:13s}] K_base={ablation_scores['K_base']:.4f} | Full_MolResK={ablation_scores['Full_MolResK']:.4f} "
        f"({cfg_mtr['regime']}) | RawFull(act)={ablation_scores['Raw_FM_FullD_Active']:.4f} | "
        f"ResFull(act)={ablation_scores['RidgeRes_FullD_Active']:.4f} | RawPLS(act)={ablation_scores['Raw_FM_SIMPLS_Active']:.4f} | "
        f"ResPLS(act)={ablation_scores['RidgeRes_SIMPLS_Active']:.4f} | Add3Wt={ablation_scores['Additive_3F_ValWeighted_Gated']:.4f} [{elapsed}s]",
        flush=True,
    )
    return unified_entry, ablation_entry


# ---------------------------------------------------------------------------
# Stage 2: Parallelized Nyström Large Dataset Evaluator (HIV & MUV)
# ---------------------------------------------------------------------------

def evaluate_large_dataset_v2(ds: str, device: "torch.device", preds_dir: Path) -> Dict[str, object]:
    import torch
    from dataset_io import CACHE_DIR, load_benchmark_dataset
    from molresk import (
        DELTA_DIMENSION,
        DELTA_OOF,
        MU_GRID,
        build_scaffold_oof_folds,
        compute_S_MM_tiled,
        compute_factor_B,
        compute_factor_E_FM,
        compute_oof_and_val_score_cls,
        fit_descriptor_residualizer,
        fit_orthonormal_simpls_basis,
        macro_observed_auc,
        paired_bootstrap_cls,
        pooled_fillzero_auc,
        predict_from_weights,
        scale_multiview_counts_on_anchor,
        select_residual_profile,
        select_stratified_scaffold_landmarks,
        spectral_factor_from_gram,
        standardize_descriptors_on_anchor,
        standardize_oof_columns,
    )

    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

    emb_dict = {
        "mtr": np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64),
        "mlm": np.load(CACHE_DIR / f"distilbert_mlm_{ds}.npz")["u"].astype(np.float64),
        "che": np.load(CACHE_DIR / f"chemeleon_{ds}.npz")["u"].astype(np.float64),
    }

    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    p_all_shared, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
    c_mv_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
    c_bin_all = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="bin_single")

    lm_local = select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)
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

    S_mv_mm = compute_S_MM_tiled(c_mv_all[lm_global], c_mv_all[lm_global], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
    S_mv_tr_cpu = compute_S_MM_tiled(c_mv_all[tr_idx], c_mv_all[lm_global], device=device, binary_fast=False).cpu()
    S_mv_va_gpu = compute_S_MM_tiled(c_mv_all[va_idx], c_mv_all[lm_global], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
    S_mv_te_gpu = compute_S_MM_tiled(c_mv_all[te_idx], c_mv_all[lm_global], device=device, binary_fast=False).to(device=device, dtype=torch.float64)

    S_bin_mm = compute_S_MM_tiled(c_bin_all[lm_global], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
    S_bin_tr_cpu = compute_S_MM_tiled(c_bin_all[tr_idx], c_bin_all[lm_global], device=device, binary_fast=True).cpu()
    S_bin_va_gpu = compute_S_MM_tiled(c_bin_all[va_idx], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)
    S_bin_te_gpu = compute_S_MM_tiled(c_bin_all[te_idx], c_bin_all[lm_global], device=device, binary_fast=True).to(device=device, dtype=torch.float64)

    fold_anc_p = [standardize_descriptors_on_anchor(d["phys_raw"], tr_idx[f_tr_loc])[0] for f_tr_loc, _ in folds]

    def build_fold_z_list(enc_name: str, lam: float, r: int) -> List[np.ndarray]:
        u_src = emb_dict[enc_name]
        out_z = []
        for k_idx, (f_tr_loc, _) in enumerate(folds):
            anc_g = tr_idx[f_tr_loc]
            u_res_k = fit_descriptor_residualizer(fold_anc_p[k_idx], u_src, anc_g, ridge_scale=lam)
            if r == -1:
                out_z.append(u_res_k)
            else:
                Q_k, _, _, _ = fit_orthonormal_simpls_basis(u_res_k[anc_g], y_tr[f_tr_loc], obs_tr[f_tr_loc], r=r)
                out_z.append(u_res_k @ Q_k)
        return out_z

    def build_full_z(enc_name: str, lam: float, r: int) -> np.ndarray:
        u_src = emb_dict[enc_name]
        u_res_full = fit_descriptor_residualizer(p_all_shared, u_src, tr_idx, ridge_scale=lam)
        if r == -1:
            return u_res_full
        Q_f, _, _, _ = fit_orthonormal_simpls_basis(u_res_full[tr_idx], y_tr, obs_tr, r=r)
        return u_res_full @ Q_f

    # Linear MFM-PLS
    best_lin_sc = -1e9
    lin_va_pred, lin_te_pred = None, None
    u_mtr = emb_dict["mtr"]
    for r in (8, 16):
        oof_l, val_l = [], []
        for f_tr_loc, f_va_loc in folds:
            anc_g = tr_idx[f_tr_loc]
            uc_k = u_mtr - u_mtr[anc_g].mean(axis=0, keepdims=True)
            _, B_l, ym_l, _ = fit_orthonormal_simpls_basis(uc_k[anc_g], y_tr[f_tr_loc], obs_tr[f_tr_loc], r=r)
            lb = np.log(np.clip(ym_l, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_l, 1e-4, 1.0 - 1e-4))
            oof_l.append(1.0 / (1.0 + np.exp(-np.clip((uc_k[tr_idx[f_va_loc]] @ B_l) + lb[None, :], -40.0, 40.0))))
            val_l.append(1.0 / (1.0 + np.exp(-np.clip((uc_k[va_idx] @ B_l) + lb[None, :], -40.0, 40.0))))
        sc_l, _, _ = compute_oof_and_val_score_cls(folds, oof_l, val_l, y_tr, obs_tr, y_va, obs_va)
        if sc_l > best_lin_sc:
            best_lin_sc = sc_l
            uc_f = u_mtr - u_mtr[tr_idx].mean(axis=0, keepdims=True)
            _, B_lf, ym_lf, _ = fit_orthonormal_simpls_basis(uc_f[tr_idx], y_tr, obs_tr, r=r)
            lbf = np.log(np.clip(ym_lf, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - ym_lf, 1e-4, 1.0 - 1e-4))
            lin_va_pred = 1.0 / (1.0 + np.exp(-np.clip((uc_f[va_idx] @ B_lf) + lbf[None, :], -40.0, 40.0)))
            lin_te_pred = 1.0 / (1.0 + np.exp(-np.clip((uc_f[te_idx] @ B_lf) + lbf[None, :], -40.0, 40.0)))
    lin_test_score = float(macro_observed_auc(y_te, lin_te_pred, obs_te))

    def build_base_tensors(mu: float, t_mode: str):
        S_mm, S_tr_c, S_va_g, S_te_g = (
            (S_mv_mm, S_mv_tr_cpu, S_mv_va_gpu, S_mv_te_gpu)
            if t_mode == "rawcount_mv"
            else (S_bin_mm, S_bin_tr_cpu, S_bin_va_gpu, S_bin_te_gpu)
        )
        Base_mm = B_mm if mu <= 0.0 else B_mm * torch.exp(-mu * (1.0 - S_mm))
        Base_va = B_va_gpu if mu <= 0.0 else B_va_gpu * torch.exp(-mu * (1.0 - S_va_g))
        Base_te = B_te_gpu if mu <= 0.0 else B_te_gpu * torch.exp(-mu * (1.0 - S_te_g))
        chunks = []
        for i in range(0, len(tr_idx), 8192):
            ie = min(i + 8192, len(tr_idx))
            b_c = B_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
            if mu > 0.0:
                s_c = S_tr_c[i:ie].to(device=device, dtype=torch.float32)
                b_c = b_c * torch.exp(-mu * (1.0 - s_c))
            chunks.append(b_c.cpu())
        return Base_mm, torch.cat(chunks, dim=0), Base_va, Base_te

    def score_folds_nystrom(base_pack, c_list: Tuple[float, ...], fm_specs_fold: List[Tuple[str, float, int, float]]) -> Tuple[float, float, float, float]:
        Base_mm, Base_tr_cpu, Base_va, _ = base_pack
        pre_z_folds = [
            (build_fold_z_list(enc_n, lam_v, r_v), eta_v)
            for enc_n, lam_v, r_v, eta_v in fm_specs_fold
            if eta_v > 0.0
        ]
        fold_phis = []
        for k_idx, (f_tr_loc, f_va_loc) in enumerate(folds):
            in_a = np.isin(lm_local, f_tr_loc)
            lm_sub_pos = np.where(in_a)[0]
            lm_sub_t = torch.tensor(lm_sub_pos, dtype=torch.long, device=device)
            lm_sub_g = lm_global[lm_sub_pos]

            K_mm_k = Base_mm[lm_sub_t][:, lm_sub_t]
            K_va_k = Base_va[:, lm_sub_t]
            z_fold_tensors = []
            for z_list, eta_v in pre_z_folds:
                z_arr = z_list[k_idx]
                z_lm_k = torch.tensor(z_arr[lm_sub_g], dtype=torch.float64, device=device)
                z_va_k = torch.tensor(z_arr[va_idx], dtype=torch.float64, device=device)
                K_mm_k = K_mm_k * compute_factor_E_FM(z_lm_k, z_lm_k, eta_v)
                K_va_k = K_va_k * compute_factor_E_FM(z_va_k, z_lm_k, eta_v)
                z_fold_tensors.append((z_arr, z_lm_k, eta_v))

            R_k, _ = spectral_factor_from_gram(K_mm_k, rel_tol=1e-7)
            R_k_32 = R_k.float()
            Phi_hv_k = (K_va_k @ R_k).cpu()

            def map_sub(sub_loc: np.ndarray) -> torch.Tensor:
                out_c = []
                for i in range(0, len(sub_loc), 8192):
                    sl = sub_loc[i : i + 8192]
                    k_c32 = Base_tr_cpu[sl][:, lm_sub_pos].to(device=device, dtype=torch.float32)
                    for z_arr, z_lm_k, eta_v in z_fold_tensors:
                        z_q = torch.tensor(z_arr[tr_idx[sl]], dtype=torch.float64, device=device)
                        k_c32 = k_c32 * compute_factor_E_FM(z_q, z_lm_k, eta_v).float()
                    out_c.append((k_c32 @ R_k_32).double().cpu())
                return torch.cat(out_c, dim=0)

            fold_phis.append((f_tr_loc, map_sub(f_tr_loc), map_sub(f_va_loc), Phi_hv_k))

        # Dispatch all 5 folds x len(c_list) L-BFGS solves in parallel!
        batch_items = [
            (k_idx, pa_k, y_tr[f_tr_loc], obs_tr[f_tr_loc], c_list, None, False)
            for k_idx, (f_tr_loc, pa_k, _, _) in enumerate(fold_phis)
        ]
        solved = solve_batch_lbfgs_parallel(batch_items, max_iter=1000)

        best = (-1e9, c_list[0], 0.0, 0.0)
        for C in c_list:
            oof_l, val_l = [], []
            for k_idx, (_, _, po_k, ph_k) in enumerate(fold_phis):
                B_k, b_k, ymk, ysk = solved[(k_idx, float(C))]
                oof_l.append(predict_from_weights(po_k, B_k, b_k, ymk, ysk, is_reg=False))
                val_l.append(predict_from_weights(ph_k, B_k, b_k, ymk, ysk, is_reg=False))
            sc, m_oof, m_val = compute_oof_and_val_score_cls(folds, oof_l, val_l, y_tr, obs_tr, y_va, obs_va)
            if sc > best[0] + 1e-12:
                best = (sc, C, m_oof, m_val)
        return best

    def fit_full_nystrom(base_pack, C: float, fm_specs_full: List[Tuple[str, float, int, float]], also_compute_oof: bool = False):
        Base_mm, Base_tr_cpu, Base_va, Base_te = base_pack
        K_mm, K_va, K_te = Base_mm, Base_va, Base_te
        z_full_tensors = []
        for enc_n, lam_v, r_v, eta_v in fm_specs_full:
            if eta_v > 0.0:
                z_arr = build_full_z(enc_n, lam_v, r_v)
                z_lm = torch.tensor(z_arr[lm_global], dtype=torch.float64, device=device)
                z_va = torch.tensor(z_arr[va_idx], dtype=torch.float64, device=device)
                z_te = torch.tensor(z_arr[te_idx], dtype=torch.float64, device=device)
                K_mm = K_mm * compute_factor_E_FM(z_lm, z_lm, eta_v)
                K_va = K_va * compute_factor_E_FM(z_va, z_lm, eta_v)
                K_te = K_te * compute_factor_E_FM(z_te, z_lm, eta_v)
                z_full_tensors.append((z_arr, z_lm, eta_v))

        R_f, _ = spectral_factor_from_gram(K_mm, rel_tol=1e-7)
        R_f_32 = R_f.float()
        Phi_va = (K_va @ R_f).cpu()
        Phi_te = (K_te @ R_f).cpu()

        phi_tr_chunks = []
        for i in range(0, len(tr_idx), 8192):
            ie = min(i + 8192, len(tr_idx))
            k_c32 = Base_tr_cpu[i:ie].to(device=device, dtype=torch.float32)
            for z_arr, z_lm, eta_v in z_full_tensors:
                z_q = torch.tensor(z_arr[tr_idx[i:ie]], dtype=torch.float64, device=device)
                k_c32 = k_c32 * compute_factor_E_FM(z_q, z_lm, eta_v).float()
            phi_tr_chunks.append((k_c32 @ R_f_32).double().cpu())
        Phi_tr = torch.cat(phi_tr_chunks, dim=0)

        solved_f = solve_batch_lbfgs_parallel([(0, Phi_tr, y_tr, obs_tr, (float(C),), None, False)], max_iter=1000)
        B_ef, b_vf, ymf, ysf = solved_f[(0, float(C))]
        p_va = predict_from_weights(Phi_va, B_ef, b_vf, ymf, ysf, is_reg=False)
        p_te = predict_from_weights(Phi_te, B_ef, b_vf, ymf, ysf, is_reg=False)

        oof_mat = None
        if also_compute_oof:
            oof_mat = np.zeros_like(y_tr, dtype=np.float64)
            pre_zf = [(build_fold_z_list(enc_n, lam_v, r_v), eta_v) for enc_n, lam_v, r_v, eta_v in fm_specs_full if eta_v > 0.0]
            fold_items = []
            fold_vas = []
            for k_idx, (f_tr_loc, f_va_loc) in enumerate(folds):
                in_a = np.isin(lm_local, f_tr_loc)
                lm_sub_pos = np.where(in_a)[0]
                lm_sub_t = torch.tensor(lm_sub_pos, dtype=torch.long, device=device)
                lm_sub_g = lm_global[lm_sub_pos]
                K_mm_k = Base_mm[lm_sub_t][:, lm_sub_t]
                z_ft = []
                for z_list, eta_v in pre_zf:
                    za = z_list[k_idx]
                    zlk = torch.tensor(za[lm_sub_g], dtype=torch.float64, device=device)
                    K_mm_k = K_mm_k * compute_factor_E_FM(zlk, zlk, eta_v)
                    z_ft.append((za, zlk, eta_v))
                R_k, _ = spectral_factor_from_gram(K_mm_k, rel_tol=1e-7)
                R_k_32 = R_k.float()

                def map_s(sub_l):
                    oc = []
                    for i in range(0, len(sub_l), 8192):
                        sl = sub_l[i : i + 8192]
                        kc = Base_tr_cpu[sl][:, lm_sub_pos].to(device=device, dtype=torch.float32)
                        for za, zlk, ev in z_ft:
                            zq = torch.tensor(za[tr_idx[sl]], dtype=torch.float64, device=device)
                            kc = kc * compute_factor_E_FM(zq, zlk, ev).float()
                        oc.append((kc @ R_k_32).double().cpu())
                    return torch.cat(oc, dim=0)

                fold_items.append((k_idx, map_s(f_tr_loc), y_tr[f_tr_loc], obs_tr[f_tr_loc], (float(C),), None, False))
                fold_vas.append((f_va_loc, map_s(f_va_loc)))

            solved_oof = solve_batch_lbfgs_parallel(fold_items, max_iter=1000)
            for k_idx, (f_va_loc, pva_phi) in enumerate(fold_vas):
                Bk, bk, ymk, ysk = solved_oof[(k_idx, float(C))]
                oof_mat[f_va_loc] = standardize_oof_columns(predict_from_weights(pva_phi, Bk, bk, ymk, ysk, is_reg=False))

        return p_va, p_te, oof_mat

    print(f"\n[Stage 2 {ds}] Profiling classical baselines...", flush=True)
    c_grid_large = (0.1, 1.0, 10.0, 100.0)
    classical_arms = {}
    base_mv_packs = {}
    for t_mode, arm_name in (("bin_single", "Exact_B_Tbin"), ("rawcount_mv", "Exact_B_TMV")):
        best_c = (-1e9, 0.0, 1.0, 0.0, 0.0)
        for mu in MU_GRID:
            b_pack = build_base_tensors(mu, t_mode)
            if t_mode == "rawcount_mv":
                base_mv_packs[mu] = b_pack
            sc, c_win, m_oof, m_val = score_folds_nystrom(b_pack, c_grid_large, [])
            if sc > best_c[0] + 1e-12:
                best_c = (sc, mu, c_win, m_oof, m_val)
        sc_s, mu_s, c_s, oof_s, val_s = best_c
        b_win_pack = base_mv_packs[mu_s] if t_mode == "rawcount_mv" else build_base_tensors(mu_s, t_mode)
        p_va, p_te, _ = fit_full_nystrom(b_win_pack, c_s, [])
        classical_arms[arm_name] = {
            "mu": mu_s, "C": c_s, "score_comb": sc_s, "metric_oof": oof_s, "metric_val": val_s,
            "val_refit": macro_observed_auc(y_va, p_va, obs_va),
            "pred_val": p_va, "pred_test": p_te,
            "test_score": macro_observed_auc(y_te, p_te, obs_te),
        }

    base_tmv = classical_arms["Exact_B_TMV"]
    mu0, c0, s0, oof0, val0 = (
        float(base_tmv["mu"]), float(base_tmv["C"]),
        float(base_tmv["score_comb"]), float(base_tmv["metric_oof"]), float(base_tmv["metric_val"]),
    )
    val_refit_0 = float(base_tmv["val_refit"])
    base_pack_mu0 = base_mv_packs[mu0]
    eta_large = (0.15, 0.3)
    c_fm_large = (1.0, 10.0, 100.0)

    def build_large_cell_table(enc_name: str, lam_list: Tuple[float, ...]):
        tbl: Dict[Tuple[float, int, float], Tuple[float, float, float, float, float]] = {}
        for idx_l, lam in enumerate(lam_list):
            t_lam = time.time()
            for r in (8, 16, -1):
                for eta in eta_large:
                    sc, c_w, m_oof, m_val = score_folds_nystrom(base_pack_mu0, c_fm_large, [(enc_name, lam, r, eta)])
                    tbl[(lam, r, eta)] = (sc, mu0, c_w, m_oof, m_val)
            print(f"  [{ds} {enc_name}] lam={lam} ({idx_l+1}/{len(lam_list)}) done in {time.time()-t_lam:.1f}s", flush=True)
        return tbl

    def materialize_large(tbl, enc_name: str, lam_sub: Tuple[float, ...], save_oof: bool = False):
        cfg, top_pos = select_from_grid_table(tbl, lam_sub, (8, 16, -1), eta_large, s0, mu0, c0, oof0, val0, DELTA_OOF, False)
        r_num = -1 if cfg["r"] == "inf" else int(cfg["r"])
        specs_win = [(enc_name, float(cfg["lam"]), r_num, float(cfg["eta"]))] if float(cfg["eta"]) > 0.0 else []
        p_va_u, p_te_u, oof_u = fit_full_nystrom(base_pack_mu0, float(cfg["C"]), specs_win, also_compute_oof=save_oof)
        cfg["val_refit"] = macro_observed_auc(y_va, p_va_u, obs_va)
        return {
            "chosen": cfg,
            "pred_val": p_va_u,
            "pred_test": p_te_u,
            "oof_mat": oof_u,
            "test_score": macro_observed_auc(y_te, p_te_u, obs_te),
            "top_pos": top_pos,
        }

    print(f"  [{ds}] Profiling mtr / mlm / che across LAMBDA_GRID...", flush=True)
    tbl_mtr = build_large_cell_table("mtr", LAMBDA_GRID)
    res_mtr_001 = materialize_large(tbl_mtr, "mtr", (0.01,), save_oof=False)
    res_mtr = materialize_large(tbl_mtr, "mtr", LAMBDA_GRID, save_oof=True)

    tbl_mlm = build_large_cell_table("mlm", LAMBDA_GRID)
    res_mlm = materialize_large(tbl_mlm, "mlm", LAMBDA_GRID, save_oof=False)

    tbl_che = build_large_cell_table("che", LAMBDA_GRID)
    res_che = materialize_large(tbl_che, "che", LAMBDA_GRID, save_oof=False)

    # Dual 1D + 2D
    single_candidates = [
        ("K_base", s0, val_refit_0, base_tmv["pred_val"], base_tmv["pred_test"], {"mode": "K_base", "mu": mu0, "C": c0}),
        ("1D_MolDeBERTa", float(res_mtr["chosen"]["score_comb"]), float(res_mtr["chosen"]["val_refit"]), res_mtr["pred_val"], res_mtr["pred_test"], res_mtr["chosen"]),
        ("2D_CheMeleon", float(res_che["chosen"]["score_comb"]), float(res_che["chosen"]["val_refit"]), res_che["pred_val"], res_che["pred_test"], res_che["chosen"]),
    ]
    best_single = max(single_candidates, key=lambda x: x[1])
    _, _, _, r1_top, eta1_top, lam1_top = res_mtr["top_pos"]
    _, _, _, r2_top, eta2_top, lam2_top = res_che["top_pos"]

    best_dual_cell = (-1e9, 0.5, 0.5, c0, 0.0, 0.0)
    for w1, w2 in DUAL_WEIGHT_GRID:
        sc_d, c_w, oof_d, val_d = score_folds_nystrom(
            base_pack_mu0, c_fm_large,
            [("mtr", lam1_top, r1_top, w1 * eta1_top), ("che", lam2_top, r2_top, w2 * eta2_top)],
        )
        if sc_d > best_dual_cell[0] + 1e-12:
            best_dual_cell = (sc_d, w1, w2, c_w, oof_d, val_d)

    sc_d, w1_d, w2_d, c_d, oof_d, val_d = best_dual_cell
    p_va_d, p_te_d, _ = fit_full_nystrom(
        base_pack_mu0, c_d,
        [("mtr", lam1_top, r1_top, w1_d * eta1_top), ("che", lam2_top, r2_top, w2_d * eta2_top)],
    )
    val_rf_d = macro_observed_auc(y_va, p_va_d, obs_va)

    if sc_d >= best_single[1] + DELTA_OOF:
        dual_pred_val, dual_pred_test = p_va_d, p_te_d
        dual_cfg = {
            "regime": "dual_1d_2d_active",
            "mu": mu0, "C": c_d,
            "eta1": round(w1_d * eta1_top, 4), "r1": "inf" if r1_top == -1 else r1_top, "lam1": lam1_top,
            "eta2": round(w2_d * eta2_top, 4), "r2": "inf" if r2_top == -1 else r2_top, "lam2": lam2_top,
            "score_comb": sc_d, "metric_oof": oof_d, "metric_val": val_d, "val_refit": val_rf_d,
        }
    else:
        dual_pred_val, dual_pred_test = best_single[3], best_single[4]
        dual_cfg = {
            "regime": f"fallback_to_{best_single[0]}",
            "base_choice": best_single[5],
            "score_comb": best_single[1],
            "val_refit": best_single[2],
        }

    np.savez_compressed(
        preds_dir / f"oof_st_v2_{ds}.npz",
        oof_preds=res_mtr["oof_mat"],
        val_preds=res_mtr["pred_val"],
        test_preds=res_mtr["pred_test"],
        chosen_json=json.dumps(res_mtr["chosen"]),
    )
    np.savez_compressed(
        preds_dir / f"{ds}_all_arms.npz",
        Linear_MFM_PLS_val=lin_va_pred.astype(np.float32),
        Linear_MFM_PLS_test=lin_te_pred.astype(np.float32),
        Exact_B_Tbin_val=classical_arms["Exact_B_Tbin"]["pred_val"].astype(np.float32),
        Exact_B_Tbin_test=classical_arms["Exact_B_Tbin"]["pred_test"].astype(np.float32),
        Exact_B_TMV_val=base_tmv["pred_val"].astype(np.float32),
        Exact_B_TMV_test=base_tmv["pred_test"].astype(np.float32),
        MolResK_1D_MolDeBERTa_lam001_val=res_mtr_001["pred_val"].astype(np.float32),
        MolResK_1D_MolDeBERTa_lam001_test=res_mtr_001["pred_test"].astype(np.float32),
        MolResK_1D_MolDeBERTa_val=res_mtr["pred_val"].astype(np.float32),
        MolResK_1D_MolDeBERTa_test=res_mtr["pred_test"].astype(np.float32),
        MolResK_1D_DistilBERT_val=res_mlm["pred_val"].astype(np.float32),
        MolResK_1D_DistilBERT_test=res_mlm["pred_test"].astype(np.float32),
        MolResK_2D_CheMeleon_val=res_che["pred_val"].astype(np.float32),
        MolResK_2D_CheMeleon_test=res_che["pred_test"].astype(np.float32),
        MolResK_Dual_1D_2D_val=dual_pred_val.astype(np.float32),
        MolResK_Dual_1D_2D_test=dual_pred_test.astype(np.float32),
    )

    _, info_m001 = fit_descriptor_residualizer(p_all_shared, emb_dict["mtr"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_m1 = fit_descriptor_residualizer(p_all_shared, emb_dict["mtr"], tr_idx, ridge_scale=1.0, return_diagnostics=True)
    _, info_c001 = fit_descriptor_residualizer(p_all_shared, emb_dict["che"], tr_idx, ridge_scale=0.01, return_diagnostics=True)
    _, info_c1 = fit_descriptor_residualizer(p_all_shared, emb_dict["che"], tr_idx, ridge_scale=1.0, return_diagnostics=True)

    top_m = res_mtr["top_pos"]
    out = {
        "dataset": ds,
        "is_reg": False,
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Linear_MFM_PLS": round(float(lin_test_score), 4),
            "Exact_B_Tbin": round(float(classical_arms["Exact_B_Tbin"]["test_score"]), 4),
            "Exact_B_TMV": round(float(base_tmv["test_score"]), 4),
            "MolResK_1D_MolDeBERTa_lam001": round(float(res_mtr_001["test_score"]), 4),
            "MolResK_1D_MolDeBERTa": round(float(res_mtr["test_score"]), 4),
            "MolResK_1D_DistilBERT": round(float(res_mlm["test_score"]), 4),
            "MolResK_2D_CheMeleon": round(float(res_che["test_score"]), 4),
            "MolResK_Dual_1D_2D": round(float(macro_observed_auc(y_te, dual_pred_test, obs_te)), 4),
        },
        "chosen_configs": {
            "Exact_B_TMV": {k: base_tmv[k] for k in ("mu", "C", "score_comb", "metric_oof", "metric_val", "val_refit")},
            "MolResK_1D_MolDeBERTa_lam001": res_mtr_001["chosen"],
            "MolResK_1D_MolDeBERTa": res_mtr["chosen"],
            "MolResK_1D_DistilBERT": res_mlm["chosen"],
            "MolResK_2D_CheMeleon": res_che["chosen"],
            "MolResK_Dual_1D_2D": dual_cfg,
        },
        "top_positive_candidate_mtr": {
            "score_comb": top_m[0], "mu": top_m[1], "C": top_m[2],
            "r": "inf" if top_m[3] == -1 else top_m[3], "eta": top_m[4], "lam": top_m[5],
            "delta_S_vs_K_base": round(float(top_m[0] - s0), 6),
        },
        "collinearity_r2": {
            "MolDeBERTa_lam0.01": round(float(info_m001["r2_collinear"]), 4),
            "MolDeBERTa_lam1.0": round(float(info_m1["r2_collinear"]), 4),
            "CheMeleon_lam0.01": round(float(info_c001["r2_collinear"]), 4),
            "CheMeleon_lam1.0": round(float(info_c1["r2_collinear"]), 4),
        },
        "pooled_fillzero_diagnostic": {
            "Exact_B_TMV": round(float(pooled_fillzero_auc(y_te, base_tmv["pred_test"], obs_te)), 4),
            "MolResK_1D_MolDeBERTa": round(float(pooled_fillzero_auc(y_te, res_mtr["pred_test"], obs_te)), 4),
            "MolResK_Dual_1D_2D": round(float(pooled_fillzero_auc(y_te, dual_pred_test, obs_te)), 4),
        },
        "paired_bootstrap_vs_Exact_B_TMV": {
            "MolDeBERTa_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, res_mtr["pred_test"], base_tmv["pred_test"]),
            "CheMeleon_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, res_che["pred_test"], base_tmv["pred_test"]),
            "Dual_vs_B_TMV": paired_bootstrap_cls(y_te, obs_te, dual_pred_test, base_tmv["pred_test"]),
        },
    }
    print(
        f"[Stage 2 DONE {ds:11s}] B_TMV={out['scores']['Exact_B_TMV']:.4f} | "
        f"mtr={out['scores']['MolResK_1D_MolDeBERTa']:.4f} ({res_mtr['chosen']['regime']}) | "
        f"Dual={out['scores']['MolResK_Dual_1D_2D']:.4f} [{out['elapsed_s']}s]",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Stage 3: Multi-Task MolResK-MTL (Parallelized L-BFGS + Saved Predictions)
# ---------------------------------------------------------------------------

def evaluate_mtl_cls_panel_v2(ds: str, device: "torch.device", preds_dir: Path) -> Dict[str, object]:
    import torch
    from dataset_io import CACHE_DIR, load_benchmark_dataset
    from run_unified_13task_val_upgrade import _build_mtl_cls_coords
    from molresk import (
        DELTA_OOF,
        build_oof_signed_higham_corr,
        build_scaffold_oof_folds,
        compute_oof_and_val_score_cls,
        macro_observed_auc,
        paired_bootstrap_cls,
        pooled_fillzero_auc,
        predict_from_weights,
        select_stratified_scaffold_landmarks,
        standardize_oof_columns,
    )

    t0 = time.time()
    d = load_benchmark_dataset(ds, device)
    is_large = bool(d["large"])
    tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
    y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
    y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
    y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]
    n_tasks = y_tr.shape[1]

    st_cache = np.load(preds_dir / f"oof_st_v2_{ds}.npz", allow_pickle=False)
    ch = json.loads(str(st_cache["chosen_json"]))
    mu_hat = float(ch["mu"])
    eta_hat = float(ch["eta"])
    r_hat = -1 if ch["r"] == "inf" else int(ch["r"])
    c_hat = float(ch["C"])
    lam_hat = float(ch.get("lam", 50.0))

    if n_tasks == 1:
        p_va = st_cache["val_preds"]
        p_te = st_cache["test_preds"]
        auc_te = macro_observed_auc(y_te, p_te, obs_te)
        np.savez_compressed(preds_dir / f"mtl_cls_{ds}.npz", val_preds=p_va.astype(np.float32), test_preds=p_te.astype(np.float32))
        return {
            "dataset": ds, "tasks": 1, "correlation_protocol": "single_task_identity",
            "elapsed_s": round(time.time() - t0, 2),
            "scores": {"Rho0_SingleTask": round(auc_te, 4), "MolResK_MTL": round(auc_te, 4)},
            "selected_rho": 0.0, "selected_C": c_hat,
        }

    u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
    folds = build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
    lm_global = tr_idx[select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)] if is_large else None

    Phi_full_tr, Phi_full_eval = _build_mtl_cls_coords(
        d, u_mtr, tr_idx, {"val": va_idx, "test": te_idx}, device,
        mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat, landmarks_idx=lm_global,
    )
    Phi_full_tr_cpu = Phi_full_tr.cpu()
    Phi_full_eval_cpu = {k: v.cpu() for k, v in Phi_full_eval.items()}

    # Build outer fold coords and all 25 nested inner-fold coords, then solve nested inner folds in parallel!
    fold_phis = []
    inner_jobs = []
    inner_meta = []
    for f_no, (f_tr_loc, f_va_loc) in enumerate(folds):
        anc_idx = tr_idx[f_tr_loc]
        pa, pe = _build_mtl_cls_coords(
            d, u_mtr, anc_idx, {"oof_val": tr_idx[f_va_loc], "hold_val": va_idx}, device,
            mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat, landmarks_idx=lm_global,
        )
        fold_phis.append((f_tr_loc, f_va_loc, pa.cpu(), {k: v.cpu() for k, v in pe.items()}))
        for in_no, (inner_tr, inner_ho) in enumerate(build_scaffold_oof_folds(d["smiles"][anc_idx], n_folds=5)):
            if not len(inner_tr) or not len(inner_ho):
                continue
            tr_i, ho_i = anc_idx[inner_tr], anc_idx[inner_ho]
            phi_in, q_in = _build_mtl_cls_coords(
                d, u_mtr, tr_i, {"hold": ho_i}, device, mu=mu_hat, eta=eta_hat, r=r_hat, lam=lam_hat, landmarks_idx=lm_global
            )
            slot = len(inner_jobs)
            inner_jobs.append((slot, phi_in.cpu(), d["y"][tr_i], d["observed"][tr_i], (c_hat,), np.eye(n_tasks), False))
            inner_meta.append((f_no, inner_ho, q_in["hold"].cpu()))

    solved_inner = solve_batch_lbfgs_parallel(inner_jobs, max_iter=1000)
    nested_preds = [np.full((len(f_tr_loc), n_tasks), np.nan, dtype=np.float64) for f_tr_loc, _, _, _ in fold_phis]
    for slot, (f_no, inner_ho, q_hold) in enumerate(inner_meta):
        w, b, ym, ys = solved_inner[(slot, float(c_hat))]
        nested_preds[f_no][inner_ho] = standardize_oof_columns(predict_from_weights(q_hold, w, b, ym, ys, is_reg=False))
    fold_oof_corrs = [build_oof_signed_higham_corr(np_arr) for np_arr in nested_preds]

    c_candidates = sorted(set([0.1, 1.0, 10.0, c_hat])) if not is_large else sorted(set([1.0, 10.0, c_hat]))

    # Solve rho = 0 outer folds + full refit in parallel
    rho0_jobs = [
        (k_idx, pa, y_tr[f_tr_loc], obs_tr[f_tr_loc], (c_hat,), np.eye(n_tasks), False)
        for k_idx, (f_tr_loc, _, pa, _) in enumerate(fold_phis)
    ] + [(99, Phi_full_tr_cpu, y_tr, obs_tr, (c_hat,), np.eye(n_tasks), False)]
    solved_rho0 = solve_batch_lbfgs_parallel(rho0_jobs, max_iter=1000)

    fold_oof_0, fold_val_0 = [], []
    oof_st = np.full_like(y_tr, np.nan, dtype=np.float64)
    for k_idx, (_, f_va_loc, _, pe) in enumerate(fold_phis):
        B_e, b_v, ym, ys = solved_rho0[(k_idx, float(c_hat))]
        po = predict_from_weights(pe["oof_val"], B_e, b_v, ym, ys, is_reg=False)
        pv = predict_from_weights(pe["hold_val"], B_e, b_v, ym, ys, is_reg=False)
        fold_oof_0.append(po)
        fold_val_0.append(pv)
        oof_st[f_va_loc] = standardize_oof_columns(po)
    sc_0, _, _ = compute_oof_and_val_score_cls(folds, fold_oof_0, fold_val_0, y_tr, obs_tr, y_va, obs_va)
    Om_oof_full = build_oof_signed_higham_corr(oof_st)

    B_e0, b_v0, ym0, ys0 = solved_rho0[(99, float(c_hat))]
    p_va_0 = predict_from_weights(Phi_full_eval_cpu["val"], B_e0, b_v0, ym0, ys0, is_reg=False)
    p_te_0 = predict_from_weights(Phi_full_eval_cpu["test"], B_e0, b_v0, ym0, ys0, is_reg=False)
    val_only_0 = macro_observed_auc(y_va, p_va_0, obs_va)
    test_auc_0 = macro_observed_auc(y_te, p_te_0, obs_te)

    # First solve full-train across all (rho, C) in parallel to screen val_sc >= val_only_0
    full_rc_jobs = []
    rc_keys = []
    for r_i, rho in enumerate((0.25, 0.5, 0.75, 1.0)):
        Om_full_r = (1.0 - rho) * np.eye(n_tasks) + rho * Om_oof_full
        full_rc_jobs.append((r_i, Phi_full_tr_cpu, y_tr, obs_tr, tuple(c_candidates), Om_full_r, False))
        rc_keys.append((r_i, rho))
    solved_full_rc = solve_batch_lbfgs_parallel(full_rc_jobs, max_iter=1000)

    best_pos = (-1e9, 0.0, c_hat, p_va_0, p_te_0)
    eligible_rc = []
    for r_i, rho in rc_keys:
        for C in c_candidates:
            B_ef, b_vf, ymf, ysf = solved_full_rc[(r_i, float(C))]
            p_va = predict_from_weights(Phi_full_eval_cpu["val"], B_ef, b_vf, ymf, ysf, is_reg=False)
            if macro_observed_auc(y_va, p_va, obs_va) >= val_only_0:
                eligible_rc.append((r_i, rho, float(C), B_ef, b_vf, ymf, ysf, p_va))

    if eligible_rc:
        fold_rc_jobs = []
        for idx_e, (_, rho, C, *_rest) in enumerate(eligible_rc):
            for fold_no, (f_tr_loc, _, pa, _) in enumerate(fold_phis):
                Om_f = (1.0 - rho) * np.eye(n_tasks) + rho * fold_oof_corrs[fold_no]
                fold_rc_jobs.append((idx_e * 10 + fold_no, pa, y_tr[f_tr_loc], obs_tr[f_tr_loc], (C,), Om_f, False))
        solved_fold_rc = solve_batch_lbfgs_parallel(fold_rc_jobs, max_iter=1000)

        for idx_e, (_, rho, C, B_ef, b_vf, ymf, ysf, p_va) in enumerate(eligible_rc):
            fold_oof_r, fold_val_r = [], []
            for fold_no, (_, _, _, pe) in enumerate(fold_phis):
                B_f, b_f, ymf_k, ysf_k = solved_fold_rc[(idx_e * 10 + fold_no, C)]
                fold_oof_r.append(predict_from_weights(pe["oof_val"], B_f, b_f, ymf_k, ysf_k, is_reg=False))
                fold_val_r.append(predict_from_weights(pe["hold_val"], B_f, b_f, ymf_k, ysf_k, is_reg=False))
            sc, _, _ = compute_oof_and_val_score_cls(folds, fold_oof_r, fold_val_r, y_tr, obs_tr, y_va, obs_va)
            if sc > best_pos[0] + 1e-12:
                p_te = predict_from_weights(Phi_full_eval_cpu["test"], B_ef, b_vf, ymf, ysf, is_reg=False)
                best_pos = (sc, rho, C, p_va, p_te)

    if best_pos[0] >= sc_0 + DELTA_OOF:
        rho_win, c_win, pred_va_win, pred_te_win = best_pos[1], best_pos[2], best_pos[3], best_pos[4]
    else:
        rho_win, c_win, pred_va_win, pred_te_win = 0.0, c_hat, p_va_0, p_te_0

    np.savez_compressed(
        preds_dir / f"mtl_cls_{ds}.npz",
        val_preds=pred_va_win.astype(np.float32),
        test_preds=pred_te_win.astype(np.float32),
        rho0_test_preds=p_te_0.astype(np.float32),
    )
    test_auc_mtl = macro_observed_auc(y_te, pred_te_win, obs_te)
    res = {
        "dataset": ds,
        "tasks": n_tasks,
        "correlation_protocol": "nested_scaffold_oof_v2",
        "elapsed_s": round(time.time() - t0, 2),
        "scores": {
            "Rho0_SingleTask": round(test_auc_0, 4),
            "MolResK_MTL": round(test_auc_mtl, 4),
        },
        "pooled_fillzero_diagnostic": {
            "MolResK_MTL": round(float(pooled_fillzero_auc(y_te, pred_te_win, obs_te)), 4),
        },
        "selected_rho": rho_win,
        "selected_C": c_win,
        "paired_bootstrap_vs_Rho0": paired_bootstrap_cls(y_te, obs_te, pred_te_win, p_te_0),
    }
    print(f"[Stage 3A MTL CLS {ds:10s}] Rho0={res['scores']['Rho0_SingleTask']:.4f} -> MTL={res['scores']['MolResK_MTL']:.4f} (rho={rho_win}) [{res['elapsed_s']}s]", flush=True)
    return res


def evaluate_mtl_adme_union_v2(device: "torch.device", preds_dir: Path) -> Dict[str, object]:
    import torch
    from dataset_io import ADME_TASKS, CACHE_DIR, load_benchmark_dataset
    from molresk import (
        DELTA_OOF,
        build_oof_signed_higham_corr,
        compute_S_MM_tiled,
        compute_factor_B,
        compute_factor_E_FM,
        fit_descriptor_residualizer,
        fit_orthonormal_simpls_basis,
        paired_bootstrap_reg,
        pearson_r,
        predict_from_weights,
        reg_secondary_metrics,
        scale_multiview_counts_on_anchor,
        spectral_factor_from_gram,
        standardize_descriptors_on_anchor,
        standardize_oof_columns,
    )

    ds_objs = {ep: load_benchmark_dataset(ep, device) for ep in ADME_TASKS}
    u_mtr_objs = {ep: np.load(CACHE_DIR / f"moldeberta_mtr_{ep}.npz")["u"].astype(np.float64) for ep in ADME_TASKS}
    st_caches = {ep: np.load(preds_dir / f"oof_st_v2_{ep}.npz", allow_pickle=False) for ep in ADME_TASKS}

    smi_to_uid: Dict[str, int] = {}
    phys_list, fp_list, mtr_list = [], [], []
    n_eps = len(ADME_TASKS)
    Y_union_list, OBS_union_list = [], []
    row_to_uid: Dict[str, np.ndarray] = {}
    train_rel_time: List[Dict[int, float]] = []

    for j, ep in enumerate(ADME_TASKS):
        d = ds_objs[ep]
        u_m = u_mtr_objs[ep]
        uids = np.empty(len(d["smiles"]), dtype=np.int64)
        for i, smi in enumerate(d["smiles"]):
            s_str = str(smi)
            if s_str not in smi_to_uid:
                uid = len(phys_list)
                smi_to_uid[s_str] = uid
                phys_list.append(d["phys_raw"][i])
                fp_list.append(d["fp"][i])
                mtr_list.append(u_m[i])
                Y_union_list.append(np.zeros(n_eps, dtype=np.float64))
                OBS_union_list.append(np.zeros(n_eps, dtype=bool))
                train_rel_time.append({})
            uid = smi_to_uid[s_str]
            uids[i] = uid
            if d["observed"][i, 0]:
                Y_union_list[uid][j] = float(d["y"][i, 0])
                OBS_union_list[uid][j] = True
        row_to_uid[ep] = uids
        tr_ep = d["split_train"]
        n_tr_ep = max(len(tr_ep), 1)
        for rank_idx, row_i in enumerate(tr_ep):
            train_rel_time[int(uids[row_i])][j] = float(rank_idx) / float(n_tr_ep)

    phys_U = np.asarray(phys_list, dtype=np.float64)
    fp_U = np.asarray(fp_list, dtype=np.float32)
    mtr_U = np.asarray(mtr_list, dtype=np.float64)
    Y_U = np.asarray(Y_union_list, dtype=np.float64)
    OBS_U = np.asarray(OBS_union_list, dtype=bool)

    results_adme = {}
    for t_idx, target_ep in enumerate(ADME_TASKS):
        t_ep0 = time.time()
        d_t = ds_objs[target_ep]
        uids_t = row_to_uid[target_ep]
        va_rows, te_rows = d_t["split_val"], d_t["split_test"]
        va_uids, te_uids = uids_t[va_rows], uids_t[te_rows]

        holdout_uids = set(va_uids.tolist()) | set(te_uids.tolist())
        M_s1 = OBS_U.copy()
        for q_idx, q_ep in enumerate(ADME_TASKS):
            tr_uids_q = set(row_to_uid[q_ep][ds_objs[q_ep]["split_train"]].tolist())
            for u in range(len(phys_U)):
                if (u in holdout_uids) or (u not in tr_uids_q):
                    M_s1[u, q_idx] = False

        raw_anc_uids = np.where(M_s1.any(axis=1))[0]

        def chrono_key(u: int) -> Tuple[float, int]:
            rt = train_rel_time[u]
            if t_idx in rt:
                return (rt[t_idx], u)
            return (max(rt.values()) if rt else 0.5, u)

        anc_uids = np.asarray(sorted(raw_anc_uids.tolist(), key=chrono_key), dtype=np.int64)
        ch_t = json.loads(str(st_caches[target_ep]["chosen_json"]))
        mu_hat = float(ch_t["mu"])
        eta_hat = float(ch_t["eta"])
        r_hat = -1 if ch_t["r"] == "inf" else int(ch_t["r"])
        c_hat = float(ch_t["C"])
        lam_hat = float(ch_t.get("lam", 0.01))
        c_candidates = sorted(set([0.1, 1.0, 10.0, 100.0, 1000.0, c_hat]))

        def build_union_phi(anc_sub: np.ndarray, eval_uid_dict: Dict[str, np.ndarray], mask_sub: np.ndarray):
            p_all_sub, _ = standardize_descriptors_on_anchor(phys_U, anc_sub)
            P_a = torch.tensor(p_all_sub[anc_sub], dtype=torch.float64, device=device)
            B_a, gamma_u = compute_factor_B(P_a, P_a, d_t["w0"], None)
            c_mv_sub = scale_multiview_counts_on_anchor(fp_U, anc_sub, mode="rawcount_mv")
            S_a = compute_S_MM_tiled(c_mv_sub[anc_sub], c_mv_sub[anc_sub], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
            K_a = B_a if mu_hat <= 0.0 else B_a * torch.exp(-mu_hat * (1.0 - S_a))

            if eta_hat > 0.0:
                u_perp_sub = fit_descriptor_residualizer(p_all_sub, mtr_U, anc_sub, ridge_scale=lam_hat)
                Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_perp_sub[anc_sub], Y_U[anc_sub], mask_sub, r=r_hat)
                z_sub_all = u_perp_sub @ Q_r
                z_a = torch.tensor(z_sub_all[anc_sub], dtype=torch.float64, device=device)
                K_a = K_a * compute_factor_E_FM(z_a, z_a, eta_hat)
            else:
                z_sub_all, z_a = None, None

            R_proj, _ = spectral_factor_from_gram(K_a)
            Phi_a = (K_a @ R_proj).cpu()
            Phi_eval = {}
            for k_name, q_uids in eval_uid_dict.items():
                Pq = torch.tensor(p_all_sub[q_uids], dtype=torch.float64, device=device)
                Bq, _ = compute_factor_B(Pq, P_a, d_t["w0"], gamma_u)
                Sq = compute_S_MM_tiled(c_mv_sub[q_uids], c_mv_sub[anc_sub], device=device, binary_fast=False).to(device=device, dtype=torch.float64)
                Kq = Bq if mu_hat <= 0.0 else Bq * torch.exp(-mu_hat * (1.0 - Sq))
                if eta_hat > 0.0 and z_sub_all is not None:
                    zq = torch.tensor(z_sub_all[q_uids], dtype=torch.float64, device=device)
                    Kq = Kq * compute_factor_E_FM(zq, z_a, eta_hat)
                Phi_eval[k_name] = (Kq @ R_proj).cpu()
            return Phi_a, Phi_eval

        edges = np.linspace(0, len(anc_uids), 5, dtype=np.int64)
        fold_data = []
        oof_std_blocks = []

        for k in range(1, 4):
            anc_k = anc_uids[np.arange(0, edges[k], dtype=np.int64)]
            val_k = anc_uids[np.arange(edges[k], edges[k + 1], dtype=np.int64)]
            mask_k = M_s1[anc_k]
            pa_k, pe_k = build_union_phi(anc_k, {"oof_val": val_k, "hold_val": va_uids}, mask_k)
            s_0k = solve_batch_lbfgs_parallel([(0, pa_k, Y_U[anc_k], mask_k, (c_hat,), np.eye(n_eps), True)], max_iter=1000)
            B_0k, b_0k, ym_0k, ys_0k = s_0k[(0, float(c_hat))]
            p_oof_0k = predict_from_weights(pe_k["oof_val"], B_0k, b_0k, ym_0k, ys_0k, is_reg=True)
            p_val_0k = predict_from_weights(pe_k["hold_val"], B_0k, b_0k, ym_0k, ys_0k, is_reg=True)
            oof_std_blocks.append(standardize_oof_columns(p_oof_0k))

            if len(oof_std_blocks) >= 2:
                Om_oof_k = build_oof_signed_higham_corr(np.concatenate(oof_std_blocks[:-1], axis=0))
            else:
                half = len(anc_k) // 2
                anc_1a, anc_1b = anc_k[:half], anc_k[half:]
                pa_1a, pe_1b = build_union_phi(anc_1a, {"half_b": anc_1b}, M_s1[anc_1a])
                s_1a = solve_batch_lbfgs_parallel([(0, pa_1a, Y_U[anc_1a], M_s1[anc_1a], (c_hat,), np.eye(n_eps), True)], max_iter=1000)
                B_1a, b_1a, ym_1a, ys_1a = s_1a[(0, float(c_hat))]
                Om_oof_k = build_oof_signed_higham_corr(standardize_oof_columns(predict_from_weights(pe_1b["half_b"], B_1a, b_1a, ym_1a, ys_1a, is_reg=True)))

            fold_data.append({
                "anc_k": anc_k, "val_k": val_k, "mask_k": mask_k,
                "pa_k": pa_k, "pe_k": pe_k, "p_oof_0k": p_oof_0k, "p_val_0k": p_val_0k, "Om_oof_k": Om_oof_k,
            })

        Phi_full_anc, Phi_full_eval = build_union_phi(anc_uids, {"val": va_uids, "test": te_uids}, M_s1[anc_uids])
        Om_oof_full = build_oof_signed_higham_corr(np.concatenate(oof_std_blocks, axis=0))
        y_va_t = d_t["y"][va_rows, 0]
        y_te_t = d_t["y"][te_rows, 0]

        def score_union_folds(fold_oof_t: List[np.ndarray], fold_val_t: List[np.ndarray]) -> Tuple[float, float, float]:
            oof_rs, v_weights, a_weights, valid_vals = [], [], [], []
            for fd, p_o, p_v in zip(fold_data, fold_oof_t, fold_val_t):
                m_t = M_s1[fd["val_k"], t_idx]
                if m_t.sum() >= 3:
                    oof_rs.append(pearson_r(Y_U[fd["val_k"][m_t], t_idx], p_o[m_t]))
                    v_weights.append(float(m_t.sum()))
                a_weights.append(float(M_s1[fd["anc_k"], t_idx].sum()))
                valid_vals.append(p_v)
            v_w = np.asarray(v_weights, dtype=np.float64)
            a_w = np.asarray(a_weights, dtype=np.float64)
            m_oof = float(np.sum(v_w * np.asarray(oof_rs)) / max(float(v_w.sum()), 1.0)) if oof_rs else 0.0
            w_norm = a_w / max(float(a_w.sum()), 1.0)
            m_val = pearson_r(y_va_t, sum(w * pv for w, pv in zip(w_norm, valid_vals)))
            return 0.5 * m_val + 0.5 * m_oof, m_oof, m_val

        sc_0, _, _ = score_union_folds(
            [fd["p_oof_0k"][:, t_idx] for fd in fold_data],
            [fd["p_val_0k"][:, t_idx] for fd in fold_data],
        )
        s_0f = solve_batch_lbfgs_parallel([(0, Phi_full_anc, Y_U[anc_uids], M_s1[anc_uids], (c_hat,), np.eye(n_eps), True)], max_iter=1000)
        B_0f, b_0f, ym_0f, ys_0f = s_0f[(0, float(c_hat))]
        p_va_0 = predict_from_weights(Phi_full_eval["val"], B_0f, b_0f, ym_0f, ys_0f, is_reg=True)[:, t_idx]
        p_te_0 = predict_from_weights(Phi_full_eval["test"], B_0f, b_0f, ym_0f, ys_0f, is_reg=True)[:, t_idx]
        test_r_0 = pearson_r(y_te_t, p_te_0)

        # Parallelize all (rho, C) across full + 3 folds!
        rc_jobs = []
        for r_i, rho in enumerate((0.25, 0.5, 0.75, 1.0)):
            Om_r_full = (1.0 - rho) * np.eye(n_eps) + rho * Om_oof_full
            rc_jobs.append((r_i * 10 + 9, Phi_full_anc, Y_U[anc_uids], M_s1[anc_uids], tuple(c_candidates), Om_r_full, True))
            for f_no, fd in enumerate(fold_data):
                Om_f = (1.0 - rho) * np.eye(n_eps) + rho * fd["Om_oof_k"]
                rc_jobs.append((r_i * 10 + f_no, fd["pa_k"], Y_U[fd["anc_k"]], fd["mask_k"], tuple(c_candidates), Om_f, True))
        solved_rc = solve_batch_lbfgs_parallel(rc_jobs, max_iter=1000)

        best = (-1e9, 0.0, c_hat, p_va_0, p_te_0)
        for r_i, rho in enumerate((0.25, 0.5, 0.75, 1.0)):
            for C in c_candidates:
                f_oofs, f_vals = [], []
                for f_no, fd in enumerate(fold_data):
                    B_k, b_k, ymk, ysk = solved_rc[(r_i * 10 + f_no, float(C))]
                    f_oofs.append(predict_from_weights(fd["pe_k"]["oof_val"], B_k, b_k, ymk, ysk, is_reg=True)[:, t_idx])
                    f_vals.append(predict_from_weights(fd["pe_k"]["hold_val"], B_k, b_k, ymk, ysk, is_reg=True)[:, t_idx])
                sc, _, _ = score_union_folds(f_oofs, f_vals)
                if sc > best[0] + 1e-12:
                    B_ef, b_vf, ymf, ysf = solved_rc[(r_i * 10 + 9, float(C))]
                    p_va = predict_from_weights(Phi_full_eval["val"], B_ef, b_vf, ymf, ysf, is_reg=True)[:, t_idx]
                    p_te = predict_from_weights(Phi_full_eval["test"], B_ef, b_vf, ymf, ysf, is_reg=True)[:, t_idx]
                    best = (sc, rho, float(C), p_va, p_te)

        if best[0] >= sc_0 + DELTA_OOF:
            rho_win, c_win, pred_va_win, pred_te_win = best[1], best[2], best[3], best[4]
        else:
            rho_win, c_win, pred_va_win, pred_te_win = 0.0, c_hat, p_va_0, p_te_0

        np.savez_compressed(
            preds_dir / f"mtl_adme_{target_ep}.npz",
            val_preds=pred_va_win.astype(np.float32),
            test_preds=pred_te_win.astype(np.float32),
            union_rho0_test_preds=p_te_0.astype(np.float32),
        )
        test_r_mtl = pearson_r(y_te_t, pred_te_win)
        results_adme[target_ep] = {
            "elapsed_s": round(time.time() - t_ep0, 2),
            "scores": {
                "Union_Rho0": round(test_r_0, 4),
                "MolResK_MTL": round(test_r_mtl, 4),
            },
            "secondary_metrics_MolResK_MTL": reg_secondary_metrics(y_te_t, pred_te_win),
            "secondary_metrics_Union_Rho0": reg_secondary_metrics(y_te_t, p_te_0),
            "selected_rho": rho_win,
            "selected_C": c_win,
            "paired_bootstrap_vs_Union_Rho0": paired_bootstrap_reg(y_te_t, pred_te_win, p_te_0),
        }
        print(f"[Stage 3B MTL ADME {target_ep:13s}] UnionRho0={test_r_0:.4f} -> MTL={test_r_mtl:.4f} (rho={rho_win}) [{results_adme[target_ep]['elapsed_s']}s]", flush=True)

    return results_adme


# ---------------------------------------------------------------------------
# Stage 4: Tabular R009 (with saved preds), Lambda Sweep & M4 30-Split v2 Check
# ---------------------------------------------------------------------------

def run_stage4_tabular_shrinkage_and_m4(device: "torch.device", out_dir: Path, preds_dir: Path) -> Dict[str, object]:
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from dataset_io import ALL_13_SURVEY_TASKS, CACHE_DIR, CLS_SMALL_TASKS, ADME_TASKS, load_benchmark_dataset
    from molresk import (
        build_molresk_kernel,
        compute_S_MM_tiled,
        compute_factor_B,
        fit_descriptor_residualizer,
        fit_orthonormal_simpls_basis,
        macro_observed_auc,
        paired_bootstrap_cls,
        paired_bootstrap_reg,
        pearson_r,
        predict_from_weights,
        scale_multiview_counts_on_anchor,
        spectral_factor_from_gram,
        standardize_descriptors_on_anchor,
    )

    tab_path = out_dir / "tabular_and_shrinkage_v2.json"
    if tab_path.exists():
        print("[Stage 4] Reusing completed tabular_and_shrinkage_v2.json", flush=True)
        return json.loads(tab_path.read_text(encoding="utf-8"))

    print("\n=== [Stage 4A] Feature-Matched Tabular Baselines (All 13 Tasks, float64 L2-LogReg + HistGBM) ===", flush=True)
    out_tab = {}
    for ds in ALL_13_SURVEY_TASKS:
        t0 = time.time()
        d = load_benchmark_dataset(ds, device)
        is_reg = bool(d["is_reg"])
        tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
        y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
        y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

        p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
        c_mv_rich = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
        u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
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

        # HistGBM compressed features (identical to R009)
        fp_end = X_full.shape[1] - 768
        var_fp = X_full[tr_idx, 210:fp_end].var(axis=0)
        top_fp = 210 + np.argsort(var_fp)[-384:]
        tail_tr = X_full[tr_idx, fp_end:]
        tm = tail_tr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(tail_tr - tm, full_matrices=False)
        tail_64 = ((X_full[:, fp_end:] - tm) @ vt[:64].T).astype(np.float32)
        X_use = np.concatenate([X_full[:, :210], X_full[:, top_fp], tail_64], axis=1)
        Xtr, Xva, Xte = X_use[tr_idx], X_use[va_idx], X_use[te_idx]

        if is_reg:
            gbm = HistGradientBoostingRegressor(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, max_iter=100, l2_regularization=1.0, random_state=42)
            gbm.fit(Xtr, y_tr[:, 0])
            p_gbm_full = gbm.predict(Xte)[:, None]
        else:
            n_t = y_tr.shape[1]
            p_gbm_full = np.full((len(te_idx), n_t), 0.5, dtype=np.float64)
            for t in range(n_t):
                m = obs_tr[:, t].astype(bool)
                if m.sum() < 4 or len(np.unique(y_tr[m, t])) < 2:
                    continue
                gbm = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, max_iter=90, l2_regularization=1.0, random_state=42)
                gbm.fit(Xtr[m], y_tr[m, t].astype(int))
                p_gbm_full[:, t] = gbm.predict_proba(Xte)[:, 1]

        np.savez_compressed(
            preds_dir / f"{ds}_tabular.npz",
            ridge_logreg_test=p_lin_full.astype(np.float32),
            histgbm_test=p_gbm_full.astype(np.float32),
        )
        m_fn = (lambda p: pearson_r(y_te[:, 0], p[:, 0])) if is_reg else (lambda p: macro_observed_auc(y_te, p, obs_te))
        p_mrk = np.load(preds_dir / f"oof_st_v2_{ds}.npz")["test_preds"].astype(np.float64)
        b_fn = (lambda pn, pb: paired_bootstrap_reg(y_te[:, 0], pn[:, 0], pb[:, 0])) if is_reg else (lambda pn, pb: paired_bootstrap_cls(y_te, obs_te, pn, pb))
        out_tab[ds] = {
            "elapsed_s": round(time.time() - t0, 2),
            "scores": {
                "Ridge_LogReg_Full": round(float(m_fn(p_lin_full)), 4),
                "HistGBM_Compressed": round(float(m_fn(p_gbm_full)), 4),
                "MolResK_Default": round(float(m_fn(p_mrk)), 4),
            },
            "paired_bootstrap_MolResK_vs_Tabular": {
                "vs_Ridge_LogReg_Full": b_fn(p_mrk, p_lin_full),
                "vs_HistGBM_Compressed": b_fn(p_mrk, p_gbm_full),
            },
        }
        print(f"  [Tabular {ds:13s}] Lin={out_tab[ds]['scores']['Ridge_LogReg_Full']:.4f} | GBM={out_tab[ds]['scores']['HistGBM_Compressed']:.4f} | MolResK={out_tab[ds]['scores']['MolResK_Default']:.4f} [{out_tab[ds]['elapsed_s']}s]", flush=True)

    print("\n=== [Stage 4B] 11-Task Lambda Shrinkage Curves under Frozen v2 (`max_iter=1000`) ===", flush=True)
    from run_attribution_study import run_lambda_sweep_on_dataset
    # Note: we evaluate exact float64 (`max_iter=1000`) across the 11 tasks
    shrinkage_11 = {}
    for ds in CLS_SMALL_TASKS + ADME_TASKS:
        d = load_benchmark_dataset(ds, device)
        is_reg = bool(d["is_reg"])
        tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
        u_mtr = np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)
        p_all, _ = standardize_descriptors_on_anchor(d["phys_raw"], tr_idx)
        from molresk import select_stratified_scaffold_landmarks, solve_spectral_krr_sherman_morrison
        eff_tr = tr_idx[select_stratified_scaffold_landmarks(d["smiles"][tr_idx], m_landmarks=2048, seed=42)] if len(tr_idx) > 4000 else tr_idx
        is_nys = len(eff_tr) < len(tr_idx)
        P_eff = torch.tensor(p_all[eff_tr], dtype=torch.float64, device=device)
        B_mm, gamma_b = compute_factor_B(P_eff, P_eff, d["w0"], d["gamma_override"])
        B_va, _ = compute_factor_B(torch.tensor(p_all[va_idx], dtype=torch.float64, device=device), P_eff, d["w0"], gamma_b)
        B_te, _ = compute_factor_B(torch.tensor(p_all[te_idx], dtype=torch.float64, device=device), P_eff, d["w0"], gamma_b)
        c_mv = scale_multiview_counts_on_anchor(d["fp"], tr_idx, mode="rawcount_mv")
        S_mm = compute_S_MM_tiled(c_mv[eff_tr], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
        S_va = compute_S_MM_tiled(c_mv[va_idx], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
        S_te = compute_S_MM_tiled(c_mv[te_idx], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
        y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
        y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
        y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

        ds_sweep = {}
        for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0, math.inf):
            u_res, info = fit_descriptor_residualizer(p_all, u_mtr, tr_idx, ridge_scale=lam, return_diagnostics=True)
            Q_r, _, _, _ = fit_orthonormal_simpls_basis(u_res[tr_idx], y_tr, obs_tr, r=16)
            z_all = u_res @ Q_r
            Z_eff = torch.tensor(z_all[eff_tr], dtype=torch.float64, device=device)
            Z_va = torch.tensor(z_all[va_idx], dtype=torch.float64, device=device)
            Z_te = torch.tensor(z_all[te_idx], dtype=torch.float64, device=device)
            K_mm = build_molresk_kernel(B_mm, S_mm, mu=0.5, Z_query=Z_eff, Z_anchor=Z_eff, eta=0.3)
            K_va = build_molresk_kernel(B_va, S_va, mu=0.5, Z_query=Z_va, Z_anchor=Z_eff, eta=0.3)
            K_te = build_molresk_kernel(B_te, S_te, mu=0.5, Z_query=Z_te, Z_anchor=Z_eff, eta=0.3)
            R_proj, lam_pos = spectral_factor_from_gram(K_mm)
            if is_nys:
                P_tr = torch.tensor(p_all[tr_idx], dtype=torch.float64, device=device)
                B_tr, _ = compute_factor_B(P_tr, P_eff, d["w0"], gamma_b)
                S_tr = compute_S_MM_tiled(c_mv[tr_idx], c_mv[eff_tr], device=device).to(device=device, dtype=torch.float64)
                Z_tr = torch.tensor(z_all[tr_idx], dtype=torch.float64, device=device)
                Phi_tr = build_molresk_kernel(B_tr, S_tr, mu=0.5, Z_query=Z_tr, Z_anchor=Z_eff, eta=0.3) @ R_proj
            else:
                Phi_tr = K_mm @ R_proj
            Phi_va, Phi_te = K_va @ R_proj, K_te @ R_proj

            best_va, best_te = -1e9, float("nan")
            if is_reg and not is_nys:
                ym, ys = float(y_tr[:, 0].mean()), max(float(y_tr[:, 0].std()), 1e-8)
                y_std = torch.tensor((y_tr[:, 0] - ym) / ys, dtype=torch.float64, device=device)
                for C in (1.0, 10.0, 100.0):
                    w_sm, b_sm = solve_spectral_krr_sherman_morrison(Phi_tr, lam_pos, y_std, C=C)
                    p_va = (Phi_va @ w_sm + b_sm).cpu().numpy() * ys + ym
                    p_te = (Phi_te @ w_sm + b_sm).cpu().numpy() * ys + ym
                    sc_va = pearson_r(y_va[:, 0], p_va[:, 0])
                    if sc_va > best_va:
                        best_va, best_te = sc_va, pearson_r(y_te[:, 0], p_te[:, 0])
            else:
                solved_s = solve_batch_lbfgs_parallel([(0, Phi_tr.cpu(), y_tr, obs_tr, (1.0, 10.0, 100.0), None, is_reg)], max_iter=1000)
                for C in (1.0, 10.0, 100.0):
                    B_e, b_v, ymv, ysv = solved_s[(0, float(C))]
                    p_va = predict_from_weights(Phi_va.cpu(), B_e, b_v, ymv, ysv, is_reg=is_reg)
                    p_te = predict_from_weights(Phi_te.cpu(), B_e, b_v, ymv, ysv, is_reg=is_reg)
                    sc_va = macro_observed_auc(y_va, p_va, obs_va)
                    if sc_va > best_va:
                        best_va, best_te = sc_va, macro_observed_auc(y_te, p_te, obs_te)
            k_str = "inf" if math.isinf(lam) else str(lam)
            ds_sweep[k_str] = {
                "r2_collinear": round(float(info["r2_collinear"]), 5),
                "val_score": round(float(best_va), 5),
                "test_score": round(float(best_te), 5),
            }
        shrinkage_11[ds] = ds_sweep
        print(f"  [Shrinkage {ds:13s}] 0.001={ds_sweep['0.001']['test_score']:.4f} | 1.0={ds_sweep['1.0']['test_score']:.4f} | inf={ds_sweep['inf']['test_score']:.4f}", flush=True)

    payload = {
        "tabular_13tasks": out_tab,
        "lambda_shrinkage_11tasks": shrinkage_11,
    }
    atomic_write_json(tab_path, payload)
    return payload


def run_stage4c_m4_multisplit_v2(device: "torch.device", out_dir: Path) -> Dict[str, object]:
    m4_path = out_dir / "m4_multisplit_30_v2.json"
    if m4_path.exists():
        print("[Stage 4C] Reusing completed m4_multisplit_30_v2.json", flush=True)
        return json.loads(m4_path.read_text(encoding="utf-8"))

    print("\n=== [Stage 4C] Verifying 30-Split Multi-Scaffold Suite (M4) under Frozen v2 ===", flush=True)
    import torch
    from scipy.stats import wilcoxon
    from dataset_io import CACHE_DIR, load_benchmark_dataset
    from run_m4_multisplit import SEEDS, SMALL_6_DATASETS, make_seeded_scaffold_split
    from molresk import (
        DELTA_OOF,
        build_forward_time_folds,
        build_oof_signed_higham_corr,
        build_scaffold_oof_folds,
        compute_oof_and_val_score_cls,
        compute_oof_and_val_score_reg,
        macro_observed_auc,
        pearson_r,
        predict_from_weights,
        spectral_factor_from_gram,
        standardize_oof_columns,
    )

    mu_grid = (0.0, 0.25, 0.5, 1.0)
    c_grid = (1.0, 10.0, 100.0)
    eta_cands = (0.15, 0.3, 0.6)

    ds_summary = {}
    all_tbin, all_tmv, all_lin, all_mtr001, all_mtr_soft, all_mtl001, all_mtl_soft = [], [], [], [], [], [], []

    for ds in SMALL_6_DATASETS:
        t_ds = time.time()
        d_orig = load_benchmark_dataset(ds, device)
        emb_mtr = {"mtr": np.load(CACHE_DIR / f"moldeberta_mtr_{ds}.npz")["u"].astype(np.float64)}
        per_seed = {}

        for s in SEEDS:
            d = dict(d_orig)
            if s != 42:
                tr_i, va_i, te_i = make_seeded_scaffold_split(d["smiles"], seed=s)
                d["split_train"], d["split_val"], d["split_test"] = tr_i, va_i, te_i
            tr_idx, va_idx, te_idx = d["split_train"], d["split_val"], d["split_test"]
            is_reg = bool(d["is_reg"])
            y_tr, obs_tr = d["y"][tr_idx], d["observed"][tr_idx]
            y_va, obs_va = d["y"][va_idx], d["observed"][va_idx]
            y_te, obs_te = d["y"][te_idx], d["observed"][te_idx]

            folds = (
                build_forward_time_folds(len(tr_idx), n_blocks=4)
                if (is_reg and s == 42)
                else build_scaffold_oof_folds(d["smiles"][tr_idx], n_folds=5)
            )
            fbs = [build_rich_anchor_bundle(d, tr_idx[ft], {"oof_val": tr_idx[fv], "hold_val": va_idx}, emb_mtr, device) for ft, fv in folds]
            full_b = build_rich_anchor_bundle(d, tr_idx, {"val": va_idx, "test": te_idx}, emb_mtr, device)

            def sc_fn(fo, fv):
                if is_reg:
                    return compute_oof_and_val_score_reg(folds, fo, fv, y_tr, y_va)
                return compute_oof_and_val_score_cls(folds, fo, fv, y_tr, obs_tr, y_va, obs_va)

            m_te = (lambda p: pearson_r(y_te[:, 0], p[:, 0])) if is_reg else (lambda p: macro_observed_auc(y_te, p, obs_te))

            def sel_cls_mode(s_mode_name: str):
                best = (-1e9, 0.0, 1.0, 0.0, 0.0)
                for mu in mu_grid:
                    fps = eval_bundles_across_c(fbs, d, c_grid, {"s_mode": s_mode_name, "mu": mu, "use_B": True, "use_T": (mu > 0.0)})
                    for C in c_grid:
                        sc, mo, mv = sc_fn([fp[C]["oof_val"] for fp in fps], [fp[C]["hold_val"] for fp in fps])
                        if sc > best[0] + 1e-12:
                            best = (sc, mu, C, mo, mv)
                pte = eval_bundles_across_c([full_b], d, (best[2],), {"s_mode": s_mode_name, "mu": best[1], "use_B": True, "use_T": (best[1] > 0.0)})[0][best[2]]["test"]
                return best, pte

            _, pte_tbin = sel_cls_mode("bin_single")
            base_best, pte_tmv = sel_cls_mode("rawcount_mv")
            s0, mu0, c0, oof0, val0 = base_best

            # Linear MFM-PLS
            best_lin = (-1e9, 8)
            for rl in (8, 16):
                scl, _, _ = sc_fn([fb["mtr_lin"][rl]["oof_val"] for fb in fbs], [fb["mtr_lin"][rl]["hold_val"] for fb in fbs])
                if scl > best_lin[0]:
                    best_lin = (scl, rl)
            pte_lin = full_b["mtr_lin"][best_lin[1]]["test"]

            mu_c_m4 = tuple(sorted(set([0.0, mu0, 0.5]))) if is_reg else (tuple(sorted(set([mu0, 0.5]))) if y_tr.shape[1] <= 2 else (mu0,))
            c_c_m4 = c_grid if is_reg else tuple(sorted(set([1.0, 10.0, c0])))

            tbl = {}
            for lam in LAMBDA_GRID:
                for rv in (8, 16, -1):
                    for eta in eta_cands:
                        bcell = (-1e9, mu0, c0, 0.0, 0.0)
                        for mu in mu_c_m4:
                            fps = eval_bundles_across_c(fbs, d, c_c_m4, {"s_mode": "rawcount_mv", "mu": mu, "enc_name": "mtr", "eta": eta, "r": rv, "lam": lam})
                            for C in c_c_m4:
                                sc, mo, mv = sc_fn([fp[C]["oof_val"] for fp in fps], [fp[C]["hold_val"] for fp in fps])
                                if sc > bcell[0] + 1e-12:
                                    bcell = (sc, mu, C, mo, mv)
                        tbl[(lam, rv, eta)] = bcell

            def eval_mtr_and_mtl(lam_sub):
                cfg_s, _ = select_from_grid_table(tbl, lam_sub, (8, 16, -1), eta_cands, s0, mu0, c0, oof0, val0, DELTA_OOF, False)
                r_int = -1 if cfg_s["r"] == "inf" else int(cfg_s["r"])
                gkw = {"s_mode": "rawcount_mv", "mu": float(cfg_s["mu"]), "enc_name": "mtr", "eta": float(cfg_s["eta"]), "r": r_int, "lam": float(cfg_s["lam"])}
                pte_s = eval_bundles_across_c([full_b], d, (float(cfg_s["C"]),), gkw)[0][float(cfg_s["C"])]["test"]

                if (not is_reg) and y_tr.shape[1] > 1:
                    from benchmarks.run_v2_patch_m4_nested_mtl import eval_nested_mtl_m4_panel
                    pte_m, _ = eval_nested_mtl_m4_panel(
                        d, emb_mtr["mtr"], tr_idx, va_idx, te_idx, folds, cfg_s, device, rho_candidates=(0.25, 0.5, 0.75)
                    )
                else:
                    pte_m = pte_s
                return round(float(m_te(pte_s)), 4), round(float(m_te(pte_m)), 4), cfg_s["regime"]

            s_mtr001, s_mtl001, reg001 = eval_mtr_and_mtl((0.01,))
            s_mtr_soft, s_mtl_soft, reg_soft = eval_mtr_and_mtl(LAMBDA_GRID)

            per_seed[str(s)] = {
                "Exact_B_Tbin": round(float(m_te(pte_tbin)), 4),
                "Exact_B_TMV": round(float(m_te(pte_tmv)), 4),
                "Linear_MFM_PLS": round(float(m_te(pte_lin)), 4),
                "MolResK_lam001": s_mtr001,
                "MolResK_MTL_lam001": s_mtl001,
                "MolResK_SoftLam": s_mtr_soft,
                "MolResK_MTL_SoftLam": s_mtl_soft,
                "regime_lam001": reg001,
                "regime_softlam": reg_soft,
            }
            all_tbin.append(per_seed[str(s)]["Exact_B_Tbin"])
            all_tmv.append(per_seed[str(s)]["Exact_B_TMV"])
            all_lin.append(per_seed[str(s)]["Linear_MFM_PLS"])
            all_mtr001.append(s_mtr001)
            all_mtl001.append(s_mtl001)
            all_mtr_soft.append(s_mtr_soft)
            all_mtl_soft.append(s_mtl_soft)

        agg = {}
        for k_arm in ("Exact_B_Tbin", "Exact_B_TMV", "Linear_MFM_PLS", "MolResK_lam001", "MolResK_MTL_lam001", "MolResK_SoftLam", "MolResK_MTL_SoftLam"):
            vals = [per_seed[str(s)][k_arm] for s in SEEDS]
            agg[k_arm] = {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals)), 4), "per_seed": vals}
        ds_summary[ds] = {"elapsed_s": round(time.time() - t_ds, 2), "summary_5split": agg, "per_seed_detail": per_seed}
        print(f"  [M4 {ds:10s}] B_TMV={agg['Exact_B_TMV']['mean']:.4f} | mtr(0.01)={agg['MolResK_lam001']['mean']:.4f} | mtr(soft)={agg['MolResK_SoftLam']['mean']:.4f} | MTL(soft)={agg['MolResK_MTL_SoftLam']['mean']:.4f} [{ds_summary[ds]['elapsed_s']}s]", flush=True)

    a_tbin, a_lin = np.asarray(all_tbin), np.asarray(all_lin)
    a_m001, a_msoft = np.asarray(all_mtr001), np.asarray(all_mtr_soft)
    out_m4 = {
        "seeds_used": list(SEEDS),
        "wilcoxon_30_split_evaluations": {
            "MolResK_lam001_vs_Exact_B_Tbin_mean_delta": round(float((a_m001 - a_tbin).mean()), 4),
            "MolResK_lam001_vs_Exact_B_Tbin_p_one_sided": float(wilcoxon(a_m001 - a_tbin, zero_method="zsplit", alternative="greater").pvalue),
            "MolResK_lam001_vs_Linear_MFM_PLS_mean_delta": round(float((a_m001 - a_lin).mean()), 4),
            "MolResK_lam001_vs_Linear_MFM_PLS_p_one_sided": float(wilcoxon(a_m001 - a_lin, zero_method="zsplit", alternative="greater").pvalue),
            "MolResK_SoftLam_vs_Exact_B_Tbin_mean_delta": round(float((a_msoft - a_tbin).mean()), 4),
            "MolResK_SoftLam_vs_Exact_B_Tbin_p_one_sided": float(wilcoxon(a_msoft - a_tbin, zero_method="zsplit", alternative="greater").pvalue),
            "MolResK_SoftLam_vs_Exact_B_TMV_mean_delta": round(float((a_msoft - np.asarray(all_tmv)).mean()), 4),
            "overall_30_means": {
                "Linear_MFM_PLS": round(float(a_lin.mean()), 4),
                "Exact_B_Tbin": round(float(a_tbin.mean()), 4),
                "Exact_B_TMV": round(float(np.mean(all_tmv)), 4),
                "MolResK_lam001": round(float(a_m001.mean()), 4),
                "MolResK_MTL_lam001": round(float(np.mean(all_mtl001)), 4),
                "MolResK_SoftLam": round(float(a_msoft.mean()), 4),
                "MolResK_MTL_SoftLam": round(float(np.mean(all_mtl_soft)), 4),
            },
        },
        "datasets": ds_summary,
    }
    atomic_write_json(m4_path, out_m4)
    print(f"[Stage 4C DONE] M4 overall 30-split means: {out_m4['wilcoxon_30_split_evaluations']['overall_30_means']}", flush=True)
    return out_m4


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    global _GLOBAL_POOL
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=15, help="Parallel L-BFGS worker processes")
    ap.add_argument("--omp-threads", type=int, default=6, help="BLAS/OMP threads per worker")
    ap.add_argument("--out-dir", default=str(_MOLRESK_ROOT / "results" / "supplement_v2_20261123"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    preds_dir = out_dir / "preds"
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 0 BEFORE initializing CUDA or worker pool
    manifest = run_stage0_manifest_and_tests(out_dir)

    # 2. Fork CPU worker pool BEFORE importing/initializing CUDA!
    if args.workers > 1:
        ctx = mp.get_context("fork") if hasattr(os, "fork") else mp.get_context("spawn")
        _GLOBAL_POOL = ctx.Pool(processes=args.workers, initializer=_lbfgs_worker_init, initargs=(args.omp_threads,))
        print(f"[Pool] Initialized {args.workers} L-BFGS workers x {args.omp_threads} OMP threads.", flush=True)

    import torch
    from dataset_io import ADME_TASKS, CLS_LARGE_TASKS, CLS_SMALL_TASKS

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    try:
        unified_path = out_dir / "unified_13task_v2.json"
        ablation_path = out_dir / "core_ablation_11tasks_v2.json"

        unified_payload = json.loads(unified_path.read_text(encoding="utf-8")) if unified_path.exists() else {}
        ablation_payload = json.loads(ablation_path.read_text(encoding="utf-8")) if ablation_path.exists() else {}

        unified_payload.setdefault("protocol", {
            "frozen_version": manifest["frozen_version"],
            "selection": "100% Strict Inner OOF + Official Validation Selected (Zero Test-Set Leakage)",
            "lambda_grid": list(LAMBDA_GRID),
            "delta_oof": 0.001,
            "delta_dimension": 0.0,
            "dual_weights": [list(w) for w in DUAL_WEIGHT_GRID],
            "nystrom_large_tasks": {"datasets": ["hiv", "muv"], "m_landmarks": 2048, "seed": 42},
        })
        unified_payload.setdefault("single_and_cross_encoder", {})
        unified_payload.setdefault("mtl_cls_table4", {})
        unified_payload.setdefault("mtl_adme_table5", {})

        ablation_payload.setdefault("protocol", {
            "frozen_version": manifest["frozen_version"],
            "selection": "100% Strict Inner OOF + Official Validation Selected across ALL branches (Zero Test-Set Tuning, Zero Post-Hoc max)",
            "datasets_11": CLS_SMALL_TASKS + ADME_TASKS,
        })
        ablation_payload.setdefault("per_dataset", {})

        # Stage 1: 11 Exact Tasks
        exact_order = [
            "adme_rppb", "adme_hppb", "adme_sol", "adme_mdr1_er", "adme_rlm", "adme_hlm",
            "bace", "clintox", "bbbp", "sider", "tox21",
        ]
        for ds in exact_order:
            if (
                ds in unified_payload["single_and_cross_encoder"]
                and ds in ablation_payload["per_dataset"]
                and (preds_dir / f"{ds}_all_arms.npz").exists()
                and (preds_dir / f"oof_st_v2_{ds}.npz").exists()
            ):
                print(f"[Skip Completed Stage 1] {ds}", flush=True)
                continue
            u_ent, a_ent = evaluate_exact_dataset_and_ablations(ds, device, preds_dir)
            unified_payload["single_and_cross_encoder"][ds] = u_ent
            ablation_payload["per_dataset"][ds] = a_ent
            atomic_write_json(unified_path, unified_payload)
            atomic_write_json(ablation_path, ablation_payload)

        # Compute aggregate 5-CLS & 6-ADME means for core_ablation_11tasks_v2.json
        cls5 = ["bbbp", "tox21", "clintox", "sider", "bace"]
        adme6 = ["adme_hlm", "adme_rlm", "adme_mdr1_er", "adme_sol", "adme_hppb", "adme_rppb"]
        common_arms = sorted(
            set.intersection(*(set(ablation_payload["per_dataset"][ds]["scores"].keys()) for ds in cls5 + adme6))
        )
        ablation_payload["summary_cls_5task_mean"] = {
            arm: round(float(np.mean([ablation_payload["per_dataset"][ds]["scores"][arm] for ds in cls5])), 4)
            for arm in common_arms
        }
        ablation_payload["summary_adme_6task_mean"] = {
            arm: round(float(np.mean([ablation_payload["per_dataset"][ds]["scores"][arm] for ds in adme6])), 4)
            for arm in common_arms
        }
        ablation_payload["summary_all_11task_mean"] = {
            arm: round(float(np.mean([ablation_payload["per_dataset"][ds]["scores"][arm] for ds in cls5 + adme6])), 4)
            for arm in common_arms
        }
        atomic_write_json(ablation_path, ablation_payload)

        # Stage 2: HIV & MUV Large Nyström
        for ds in CLS_LARGE_TASKS:
            if (
                ds in unified_payload["single_and_cross_encoder"]
                and (preds_dir / f"{ds}_all_arms.npz").exists()
                and (preds_dir / f"oof_st_v2_{ds}.npz").exists()
            ):
                print(f"[Skip Completed Stage 2] {ds}", flush=True)
                continue
            unified_payload["single_and_cross_encoder"][ds] = evaluate_large_dataset_v2(ds, device, preds_dir)
            atomic_write_json(unified_path, unified_payload)

        # Stage 3A: MTL Classification Panels
        for ds in ["bace", "bbbp", "clintox", "sider", "tox21", "hiv", "muv"]:
            if ds in unified_payload["mtl_cls_table4"] and (preds_dir / f"mtl_cls_{ds}.npz").exists():
                print(f"[Skip Completed Stage 3A] {ds}", flush=True)
                continue
            unified_payload["mtl_cls_table4"][ds] = evaluate_mtl_cls_panel_v2(ds, device, preds_dir)
            atomic_write_json(unified_path, unified_payload)

        # Stage 3B: MTL ADME 6-Endpoint Union
        if not unified_payload["mtl_adme_table5"] or not all((preds_dir / f"mtl_adme_{ep}.npz").exists() for ep in ADME_TASKS):
            unified_payload["mtl_adme_table5"] = evaluate_mtl_adme_union_v2(device, preds_dir)
            atomic_write_json(unified_path, unified_payload)

        # Summary tables for unified_13task_v2.json
        cls_order = ["bbbp", "tox21", "clintox", "sider", "bace", "hiv", "muv"]
        summary_cls = {}
        for arm in (
            "Linear_MFM_PLS", "Exact_B_Tbin", "Exact_B_TMV",
            "MolResK_1D_MolDeBERTa_lam001", "MolResK_1D_MolDeBERTa",
            "MolResK_1D_DistilBERT", "MolResK_2D_CheMeleon", "MolResK_Dual_1D_2D",
        ):
            vals = [unified_payload["single_and_cross_encoder"][ds]["scores"][arm] for ds in cls_order]
            summary_cls[arm] = {ds: v for ds, v in zip(cls_order, vals)}
            summary_cls[arm]["mean_7task"] = round(float(np.mean(vals)), 4)
        mtl_cls_vals = [unified_payload["mtl_cls_table4"][ds]["scores"]["MolResK_MTL"] for ds in cls_order]
        summary_cls["MolResK_MTL"] = {ds: v for ds, v in zip(cls_order, mtl_cls_vals)}
        summary_cls["MolResK_MTL"]["mean_7task"] = round(float(np.mean(mtl_cls_vals)), 4)

        summary_adme = {}
        for arm in (
            "Linear_MFM_PLS", "Exact_B_Tbin", "Exact_B_TMV",
            "MolResK_1D_MolDeBERTa_lam001", "MolResK_1D_MolDeBERTa",
            "MolResK_1D_DistilBERT", "MolResK_2D_CheMeleon", "MolResK_Dual_1D_2D",
        ):
            vals = [unified_payload["single_and_cross_encoder"][ds]["scores"][arm] for ds in adme6]
            summary_adme[arm] = {ds: v for ds, v in zip(adme6, vals)}
            summary_adme[arm]["mean_6task"] = round(float(np.mean(vals)), 4)
        mtl_adme_vals = [unified_payload["mtl_adme_table5"][ds]["scores"]["MolResK_MTL"] for ds in adme6]
        summary_adme["MolResK_MTL"] = {ds: v for ds, v in zip(adme6, mtl_adme_vals)}
        summary_adme["MolResK_MTL"]["mean_6task"] = round(float(np.mean(mtl_adme_vals)), 4)

        unified_payload["summary_table4_cls"] = summary_cls
        unified_payload["summary_table5_adme"] = summary_adme
        unified_payload["solver_convergence_audit"] = AUDIT_TRACKER.to_dict()
        unified_payload["total_elapsed_s"] = round(time.time() - t_start, 2)
        atomic_write_json(unified_path, unified_payload)

        # Stage 4: Tabular + Shrinkage + M4 30-Split
        run_stage4_tabular_shrinkage_and_m4(device, out_dir, preds_dir)
        run_stage4c_m4_multisplit_v2(device, out_dir)

        atomic_write_json(out_dir / "SOLVER_CONVERGENCE_AUDIT.json", AUDIT_TRACKER.to_dict())
        print(f"\n=== ALL STAGES OF SCRIPT 1 COMPLETE in {round(time.time() - t_start, 2)}s! ===", flush=True)
    finally:
        if _GLOBAL_POOL is not None:
            _GLOBAL_POOL.close()
            _GLOBAL_POOL.join()


if __name__ == "__main__":
    main()
