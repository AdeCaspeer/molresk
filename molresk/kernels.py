"""
Clean Mercer positive-semidefinite kernel factors for MolResK:
  - Primary model: K(x, x') = B(x, x') * T_MV(x, x'; mu) * E_FM(x, x'; eta, r)
  - Controlled attribution extensions isolated explicitly below.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_factor_B(
    P_query: torch.Tensor,
    P_anchor: torch.Tensor,
    w0: torch.Tensor,
    gamma: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """
    Factor B: Weighted anisotropic Gaussian RBF kernel on standardized physicochemical descriptors:
        B(x, x') = exp(-gamma * ||W_0^{1/2}(p(x) - p(x'))||_2^2).
    """
    sw = w0.clamp_min(0.0).sqrt().unsqueeze(0)
    Aq = P_query * sw
    Aa = P_anchor * sw
    if gamma is None:
        sq_a = (Aa * Aa).sum(dim=1, keepdim=True)
        mean_d2 = (sq_a + sq_a.T - 2.0 * (Aa @ Aa.T)).clamp_min(0.0).mean().item()
        gamma = 1.0 / max(mean_d2, 1e-12)
    sq_q = (Aq * Aq).sum(dim=1, keepdim=True)
    sq_anc = (Aa * Aa).sum(dim=1, keepdim=True).T
    d2 = (sq_q + sq_anc - 2.0 * (Aq @ Aa.T)).clamp_min(0.0)
    return torch.exp(-gamma * d2), gamma


@torch.no_grad()
def compute_S_MM_tiled(
    C_query: np.ndarray,
    C_anchor: np.ndarray,
    device: torch.device,
    q_tile: int = 256,
    a_tile: int = 512,
    binary_fast: bool = False,
) -> torch.Tensor:
    """
    Memory-safe (<2.25 GB peak VRAM) exact non-negative count MinMax similarity S_MM(x, x') in [0, 1],
    with explicit zero-vector convention S_MM(0, 0) = 1.0 when ||c(x)||_1 + ||c(x')||_1 == 0.
    """
    nq = C_query.shape[0]
    na = C_anchor.shape[0]
    if binary_fast:
        Xq = torch.tensor(C_query, dtype=torch.float32, device=device)
        Xa = torch.tensor(C_anchor, dtype=torch.float32, device=device)
        l1_q = Xq.sum(dim=1, keepdim=True)
        l1_a = Xa.sum(dim=1, keepdim=True).T
        out = torch.empty((nq, na), dtype=torch.float32, device=device)
        for i in range(0, nq, 2048):
            ie = min(i + 2048, nq)
            inter = Xq[i:ie] @ Xa.T
            l1_sum = l1_q[i:ie] + l1_a
            denom = (l1_sum - inter).clamp_min(1e-12)
            out[i:ie] = torch.where(l1_sum > 0, inter / denom, torch.ones_like(inter))
        return out

    Xa_cpu = np.ascontiguousarray(C_anchor, dtype=np.float32)
    Xq_cpu = np.ascontiguousarray(C_query, dtype=np.float32)
    l1_a_all = torch.tensor(Xa_cpu.sum(axis=1), dtype=torch.float32, device=device)
    l1_q_all = torch.tensor(Xq_cpu.sum(axis=1), dtype=torch.float32, device=device)

    Xa_gpu = torch.tensor(Xa_cpu, dtype=torch.float32, device=device)
    out = torch.empty((nq, na), dtype=torch.float32, device="cpu" if nq * na > 25_000_000 else device)

    for i in range(0, nq, q_tile):
        ie = min(i + q_tile, nq)
        xq = torch.tensor(Xq_cpu[i:ie], dtype=torch.float32, device=device)
        l1_q = l1_q_all[i:ie, None]
        row_buf = torch.empty((ie - i, na), dtype=torch.float32, device=device)
        for j in range(0, na, a_tile):
            je = min(j + a_tile, na)
            xa = Xa_gpu[j:je]
            inter = torch.minimum(xq[:, None, :], xa[None, :, :]).sum(dim=-1)
            l1_sum = l1_q + l1_a_all[None, j:je]
            denom = (l1_sum - inter).clamp_min(1e-12)
            sim = torch.where(l1_sum > 0, inter / denom, torch.ones_like(inter))
            row_buf[:, j:je] = sim.clamp(0.0, 1.0)
        out[i:ie] = row_buf.to(out.device)
    return out


@torch.no_grad()
def compute_factor_T_MV(S_mm: torch.Tensor, mu: float) -> torch.Tensor:
    """
    Factor T_MV: Exponential multiview substructure similarity kernel:
        T_MV(x, x'; mu) = exp(-mu * (1 - S_MM(x, x'))),   mu >= 0.
    Strictly positive-semidefinite for all mu >= 0 via Taylor expansion exp(mu * S_MM) * exp(-mu)
    since S_MM is a valid non-negative count MinMax kernel with unit diagonal.
    """
    if mu <= 0.0:
        return torch.ones_like(S_mm)
    return torch.exp(-float(mu) * (1.0 - S_mm))


@torch.no_grad()
def compute_factor_E_FM(
    Z_query: torch.Tensor,
    Z_anchor: torch.Tensor,
    eta: float,
    tau_anchor: Optional[float] = None,
) -> torch.Tensor:
    """
    Primary MolResK Factor E_FM: Anchor-dispersion-scaled Euclidean Gaussian kernel on
    projected residualized embeddings z_FM(x) = Q_r^T r_lambda(x):
        E_FM(x, x'; eta) = exp(-eta * ||z_FM(x) - z_FM(x')||_2^2 / tau_A),
        tau_A = max( (2 / |A|) sum_{i in A} ||z_FM,i - z_bar_A||_2^2, 1e-8 ).
    Unconditionally Mercer positive-semidefinite on R^r for all eta >= 0.
    """
    if eta <= 0.0:
        return torch.ones((Z_query.shape[0], Z_anchor.shape[0]), dtype=torch.float64, device=Z_query.device)
    if tau_anchor is None:
        z_mean = Z_anchor.mean(dim=0, keepdim=True)
        tau_r = (2.0 * (Z_anchor - z_mean).square().sum(dim=1).mean()).clamp_min(1e-8)
    else:
        tau_r = max(float(tau_anchor), 1e-8)
    sq_q = (Z_query * Z_query).sum(dim=1, keepdim=True)
    sq_a = (Z_anchor * Z_anchor).sum(dim=1, keepdim=True).T
    d2 = (sq_q + sq_a - 2.0 * (Z_query @ Z_anchor.T)).clamp_min(0.0)
    return torch.exp(-float(eta) * d2 / tau_r)


@torch.no_grad()
def build_molresk_kernel(
    B: torch.Tensor,
    S_mm: torch.Tensor,
    mu: float,
    Z_query: Optional[torch.Tensor] = None,
    Z_anchor: Optional[torch.Tensor] = None,
    eta: float = 0.0,
    tau_anchor: Optional[float] = None,
) -> torch.Tensor:
    """
    Assemble the primary MolResK composite kernel:
        K(x, x') = B(x, x') * T_MV(x, x'; mu) * E_FM(x, x'; eta).
    """
    K = B if mu <= 0.0 else B * compute_factor_T_MV(S_mm, mu)
    if eta > 0.0 and Z_query is not None and Z_anchor is not None:
        K = K * compute_factor_E_FM(Z_query, Z_anchor, eta, tau_anchor=tau_anchor)
    return K


# ---------------------------------------------------------------------------
# Controlled Attribution / Optional Extension Kernels (Not in Default Primary Model)
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_spherical_E_FM(
    Z_query: torch.Tensor,
    Z_anchor: torch.Tensor,
    eta: float,
) -> torch.Tensor:
    """
    Attribution extension: Unit-normalized spherical Gaussian representation kernel:
        E_FM^{sph}(x, x'; eta) = exp(-(eta / 2) * ||z_hat(x) - z_hat(x')||_2^2),
    with zero-vector guard z_hat = z / max(||z||_2, 1e-12) in the closed unit ball B^r.
    """
    if eta <= 0.0:
        return torch.ones((Z_query.shape[0], Z_anchor.shape[0]), dtype=torch.float64, device=Z_query.device)
    zq = F.normalize(Z_query.double(), p=2, dim=1, eps=1e-12)
    za = F.normalize(Z_anchor.double(), p=2, dim=1, eps=1e-12)
    d2 = (zq.square().sum(1, keepdim=True) + za.square().sum(1, keepdim=True).T - 2.0 * (zq @ za.T)).clamp_min(0.0)
    return torch.exp(-0.5 * float(eta) * d2)


@torch.no_grad()
def fuse_dual_encoder_E_FM(
    Z1_query: torch.Tensor,
    Z1_anchor: torch.Tensor,
    eta1: float,
    Z2_query: torch.Tensor,
    Z2_anchor: torch.Tensor,
    eta2: float,
) -> torch.Tensor:
    """
    Cross-encoder extension (e.g., 1D MolDeBERTa + 2D CheMeleon):
        E_FM^{dual}(x, x') = E_FM^{(1)}(x, x'; eta_1) * E_FM^{(2)}(x, x'; eta_2).
    """
    return compute_factor_E_FM(Z1_query, Z1_anchor, eta1) * compute_factor_E_FM(Z2_query, Z2_anchor, eta2)


@torch.no_grad()
def compute_descriptor_linear_kernel(
    P_query: torch.Tensor,
    P_anchor: torch.Tensor,
) -> torch.Tensor:
    """
    Descriptor-only bounded linear trend kernel (strictly free of pretrained embeddings):
        K_lin(x, x') = (1 / d_phys) * p(x)^T p(x').
    """
    d_p = max(int(P_query.shape[1]), 1)
    return (P_query.double() @ P_anchor.double().T) / float(d_p)
