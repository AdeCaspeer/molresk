"""
Exact spectral Gram factorization (R^T K R = I_{r_K}) and stratified
Bemis-Murcko scaffold Nystrom landmark selection for MolResK.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .featurizer import bemis_murcko_scaffolds

EIG_REL_TOL = 1e-8


@torch.no_grad()
def spectral_factor_from_gram(
    K_mm: torch.Tensor,
    rel_tol: float = EIG_REL_TOL,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute whitening projector R = V_+ Lambda_+^{-1/2} and retained eigenvalues Lambda_+
    from symmetric positive-semidefinite Gram matrix K_mm:
      - Exact mode (m = |A|): Phi_A = K_{AA} R = V_+ Lambda_+^{1/2} satisfies Phi_A^T Phi_A = Lambda_+.
      - Nystrom mode (L subset A): Phi_A = K_{AL} R satisfies R^T K_{LL} R = I_{r_K}, while
        Phi_A^T Phi_A is a general r_K x r_K positive-semidefinite matrix solved via dense normal
        equations or matrix-free L-BFGS.
    """
    K_sym = 0.5 * (K_mm + K_mm.T)
    evals, evecs = torch.linalg.eigh(K_sym)
    cutoff = float(rel_tol) * float(evals.clamp_min(0.0).max().item())
    keep = evals > max(cutoff, 1e-12)
    lam_pos = evals[keep]
    v_pos = evecs[:, keep]
    R = v_pos / lam_pos.sqrt().unsqueeze(0)
    return R, lam_pos


def select_stratified_scaffold_landmarks(
    smiles_anchor: np.ndarray | List[str],
    m_landmarks: int = 2048,
    seed: int = 42,
) -> np.ndarray:
    """
    Select m_landmarks stratified across the largest Bemis-Murcko scaffolds in anchor set A.
    Returns sorted local indices in {0, ..., |A| - 1}.
    """
    n_a = len(smiles_anchor)
    if n_a <= m_landmarks:
        return np.arange(n_a, dtype=np.int64)
    scaffs = bemis_murcko_scaffolds(smiles_anchor)
    rng = np.random.RandomState(seed)
    buckets: Dict[str, List[int]] = {}
    for i, sc in enumerate(scaffs):
        buckets.setdefault(str(sc), []).append(i)
    sorted_keys = sorted(buckets.keys(), key=lambda k: (-len(buckets[k]), k))
    chosen = []
    chosen_set = set()
    for k in sorted_keys[:m_landmarks]:
        members = buckets[k]
        pick = int(members[rng.randint(0, len(members))])
        chosen.append(pick)
        chosen_set.add(pick)
    if len(chosen) < m_landmarks:
        rem = np.array([i for i in range(n_a) if i not in chosen_set], dtype=np.int64)
        extra = rng.choice(rem, size=m_landmarks - len(chosen), replace=False)
        chosen.extend(int(x) for x in extra)
    return np.sort(np.asarray(chosen, dtype=np.int64))
