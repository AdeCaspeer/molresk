"""
MolResK: Molecular Kernel Learning with Residualized Representations.

Clean, leak-free implementation coupling descriptor-conditioned ridge-residualized
pretrained molecular representations with multiview substructure count and
physicochemical descriptor kernels.
"""

from .featurizer import (
    BIN_SINGLE_COLS,
    FP_BLOCKS,
    bemis_murcko_scaffolds,
    build_forward_time_folds,
    build_scaffold_oof_folds,
    canonicalize_smiles,
    extract_chemeleon_graph_embeddings,
    extract_foundation_embeddings,
    extract_rdkit_descriptors_and_fingerprints,
    scale_multiview_counts_on_anchor,
    standardize_descriptors_on_anchor,
)
from .kernels import (
    build_molresk_kernel,
    compute_S_MM_tiled,
    compute_descriptor_linear_kernel,
    compute_factor_B,
    compute_factor_E_FM,
    compute_factor_T_MV,
    compute_spherical_E_FM,
    fuse_dual_encoder_E_FM,
)
from .metrics import (
    macro_observed_auc,
    paired_bootstrap_cls,
    paired_bootstrap_reg,
    pearson_r,
    pooled_fillzero_auc,
    reg_secondary_metrics,
    regression_metrics,
    spearman_rho,
)
from .model import MolResK
from .multitask import (
    build_label_corr_psd,
    build_oof_residual_higham_corr,
    build_oof_signed_higham_corr,
    higham_psd_correlation,
    standardize_oof_columns,
)
from .selection import (
    C_GRID,
    DELTA_OOF,
    DELTA_DIMENSION,
    ETA_GRID,
    LAMBDA_GRID,
    MU_GRID,
    R_GRID,
    RHO_GRID,
    compute_oof_and_val_score_cls,
    compute_oof_and_val_score_reg,
    select_molresk_regime,
    select_residual_profile,
)
from .solvers import (
    compute_conditional_krr_loo,
    predict_from_weights,
    solve_kronecker_lbfgs,
    SolverConvergenceError,
    solve_spectral_krr_sherman_morrison,
)
from .spectral import (
    EIG_REL_TOL,
    select_stratified_scaffold_landmarks,
    spectral_factor_from_gram,
)
from .subspace import (
    fit_descriptor_residualizer,
    fit_orthonormal_simpls_basis,
)

__version__ = "1.0.0"
__all__ = [
    "BIN_SINGLE_COLS",
    "C_GRID",
    "DELTA_OOF",
    "DELTA_DIMENSION",
    "EIG_REL_TOL",
    "ETA_GRID",
    "FP_BLOCKS",
    "LAMBDA_GRID",
    "MU_GRID",
    "MolResK",
    "SolverConvergenceError",
    "RHO_GRID",
    "R_GRID",
    "bemis_murcko_scaffolds",
    "build_forward_time_folds",
    "build_label_corr_psd",
    "build_molresk_kernel",
    "build_oof_residual_higham_corr",
    "build_oof_signed_higham_corr",
    "build_scaffold_oof_folds",
    "canonicalize_smiles",
    "compute_S_MM_tiled",
    "compute_conditional_krr_loo",
    "compute_descriptor_linear_kernel",
    "compute_factor_B",
    "compute_factor_E_FM",
    "compute_factor_T_MV",
    "compute_oof_and_val_score_cls",
    "compute_oof_and_val_score_reg",
    "compute_spherical_E_FM",
    "extract_chemeleon_graph_embeddings",
    "extract_foundation_embeddings",
    "extract_rdkit_descriptors_and_fingerprints",
    "fit_descriptor_residualizer",
    "fit_orthonormal_simpls_basis",
    "fuse_dual_encoder_E_FM",
    "higham_psd_correlation",
    "macro_observed_auc",
    "paired_bootstrap_cls",
    "paired_bootstrap_reg",
    "pearson_r",
    "pooled_fillzero_auc",
    "predict_from_weights",
    "reg_secondary_metrics",
    "regression_metrics",
    "scale_multiview_counts_on_anchor",
    "select_molresk_regime",
    "select_residual_profile",
    "select_stratified_scaffold_landmarks",
    "solve_kronecker_lbfgs",
    "solve_spectral_krr_sherman_morrison",
    "spearman_rho",
    "spectral_factor_from_gram",
    "standardize_descriptors_on_anchor",
    "standardize_oof_columns",
]
