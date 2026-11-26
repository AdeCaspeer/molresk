"""
Unified 1/C-regularized convex predictors for MolResK:
  1. Exact O(|A| r_K) diagonal Sherman-Morrison KRR (and r_K x r_K Nystrom dense branch)
     with exact unpenalized intercept + analytic fixed-representation conditional LOO;
  2. Float64 L-BFGS solver with measured stationarity for classification,
     missing-label masks, and Kronecker task-coupled multi-task learning.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit


class SolverConvergenceError(RuntimeError):
    """A fitted predictor must not be scored when its optimization is uncertified."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(
            f"Solver did not converge: gradient_inf={diagnostics['gradient_inf']:.3g}, "
            f"required<={diagnostics['convergence_tol']:.3g}, "
            f"iterations={diagnostics['iterations']}/{diagnostics['max_iter']}"
        )


@torch.no_grad()
def solve_spectral_krr_sherman_morrison(
    Phi_anc: torch.Tensor,
    lam_pos: Optional[torch.Tensor],
    y_anc_std: torch.Tensor,
    C: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Solve single-task kernel ridge regression with unpenalized intercept b under unified 1/C penalty:
        min_{w, b} (1 / 2) ||Phi_A w + 1 b - y_std||_2^2 + (1 / (2 C)) ||w||_2^2.

    Normal equations:
        (Phi_A^T Phi_A + C^{-1} I) w + Phi_A^T 1 b = Phi_A^T y_std,
        1^T (Phi_A w + 1 b - y_std) = 0.

    - Exact spectral mode (lam_pos provided, Phi_A^T Phi_A = diag(lam_pos)): O(|A| r_K) diagonal solve.
    - Nystrom mode (lam_pos is None): solves the exact r_K x r_K dense system + Sherman-Morrison intercept.
    """
    n_a, d_eff = Phi_anc.shape
    y_vec = y_anc_std.reshape(-1)
    u = Phi_anc.sum(dim=0)
    rhs = Phi_anc.T @ y_vec
    y_sum = y_vec.sum()
    inv_c = 1.0 / float(C)

    if lam_pos is not None and len(lam_pos) == d_eff:
        diag_inv = 1.0 / (lam_pos + inv_c)
        d_inv_u = diag_inv * u
        d_inv_rhs = diag_inv * rhs
    else:
        A_mat = Phi_anc.T @ Phi_anc + inv_c * torch.eye(d_eff, dtype=Phi_anc.dtype, device=Phi_anc.device)
        sol = torch.linalg.solve(A_mat, torch.stack([u, rhs], dim=1))
        d_inv_u, d_inv_rhs = sol[:, 0], sol[:, 1]

    denom = max(float(n_a - (u * d_inv_u).sum().item()), 1e-12)
    b = (y_sum - (u * d_inv_rhs).sum()) / denom
    w = d_inv_rhs - d_inv_u * b
    return w.unsqueeze(1), b.reshape(1)


@torch.no_grad()
def compute_conditional_krr_loo(
    Phi_anc: torch.Tensor,
    lam_pos: Optional[torch.Tensor],
    y_anc_std: torch.Tensor,
    C: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute analytic Hat-Matrix conditional leave-one-out (LOO) predictions and leverages h_{ii}
    under a FIXED coordinate matrix Phi_anc (symmetric shrinkage hat operator H, NOT full-pipeline OOF):
        r_i^{(-i)} = (y_i - f_hat_i) / (1 - h_{ii}),
        h_{ii} = Phi_{i,:} D^{-1} Phi_{i,:}^T + (1 - Phi_{i,:} D^{-1} u)^2 / (n_A - u^T D^{-1} u).
    """
    n_a, d_eff = Phi_anc.shape
    w, b = solve_spectral_krr_sherman_morrison(Phi_anc, lam_pos, y_anc_std, C=C)
    y_vec = y_anc_std.reshape(-1)
    f_hat = (Phi_anc @ w).reshape(-1) + b.reshape(-1)
    u = Phi_anc.sum(dim=0)
    inv_c = 1.0 / float(C)

    if lam_pos is not None and len(lam_pos) == d_eff:
        diag_inv = 1.0 / (lam_pos + inv_c)
        quad_diag = (Phi_anc.square() * diag_inv.unsqueeze(0)).sum(dim=1)
        d_inv_u = diag_inv * u
    else:
        A_mat = Phi_anc.T @ Phi_anc + inv_c * torch.eye(d_eff, dtype=Phi_anc.dtype, device=Phi_anc.device)
        A_inv_PhiT = torch.linalg.solve(A_mat, Phi_anc.T)
        quad_diag = (Phi_anc * A_inv_PhiT.T).sum(dim=1)
        d_inv_u = torch.linalg.solve(A_mat, u)

    denom = max(float(n_a - (u * d_inv_u).sum().item()), 1e-12)
    proj_u = Phi_anc @ d_inv_u
    h_diag = quad_diag + (1.0 - proj_u).square() / denom
    one_minus_h = (1.0 - h_diag).clamp_min(1e-8)
    loo_res = (y_vec - f_hat) / one_minus_h
    loo_pred = y_vec - loo_res
    return loo_pred, h_diag


def solve_kronecker_lbfgs(
    Phi_anc: torch.Tensor,
    y_anc: np.ndarray,
    obs_anc: np.ndarray,
    C: float,
    Omega_np: Optional[np.ndarray] = None,
    is_reg: bool = False,
    max_iter: int = 1000,
    tol_change: float = 1e-15,
    *,
    tol_grad: float = 1e-11,
    convergence_tol: float = 1e-9,
    require_convergence: bool = True,
    return_diagnostics: bool = False,
):
    """
    Unified convex solver under total-observation-normalized 1/C penalty:
        L(W, b) = (1 / N_obs) * [ sum_{(i,t) in O} ell((Phi W Omega^{1/2})_{i,t} + b_t, y_{i,t})
                                  + ||W||_F^2 / (2 C) ],
    returning effective weights B_eff = W Omega^{1/2} so f(x) = phi(x)^T B_eff + b^T.
    Optimization uses SciPy float64 on CPU; tensors return to Phi_anc.device.
    max_iter is the TOTAL iteration budget, without a hidden classification cap.
    Convergence is certified by the infinity norm of the actual gradient of L,
    not by an optimizer success flag or a small objective change alone. A bounded
    refinement with zero relative-objective tolerance and matrix-free Newton-CG
    polishing handles objective-roundoff stalls within the same total budget.
    Uncertified fits raise SolverConvergenceError by default. Optional diagnostics
    are returned as a fifth element; the default four-element API is preserved.
    At single-task complete regression (N_obs = |A|, Omega = [1]), this objective has the exact
    same minimizer as solve_spectral_krr_sherman_morrison.
    """
    if not np.isfinite(C) or C <= 0 or int(max_iter) != max_iter or max_iter < 1:
        raise ValueError("C and max_iter must be positive; max_iter must be an integer")
    if not (0 < tol_grad <= convergence_tol) or not np.isfinite(convergence_tol) or not np.isfinite(tol_change) or tol_change < 0:
        raise ValueError("Require 0 < tol_grad <= convergence_tol and tol_change >= 0")
    device = Phi_anc.device
    X = np.ascontiguousarray(Phi_anc.detach().cpu().numpy(), dtype=np.float64)
    y_anc = np.asarray(y_anc, dtype=np.float64)
    obs_anc = np.asarray(obs_anc, dtype=bool)
    if y_anc.ndim == 1:
        y_anc = y_anc[:, None]
    if obs_anc.ndim == 1:
        obs_anc = obs_anc[:, None]
    if y_anc.shape != obs_anc.shape or y_anc.shape[0] != X.shape[0]:
        raise ValueError("Feature, target, and observation-mask shapes differ")
    if not np.isfinite(X).all() or not np.isfinite(y_anc[obs_anc]).all():
        raise ValueError("Features and observed targets must be finite")
    if not is_reg and not np.isin(y_anc[obs_anc], [0., 1.]).all():
        raise ValueError("Observed classification targets must be binary")
    _, n_tasks = y_anc.shape
    d_eff = X.shape[1]

    y_means = np.zeros(n_tasks, dtype=np.float64)
    y_stds = np.ones(n_tasks, dtype=np.float64)
    y_sup = np.zeros_like(y_anc, dtype=np.float64)
    for t in range(n_tasks):
        m = obs_anc[:, t].astype(bool)
        if m.any():
            if is_reg:
                y_means[t] = float(y_anc[m, t].mean())
                y_stds[t] = max(float(y_anc[m, t].std()), 1e-8)
                y_sup[m, t] = (y_anc[m, t] - y_means[t]) / y_stds[t]
            else:
                y_sup[m, t] = y_anc[m, t]

    if Omega_np is None:
        Om_half = np.eye(n_tasks, dtype=np.float64)
    else:
        Omega_np = np.asarray(Omega_np, dtype=np.float64)
        if Omega_np.shape != (n_tasks, n_tasks) or not np.isfinite(Omega_np).all():
            raise ValueError("Invalid task-coupling matrix")
        vals, vecs = np.linalg.eigh(0.5 * (Omega_np + Omega_np.T))
        vals = np.clip(vals, 1e-6, None)
        Om_half = vecs @ np.diag(np.sqrt(vals)) @ vecs.T
    mask = obs_anc.astype(np.float64)
    total_obs = float(mask.sum())
    if total_obs == 0:
        raise ValueError("No observed training targets")
    n_weights = d_eff * n_tasks

    def objective(beta):
        W = beta[:n_weights].reshape(d_eff, n_tasks)
        b = beta[n_weights:]
        pred = (X @ W) @ Om_half + b
        if is_reg:
            residual = pred - y_sup
            cell_loss = .5 * residual ** 2
        else:
            residual = expit(pred) - y_sup
            cell_loss = np.logaddexp(0., pred) - y_sup * pred
        residual = residual * mask
        value = ((cell_loss * mask).sum() + (W * W).sum() / (2. * float(C))) / total_obs
        grad_w = (X.T @ residual @ Om_half.T + W / float(C)) / total_obs
        grad_b = residual.sum(axis=0) / total_obs
        return float(value), np.r_[grad_w.ravel(), grad_b]

    beta = np.zeros(n_weights + n_tasks, dtype=np.float64)
    iterations = evaluations = 0
    messages = []
    successes = []
    polishing_budget = min(8, int(max_iter) // 5)
    quasi_budget = int(max_iter) - polishing_budget
    for ftol in (float(tol_change), 0.):
        remaining = quasi_budget - iterations
        if remaining <= 0:
            break
        opt = minimize(objective, beta, method="L-BFGS-B", jac=True,
                       options={"maxiter": remaining, "maxls": 80, "maxcor": 40,
                                "maxfun": max(20000, 80 * remaining),
                                "ftol": ftol, "gtol": float(tol_grad)})
        beta = np.asarray(opt.x, dtype=np.float64)
        iterations += int(opt.nit)
        evaluations += int(opt.nfev)
        messages.append(str(opt.message)); successes.append(bool(opt.success))
        value, gradient = objective(beta)
        if np.isfinite(value) and np.isfinite(gradient).all() and np.max(np.abs(gradient)) <= convergence_tol:
            break
        if not np.isfinite(beta).all() or not np.isfinite(value):
            break
    quasi_iterations = iterations
    polishing_steps = hessian_products = cg_iterations = 0
    # L-BFGS may report success because the objective rounded to the same double
    # while its measured gradient still exceeds the requested criterion. Polish
    # with exact Hessian-vector products, never a relaxed acceptance tolerance.
    for _ in range(polishing_budget):
        value, gradient = objective(beta)
        old_grad = float(np.max(np.abs(gradient)))
        if old_grad <= convergence_tol or iterations >= int(max_iter) or not np.isfinite(gradient).all():
            break
        W = beta[:n_weights].reshape(d_eff, n_tasks)
        pred = (X @ W) @ Om_half + beta[n_weights:]
        probabilities = expit(pred)
        curvature = mask if is_reg else probabilities * (1. - probabilities) * mask
        diagonal_w = ((X * X).T @ curvature @ (Om_half * Om_half).T + 1. / float(C)) / total_obs
        diagonal = np.r_[diagonal_w.ravel(), curvature.sum(0) / total_obs].clip(1e-14)

        def hessian_product(vector):
            V = vector[:n_weights].reshape(d_eff, n_tasks)
            changed = ((X @ V) @ Om_half + vector[n_weights:]) * curvature
            hw = (X.T @ changed @ Om_half.T + V / float(C)) / total_obs
            return np.r_[hw.ravel(), changed.sum(0) / total_obs]

        step = np.zeros_like(beta)
        residual = -gradient.copy()
        z = residual / diagonal
        direction = z.copy()
        rz = float(residual @ z)
        target = max(float(np.linalg.norm(residual)) * 1e-10, 1e-30)
        for _cg in range(min(2000, max(20, 2 * len(beta)))):
            Hd = hessian_product(direction); hessian_products += 1; cg_iterations += 1
            denom = float(direction @ Hd)
            if not np.isfinite(denom) or denom <= 0:
                break
            length = rz / denom
            step += length * direction
            residual -= length * Hd
            if np.linalg.norm(residual) <= target:
                break
            z = residual / diagonal
            rz_new = float(residual @ z)
            direction = z + (rz_new / max(rz, 1e-300)) * direction
            rz = rz_new
        slope = float(gradient @ step)
        if not np.isfinite(step).all() or slope >= 0:
            break
        allowance = 16 * np.finfo(np.float64).eps * max(1., abs(value))
        accepted = False
        for backtrack in range(25):
            scale = 0.5 ** backtrack
            trial = beta + scale * step
            trial_value, trial_grad = objective(trial); evaluations += 1
            if (np.isfinite(trial_value) and np.isfinite(trial_grad).all()
                    and trial_value <= value + 1e-4 * scale * slope + allowance
                    and (trial_value < value - allowance or np.max(np.abs(trial_grad)) < old_grad)):
                beta = trial; accepted = True; break
        iterations += 1; polishing_steps += 1
        if not accepted:
            break
    value, gradient = objective(beta)
    grad_inf = float(np.max(np.abs(gradient)))
    converged = bool(np.isfinite(value) and np.isfinite(beta).all() and np.isfinite(gradient).all()
                     and grad_inf <= convergence_tol)
    diagnostics = {"backend": "scipy-L-BFGS-B", "precision": "float64", "converged": converged,
                   "objective": value, "gradient_inf": grad_inf,
                   "gradient_inf_unscaled": grad_inf * total_obs,
                   "iterations": iterations, "max_iter": int(max_iter), "function_evaluations": evaluations,
                   "quasi_newton_iterations": quasi_iterations, "newton_polishing_steps": polishing_steps,
                   "cg_iterations": cg_iterations, "hessian_vector_products": hessian_products,
                   "tol_grad": float(tol_grad), "tol_change": float(tol_change),
                   "convergence_tol": float(convergence_tol), "observed_targets": int(total_obs),
                   "optimizer_success": successes, "optimizer_messages": messages,
                   "termination": "gradient_tolerance" if converged else "uncertified"}
    if require_convergence and not converged:
        raise SolverConvergenceError(diagnostics)
    W = beta[:n_weights].reshape(d_eff, n_tasks)
    result = (torch.tensor(W @ Om_half, dtype=torch.float64, device=device),
              torch.tensor(beta[n_weights:], dtype=torch.float64, device=device), y_means, y_stds)
    return (*result, diagnostics) if return_diagnostics else result


@torch.no_grad()
def predict_from_weights(
    Phi_q: torch.Tensor,
    B_eff: torch.Tensor,
    b: torch.Tensor,
    y_means: np.ndarray,
    y_stds: np.ndarray,
    is_reg: bool,
) -> np.ndarray:
    """Predict denormalized regression values or calibrated classification probabilities."""
    raw = (Phi_q.double() @ B_eff.double() + b.double()).cpu().numpy()
    if is_reg:
        return raw * np.asarray(y_stds)[None, :] + np.asarray(y_means)[None, :]
    return 1.0 / (1.0 + np.exp(-np.clip(raw, -40.0, 40.0)))
