"""Matrix-free symmetric positive-definite conjugate gradients with certificates."""

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CGResult:
    solution: torch.Tensor
    iterations: int
    relative_residual: float
    converged: bool
    reason: str


def conjugate_gradient(
    action: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    rtol: float = 1e-7,
    maxiter: int = 300,
    precondition=None,
) -> CGResult:
    if rtol <= 0 or maxiter < 1:
        raise ValueError("CG requires positive tolerance and iteration budget")
    b = rhs.detach()
    x = torch.zeros_like(b)
    r = b.clone()
    b_norm = float(torch.linalg.vector_norm(b))
    if b_norm == 0:
        return CGResult(x, 0, 0, True, "ZERO_RHS")
    z = precondition(r) if precondition else r.clone()
    p = z.clone()
    rz = torch.dot(r.reshape(-1), z.reshape(-1))
    if float(rz) <= 0:
        return CGResult(x, 0, float("inf"), False, "INVALID_PRECONDITIONER")
    reason = "MAXITER"
    for iteration in range(1, maxiter + 1):
        ap = action(p).detach()
        p_ap = torch.dot(p.reshape(-1), ap.reshape(-1))
        if not torch.isfinite(p_ap) or float(p_ap) <= 0:
            reason = "NON_POSITIVE_CURVATURE"
            break
        alpha = rz / p_ap
        x = x + alpha * p
        # Recompute true residual periodically to detect roundoff drift.
        r = (b - action(x).detach()) if iteration % 30 == 0 else (r - alpha * ap)
        rel = float(torch.linalg.vector_norm(r)) / b_norm
        if rel <= rtol:
            true_r = b - action(x).detach()
            true_rel = float(torch.linalg.vector_norm(true_r)) / b_norm
            if true_rel <= rtol:
                return CGResult(x, iteration, true_rel, True, "TOLERANCE")
            # A recursively small residual is not a convergence certificate.
            # Continue from the explicitly recomputed residual, with a fresh
            # conjugate direction, inside the SAME tolerance and budget.
            r = true_r
            z = precondition(r) if precondition else r.clone()
            rz = torch.dot(r.reshape(-1), z.reshape(-1))
            if not torch.isfinite(rz) or float(rz) <= 0:
                reason = "BREAKDOWN"
                break
            p = z.clone()
            continue
        z = precondition(r) if precondition else r.clone()
        rz_new = torch.dot(r.reshape(-1), z.reshape(-1))
        if not torch.isfinite(rz_new) or float(rz_new) <= 0:
            reason = "BREAKDOWN"
            break
        p = z + (rz_new / rz) * p
        rz = rz_new
    else:
        iteration = maxiter
    true_rel = float(torch.linalg.vector_norm(b - action(x).detach())) / b_norm
    return CGResult(x, iteration, true_rel, False, reason)
