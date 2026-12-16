"""Primal-dual predictor/corrector to propose a working face for SSAC.

The interior iterate is never an image certificate. The caller solves the
original equality-face problem, then runs the full projected SSAC checks.
"""

import math
import time

import torch

from .constraint_geometry import SpectralConstraints
from .linear_solve import conjugate_gradient
from .precondition import native_tangent_preconditioner
from .projection import SpectralProjector


def _feasibility_merit(row, initial):
    """Scaled primal and dual infeasibility, separate from barrier centering."""
    dual = row["stationarity"] / max(1.0, initial["stationarity"])
    primal = row["primal"] / max(math.sqrt(torch.finfo(torch.float64).eps), initial["primal"])
    return max(dual, primal)


def _central_pair(spectrum, multiplier, rho, dual_defect):
    """Positive slacks/duals on sz=mu preserving the previous normal displacement."""
    unit = torch.finfo(spectrum.dtype).eps
    displacement = min(0.01, max(unit**0.25, float(dual_defect.square().mean().sqrt()) / rho))
    scaled_mu = displacement**2
    difference = spectrum + multiplier / rho  # signed native multiplier is nonpositive
    magnitude = torch.hypot(difference, difference.new_tensor(2 * displacement))
    large = 0.5 * (magnitude + difference.abs())
    small = scaled_mu / large
    positive = difference >= 0
    return torch.where(positive, large, small), rho * torch.where(positive, small, large)


def working_face(
    obj,
    q,
    cond,
    anchor,
    initial,
    stage,
    *,
    deadline=math.inf,
    observer=None,
    warm_multiplier=None,
    warm_rho=None,
):
    """Use the original interior start if the first warm Newton system fails."""
    point, mask, history = _working_face(
        obj,
        q,
        cond,
        anchor,
        initial,
        stage,
        deadline=deadline,
        observer=observer,
        warm_multiplier=warm_multiplier,
        warm_rho=warm_rho,
    )
    if point is not None:
        return point, mask, history
    # The warm trial produced no Newton step. Release its factor and restart
    # at the very same coefficients, within the original wall-clock budget.
    point, mask, fallback = _working_face(
        obj, q, cond, anchor, initial, stage, deadline=deadline, observer=observer
    )
    return point, mask, history + fallback


def _working_face(
    obj,
    q,
    cond,
    anchor,
    initial,
    stage,
    *,
    deadline,
    observer,
    warm_multiplier=None,
    warm_rho=None,
):
    basis = obj.spectral.basis
    a = initial.detach()
    cond = cond.detached()
    q = q.detach()

    def forward(v):
        return (basis @ v.flatten(1)).reshape(basis.shape[0], *a.shape[1:])

    def adjoint(v):
        return (basis.T @ v.flatten(1)).reshape_as(a)

    def boundary(x, step, fraction=1.0):
        bound = float(torch.where(step < 0, -x / step, torch.inf).min())
        return min(1.0, fraction * bound)

    # Independent positive slacks permit a boundary or infeasible initial
    # point. The primal residual explicitly restores X=slack in each solve.
    slack = obj.spectral.decode(a).clamp_min(0.01)
    dual = torch.full_like(slack, 0.01)
    if warm_multiplier is not None:
        if (
            warm_multiplier.shape != slack.shape
            or warm_rho is None
            or not math.isfinite(warm_rho)
            or warm_rho <= 0
        ):
            raise ValueError("invalid primal-dual warm-start coordinates")
        av = a.detach().requires_grad_(True)
        with torch.enable_grad():
            gradient = torch.autograd.grad(obj.energy(av, q, cond, anchor, stage), av)[0]
        slack, dual = _central_pair(
            obj.spectral.decode(a),
            warm_multiplier.detach(),
            warm_rho,
            gradient.detach() + adjoint(warm_multiplier.detach()),
        )
    pre = None
    history = []
    # Restoring GUARD or initializing a cold UPDATE can leave a large data
    # residual. A central path that is still reducing it can suggest a very
    # different working face a few steps later.
    for iteration in range(96):
        if time.perf_counter() >= deadline:
            raise RuntimeError("interior initialization time limit")
        av = a.detach().requires_grad_(True)
        with torch.enable_grad():
            grad = torch.autograd.grad(
                obj.energy(av, q, cond, anchor, stage), av, create_graph=True
            )[0]
        rd = grad.detach() - adjoint(dual)
        rp = obj.spectral.decode(a) - slack
        mu = float((slack * dual).mean())
        row = dict(
            interior_iteration=iteration,
            mean_complementarity=mu,
            stationarity=float(rd.norm()),
            primal=float(rp.abs().max()),
            proposed_active=int((dual > slack).sum()),
            warm_barrier=warm_multiplier is not None,
        )
        history.append(row)
        if observer is not None:
            observer(dict(stage=stage, **row))
        if (
            not all(math.isfinite(v) for v in (mu, row["stationarity"], row["primal"]))
            or mu <= 0
        ):
            raise RuntimeError("invalid interior residuals")
        if iteration and mu < 1e-13:
            break
        if iteration >= 32:
            old = history[-9]
            if (
                mu > 0.75 * old["mean_complementarity"]
                and row["stationarity"] > 0.75 * old["stationarity"]
            ):
                advancing = _feasibility_merit(row, history[0]) < 0.99 * _feasibility_merit(
                    old, history[0]
                )
                if not advancing:
                    row["termination"] = "no progress over eight centering updates"
                    break
        if iteration == 63:
            old = history[-17]
            if mu >= 0.25 * old["mean_complementarity"] and _feasibility_merit(
                row, history[0]
            ) >= 0.5 * _feasibility_merit(old, history[0]):
                row["termination"] = "no sustained reduction for interior extension"
                break
            row["interior_extension"] = "observed reduction over sixteen updates"
        weight = dual / slack
        pre = None
        try:
            pre = native_tangent_preconditioner(obj, q, None, stage, barrier_weights=weight)
        except torch.linalg.LinAlgError as exc:
            # As s tends to zero the barrier normal can lose numerical rank,
            # even though the original SSAC Hessian stays positive definite.
            # Keep the current primal/dual for crossover and independent KKT.
            row["linear_failure"] = str(exc)
            if observer is not None:
                observer(dict(stage=stage, **row))
            break
        if pre is None:
            raise ValueError("native interior preconditioner unavailable")

        def hessian(v):
            h = torch.autograd.grad(grad, av, v, retain_graph=True)[0].detach()
            return h + adjoint(weight * forward(v))

        def direction(centering):
            rhs = -rd + adjoint((centering - dual * rp) / slack)
            cg = conjugate_gradient(hessian, rhs, 1e-9, 300, pre)
            if not cg.converged:
                raise ArithmeticError(f"interior Newton CG {cg.reason}: {cg.relative_residual}")
            ds = forward(cg.solution) + rp
            return cg.solution, ds, (centering - dual * ds) / slack

        try:
            _, ds, dz = direction(-slack * dual)
            affine_mu = float(
                ((slack + boundary(slack, ds) * ds) * (dual + boundary(dual, dz) * dz)).mean()
            )
            sigma = max(0.0, min(1.0, affine_mu / mu)) ** 3
            da, ds, dz = direction(sigma * mu - slack * dual - ds * dz)
        except ArithmeticError as exc:
            row["linear_failure"] = str(exc)
            if observer is not None:
                observer(dict(stage=stage, **row))
            break
        primal_step = boundary(slack, ds, 0.995)
        dual_step = boundary(dual, dz, 0.995)
        a = a + primal_step * da
        slack = slack + primal_step * ds
        dual = dual + dual_step * dz
    if warm_multiplier is not None and len(history) == 1 and "linear_failure" in history[0]:
        history[0]["cold_restart"] = "first warm Newton system failed before a primal update"
        if observer is not None:
            observer(dict(stage=stage, **history[0]))
        return None, None, history
    # Thresholding dual/slack on near-parallel rows can suggest inconsistent
    # equalities before the central path reaches a vertex. Use the original
    # full polyhedron to obtain a simultaneously feasible working basis.
    center = (a - adjoint(dual)).flatten(1).T.contiguous()
    projection = SpectralProjector(basis, obj.spectral.mean).project(center)
    if not projection.converged:
        raise ValueError("uncertified interior face proposal")
    point = projection.coefficients.T.reshape_as(a).contiguous()
    mask = projection.dual.T.reshape_as(slack) > 0
    # Near a central-path solution small positive multipliers can be missed
    # by the Euclidean projection of a far-outside center. Test the crossover
    # basis against every inequality and the active equalities in each pixel.
    central = dual > slack
    different = (mask != central).any(0)
    if bool(different.any()):
        geom = SpectralConstraints(obj.spectral, central & different, check_affine=False)
        proposed = geom.affine(a)
        spectrum = obj.spectral.decode(proposed)
        use = (
            different
            & (spectrum.amin(0) >= -2e-12)
            & (spectrum.abs().masked_fill(~central, 0).amax(0) <= 2e-12)
        )
        for pixels, _, c, _, _, _ in geom.blocks:
            sigma = torch.linalg.svdvals(c)
            if len(c) > len(sigma) or float(sigma[-1]) <= 1e-10 * float(sigma[0]):
                use.flatten()[pixels] = False
        point = torch.where(use[None], proposed, point)
        mask = torch.where(use[None], central, mask)
        history[-1]["crossover_changed_pixels"] = int(use.sum())
        history[-1]["crossover_differing_pixels"] = int(different.sum())
    return point, mask, history
