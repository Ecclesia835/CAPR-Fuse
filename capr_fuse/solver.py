"""Projected image solve with certified active-face refinement."""

from dataclasses import dataclass, field

import torch

from .linear_solve import conjugate_gradient
from .objective import FusionObjective
from .potential import Conditions
from .precondition import native_data_preconditioner


@dataclass(frozen=True)
class ImageSolveConfig:
    newton_steps: int = 14
    newton_cg_rtol: float = 1e-9
    newton_cg_maxiter: int = 180
    primal_tol: float = 1e-5
    dual_tol: float = 1e-5
    kkt_tol: float = 3e-4
    feasibility_tol: float = 1e-6
    data_preconditioner: bool = True
    time_limit_s: float | None = None
    projected_steps: int = 6000
    projection_maxiter: int = 160
    projected_history: int = 20
    reuse_solver_state: bool = True
    interior_face_start: bool = False
    verify_warm_start_first: bool = False
    warm_barrier_start: bool = False

    def __post_init__(self):
        if self.time_limit_s is not None and self.time_limit_s <= 0:
            raise ValueError("positive time limit required")
        if self.projected_steps < 1 or self.projection_maxiter < 1:
            raise ValueError("positive projection budgets required")
        if self.projected_history < 0:
            raise ValueError("nonnegative acceleration memory required")


@dataclass
class ImageSolution:
    coefficients: torch.Tensor
    primal: float
    dual: float
    stationarity: float
    negativity: float
    objective: float
    iterations: int
    converged: bool
    trace: list[dict] = field(default_factory=list)
    multiplier: torch.Tensor | None = None  # unscaled dual Lambda = rho*U


def _solve_a_newton_cg(
    obj: FusionObjective,
    q: torch.Tensor,
    cond: Conditions,
    anchor: torch.Tensor,
    starting: torch.Tensor,
    v: torch.Tensor,
    u: torch.Tensor,
    rho: float,
    stage: str,
    config: ImageSolveConfig,
) -> torch.Tensor:
    """Damped exact Newton-CG for one strongly convex smooth ADMM A-step."""
    a = starting.detach().clone()
    obj._newton_cg_certificates = []
    for _ in range(config.newton_steps):
        av = a.detach().requires_grad_(True)
        with torch.enable_grad():
            f = obj.energy(av, q, cond, anchor, stage)
            z = obj.spectral.decode(av)
            f_aug = f + 0.5 * rho * ((z - v + u) ** 2).sum()
            grad = torch.autograd.grad(f_aug, av, create_graph=True)[0]
        g = grad.detach()
        norm_g = float(torch.linalg.vector_norm(g))
        if norm_g <= max(1e-12, config.kkt_tol * 0.01):
            return a

        def hvp(direction):
            return torch.autograd.grad(grad, av, grad_outputs=direction, retain_graph=True)[
                0
            ].detach()

        pre = (
            native_data_preconditioner(obj, q, obj.potential.anchor_strength + rho, stage)
            if config.data_preconditioner
            else None
        )
        direction = conjugate_gradient(
            hvp, -g, config.newton_cg_rtol, config.newton_cg_maxiter, pre
        )
        obj._newton_cg_certificates.append(
            {
                "iterations": direction.iterations,
                "relative_residual": direction.relative_residual,
                "converged": direction.converged,
            }
        )
        if not direction.converged:
            raise RuntimeError(
                f"inner Newton-CG failed: {direction.reason}, {direction.relative_residual}"
            )
        d = direction.solution
        gd = float((g * d).sum())
        if gd >= 0:
            raise RuntimeError("inner Newton-CG direction is not descent")
        # When the predicted decrease is below scalar-energy roundoff, take
        # the Newton step based on its well-resolved gradient and Hessian.
        if -gd < 1e-12 * max(1.0, abs(float(f_aug.detach()))):
            return (a + d).detach()
        found = False
        scale = 1.0
        for _ in range(18):
            cand = a + scale * d
            with torch.no_grad():
                ecand = float(
                    obj.energy(cand, q, cond, anchor, stage)
                    + 0.5 * rho * ((obj.spectral.decode(cand) - v + u) ** 2).sum()
                )
            if ecand <= float(f_aug.detach()) + 1e-4 * scale * gd:
                a = cand.detach()
                found = True
                break
            scale *= 0.5
        if not found:
            # A trial at machine-precision minimum may not change f in float64.
            if norm_g <= max(1e-9, config.kkt_tol * 0.1):
                return a
            raise RuntimeError("inner Newton-CG line search did not make progress")
    return a


def solve_image(
    obj: FusionObjective,
    q: torch.Tensor,
    cond: Conditions,
    anchor: torch.Tensor,
    starting: torch.Tensor | None = None,
    stage: str = "update",
    config: ImageSolveConfig = ImageSolveConfig(),
) -> ImageSolution:
    """Solve on the nonnegative spectral domain, using a previous root only as a start."""
    from .face_refinement import seed_projected, solve_refined

    store = (
        getattr(obj, "numerical_initial_guesses", None) if config.reuse_solver_state else None
    )
    role = getattr(obj, "solver_role", None)
    key = stage if role is None else (stage, role)
    saved = store.get(key) if store is not None else None
    if saved is not None:
        a, dual, rho, previous = saved
        current = getattr(obj, "_last_solve_q", {}).get(stage)
        # If branches switch, the closest actual q may belong to the
        # immediately preceding solve rather than last epoch's role.
        if (
            current is None
            or (q.detach().cpu() - previous).norm() <= (q.detach().cpu() - current).norm()
        ):
            seed_projected(obj, anchor, a.to(anchor), dual.to(anchor), stage, rho)
    result = solve_refined(obj, q, cond, anchor, starting, stage, config)
    if store is not None and result.converged:
        point = q.detach().cpu().clone()
        if not hasattr(obj, "_last_solve_q"):
            obj._last_solve_q = {}
        obj._last_solve_q[stage] = point
        store[key] = (
            result.coefficients.detach().cpu(),
            result.multiplier.detach().cpu(),
            result.trace[-1]["rho"],
            point,
        )
    return result
