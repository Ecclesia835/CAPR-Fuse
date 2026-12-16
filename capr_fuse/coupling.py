"""Tangent projection for implicit differentiation at a certified root."""

from dataclasses import dataclass

import torch

from .objective import FusionObjective
from .precondition import native_data_preconditioner, native_tangent_preconditioner
from .solver import ImageSolution


def _tangent_preconditioner(obj, q, tangent, stage="update"):
    base = (
        native_tangent_preconditioner(obj, q, tangent.geometry, stage)
        if tangent.active_count
        else None
    )
    if base is None:
        base = native_data_preconditioner(obj, q, obj.potential.anchor_strength, stage)
    if base is None:
        return None
    return lambda v: tangent.project(base(tangent.project(v))) + (v - tangent.project(v))


@dataclass(frozen=True)
class CouplingConfig:
    cg_rtol: float = 1e-10
    cg_maxiter: int = 500
    active_tol: float = 1e-7
    active_dual_tol: float = 1e-6
    dark_norm: float = 1e-6
    svd_rtol: float = 1e-9
    require_kkt: bool = True
    certify_weak_face: bool = False
    reuse_image_hessian: bool = False


class _ActiveTangent:
    """Exact per-pixel nullspace projection of stable active X-band constraints.

    For each p: E[active_bands(p), :] dA_p=0. The active set is fixed across
    local differentiation and must be checked against perturbation solves.
    """

    def __init__(
        self,
        obj: FusionObjective,
        solution: ImageSolution,
        config: CouplingConfig,
        q=None,
        cond=None,
        anchor=None,
        stage="update",
    ):
        x = obj.spectral.decode(solution.coefficients)
        multiplier = solution.multiplier
        if multiplier is None:
            raise ValueError("ADMM multiplier missing: cannot identify active tangent")
        stable = (x <= config.active_tol) & (multiplier < -config.active_dual_tol)
        uncertain = (x <= config.active_tol) & (multiplier >= -config.active_dual_tol)
        self.active_count = int(stable.sum())
        self.uncertain_count = int(uncertain.sum())
        self.weak_count = self.uncertain_count
        self.certificate = None
        if self.uncertain_count and config.certify_weak_face and q is not None:
            from .face_refinement import certify_face

            self.geometry, self.certificate = certify_face(
                obj, q, cond, anchor, solution, config, stage
            )
            self.active_count = self.certificate["active"]
            self.uncertain_count = 0
            return
        from .constraint_geometry import SpectralConstraints

        self.geometry = SpectralConstraints(
            obj.spectral, stable, config.svd_rtol, check_affine=False
        )

    def project(self, v: torch.Tensor) -> torch.Tensor:
        return self.geometry.project(v)
