"""Implicit physical response of the constrained SSAC solution, per metre."""

import torch

from .coupling import _ActiveTangent, _tangent_preconditioner
from .linear_solve import conjugate_gradient
from .support import make_support_descriptors


def physical_anchor(case, q):
    item = case.observations.items[0]
    mask = item.update_mask
    coverage = item.sensor.adjoint_x(mask.to(q.dtype), q)
    back = item.sensor.adjoint_x(torch.where(mask, item.measured, 0.0), q)
    mean = case.spectral.mean[:, None, None].expand_as(coverage)
    observed = torch.where(
        coverage > 0, back / coverage.clamp_min(torch.finfo(q.dtype).tiny), mean
    )
    return case.spectral.encode(observed).detach()


def terminal_response(case, conditioner, model, objective, root, q, condition, role, cfg):
    """Differentiate the stationarity equation on the fixed active face.

    The mixed derivative includes the dependence of the condition on q.
    Pixel-normalized derivatives are converted to per-metre columns here.
    """
    coeff = root.coefficients.detach().requires_grad_(True)
    tangent = _ActiveTangent(
        objective, root, model.coupling, q, condition, case.coefficient_start, stage=role
    )
    if tangent.uncertain_count:
        raise RuntimeError("Uncertified spectral tangent at the anchor")
    energy = objective.energy(coeff, q, condition, case.coefficient_start, role)
    gradient = torch.autograd.grad(energy, coeff, create_graph=True)[0]

    def action(v):
        projected = tangent.project(v)
        product = torch.autograd.grad(gradient, coeff, projected, retain_graph=True)[0].detach()
        return tangent.project(product) + v - projected

    precondition = _tangent_preconditioner(objective, q, tangent, role)
    point = q.detach().requires_grad_(True)
    support = make_support_descriptors(
        case.observations,
        case.spectral,
        point,
        coeff.shape[-2:],
        model.support,
        differentiate_q=True,
    )
    conditioned = objective.energy(
        coeff, point, conditioner(support), case.coefficient_start, role
    )
    derivative = torch.autograd.grad(conditioned, point, create_graph=True)[0]
    columns = []
    for j in range(3):
        cross = torch.autograd.grad(derivative[j], coeff, retain_graph=True)[0].detach()
        rhs = tangent.project(-cross / case.pixel_size_m)
        result = conjugate_gradient(
            action, rhs, cfg["implicit_cg_rtol"], cfg["implicit_cg_maxiter"], precondition
        )
        if not result.converged or result.relative_residual > cfg["implicit_cg_rtol"]:
            raise RuntimeError(
                f"Uncertified response column {j}, residual {result.relative_residual}"
            )
        columns.append(tangent.project(result.solution).detach().cpu())
    return torch.stack(columns)
