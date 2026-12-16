"""Supervision through certified SSAC roots on controlled Track A data."""

from dataclasses import replace
from itertools import combinations

import numpy as np
import torch
from scipy.optimize import brentq, minimize

from .coupling import _ActiveTangent, _tangent_preconditioner
from .data_io import training_guard_observations
from .linear_solve import conjugate_gradient
from .observations import ObservationSet


def sample_block(update, core, epoch, scene_index):
    """Draw a 6 x 6 MSI10 window and keep only legal UPDATE positions."""
    if not torch.equal(update, update[:1].expand_as(update)):
        raise ValueError("MSI10 bands need common UPDATE support")
    mask = core.cpu().numpy()
    legal = mask & update[0].cpu().numpy()
    rows, cols = np.where(mask)
    width = 6
    # Enumerate origins in row-major order for the fixed per-epoch stream.
    origins = [
        (y, x)
        for y in range(rows.min(), rows.max() - width + 2)
        for x in range(cols.min(), cols.max() - width + 2)
    ]
    rng = np.random.default_rng(np.random.SeedSequence([510017, scene_index, epoch, 0]))
    for index in rng.permutation(len(origins)):
        y, x = origins[index]
        block = np.zeros_like(legal)
        block[y : y + width, x : x + width] = True
        block &= legal
        if block.any():
            return torch.as_tensor(block, device=update.device).expand_as(update).clone()
    raise ValueError("No supervised MSI10 block in the training core")


def auxiliary_inputs(observations, block):
    """Delete GUARD and the extra MSI10 block before recomputing support."""
    items = []
    for item in observations.items:
        keep = item.update_mask
        if item.name == "MSI10":
            keep = keep & ~block
        items.append(
            replace(
                item,
                measured=torch.where(keep, item.measured, 0.0),
                fit_mask=keep,
                update_mask=keep,
                guard_mask=torch.zeros_like(keep),
            )
        )
    return ObservationSet(tuple(items))


def reference_loss(image, target, core, weights):
    """Amplitude and unit spectral direction on the full FIT solution."""
    amplitude = ((image - target) / weights["reflectance_norm"])[:, core].square().mean()
    floor = weights["non_dark_norm"]
    norms = torch.linalg.vector_norm(target, dim=0)
    valid = core & (norms > floor)
    direction = amplitude * 0
    if valid.any():
        vectors = image[:, valid]
        unit = vectors / torch.linalg.vector_norm(vectors, dim=0).clamp_min(floor)[None]
        reference_unit = target[:, valid] / norms[valid].clamp_min(floor)[None]
        direction = (unit - reference_unit).square().sum(0).mean()
    return weights["amplitude"] * amplitude + weights["spectral_direction"] * direction


def prediction_losses(image, observations, q, core, block, weight):
    """Compute prediction losses only after solving the independent UPDATE root."""
    count = sum(int(item.guard_mask.sum()) for item in observations.items)
    if not count:
        raise ValueError("Empty training GUARD")
    if block is None:
        guard = training_guard_observations(observations)
        return [weight * (guard.weighted_loss(image, q, "update") / count)]

    # Preserve the original sensor mixture. Within MSI10, equalize three
    # separately normalized regions: core GUARD, context GUARD, and block.
    terms = {}
    for item in observations.items:
        residual = (item.sensor.forward(image, q) - item.measured) / item.noise_sd
        guard = item.guard_mask
        regions = {item.name: guard}
        if item.name == "MSI10":
            regions = {"core": guard & core, "context": guard & ~core, "block": block}
        sensor_weight = int(guard.sum()) / count
        for name, mask in regions.items():
            if not mask.any():
                raise ValueError(f"Empty prediction region {name}")
            terms[name] = (
                weight * sensor_weight / len(regions) * 0.5 * residual[mask].square().mean()
            )
    return [terms["core"] + terms["block"], terms["HSI"] + terms["MSI20"] + terms["context"]]


def implicit_gradients(
    obj, condition, q, anchor, solution, stage, config, params, loss_fn, cfg
):
    """Differentiate each scalar loss on the active face of the 86-band constraint."""
    tangent = _ActiveTangent(obj, solution, config.coupling, q, condition, anchor, stage=stage)
    if tangent.uncertain_count:
        raise ValueError("Cannot differentiate through an ambiguous active set")

    coeff = solution.coefficients.detach().requires_grad_(True)
    energy = obj.energy(coeff, q, condition, anchor, stage)
    gradient = torch.autograd.grad(energy, coeff, create_graph=True)[0]

    def hessian(vector):
        projected = tangent.project(vector)
        product = torch.autograd.grad(
            gradient, coeff, grad_outputs=projected, retain_graph=True
        )[0]
        return tangent.project(product.detach()) + (vector - projected)

    precondition = _tangent_preconditioner(obj, q, tangent, stage)
    losses = loss_fn(obj.spectral.decode(coeff))
    gradients = []
    for loss in losses:
        rhs = torch.autograd.grad(loss, coeff, retain_graph=True)[0].detach()
        tolerance = cfg["implicit_cg_rtol"]
        cg = conjugate_gradient(
            hessian, tangent.project(rhs), tolerance, cfg["implicit_cg_maxiter"], precondition
        )
        if not cg.converged or cg.relative_residual > tolerance:
            raise RuntimeError(f"Implicit gradient failed at residual {cg.relative_residual}")
        # Implicit derivative of the stationarity equation, in network parameter order.
        vjp = torch.autograd.grad(
            -(gradient * cg.solution.detach()).sum(), params, retain_graph=True
        )
        gradients.append(torch.cat([value.detach().reshape(-1) for value in vjp]))
    return sum(float(value.detach()) for value in losses), gradients


def coordinate_gradients(gradients, alpha=0.5):
    """CAGrad with the sum-loss convention (Liu et al., NeurIPS 2021).

    Solve the three-task dual in FP64. The radius applies before rescaling
    and before Adam, so it does not imply monotonicity of the training loss.
    """
    matrix = torch.stack(gradients, dim=1)
    if matrix.dtype != torch.float64 or not torch.isfinite(matrix).all():
        raise ValueError("Finite FP64 gradients required")
    gram = (matrix.T @ matrix).cpu().numpy()
    scale = float(np.diag(gram).max())
    if scale == 0:
        return matrix.sum(1)
    gram /= scale
    uniform = np.full(3, 1 / 3)
    radius = alpha * np.sqrt(max(float(uniform @ gram @ uniform), 0.0))

    def norm(w):
        return np.sqrt(max(float(w @ gram @ w), 0.0))

    def value(w):
        return float(w @ gram @ uniform + radius * norm(w))

    def jacobian(w):
        return gram @ uniform + radius * (gram @ w) / max(norm(w), 1e-30)

    def certified(w):
        grad = jacobian(w)
        gap = float(w @ grad - grad.min())
        return abs(w.sum() - 1) <= 1e-10 and w.min() >= -1e-12 and gap <= 1e-8

    result = minimize(
        value,
        uniform,
        jac=jacobian,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 3,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(3)}],
        options={"ftol": 1e-14, "maxiter": 300},
    )
    weights = result.x
    if not result.success or not certified(weights):
        # A boundary optimum can miss the tolerance in SLSQP. Test the same
        # dual on each edge, then require the full simplex certificate.
        if np.linalg.eigvalsh(gram).min() <= 0:
            raise RuntimeError("Cannot certify the CAGrad dual")
        vertices = np.eye(3)
        candidates = list(vertices)
        for start, end in combinations(vertices, 2):
            direction = end - start

            def derivative(t, start=start, direction=direction):
                return float(jacobian(start + t * direction) @ direction)

            if derivative(0.0) < 0 < derivative(1.0):
                root = brentq(derivative, 0.0, 1.0, xtol=5e-16)
                candidates.append(start + root * direction)
        weights = min(candidates, key=value)
        if not certified(weights):
            raise RuntimeError("CAGrad simplex certificate failed")

    weighted = matrix @ torch.as_tensor(weights, dtype=matrix.dtype, device=matrix.device)
    mean = matrix.mean(1)
    bound = alpha * float(mean.norm())
    combined = mean + bound / weighted.norm().clamp_min(1e-30) * weighted
    if float((combined - mean).norm()) > bound + 1e-12 * max(1.0, bound):
        raise RuntimeError("CAGrad radius certificate failed")
    return combined * 3 / (1 + alpha**2)
