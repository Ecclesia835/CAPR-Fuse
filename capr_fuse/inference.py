"""Solve SSAC conditions from observations, then reconstruct in physical units."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .constraint_geometry import SpectralConstraints
from .data_io import load_observations
from .objective import FusionObjective
from .observations import ObservationSet
from .pacm import cpu, physical_q
from .pipeline import load_components, model_config, read_config, set_global_seed
from .projection import SpectralProjector
from .reconstruction import offsets, reconstruct
from .response import physical_anchor, terminal_response
from .solver import solve_image
from .support import make_support_descriptors


def _update_only(case):
    """Remove GUARD values even from the measurement tensors used for selection roots."""
    items = tuple(
        replace(
            o,
            measured=torch.where(o.update_mask, o.measured, 0.0),
            fit_mask=o.update_mask,
            guard_mask=torch.zeros_like(o.guard_mask),
        )
        for o in case.observations.items
    )
    return replace(case, observations=ObservationSet(items))


def _initial_guess(case, q, roots, points, jacobian):
    """Extrapolate from the anchor or the closest certified real-window root."""
    reference = (0, 0)
    target = cpu(q * case.pixel_size_m)
    delta = cpu((q - case.q_anchor) * case.pixel_size_m)
    if case.ref.track == "B":
        delta = target - points[reference]
        distance = float(np.linalg.norm(delta))
        for pair in sorted(points):
            residual = target - points[pair]
            if np.linalg.norm(residual) + 1e-14 < distance:
                distance = float(np.linalg.norm(residual))
                reference = pair
                delta = residual
    guess = cpu(roots[reference]) + np.einsum("i,ikhw->khw", delta, cpu(jacobian))
    return q.new_tensor(guess)


def _seed(case, guess, objective, q, condition, role, rho):
    """Project the extrapolation and compute multipliers for the new physical point."""
    projector = SpectralProjector(case.spectral.basis, case.spectral.mean)
    projection = projector.project(guess.flatten(1).T.contiguous())
    if not projection.converged:
        return None
    coeff = projection.coefficients.T.reshape_as(guess).detach().requires_grad_(True)
    energy = objective.energy(coeff, q, condition, case.coefficient_start, role)
    gradient = torch.autograd.grad(energy, coeff)[0].detach()
    active = case.spectral.decode(coeff.detach()).abs() < 1e-10
    dual = SpectralConstraints(case.spectral, active).multipliers(gradient).clamp(max=0)
    return coeff.detach().cpu(), dual.cpu(), rho, q.cpu()


def condition_bank(case, support, modules, cfg, role, warm=None):
    """Solve the Cartesian geometry/width bank in registration order.

    The anchor response seeds later points. Every root has to pass the
    original KKT, primal, dual and feasibility checks independently.
    """
    if role == "update":
        case = _update_only(case)
    case = replace(case, coefficient_start=physical_anchor(case, case.q_anchor))
    potential, conditioner = modules
    model = model_config(cfg)
    limits = model.image
    starts = {} if warm is None else {role: warm}
    roots = {}
    points = {}
    jacobian = None
    for i, j in np.ndindex(len(support), len(support)):
        q = physical_q(case, support, i, j)
        objective = FusionObjective(case.observations, case.spectral, potential)
        objective.large_native_grid = case.ref.track == "B" and cfg["channels"] == 8
        objective.numerical_initial_guesses = starts
        descriptor = make_support_descriptors(
            case.observations,
            case.spectral,
            q,
            case.coefficient_start.shape[-2:],
            model.support,
        )
        condition = conditioner(descriptor).detached()
        if roots:
            guess = _initial_guess(case, q, roots, points, jacobian)
            try:
                seed = _seed(case, guess, objective, q, condition, role, starts[role][2])
            except (RuntimeError, ValueError, AssertionError):
                # An unstable extrapolation can fall back to the previous certified root.
                seed = None
            if seed is not None:
                starts[role] = seed
        initial = starts[role][0].to(q) if role in starts else case.coefficient_start
        solution = solve_image(
            objective,
            q,
            condition,
            case.coefficient_start,
            starting=initial,
            stage=role,
            config=limits,
        )
        if not (
            solution.converged
            and solution.stationarity <= limits.kkt_tol
            and solution.primal <= limits.primal_tol
            and solution.dual <= limits.dual_tol
            and solution.negativity <= limits.feasibility_tol
        ):
            raise RuntimeError(f"Uncertified {role} root at pair {(i, j)}")
        if not roots:
            jacobian = terminal_response(
                case, conditioner, model, objective, solution, q, condition, role, cfg
            )
            warm = starts[role]
        roots[i, j] = solution.coefficients.detach().cpu()
        points[i, j] = cpu(q * case.pixel_size_m)
    return roots, jacobian, warm


def infer(mode, site, input_path, calibration_path, checkpoint, output, device="cuda"):
    """Recover one 86-band cube without loading reference or HELD arrays."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    cfg = read_config(mode)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_global_seed(cfg["seed"])
    modules = load_components(cfg, checkpoint, device)
    case = load_observations(mode, input_path, calibration_path, device)
    support = offsets(case, mode, site)
    update, _, warm = condition_bank(case, support, modules, cfg, "update")
    fit, jacobian, _ = condition_bank(case, support, modules, cfg, "fit", warm)

    # The terminal quadratic programs run in double precision on the CPU.
    if case.q_anchor.is_cuda:
        cpu_case = load_observations(mode, input_path, calibration_path)
        if (cpu_case.case_sha256, cpu_case.calibration_sha256) != (
            case.case_sha256,
            case.calibration_sha256,
        ):
            raise ValueError("Observation or calibration changed during the solve")
        case = cpu_case
    coeff, index = reconstruct(
        case, support, lambda i, j: update[i, j], lambda i, j: fit[i, j], jacobian
    )
    q = physical_q(case, support, index, index)
    image = cpu(case.spectral.decode(coeff).permute(1, 2, 0))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        np.savez(
            stream,
            image=image,
            theta_m=cpu(q * case.pixel_size_m),
            mode=mode,
            hr_center_affine=case.raw["hr_center_affine"],
            wavelength_nm=case.raw["wavelength_nm"],
            case_sha256=case.case_sha256,
            calibration_sha256=case.calibration_sha256,
        )
