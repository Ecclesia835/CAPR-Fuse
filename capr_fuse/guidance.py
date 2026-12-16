"""FIT-only spatial guidance on the two native multispectral grids."""

import torch
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .projection import SpectralProjector


def blur(x, width):
    """Zero-extended Gaussian, with no smoothing across bands."""
    sigma = width if x.ndim == 2 else (0, width, width)
    return torch.from_numpy(gaussian_filter(x.numpy(), sigma, mode="constant"))


def local_mean(x, mask, width, floor=1e-12):
    density = blur(mask.double(), width)
    return blur(x * mask, width) / density.clamp_min(floor)


def _pair_average(x, guide, mask, fallback, *, noise=None):
    """Average opposite samples. Reject pairs that would wrap around edges."""
    total = torch.zeros_like(mask, dtype=x.dtype)
    value = torch.zeros_like(x)
    diagonals = ((1, 1), (1, -1)) if noise is None else ((1, -1), (1, 1))

    for i, j in ((0, 1), (1, 0), *diagonals):

        def shift(t, sign, i=i, j=j):
            return torch.roll(t, (sign * i, sign * j), (-2, -1))

        pair = shift(mask, 1) & shift(mask, -1)
        if i:
            pair[[0, -1]] = False
        if j:
            pair[:, [0, -1]] = False

        # In the transport step the guide is already whitened. For the
        # spectral step, form the difference first in physical units.
        contrast = shift(guide, 1) - shift(guide, -1)
        if noise is None:
            weight = pair.double() / (i * i + j * j) / (1 + contrast.square().mean(0))
        else:
            cost = (contrast / noise).square().mean(0)
            weight = pair.double() / ((i * i + j * j) * (1 + cost))
        value += 0.5 * weight * (shift(x, 1) + shift(x, -1))
        total += weight
    return torch.where(total > 1e-10, value / total.clamp_min(1e-10), fallback)


def transport(grid, coordinated, reference, pred10, original10):
    """Return a donor direction, its MSI residual and the allowed fraction."""
    mask = grid.mask
    guide = grid.fine.measured / grid.fine.noise_sd
    center = coordinated + (reference - coordinated) * mask.double()
    support = grid.free & (blur(mask.double(), 0.7) > 1e-8)

    mean = local_mean(guide, mask, 0.7)
    target = _pair_average(guide, guide, mask, mean)
    donor = _pair_average(center, guide, mask, local_mean(center, mask, 0.7))
    displacement = (donor - center) * support

    motion = blur((pred10 - original10).square().mean(0), 24)
    variance = (local_mean(guide.square(), mask, 0.7) - mean.square()).clamp_min(0).mean(0)
    residual = pred10 - target
    shift = residual.square().mean(0)
    cap = (motion / (motion + 0.4**2)) * (shift / (shift + 1.5 * (variance + 1)))
    return center, displacement, residual, cap


def footprint_guide(grid):
    """Infer missing high-grid amplitudes from overlapping low-grid footprints."""
    mask, fit = grid.mask, grid.fit
    fine, coarse = grid.fine, grid.coarse
    y = fine.measured * mask
    z = coarse.measured * fit
    mass = grid.adjoint(fit.double(), fit)
    coverage = grid.forward(mask.double(), fit)
    observed = grid.forward(y, fit) / coverage.clamp_min(1e-12)
    overlap = coverage > 0.92
    if overlap.sum() < 20:
        overlap = coverage > 0.5
    if overlap.sum() < 10:
        raise ValueError("Dual-grid guidance requires at least ten overlapping FIT footprints")

    # Local affine map from coarse to fine channels. Each column is one
    # footprint. Its spectral response never replaces either sensor's SRF.
    a, b = z[:, overlap], observed[:, overlap]
    mu, center = a.mean(1, keepdim=True), b.mean(1, keepdim=True)
    a, b = a - mu, b - center
    ridge = coarse.noise_sd.reshape(-1).square() * a.shape[1]
    transfer = torch.linalg.solve(a @ a.T + torch.diag(ridge), a @ b.T).T
    estimate = (transfer @ z.flatten(1) + (center - transfer @ mu)).reshape(4, *fit.shape) * fit
    bias = local_mean(estimate - observed, overlap, 1.5, 1e-14)
    target = estimate - bias * fit

    fallback = local_mean(y, mask, 0.95, 1e-14)
    edge = _pair_average(y, y, mask, fallback, noise=fine.noise_sd)
    filled = torch.where(mask, y, edge)
    for _ in range(6):
        error = target - grid.forward(filled, fit)
        update = grid.adjoint(error, fit) / mass.clamp_min(0.28)
        assert torch.isfinite(update).all()
        filled = filled + update * ~mask
    distance = torch.from_numpy(distance_transform_edt(~mask.numpy()))
    return filled, mass, distance


def spectral_endpoint(grid, center, signal, support):
    """Lift a four-band innovation in the FIT covariance metric, then project."""
    case = grid.case
    hsi = case.observations.items[0]
    basis = case.spectral.basis
    x = basis.T @ hsi.measured[:, hsi.fit_mask[0]]
    x = x - x.mean(1, keepdim=True)
    cov = (x @ x.T) / x.shape[1]
    ridge = 0.015 * torch.trace(cov) / cov.shape[0] + 1e-7
    cov = cov + ridge * torch.eye(cov.shape[0], dtype=cov.dtype)

    sensor = grid.fine.sensor
    matrix = torch.as_tensor(sensor.gain[:, None] * sensor.response) @ basis
    lift = torch.linalg.solve(matrix @ cov @ matrix.T, matrix @ cov).T
    assert (matrix @ lift - torch.eye(4, dtype=matrix.dtype)).abs().max() <= 1e-10
    delta = (lift @ (signal * grid.fine.noise_sd).flatten(1)).reshape_as(center)
    endpoint = center + delta * support
    if support.any():
        projector = SpectralProjector(basis, case.spectral.mean)
        result = projector.project(endpoint[:, support].T.contiguous())
        assert result.converged
        assert max(result.stationarity, result.complementarity, result.feasibility) <= 1e-10
        endpoint[:, support] = result.coefficients.T
    assert case.spectral.decode(endpoint).min() >= -1e-9
    return endpoint
