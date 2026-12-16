"""Final FIT refinements of the signed PACM solution, in CPU float64.

Spatial tensors are channel-first. A response bank has shape (K, C, H, W),
with the first K/2 columns for geometry and the remaining columns for PSF.
"""

import numpy as np
import torch

from .guidance import blur, footprint_guide, spectral_endpoint, transport


def _response(bank, weights):
    return torch.einsum("kchw,khw->chw", bank, weights)


def _toward_vertex(gradient, weights):
    """One feasible line per l1 ball. Ties use the first maximum."""
    vertex = torch.zeros_like(weights)
    for grad, part in zip(gradient.chunk(2), vertex.chunk(2)):
        index = grad.abs().argmax(0, keepdim=True)
        part.scatter_(0, index, -grad.gather(0, index).sign())
    return vertex - weights


def _check_budget(weights):
    assert all(group.abs().sum(0).max() <= 1 + 1e-10 for group in weights.chunk(2))


def _directions(case, q, offsets, jacobian, pilot, endpoint, tau, weights):
    """Meter offsets multiply per-meter derivatives before the safety scaling."""
    fine = case.observations.items[1]
    geometry = [dx * jacobian[0] + dy * jacobian[1] for dx, dy, _ in offsets[1:]]
    psf = [width * jacobian[2] for _, _, width in offsets[1:]]
    bank = torch.stack(geometry + psf) * tau
    assert (pilot + _response(bank, weights) - endpoint).abs().max() < 1e-10
    base = fine.sensor.forward(case.spectral.decode(pilot), q)
    columns = torch.stack(
        [
            (fine.sensor.forward(case.spectral.decode(pilot + column), q) - base)
            / fine.noise_sd
            for column in bank
        ]
    )
    return bank, columns


def _innovation(case, q, anchor, endpoint, width):
    """Compare endpoint motion with the anchor residual seen on nearby FIT rows."""
    m = case.observations.items[1]
    mask = m.fit_mask[0]
    first = m.sensor.forward(case.spectral.decode(anchor), q)
    movement = (m.sensor.forward(case.spectral.decode(endpoint), q) - first) / m.noise_sd
    residual = torch.where(mask, (m.measured - first) / m.noise_sd, 0.0)
    density = blur(mask.double(), width)
    mean = blur(residual, width) / density.clamp_min(1e-10)
    support = ~mask & (density > 1e-10)
    error = movement - mean
    return error, support, first, mean, movement, residual, density


def refine_four_band(case, q, offsets, jacobian, anchor, pilot, endpoint, tau, weights):
    """Move both response groups by one analytic, pixel-wise line search."""
    bank, columns = _directions(case, q, offsets, jacobian, pilot, endpoint, tau, weights)
    error, support, *_ = _innovation(case, q, anchor, endpoint, 1.0)
    gradient = torch.einsum("kchw,chw->khw", columns, error) / 4
    direction = _toward_vertex(gradient, weights)
    projected = _response(columns, direction)
    curvature = projected.square().mean(0) + 2.0**2
    linear = (projected * error).mean(0)
    step = torch.where(support, (-linear / curvature).clamp(0, 1), 0.0)
    stationarity = step - (step - (curvature * step + linear)).clamp(0, 1)
    assert (stationarity[support].abs() <= 1e-10).all()
    _check_budget(weights + step * direction)
    output = endpoint + step * _response(bank, direction)
    assert case.spectral.decode(output).min() >= -1e-9
    return output


class _GridPair:
    """White native measurements and the separable coarse spatial footprint."""

    def __init__(self, case, q):
        self.case, self.q = case, q
        _, self.fine, self.coarse = case.observations.items
        self.mask, self.fit = self.fine.fit_mask[0], self.coarse.fit_mask[0]
        assert torch.equal(self.mask.expand_as(self.fine.fit_mask), self.fine.fit_mask)
        assert torch.equal(self.fit.expand_as(self.coarse.fit_mask), self.coarse.fit_mask)
        self.valid10 = torch.as_tensor(self.fine.sensor.output_valid)
        self.free = self.valid10 & ~self.mask
        sensor = self.coarse.sensor
        self.source = torch.as_tensor(sensor.source_valid)
        self.valid20 = torch.as_tensor(sensor.output_valid)
        self.wy, self.wx = torch.as_tensor(sensor.wy), torch.as_tensor(sensor.wx)
        assert self.wy.min() >= -1e-14 and self.wx.min() >= -1e-14
        self.matrix10, self.matrix20 = [
            torch.as_tensor(obs.sensor.gain[:, None] * obs.sensor.response)
            @ case.spectral.basis
            for obs in (self.fine, self.coarse)
        ]

    def native(self, coeff):
        image = self.case.spectral.decode(coeff)
        return tuple(
            obs.sensor.forward(image, self.q) / obs.noise_sd for obs in (self.fine, self.coarse)
        )

    def forward(self, x, mask):
        return (self.wy @ (x * self.source) @ self.wx.T) * mask

    def adjoint(self, x, mask):
        return (self.wy.T @ (x * mask) @ self.wx) * self.source


def _box(gradient, diagonal, upper, iterations):
    """Projected acceleration with an absolute row-sum majorizer and restart."""

    def project(x):
        return torch.minimum(x.clamp_min(0.0), upper)

    assert diagonal.min() > 0 and upper.min() >= 0 and upper.max() <= 1
    t = torch.zeros_like(diagonal)
    y, speed = t, 1.0
    for i in range(1, iterations + 1):
        step = project(y - gradient(y) / diagonal)
        next_speed = (1 + np.sqrt(1 + 4 * speed * speed)) / 2
        if ((y - step) * (step - t)).sum() > 0:
            speed = next_speed = 1.0
        y = step + (speed - 1) / next_speed * (step - t)
        t, speed = step, next_speed
        if i == 1 or i % 10 == 0:
            if (t - project(t - gradient(t))).abs().max() <= 1e-10:
                return t
    raise RuntimeError("Local step failed the projected stationarity test")


def _combine(columns, step):
    return (columns * step[:, None]).sum(0)


def _coordinate(grid, bank, fine_columns, anchor, endpoint, weights, reference):
    """Optimize geometry and PSF steps jointly under the true coarse footprint."""
    case, q = grid.case, grid.q
    err, support, initial, h, movement, residual, density = _innovation(
        case, q, anchor, endpoint, 0.65
    )
    motion = movement.square().mean(0)
    variance = blur(residual.square(), 0.65) / density.clamp_min(1e-10) - h.square()
    agreement = (1 + h.square().mean(0)) / (
        1 + h.square().mean(0) + variance.clamp_min(0).mean(0)
    )
    confidence = density.clamp(0, 1).sqrt() * agreement.sqrt()
    coarse = grid.coarse
    pred = coarse.sensor.forward(case.spectral.decode(endpoint), q)
    ref = coarse.sensor.forward(case.spectral.decode(reference), q)
    fit = (pred - coarse.measured) / coarse.noise_sd * grid.fit
    keep = (pred - ref) / coarse.noise_sd * grid.fit
    linear = 3 * fit + 12 * keep
    coarse_columns = torch.einsum("bc,kchw->kbhw", grid.matrix20, bank) / coarse.noise_sd
    cost = torch.einsum("kchw,chw->khw", fine_columns, err) / 4
    cost += torch.einsum("kchw,chw->khw", coarse_columns, grid.adjoint(linear, grid.fit)) / 4
    direction = _toward_vertex(cost, weights) * support

    def groups(columns):
        return torch.stack(
            [_response(group, d) for group, d in zip(columns.chunk(2), direction.chunk(2))]
        )

    p, u, delta = groups(fine_columns), groups(coarse_columns), groups(bank)
    ridge = 18 / (1 + 32 * (confidence * motion / (motion + 4)))

    def forward(t):
        return grid.forward(_combine(u, t), grid.fit)

    def adjoint(r):
        return (u * grid.adjoint(r, grid.fit)).mean(1)

    def gradient(t):
        return (
            (p * (err + _combine(p, t))).mean(1) + ridge * t + adjoint(linear + 15 * forward(t))
        )

    bound = grid.adjoint(grid.forward(u.abs().sum(0), grid.fit), grid.fit)
    diagonal = ridge + (p.abs() * p.abs().sum(0)).mean(1) + 15 * (u.abs() * bound).mean(1)
    step = _box(gradient, diagonal, torch.ones_like(ridge), 5000)
    result = endpoint + _combine(delta, step)
    updated = torch.cat(
        [w + d * s for w, d, s in zip(weights.chunk(2), direction.chunk(2), step)]
    )
    _check_budget(updated)
    assert torch.equal(result[:, ~support], endpoint[:, ~support])
    assert case.spectral.decode(result).min() >= -1e-9

    def value(t):
        a, b = _combine(p, t), forward(t)
        return (
            ((err + a / 2) * a).sum() / 4
            + ((linear + 15 * b / 2) * b).sum() / 4
            + (ridge * t.square()).sum() / 2
        )

    def direct(t):
        image = case.spectral.decode(endpoint + _combine(delta, t))
        fine = (grid.fine.sensor.forward(image, q) - initial) / grid.fine.noise_sd - h
        low = (coarse.sensor.forward(image, q) - pred) / coarse.noise_sd * grid.fit
        return (
            ((fine - err) * (fine + err)).sum() / 8
            + ((linear + 15 * low / 2) * low).sum() / 4
            + (ridge * t.square()).sum() / 2
        )

    projected = coarse.sensor.forward(case.spectral.decode(result), q)
    assert (
        ((projected - pred) / coarse.noise_sd) * grid.fit - forward(step)
    ).abs().max() < 1e-9
    sample = torch.full_like(step, 0.35) * support
    _certify(forward, adjoint, gradient, value, direct, sample, linear, 1701, support)
    assert value(step) <= 1e-9
    return result


def _certify(forward, adjoint, gradient, value, direct, point, linear, seed, support=None):
    """Cross-check the adjoint, quadratic energy and a directional derivative."""
    rng = torch.Generator().manual_seed(seed)
    probe = torch.randn(point.shape, generator=rng, dtype=point.dtype)
    if support is not None:
        probe *= support
    r = torch.randn(linear.shape, generator=rng, dtype=point.dtype)
    lhs = (forward(probe) * r).sum() / 4
    assert abs(lhs - (probe * adjoint(r)).sum()) / max(1.0, abs(lhs)) < 1e-9
    exact = (gradient(point) * probe).sum()
    measured = 2 * (direct(point + 0.25 * probe) - direct(point - 0.25 * probe))
    assert abs(exact - measured) / max(1.0, abs(exact)) < 1e-9
    if support is not None:
        energy = value(point)
        assert abs(energy - direct(point)) / max(1.0, abs(energy)) < 1e-9


def _laplacian(field, valid, bound=False):
    """Use each valid horizontal and vertical edge once, without wraparound."""
    sign = 1 if bound else -1
    result = torch.zeros_like(field)
    all_rows, left, right = slice(None), slice(None, -1), slice(1, None)
    for start, end in (
        ((left, all_rows), (right, all_rows)),
        ((all_rows, left), (all_rows, right)),
    ):
        first, last = (all_rows,) + start, (all_rows,) + end
        delta = (field[first] + sign * field[last]) * (valid[start] & valid[end])
        result[first] += delta
        result[last] += sign * delta
    return result


def _joint_step(grid, center, direction, cap, error, ref20, orig20, *, fit, keep, slope, ridge):
    """Shared box program for spatial transport and the projected spectral endpoint."""
    fine, coarse = grid.native(center)
    mask, valid = grid.fit, grid.valid20
    measured = grid.coarse.measured / grid.coarse.noise_sd
    linear = fit * mask.double() * (coarse - measured) + keep * (coarse - ref20) * valid
    linear += slope * _laplacian(coarse - orig20, valid)
    weight = fit * mask.double() + keep * valid.double()

    def hessian(x, bound=False):
        return weight * x + slope * _laplacian(x, valid, bound)

    # Keep a leading direction axis so that each step scales a full spectrum.
    disp = direction[None]
    m = grid.matrix10 / grid.fine.noise_sd.reshape(-1, 1)
    n = grid.matrix20 / grid.coarse.noise_sd.reshape(-1, 1)
    p = torch.einsum("bc,kchw->kbhw", m, disp) * grid.valid10
    u = torch.einsum("bc,kchw->kbhw", n, disp)

    def forward(t):
        return grid.forward(_combine(u, t), valid)

    def adjoint(r):
        return (u * grid.adjoint(r, valid)).mean(1)

    def gradient(t):
        high = (p * (_combine(p, t) + error)).mean(1)
        return high + adjoint(linear + hessian(forward(t))) + ridge * t

    def value(a, b, t):
        return (
            (a * (error + 0.5 * a)).sum() / 4
            + (b * (linear + 0.5 * hessian(b))).sum() / 4
            + (ridge * t.square()).sum() / 2
        )

    def native(t):
        a, b = grid.native(center + _combine(disp, t))
        return a - fine, b - coarse

    bound = grid.adjoint(hessian(grid.forward(u.abs().sum(0), valid), True), valid)
    diagonal = ridge + (p.abs() * p.abs().sum(0)).mean(1) + (u.abs() * bound).mean(1)
    step = _box(gradient, diagonal, cap, 6000)

    def direct(t):
        return value(*native(t), t)

    def reduced(t):
        return value(_combine(p, t), forward(t), t)

    _certify(forward, adjoint, gradient, reduced, direct, step * 0.2 + 0.12, linear, 23489)
    objective = reduced(step)
    assert objective <= 1e-9 and abs(objective - direct(step)) / max(1.0, abs(objective)) < 1e-9
    for actual, expected in zip(native(step), (_combine(p, step), forward(step))):
        assert (actual - expected).abs().max() < 1e-9
    result = center + step[0] * direction
    assert grid.case.spectral.decode(result).min() >= -1e-9 and torch.isfinite(result).all()
    return result


def refine_dual_grid(
    case, q, offsets, jacobian, anchor, pilot, endpoint, tau, weights, reference
):
    """Coordinate two response groups, transport neighbors, then lift the FIT guide.

    The unit-weight reference and the weighted endpoint share a single pilot,
    signed response dictionary and nonnegativity envelope.
    """
    grid = _GridPair(case, q)
    bank, columns = _directions(case, q, offsets, jacobian, pilot, endpoint, tau, weights)
    coordinated = _coordinate(grid, bank, columns, anchor, endpoint, weights, reference)
    pred10, pred20 = grid.native(coordinated)
    original10, original20 = grid.native(reference)

    center, displacement, error, cap = transport(
        grid, coordinated, reference, pred10, original10
    )
    transported = _joint_step(
        grid,
        center,
        displacement,
        cap,
        grid.native(center)[0] - pred10 + error,
        pred20,
        original20,
        fit=0.25,
        keep=0.75,
        slope=1.0,
        ridge=8.0,
    )

    guide, density, distance = footprint_guide(grid)
    blend = 0.5 * torch.exp(-((distance - 1).clamp_min(0) ** 2))
    center = coordinated + (transported - coordinated) * blend
    signal = guide / grid.fine.noise_sd - grid.native(center)[0]
    signal[:3] *= 0.15  # B04, B03, B02. Retain the full B08 innovation.
    support = grid.free & (density > 0.03)
    projected = spectral_endpoint(grid, center, signal, support)
    cap = (density / 0.65).clamp(0, 1) * min(1.0, 10 / case.pixel_size_m) * support
    return _joint_step(
        grid,
        center,
        projected - center,
        cap,
        -signal,
        pred20,
        original20,
        fit=1.0,
        keep=0.1,
        slope=0.25,
        ridge=1.0,
    )
