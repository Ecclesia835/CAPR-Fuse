"""GUARD selection followed by FIT-only recovery, common to both tracks."""

import json

import numpy as np
import torch

from .pacm import (
    BoundedPilot,
    SignedRecovery,
    WeightedRecovery,
    cpu,
    physical_q,
    response_bank,
)
from .pipeline import CONFIGS
from .refinement import refine_dual_grid, refine_four_band


def offsets(case, mode, site):
    """Physical candidate offsets [dx,dy,PSF width] in metres, anchor first."""
    values = json.loads((CONFIGS / "offsets.json").read_text("utf8"))[mode[0]][site]
    if not values:
        # A controlled window without measured offsets uses the calibrated
        # leading covariance direction, with deterministic sign.
        variances, vectors = np.linalg.eigh(cpu(case.anchor_cov_q) * case.pixel_size_m**2)
        d = vectors[:, -1] * np.sqrt(variances[-1])
        if d[np.argmax(abs(d))] < 0:
            d = -d
        values = [np.zeros(3), d, -d]
    support = np.asarray(values, dtype=np.float64)
    if not np.all(support[0] == 0) or len(support) < 2:
        raise ValueError("The physical support must begin at zero and include a perturbation")
    for i in range(len(support)):
        q = physical_q(case, support, i, i)
        if not ((q >= case.bounds_q[:, 0]) & (q <= case.bounds_q[:, 1])).all():
            raise ValueError("Offset outside the calibration bounds")
    return support


def select_guard(case, offsets, update):
    """Score paired UPDATE roots on the even half of the 4 by 4 GUARD grid."""
    images = [case.spectral.decode(update(i, i)) for i in range(len(offsets))]
    gram = []
    by_sensor = []
    blocks = []
    for obs in case.observations.items:
        guard = obs.guard_mask
        _, height, width = guard.shape
        _, row, col = cpu(guard.nonzero()).T
        tile_y, tile_x = 4 * row // height, 4 * col // width
        tile = 4 * tile_y + tile_x
        even = (tile_y + tile_x) % 2 == 0
        if not even.any():
            raise ValueError(f"No active GUARD samples for {obs.name}")
        residuals = []
        for i, image in enumerate(images):
            q = physical_q(case, offsets, i, i)
            pred = obs.sensor.forward(image, q)
            residuals.append(cpu(((pred - obs.measured) / obs.noise_sd)[guard]))
        r = np.stack(residuals)
        gram.append(r[:, even] @ r[:, even].T / even.sum())
        by_sensor.append((r[:, even] ** 2).mean(1))
        blocks.append({j: (r[:, tile == j] ** 2).mean(1) for j in np.unique(tile[even])})
    keys = sorted(set.union(*(set(b) for b in blocks)))
    scores = np.array([np.mean([b[j] for b in blocks if j in b], axis=0) for j in keys])
    sensors = np.array(by_sensor)
    allowed = np.all(sensors <= sensors[:, :1], axis=0) & (
        (scores < scores[:, :1]).mean(0) >= 0.75
    )
    allowed[0] = True
    balanced = np.diag(np.mean(gram, axis=0))
    return int(min(np.flatnonzero(allowed), key=lambda i: (balanced[i], i)))


def reconstruct(case, offsets, update, fit, jacobian):
    """Choose one physical point, construct the pilot and refine the FIT solution."""
    index = select_guard(case, offsets, update)
    q = physical_q(case, offsets, index, index)
    anchor = fit(index, index)
    roots = torch.stack([anchor, *[fit(i, i) for i in range(len(offsets))]])
    mixture, delta = BoundedPilot(case, roots, q, "fit", offsets, index).solve()
    pilot = (roots * torch.from_numpy(mixture)[:, None]).sum(0)
    columns, radius = response_bank(
        case, offsets, fit, jacobian, "fit", dict(base=pilot, q=q, delta=delta)
    )
    assert torch.isfinite(radius).all() and radius.min() >= 0 and radius.max() <= 1
    args = (case, pilot, columns, q, "fit", delta)
    if len(case.observations.items) == 2:
        endpoint, weights = WeightedRecovery(*args, gains=[1.0, 1.5], ridge=0.5).solve()
        coeff = refine_four_band(
            case, q, offsets, jacobian, anchor, pilot, endpoint, radius, weights
        )
    else:
        # Both paths share the same pilot, discrepancy and safe response radius.
        reference, _ = SignedRecovery(*args).solve()
        if case.ref.track == "B":
            # Real-window reference endpoints are defined in reflectance space.
            image = case.spectral.decode(reference).permute(1, 2, 0).contiguous()
            reference = case.spectral.encode(image.permute(2, 0, 1))
        endpoint, weights = WeightedRecovery(*args, gains=[1.0, 1.5, 1.25], ridge=0.625).solve()
        coeff = refine_dual_grid(
            case, q, offsets, jacobian, anchor, pilot, endpoint, radius, weights, reference
        )
    assert torch.isfinite(coeff).all() and case.spectral.decode(coeff).min() >= -1e-9
    return coeff, index
