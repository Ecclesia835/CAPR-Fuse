"""Local probe energy and physical footprint statistics on each native grid."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class SupportReadout:
    """The linear part of the actual native operator, excluding radiometric offsets.

    None for both spatial factors denotes collocated point samples. Nominal
    acquisition centres are in HR pixel coordinates, before estimated shifts.
    """

    wy: torch.Tensor | None
    wx: torch.Tensor | None
    response: torch.Tensor
    valid: torch.Tensor
    centres_y: np.ndarray
    centres_x: np.ndarray
    pitch_xy_m: tuple[float, float]
    pixel_m: float
    aperture_m: float

    def spatial(self, v):
        v = v * self.valid
        if self.wy is None:
            return v
        return self.wy @ v @ self.wx.T

    def transpose(self, v):
        if self.wy is not None:
            v = self.wy.T @ v @ self.wx
        return v * self.valid


def footprint_maps(op, mask, length_scale):
    """Nominal distance, effective UPDATE footprint variance, true native sizes."""
    h, w = op.valid.shape
    dtype, device = op.response.dtype, op.response.device
    coverage = mask.to(dtype).mean(0)
    y, x = np.meshgrid(op.centres_y, op.centres_x, indexing="ij")
    native = mask.any(0).detach().cpu().numpy()
    grid = np.indices((h, w), dtype=float)
    if native.any():
        points = np.stack((y[native], x[native]), axis=-1)
        distance = cKDTree(points).query(grid.reshape(2, -1).T)[0].reshape(h, w)
    else:
        distance = np.full((h, w), np.hypot(h, w))
    distance = torch.as_tensor(distance, device=device, dtype=dtype)
    unit = op.pixel_m / length_scale
    mass = op.spatial(torch.ones_like(distance))
    # Centre the coordinates before taking moments to limit cancellation.
    coords = torch.as_tensor(grid.copy(), device=device, dtype=dtype)
    coords = coords - coords.new_tensor([(h - 1) / 2, (w - 1) / 2])[:, None, None]
    norm = torch.where((coverage > 0) & (mass > 0), mass, 1.0)
    variance = op.spatial(coords.square().sum(0)) / norm - (
        op.spatial(coords) / norm
    ).square().sum(0)
    density = op.transpose(coverage)
    # Expose the mass and its second moment separately. Dividing these two
    # backprojections in a Gaussian tail can overflow their q derivative
    # even when both forward values are finite. Both sufficient statistics
    # are retained at every input cell, including cells with zero mass.
    footprint = op.transpose(coverage * variance)
    constants = [
        distance.new_full((h, w), size / length_scale)
        for size in (*op.pitch_xy_m, op.aperture_m)
    ]
    return [distance * unit, footprint * unit**2, density, op.valid.to(dtype), *constants]


def probe_blocks(op, mask, projectors, tile):
    """Trace-mean masked normal-operator Gram on localized unit atoms.

    Output [3 spectral groups, 5 probes, tile rows, tile columns]. The
    first three entries are DC and x/y Nyquist energies. The last two are
    the DC Gram entries with the right/down neighbouring atom (zero at the
    edge). Summing all physical spectral axes avoids arbitrary SVD vectors.
    """
    h, w = op.valid.shape
    dtype = op.response.dtype
    counts = projectors.diagonal(dim1=-2, dim2=-1).sum(-1).round().clamp_min(1)
    spectral = (
        torch.einsum("cl,glm,cm->gc", op.response, projectors, op.response) / counts[:, None]
    )
    weights = torch.einsum("gc,cij->gij", spectral, mask.to(dtype))
    pad_y, pad_x = (-h) % tile, (-w) % tile

    def blocks(v):
        return F.pad(v, (0, pad_x, 0, pad_y)).unfold(-2, tile, tile).unfold(-2, tile, tile)

    valid = op.valid.to(dtype)
    area = blocks(torch.ones_like(valid)).sum((-2, -1))
    if op.wy is None:
        power = blocks(weights * valid).sum((-2, -1)) / area
        zero = torch.zeros_like(power)
        return torch.stack((power, power, power, zero, zero), dim=1)
    wy = F.pad(op.wy, (0, pad_y)).unfold(-1, tile, tile)
    wx = F.pad(op.wx, (0, pad_x)).unfold(-1, tile, tile)
    atom = blocks(valid) / area.sqrt()[..., None, None]
    signs = 1 - 2 * (torch.arange(tile, device=valid.device) % 2).to(dtype)

    def apply(pattern):
        # Split all tile supports once. These are precisely S(v) for the
        # native separable maps, with source QA applied to each input atom.
        left = torch.einsum("iay,abys->abis", wy, atom * pattern)
        return torch.einsum("abis,jbs->abij", left, wx)

    dc = apply(1.0)

    def inner(v):
        return torch.einsum("abij,gij->gab", v, weights)

    right = F.pad(inner(dc[:, :-1] * dc[:, 1:]), (0, 1))
    down = F.pad(inner(dc[:-1] * dc[1:]), (0, 0, 0, 1))
    return torch.stack(
        (
            inner(dc.square()),
            inner(apply(signs).square()),
            inner(apply(signs[:, None]).square()),
            right,
            down,
        ),
        dim=1,
    )
