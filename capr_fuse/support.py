"""SSAC spatial features and spectral projectors, computed on UPDATE only."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .observations import ObservationSet
from .spectral import SpectralSubspace
from .support_probes import footprint_maps, probe_blocks

GROUPS = ("visible10", "increment20", "weak")
LOCAL_CHANNELS = (
    "coverage",
    "texture",
    "mean_residual",
    "local_coverage",
    "cross_modal_residual",
    "nominal_distance",
    "footprint_second_moment",
    "spatial_density",
    "source_valid",
    "pitch_x",
    "pitch_y",
    "aperture",
    *(f"projected_residual_{g}" for g in GROUPS),
    *(f"{g}_{f}" for g in GROUPS for f in ("dc", "high_x", "high_y", "right", "down")),
)


@dataclass(frozen=True)
class SupportConfig:
    coverage_scale: float = 1.0
    reflectance_scale: float = 0.3
    residual_scale: float = 0.1
    min_scale: float = 1e-8
    length_scale_m: float = 30.0
    tile: int = 8
    channel_scales: tuple[float, ...] = ()

    def __post_init__(self):
        values = (
            self.coverage_scale,
            self.reflectance_scale,
            self.residual_scale,
            self.min_scale,
            self.length_scale_m,
            *self.channel_scales,
        )
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("support scales must be finite positive calibration constants")
        if not isinstance(self.tile, int) or self.tile < 2:
            raise ValueError("support probe tile must contain at least two rows and columns")


@dataclass(frozen=True)
class SupportDescriptors:
    spatial: torch.Tensor  # [1, branches * features, H, W]
    spectral: torch.Tensor  # [3, L(L+1)/2] physical projector entries

    def detach(self):
        return SupportDescriptors(self.spatial.detach(), self.spectral.detach())


def _grad_mag(v):
    dx = F.pad(v[:, 1:] - v[:, :-1], (0, 1))
    dy = F.pad(v[1:] - v[:-1], (0, 0, 0, 1))
    return torch.sqrt(dx.square() + dy.square() + 1e-12)


def raw_support_descriptors(obs, spec, q, spatial_hw, config):
    """Pre-calibration spatial maps and lossless upper triangles in physical bands."""
    h, w = spatial_hw
    order = {"hsi": 0, "msi10": 1, "msi20": 2}
    names = [v.name.lower() for v in obs.items]
    if any(k not in order for k in names) or len(set(names)) != len(names):
        raise ValueError("identify each native support branch once as HSI, MSI10 or MSI20")
    items = sorted(obs.items, key=lambda item: order[item.name.lower()])
    responses = {
        v.name.lower(): v.spectral_response
        for v in obs.items
        if v.spectral_response is not None
    }
    if responses.keys() - {"msi10", "msi20"}:
        raise ValueError("identify native MSI spectral responses as MSI10 or MSI20")
    projections = spec.physical_support_projectors(
        [responses["msi10"]] if "msi10" in responses else [],
        [responses["msi20"]] if "msi20" in responses else [],
    )
    mean = spec.mean[:, None, None].expand(-1, h, w)
    source = []
    for item in items:
        update = item.update_mask
        sensor = item.sensor
        coverage = sensor.adjoint_x(update.to(q.dtype), q)
        predicted = sensor.forward(mean, q)
        innovation = sensor.adjoint_x(torch.where(update, item.measured - predicted, 0.0), q)
        measured = sensor.adjoint_x(torch.where(update, item.measured, 0.0), q)
        if coverage.shape != mean.shape or innovation.shape != mean.shape:
            raise ValueError(f"{item.name}: physical adjoint shape mismatch")
        source.append((coverage, innovation, measured))
    layers = []
    for index, item in enumerate(items):
        coverage, innovation, measured = source[index]
        density = coverage.norm(dim=0) / config.coverage_scale
        layers.extend(
            (
                density,
                _grad_mag(measured.mean(0) / config.reflectance_scale),
                innovation.norm(dim=0) / config.residual_scale,
                F.avg_pool2d(density[None, None], 5, 1, 2)[0, 0],
            )
        )
        # Coverage-regularized backprojection from the OTHER UPDATE branches.
        # Unsupported sites use the independent spectral mean for prediction.
        others = [entry for j, entry in enumerate(source) if j != index]
        proxy = mean
        if others:
            correction = sum(v[1] for v in others)
            proxy = mean + correction / (
                config.coverage_scale + sum(v[0].abs() for v in others)
            )
        cross = item.sensor.forward(proxy, q) - item.measured
        cross = item.sensor.adjoint_x(torch.where(item.update_mask, cross, 0.0), q)
        layers.append(cross.norm(dim=0) / config.residual_scale)
        op = item.sensor.support_readout(q)
        layers.extend(footprint_maps(op, item.update_mask, config.length_scale_m))
        projected = projections @ innovation.flatten(1)
        layers.extend((projected.norm(dim=1) / config.residual_scale).reshape(3, h, w).unbind())
        blocks = probe_blocks(op, item.update_mask, projections, config.tile).flatten(0, 1)
        maps = blocks.repeat_interleave(config.tile, dim=1).repeat_interleave(
            config.tile, dim=2
        )
        layers.extend(maps[:, :h, :w].unbind())
    idx = torch.triu_indices(spec.bands, spec.bands, device=q.device)
    return SupportDescriptors(torch.stack(layers)[None], projections[:, idx[0], idx[1]])


def make_support_descriptors(
    obs: ObservationSet,
    spec: SpectralSubspace,
    q: torch.Tensor,
    spatial_hw: tuple[int, int],
    config: SupportConfig = SupportConfig(),
    *,
    differentiate_q=False,
) -> SupportDescriptors:
    with torch.set_grad_enabled(differentiate_q):
        raw = raw_support_descriptors(
            obs, spec, q if differentiate_q else q.detach(), spatial_hw, config
        )
        maps = raw.spatial
        if config.channel_scales:
            if len(config.channel_scales) != maps.shape[1]:
                raise ValueError("support calibration does not match the native branch count")
            maps = maps / maps.new_tensor(config.channel_scales)[None, :, None, None]
        return SupportDescriptors(torch.tanh(maps), raw.spectral)
