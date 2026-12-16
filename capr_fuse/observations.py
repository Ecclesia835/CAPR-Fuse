"""Immutable measured-data partitions and differentiable sensor contracts.

Only UPDATE is used in reconstruction and support features. GUARD is exclusively
for candidate acceptance; all FIT is for final fixed-theta restoration.
HELD data are intentionally absent from this API.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from .support_probes import SupportReadout


class DifferentiableSensor(Protocol):
    """Sensor forward and spatial adjoint in the original, native grid.

    q=(dx,dy,sigma)/HR_pixel_meters, measured relative to the MSI reference.
    For implicit curvature, forward must support first AND second PyTorch AD;
    a NumPy-only adapter is insufficient until higher-order derivatives have
    been validated against the original physical_model.py.
    """

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor: ...
    def adjoint_x(self, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor: ...
    def support_readout(self, q: torch.Tensor) -> SupportReadout:
        """Calibrated linear factors, source QA, nominal centres and metric sizes."""
        ...


@dataclass(frozen=True)
class SensorObservation:
    name: str
    sensor: DifferentiableSensor
    measured: torch.Tensor  # [C,h,w] native sensor grid, raw reflectance
    fit_mask: torch.Tensor  # boolean and identical to update|guard
    update_mask: torch.Tensor  # boolean only UPDATE
    guard_mask: torch.Tensor  # boolean only GUARD
    noise_sd: torch.Tensor  # scalar or [C,1,1], fixed from calibration
    spectral_response: torch.Tensor | None = None  # raw MSI R [C,L] for rank analysis

    def __post_init__(self):
        y = self.measured
        if y.ndim != 3 or not torch.is_floating_point(y) or not torch.isfinite(y).all():
            raise ValueError(f"{self.name}: measured tensor must be finite [C,h,w]")
        for key in ("fit_mask", "update_mask", "guard_mask"):
            m = getattr(self, key)
            if m.shape != y.shape or m.dtype != torch.bool or m.device != y.device:
                raise ValueError(f"{self.name}: {key} needs bool mask matching measured")
        if torch.any(self.update_mask & self.guard_mask):
            raise ValueError(f"{self.name}: update and guard overlap")
        if not torch.equal(self.fit_mask, self.update_mask | self.guard_mask):
            raise ValueError(f"{self.name}: FIT must partition exactly into UPDATE and GUARD")
        if (
            not torch.is_floating_point(self.noise_sd)
            or not torch.isfinite(self.noise_sd).all()
        ):
            raise ValueError(f"{self.name}: invalid working noise")
        if bool((self.noise_sd <= 0).any()):
            raise ValueError(f"{self.name}: working noise must be positive")
        if self.noise_sd.ndim not in (0, 3):
            raise ValueError(f"{self.name}: noise_sd must be scalar or [C,1,1]")
        if self.noise_sd.ndim == 3 and self.noise_sd.shape != (y.shape[0], 1, 1):
            raise ValueError(f"{self.name}: per-band noise must have shape [C,1,1]")
        if self.noise_sd.device != y.device or self.noise_sd.dtype != y.dtype:
            raise ValueError(f"{self.name}: noise dtype/device mismatch")
        if self.spectral_response is not None:
            if (
                self.spectral_response.ndim != 2
                or self.spectral_response.shape[0] != y.shape[0]
            ):
                raise ValueError(f"{self.name}: invalid MSI spectral response")

    def mask(self, stage: str) -> torch.Tensor:
        if stage == "update":
            return self.update_mask
        if stage == "fit":
            return self.fit_mask
        if stage == "guard":
            return self.guard_mask
        raise ValueError(f"unknown stage: {stage}")


@dataclass(frozen=True)
class ObservationSet:
    items: tuple[SensorObservation, ...]

    def __post_init__(self):
        if not self.items:
            raise ValueError("at least one measured source is necessary")
        if len({v.name for v in self.items}) != len(self.items):
            raise ValueError("duplicate sensor labels")
        ref = self.items[0].measured
        for v in self.items:
            if v.measured.dtype != ref.dtype or v.measured.device != ref.device:
                raise ValueError("all observations must use matching dtype/device")

    def residual(self, x: torch.Tensor, q: torch.Tensor, stage: str = "update") -> torch.Tensor:
        """Flatten full native arrays with zero rows for excluded observations.

        Zero rows are constant zeros and do not enter gradients. They preserve a
        fixed residual dimension across masks, supporting consistent Jv/JTv.
        """
        out = []
        for item in self.items:
            pred = item.sensor.forward(x, q)
            if pred.shape != item.measured.shape:
                raise ValueError(f"{item.name}: forward output shape mismatch")
            v = torch.where(
                item.mask(stage), (pred - item.measured) / item.noise_sd, torch.zeros_like(pred)
            )
            out.append(v.reshape(-1))
        return torch.cat(out)

    def weighted_loss(self, x: torch.Tensor, q: torch.Tensor, stage: str) -> torch.Tensor:
        r = self.residual(x, q, stage)
        return 0.5 * (r * r).sum()
