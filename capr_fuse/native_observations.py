"""Native HWC measurement ingestion for CAPR-Fuse.

No interpolation to the latent grid, no imputation of FIT data, no SRF
synthesis, and no calibration performed here. Source QA, immutable FIT and
internal GUARD masks must come from the frozen data protocol. Test HELD
is excluded from the model API by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .observations import ObservationSet, SensorObservation


@dataclass(frozen=True)
class NativeMeasurement:
    name: str
    sensor: object
    measured_hwc: np.ndarray
    fit_mask: np.ndarray
    guard_mask: np.ndarray
    noise_sd: float | np.ndarray
    raw_srf: np.ndarray | None = None


def _mask_hwc(mask: np.ndarray, shape: tuple[int, int, int], label: str) -> np.ndarray:
    m = np.asarray(mask)
    if m.dtype != np.bool_:
        raise TypeError(f"{label} must be boolean")
    if m.shape == shape[:2]:
        return np.broadcast_to(m[:, :, None], shape).copy()
    if m.shape == shape:
        return m.copy()
    raise ValueError(f"{label} must have HW or HWC shape")


def native_observation_set(
    sources: list[NativeMeasurement] | tuple[NativeMeasurement, ...],
    *,
    device: str | torch.device = "cpu",
) -> ObservationSet:
    """Convert finite native HWC arrays and QA masks into CHW training contracts.

    ``fit_mask`` must be a subset of each sensor's *fixed* prepared support.
    The outer dataset protocol is responsible for removing test HELD values.
    Non-FIT values may be NaN in the supplied arrays and are set to zero only
    after exclusion; no invalid value enters the objective or descriptor.
    """
    if not sources:
        raise ValueError("no original-grid sources supplied")
    result = []
    for src in sources:
        val = np.asarray(src.measured_hwc, dtype=np.float64)
        if val.ndim != 3:
            raise ValueError(f"{src.name}: measured data must be HWC")
        fit = _mask_hwc(src.fit_mask, val.shape, f"{src.name} FIT")
        guard = _mask_hwc(src.guard_mask, val.shape, f"{src.name} GUARD")
        physical = np.asarray(src.sensor.output_valid, bool)
        if physical.shape != val.shape[:2]:
            raise ValueError(f"{src.name}: sensor fixed-output mask shape mismatch")
        if np.any(fit & ~physical[:, :, None]):
            raise ValueError(f"{src.name}: FIT includes measurements outside physical support")
        if np.any(guard & ~fit):
            raise ValueError(f"{src.name}: GUARD is outside FIT")
        if np.any(fit & ~np.isfinite(val)):
            raise ValueError(f"{src.name}: nonfinite observations on FIT support")
        if fit.sum() == 0:
            raise ValueError(f"{src.name}: empty FIT support")
        val = np.where(fit, val, 0.0)
        update = fit & ~guard
        std = np.asarray(src.noise_sd, dtype=np.float64)
        if std.ndim == 0:
            ns = torch.as_tensor(std, device=device, dtype=torch.float64)
        elif std.shape == (val.shape[-1],):
            ns = torch.as_tensor(std[:, None, None], device=device, dtype=torch.float64)
        else:
            raise ValueError(f"{src.name}: noise must be scalar or per-band vector")
        sr = (
            None
            if src.raw_srf is None
            else torch.as_tensor(src.raw_srf, device=device, dtype=torch.float64)
        )

        def chw(v):
            return torch.as_tensor(np.ascontiguousarray(v.transpose(2, 0, 1)), device=device)

        result.append(
            SensorObservation(
                src.name, src.sensor, chw(val), chw(fit), chw(update), chw(guard), ns, sr
            )
        )
    return ObservationSet(tuple(result))
