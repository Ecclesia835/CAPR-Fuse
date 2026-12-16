"""Common objective for the image solver, implicit response and acceptance."""

from dataclasses import dataclass

import torch

from .observations import ObservationSet
from .potential import ConditionalPotential, Conditions
from .spectral import SpectralSubspace


@dataclass
class FusionObjective:
    observations: ObservationSet
    spectral: SpectralSubspace
    potential: ConditionalPotential
    large_native_grid: bool = False

    def __post_init__(self):
        # The public subspace accepts a looser import tolerance. The fast
        # orthogonal decomposition is only valid at floating-point precision;
        # otherwise use the original full spectral energy without altering E.
        e = self.spectral.basis
        eye = torch.eye(e.shape[1], device=e.device, dtype=e.dtype)
        threshold = 32 * torch.finfo(e.dtype).eps * max(e.shape)
        self._projected_orthonormal = bool((e.T @ e - eye).abs().max() <= threshold)

    def energy(
        self,
        coeff: torch.Tensor,
        q: torch.Tensor,
        cond: Conditions,
        anchor: torch.Tensor,
        stage: str = "update",
    ) -> torch.Tensor:
        data = self.data_energy(coeff, q, stage)
        return data + self.potential(coeff, self.spectral, cond, anchor)

    def data_energy(
        self, coeff: torch.Tensor, q: torch.Tensor, stage: str = "update"
    ) -> torch.Tensor:
        if self._projected_orthonormal:
            projected = self._projected_native_energy(coeff, q, stage)
            if projected is not None:
                return projected
        return self.observations.weighted_loss(self.spectral.decode(coeff), q, stage)

    def _projected_native_energy(self, a, q, stage):
        """Exact L2 association in PCA coordinates, including HSI complement.

        Physical weights still come exclusively from native_physics. The
        orthogonal HSI residual is retained, including its q derivatives.
        """
        from .native_physics import (
            CoarseMSIReadout,
            FineMSIReadout,
            HSIReadout,
            _factor_forward,
        )

        e = self.spectral.basis
        mean = self.spectral.mean
        total = a.new_zeros(())
        for item in self.observations.items:
            s = item.sensor
            mask = item.mask(stage)
            if not isinstance(s, (HSIReadout, FineMSIReadout, CoarseMSIReadout)):
                return None
            output_valid = torch.as_tensor(s.output_valid, device=a.device)
            if bool((mask & ~output_valid).any()):
                return None
            if a.dtype != torch.float64 or q.dtype != a.dtype or q.device != a.device:
                raise TypeError(
                    "native projected goal requires matching float64 coefficients and q"
                )
            valid = torch.as_tensor(s.source_valid, device=a.device)
            if isinstance(s, HSIReadout):
                if item.noise_sd.numel() != 1 or not torch.equal(
                    mask, mask[:1].expand_as(mask)
                ):
                    return None
                wy, wx = s._weights(q)
                pred = _factor_forward(a * valid, wy, wx)
                mass = _factor_forward(valid[None].to(a.dtype), wy, wx)[0]
                b = mean[:, None, None] * mass - item.measured
                bp = torch.einsum("lk,lhw->khw", e, b)
                outside = b - torch.einsum("lk,khw->lhw", e, bp)
                total = (
                    total
                    + 0.5
                    * ((pred + bp).square().sum(0) + outside.square().sum(0))[mask[0]].sum()
                    / item.noise_sd.square()
                )
            else:
                r = torch.as_tensor(
                    s.gain[:, None] * s.response, device=a.device, dtype=a.dtype
                )
                offset = torch.as_tensor(s.offset, device=a.device, dtype=a.dtype)[
                    :, None, None
                ]
                pred = torch.einsum("ck,khw->chw", r @ e, a) + (r @ mean)[:, None, None]
                if isinstance(s, CoarseMSIReadout):
                    wy = torch.as_tensor(s.wy, device=a.device, dtype=a.dtype)
                    wx = torch.as_tensor(s.wx, device=a.device, dtype=a.dtype)
                    pred = _factor_forward(pred * valid, wy, wx) + offset
                else:
                    pred = pred + offset
                residual = (pred - item.measured) / item.noise_sd
                total = total + 0.5 * residual[mask].square().sum()
        return total
