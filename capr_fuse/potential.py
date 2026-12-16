"""Support-conditioned smooth convex spectral/spatial potential.

Neural weights/targets are held fixed during each exact image subproblem;
under this condition the potential is convex in spectral coefficients.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .spectral import SpectralSubspace
from .support import LOCAL_CHANNELS, SupportDescriptors


@dataclass(frozen=True)
class Conditions:
    weight: torch.Tensor  # [J,H,W], >=0, fixed during any single A solve
    target: torch.Tensor  # [J,H,W], produced only from UPDATE

    def detached(self) -> "Conditions":
        return Conditions(self.weight.detach(), self.target.detach())


class SupportConditioner(nn.Module):
    """Predict fixed convex weights and targets from UPDATE descriptors."""

    def __init__(
        self,
        descriptor_channels: int,
        filters: int = 4,
        hidden: int = 16,
        max_weight: float = 0.2,
        target_scale: float = 0.05,
        *,
        spectral_bands: int,
    ):
        super().__init__()
        if hidden < 1 or filters < 1 or max_weight <= 0:
            raise ValueError("invalid conditioner dimensions/weight")
        self.net = nn.Sequential(
            nn.Conv2d(descriptor_channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 2 * filters, 1),
        )
        self.filters = filters
        self.max_weight = max_weight
        self.target_scale = target_scale
        self.spectral_input = nn.Linear(
            3 * spectral_bands * (spectral_bands + 1) // 2, hidden, bias=False
        )

    @classmethod
    def for_native_support(cls, branches, bands, *args, **kwargs):
        return cls(len(LOCAL_CHANNELS) * branches, *args, spectral_bands=bands, **kwargs)

    def forward(self, descriptor: SupportDescriptors) -> Conditions:
        # Apply the constant spectral projector channels once per window.
        first = self.net[0](descriptor.spatial)
        global_term = self.spectral_input(descriptor.spectral.flatten())
        logits = self.net[1:](first + global_term[None, :, None, None])
        raw_w, raw_t = logits.chunk(2, dim=1)
        w = self.max_weight * torch.sigmoid(raw_w[0])  # bounded positive
        t = self.target_scale * torch.tanh(raw_t[0])
        return Conditions(w, t)


class ConditionalPotential(nn.Module):
    """Physical spectral-space linear filters K_j with spatial zero-DC.

    Conv output is J scalar maps, and a smooth Euclidean absolute value
    phi_tau. For fixed weights and targets, the sum is convex in X(A).
    Replicate padding ensures zero response to constant spatial spectra.
    """

    def __init__(
        self,
        bands: int,
        filters: int = 4,
        kernel_size: int = 3,
        anchor_strength: float = 0.02,
        tau: float = 0.01,
    ):
        super().__init__()
        if kernel_size % 2 != 1 or kernel_size < 3:
            raise ValueError("filter size must be odd and >=3")
        if anchor_strength <= 0 or tau <= 0:
            raise ValueError("strongly convex anchor and smoothing tau required")
        self.raw_kernels = nn.Parameter(
            torch.randn(filters, bands, kernel_size, kernel_size) * 0.005
        )
        self.filters = filters
        self.pad = kernel_size // 2
        self.anchor_strength = anchor_strength
        self.tau = tau

    def kernels(self) -> torch.Tensor:
        r = self.raw_kernels
        return r - r.mean(dim=(-1, -2), keepdim=True)

    def filter_response(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != self.raw_kernels.shape[1]:
            raise ValueError("filter requires [L,H,W] reflectance")
        return F.conv2d(F.pad(x[None], (self.pad,) * 4, mode="replicate"), self.kernels())[0]

    def forward(
        self,
        coeff: torch.Tensor,
        spectral: SpectralSubspace,
        cond: Conditions,
        anchor: torch.Tensor,
    ) -> torch.Tensor:
        if coeff.shape != anchor.shape:
            raise ValueError("anchor/coeff shape mismatch")
        # Exact association K*(mu+EA) = (K E)*A + K*mu.
        # Spatial zero-DC and replicate padding annihilate constant mu.
        # Retain the tiny floating-point DC term for numerical equivalence.
        kernels = self.kernels()
        projected = torch.einsum("jluv,lk->jkuv", kernels, spectral.basis)
        z = F.conv2d(F.pad(coeff[None], (self.pad,) * 4, mode="replicate"), projected)[0]
        dc = torch.einsum("jl,l->j", kernels.sum(dim=(-1, -2)), spectral.mean)
        z = z + dc[:, None, None]
        if cond.weight.shape != z.shape or cond.target.shape != z.shape:
            raise ValueError("conditioned potentials must match [J,H,W]")
        if bool((cond.weight.detach() < 0).any()):
            raise ValueError("negative convex weights")
        delta = z - cond.target
        smooth_abs = torch.sqrt(delta.square() + self.tau**2) - self.tau
        return (
            0.5 * self.anchor_strength * (coeff - anchor).square().sum()
            + (cond.weight * smooth_abs).sum()
        )
