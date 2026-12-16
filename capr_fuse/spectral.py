"""Orthogonal spectral representation; no target-region basis fitting."""

from dataclasses import dataclass

import torch


def row_space_projection(matrix: torch.Tensor, rtol: float = 1e-9) -> torch.Tensor:
    """Orthogonal projector onto row(matrix), in its K-dimensional domain.

    The threshold is a pre-registered relative SVD cutoff, never selected from
    test-reference quality. Rank-zero inputs return zero projection.
    """
    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    ncols = matrix.shape[1]
    if min(matrix.shape) == 0:
        return matrix.new_zeros((ncols, ncols))
    _, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    rank = int((s > rtol * s.max().clamp_min(torch.finfo(s.dtype).eps)).sum())
    return vh[:rank].T @ vh[:rank] if rank else matrix.new_zeros((ncols, ncols))


@dataclass(frozen=True)
class SpectralSubspace:
    mean: torch.Tensor  # [L], reflectance units
    basis: torch.Tensor  # [L, K], orthonormal columns, calibration only
    orthogonality_atol: float = 1e-6

    def __post_init__(self):
        if (
            self.mean.ndim != 1
            or self.basis.ndim != 2
            or self.basis.shape[0] != self.mean.numel()
        ):
            raise ValueError("mean [L] and basis [L,K] must share the same L")
        if not self.mean.is_floating_point() or not self.basis.is_floating_point():
            raise TypeError("spectral input must use floating-point tensors")
        if self.mean.dtype != self.basis.dtype or self.mean.device != self.basis.device:
            raise ValueError("mean and basis dtype/device mismatch")
        if not torch.isfinite(self.basis).all() or not torch.isfinite(self.mean).all():
            raise ValueError("nonfinite spectral calibration")
        eye = torch.eye(self.basis.shape[1], dtype=self.basis.dtype, device=self.basis.device)
        if not torch.allclose(
            self.basis.T @ self.basis, eye, atol=self.orthogonality_atol, rtol=0
        ):
            raise ValueError("spectral basis must have orthonormal columns")

    @property
    def bands(self) -> int:
        return self.basis.shape[0]

    @property
    def modes(self) -> int:
        return self.basis.shape[1]

    def decode(self, coeff: torch.Tensor) -> torch.Tensor:
        if coeff.ndim != 3 or coeff.shape[0] != self.modes:
            raise ValueError("coefficients need [K,H,W]")
        return torch.einsum("lk,khw->lhw", self.basis, coeff) + self.mean[:, None, None]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[0] != self.bands:
            raise ValueError("image needs [L,H,W]")
        return torch.einsum("lk,lhw->khw", self.basis, x - self.mean[:, None, None])

    def weak_spectral_projector(
        self, responses: list[torch.Tensor], rtol: float = 1e-9
    ) -> torch.Tensor:
        """Projector in K coordinates of directions invisible to listed MSI SRFs."""
        if not responses:
            return torch.eye(self.modes, dtype=self.basis.dtype, device=self.basis.device)
        mat = torch.cat([response @ self.basis for response in responses], dim=0)
        eye = torch.eye(self.modes, dtype=self.basis.dtype, device=self.basis.device)
        p = eye - row_space_projection(mat, rtol)
        return (p + p.T) / 2

    def physical_support_projectors(self, responses10, responses20):
        """Split the spectrum into fine-grid, additional coarse-grid and weak support."""
        eye = torch.eye(self.modes, device=self.basis.device, dtype=self.basis.dtype)
        visible = eye - self.weak_spectral_projector(responses10)
        weak = (
            self.weak_spectral_projector(responses10 + responses20)
            if responses20
            else eye - visible
        )
        incremental = eye - weak - visible if responses20 else torch.zeros_like(eye)
        return self.basis @ torch.stack((visible, incremental, weak)) @ self.basis.T
