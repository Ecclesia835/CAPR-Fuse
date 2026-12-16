"""Batched exact affine/tangent projections for X=mean+E A constraints.

Shared by primal-dual numerical solves and implicit derivatives. Only small
per-pixel matrices are factored; no global image Hessian is assembled.
"""

import torch


class SpectralConstraints:
    def __init__(self, spectral, active, rtol=1e-10, check_affine=True):
        self.shape = active.shape[1:]
        self.k = spectral.modes
        self.blocks = []
        self.active = active.detach()
        flat = active.reshape(spectral.bands, -1).T
        indices = torch.where(flat.any(1))[0]
        if len(indices) == 0:
            return
        patterns, inverse = torch.unique(flat[indices], dim=0, return_inverse=True)
        for i, mask in enumerate(patterns):
            pixels = indices[inverse == i]
            c = spectral.basis[mask]
            left, singular, right = torch.linalg.svd(c, full_matrices=False)
            keep = singular > rtol * singular.max()
            pinv = (right[keep].T / singular[keep]) @ left[:, keep].T
            projector = right[keep].T @ right[keep]
            offset = -pinv @ spectral.mean[mask]
            residual = c @ offset + spectral.mean[mask]
            if check_affine and float(residual.abs().max()) > 1e-8:
                raise RuntimeError("inconsistent active affine constraints")
            self.blocks.append((pixels, mask, c, pinv, projector, offset))
        self._pixels = torch.cat([b[0] for b in self.blocks])
        self._projectors = torch.cat([b[4].expand(len(b[0]), -1, -1) for b in self.blocks])

    def project(self, v):
        if not self.blocks:
            return v.clone()
        flat = v.reshape(self.k, -1).T
        selected = flat[self._pixels]
        correction = (self._projectors @ selected[..., None])[..., 0]
        out = flat.clone()
        out[self._pixels] = selected - correction
        return out.T.reshape_as(v)

    def affine(self, a):
        out = a.reshape(self.k, -1).clone()
        for pixels, mask, c, pinv, p, offset in self.blocks:
            out[:, pixels] = out[:, pixels] - p @ out[:, pixels] + offset[:, None]
        return out.reshape_as(a)

    def multipliers(self, gradient):
        out = torch.zeros_like(self.active, dtype=gradient.dtype).reshape(
            self.active.shape[0], -1
        )
        g = gradient.reshape(self.k, -1)
        for pixels, mask, c, pinv, p, offset in self.blocks:
            rows = torch.where(mask)[0]
            out[rows[:, None], pixels[None, :]] = -pinv.T @ g[:, pixels]
        return out.reshape(self.active.shape)
