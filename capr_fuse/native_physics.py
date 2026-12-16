"""Differentiable native-grid sensor models.

Build the spatial factors on CPU and apply them on the tensor device.
At each q, a local quadratic expansion uses analytic first derivatives
and centered differences of those derivatives. Rebuild it at every
new physical point. Only derivatives through second order are supported.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import torch

from .physical_model import ContinuousMetricReadout, SpectralGridObservation
from .support_probes import SupportReadout


def _support_geometry(core, weights, response, valid, q):
    return SupportReadout(
        *weights,
        response,
        torch.as_tensor(valid, device=q.device),
        core.coords[1],
        core.coords[0],
        tuple(abs(core.grid[i, i]) * core.pixel_m for i in (0, 1)),
        core.pixel_m,
        core.aperture * core.pixel_m,
    )


def _as_numpy(a: Any, dtype=None) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=dtype)


def _check_xq(
    x: torch.Tensor, q: torch.Tensor, bands: int, spatial_shape: tuple[int, int]
) -> None:
    if x.ndim != 3 or x.shape != (bands, *spatial_shape):
        raise ValueError(f"expected source CHW {(bands, *spatial_shape)}, got {tuple(x.shape)}")
    if q.shape != (3,) or q.device != x.device or q.dtype != x.dtype:
        raise ValueError("q must be [3] with same dtype and device as X")
    if x.dtype != torch.float64:
        raise TypeError("original physical bridge uses torch.float64 for audited derivatives")
    if not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(q).all()):
        raise ValueError("source image and q must be finite")


def _factor_forward(x: torch.Tensor, wy: torch.Tensor, wx: torch.Tensor) -> torch.Tensor:
    """Use *only* factor matrices from the original core (CHW -> Chw)."""
    return torch.einsum("oi,ciw->cow", wy, x) @ wx.T


def _factor_adjoint(y: torch.Tensor, wy: torch.Tensor, wx: torch.Tensor) -> torch.Tensor:
    return torch.einsum("io,cow->ciw", wy.T, y @ wx)


class HSIReadout:
    """PyTorch CHW interface to ContinuousMetricReadout with pixel-normalized q.

    ``q * pixel_size_m`` is (east/right metres, down metres, sigma metres).
    ``output_valid`` is prepared from a frozen *source_valid* spatial QA mask
    and the whole allowed (shift,sigma) domain, exactly as in the original.
    Invalid output rows become zeros for the existing differentiable residual
    API; they must ALWAYS be excluded by observation masks.
    """

    def __init__(
        self,
        *,
        bands: int,
        source_valid: np.ndarray,
        source_center_affine: np.ndarray,
        output_center_affine: np.ndarray,
        output_shape: tuple[int, int],
        pixel_size_m: float,
        max_sigma_m: float,
        max_shift_m: float,
        aperture_input_pixels: float = 3.0,
        psf_axis_factors=(1.0, 1.0),
        psf_axis_slopes=(0.0, 0.0),
        local_scale=(0.0, 0.0),
        support_sigma_m=None,
        second_derivative_step_m: float = 0.01,
        cache_size: int = 4,
    ):
        mask = np.asarray(source_valid, dtype=bool)
        if mask.ndim != 2 or bands < 1 or pixel_size_m <= 0:
            raise ValueError("invalid HSI source dimensions or scale")
        if not np.isclose(float(source_center_affine[0][0]), pixel_size_m):
            raise ValueError("HR pixel size differs from source affine")
        self.bands = int(bands)
        self.spatial_shape = mask.shape
        self.pixel_size_m = float(pixel_size_m)
        self.max_sigma_m = float(max_sigma_m)
        self.max_shift_m = float(max_shift_m)
        if second_derivative_step_m <= 0:
            raise ValueError("second_derivative_step_m must be positive")
        self.second_derivative_step_m = float(second_derivative_step_m)
        self.core = ContinuousMetricReadout(
            np.zeros((*mask.shape, 1), dtype=np.float64),
            mask,
            _as_numpy(source_center_affine, float),
            _as_numpy(output_center_affine, float),
            tuple(output_shape),
            max_sigma_m=max_sigma_m,
            max_shift_m=max_shift_m,
            aperture=aperture_input_pixels,
            psf_axis_factors=psf_axis_factors,
            psf_axis_slopes=psf_axis_slopes,
            local_scale=local_scale,
            support_sigma_m=support_sigma_m,
        )
        self.source_valid = mask.copy()
        self.output_valid = self.core.mask.copy()
        if cache_size < 0:
            raise ValueError("cache_size must be nonnegative")
        self._cache_size = int(cache_size)
        self._cache: OrderedDict[tuple, tuple] = OrderedDict()
        # Benchmark switch only; the value path uses the same original weights.
        self.use_constant_q_fastpath = True

    def _binding(self, theta: np.ndarray):
        return self.core.bind(theta)

    def _derivative_at(self, theta: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
        b = self._binding(theta)
        return b.axis_derivatives[axis]

    def _difference_derivative(
        self, theta: np.ndarray, wrt: int, source_axis: int, source_derivative: int
    ) -> np.ndarray:
        """Finite-difference d(first derivative)/d(theta[wrt]), exact source first derivative."""
        step = min(self.second_derivative_step_m, self.max_sigma_m * 0.05)
        if wrt == 2:
            step = min(step, 0.2 * float(theta[2]))
        if step <= 0:
            raise ValueError("invalid second derivative difference step")
        lo, hi = (
            (-self.max_shift_m, self.max_shift_m) if wrt in (0, 1) else (0.0, self.max_sigma_m)
        )
        left = float(theta[wrt]) - step > lo
        right = float(theta[wrt]) + step < hi
        orig = self._derivative_at(theta, source_axis)[source_derivative]
        if left and right:
            plus = theta.copy()
            plus[wrt] += step
            minus = theta.copy()
            minus[wrt] -= step
            return (
                self._derivative_at(plus, source_axis)[source_derivative]
                - self._derivative_at(minus, source_axis)[source_derivative]
            ) / (2 * step)
        if right:
            plus = theta.copy()
            plus[wrt] += step
            return (self._derivative_at(plus, source_axis)[source_derivative] - orig) / step
        if left:
            minus = theta.copy()
            minus[wrt] -= step
            return (orig - self._derivative_at(minus, source_axis)[source_derivative]) / step
        raise ValueError("cannot evaluate derivative within theta bounds")

    def _prepare(
        self, theta: tuple[float, float, float], device: torch.device, dtype: torch.dtype
    ):
        key = (theta, str(device), str(dtype))
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        t = np.array(theta, dtype=np.float64)
        base = self._binding(t)
        factors = []
        s = self.pixel_size_m
        for axis in range(2):
            w = np.array(base.matrices[axis], copy=True)
            dshift = np.array(base.axis_derivatives[axis][0], copy=True) * s
            dsig = np.array(base.axis_derivatives[axis][1], copy=True) * s
            dss = self._difference_derivative(t, axis, axis, 0) * s * s
            dsg_1 = self._difference_derivative(t, 2, axis, 0)
            dsg_2 = self._difference_derivative(t, axis, axis, 1)
            dsg = 0.5 * (dsg_1 + dsg_2) * s * s
            dgg = self._difference_derivative(t, 2, axis, 1) * s * s

            def tensor(v):
                return torch.as_tensor(v, device=device, dtype=dtype)

            factors.append(tuple(map(tensor, (w, dshift, dsig, dss, dsg, dgg))))
        if self._cache_size > 0:
            self._cache[key] = tuple(factors)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return tuple(factors)

    def _weights(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q0 = q.detach()
        theta = tuple((q0.cpu().numpy() * self.pixel_size_m).tolist())
        factors = self._prepare(theta, q.device, q.dtype)
        # Fixed-q image solves do not need zero-valued derivative-jet products.
        # Keep the jet for both reverse and forward automatic differentiation.
        if (
            self.use_constant_q_fastpath
            and not q.requires_grad
            and torch.autograd.forward_ad.unpack_dual(q).tangent is None
        ):
            return factors[1][0], factors[0][0]
        delta = q - q0
        matrices = []
        for axis, f in enumerate(factors):
            w, dshift, dsig, dss, dsg, dgg = f
            da, db = delta[axis], delta[2]
            mat = (
                w
                + da * dshift
                + db * dsig
                + (0.5 * da * da) * dss
                + (da * db) * dsg
                + (0.5 * db * db) * dgg
            )
            matrices.append(mat)
        return matrices[1], matrices[0]

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        _check_xq(x, q, self.bands, self.spatial_shape)
        wy, wx = self._weights(q)
        valid = torch.as_tensor(self.source_valid, device=x.device)
        out_mask = torch.as_tensor(self.output_valid, device=x.device)
        pred = _factor_forward(torch.where(valid[None], x, 0.0), wy, wx)
        return torch.where(out_mask[None], pred, torch.zeros_like(pred))

    def adjoint_x(self, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if y.shape != (self.bands, *self.output_valid.shape):
            raise ValueError("adjoint HSI shape mismatch")
        _check_xq(
            torch.zeros((self.bands, *self.spatial_shape), device=y.device, dtype=y.dtype),
            q,
            self.bands,
            self.spatial_shape,
        )
        wy, wx = self._weights(q)
        out_mask = torch.as_tensor(self.output_valid, device=y.device)
        valid = torch.as_tensor(self.source_valid, device=y.device)
        out = _factor_adjoint(torch.where(out_mask[None], y, 0.0), wy, wx)
        return torch.where(valid[None], out, torch.zeros_like(out))

    def support_readout(self, q):
        identity = torch.eye(self.bands, device=q.device, dtype=q.dtype)
        return _support_geometry(self.core, self._weights(q), identity, self.source_valid, q)


class FineMSIReadout:
    """Native reference-grid MSI: calibrated band responses, no added PSF."""

    def __init__(
        self,
        response: np.ndarray,
        gain: np.ndarray,
        offset: np.ndarray,
        source_valid: np.ndarray,
        *,
        pixel_size_m: float = 10.0,
    ):
        r = _as_numpy(response, float)
        g = _as_numpy(gain, float)
        b = _as_numpy(offset, float)
        valid = np.asarray(source_valid, bool)
        if (
            r.ndim != 2
            or g.shape != (r.shape[0],)
            or b.shape != (r.shape[0],)
            or valid.ndim != 2
            or not np.isfinite(r).all()
            or not np.isfinite(g).all()
            or not np.isfinite(b).all()
            or (g <= 0).any()
        ):
            raise ValueError("invalid MSI 10m SRF/calibration")
        self.response = r.copy()
        self.gain = g.copy()
        self.offset = b.copy()
        self.bands = r.shape[1]
        self.spatial_shape = valid.shape
        self.source_valid = valid.copy()
        self.output_valid = valid.copy()
        self.pixel_size_m = float(pixel_size_m)
        if not np.isfinite(self.pixel_size_m) or self.pixel_size_m <= 0:
            raise ValueError("invalid MSI reference pixel size")

    def support_readout(self, q):
        h, w = self.spatial_shape
        response = torch.as_tensor(
            self.gain[:, None] * self.response, device=q.device, dtype=q.dtype
        )
        return SupportReadout(
            None,
            None,
            response,
            torch.as_tensor(self.source_valid, device=q.device),
            np.arange(h),
            np.arange(w),
            (self.pixel_size_m,) * 2,
            self.pixel_size_m,
            self.pixel_size_m,
        )

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        _check_xq(x, q, self.bands, self.spatial_shape)
        r = torch.as_tensor(self.response, device=x.device, dtype=x.dtype)
        gain = torch.as_tensor(self.gain, device=x.device, dtype=x.dtype)
        offset = torch.as_tensor(self.offset, device=x.device, dtype=x.dtype)
        pred = torch.einsum("ml,lhw->mhw", gain[:, None] * r, x) + offset[:, None, None]
        valid = torch.as_tensor(self.output_valid, device=x.device)
        return torch.where(valid[None], pred, torch.zeros_like(pred))

    def adjoint_x(self, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if y.shape != (self.response.shape[0], *self.output_valid.shape):
            raise ValueError("MSI10 adjoint shape mismatch")
        if q.shape != (3,) or q.device != y.device or q.dtype != y.dtype:
            raise ValueError("q must be [3] with matching dtype/device")
        r = torch.as_tensor(self.response, device=y.device, dtype=y.dtype)
        gain = torch.as_tensor(self.gain, device=y.device, dtype=y.dtype)
        mask = torch.as_tensor(self.source_valid, device=y.device)
        back = torch.einsum(
            "lm,mhw->lhw", (gain[:, None] * r).T, torch.where(mask[None], y, 0.0)
        )
        return torch.where(mask[None], back, torch.zeros_like(back))


class CoarseMSIReadout:
    """Native 20 m MSI via the original fixed SpectralGridObservation operator."""

    def __init__(
        self,
        *,
        source_valid: np.ndarray,
        input_geo: np.ndarray,
        output_geo: np.ndarray,
        output_shape: tuple[int, int],
        response: np.ndarray,
        gain: np.ndarray,
        offset: np.ndarray,
        theta20_m: np.ndarray,
        aperture: float = 2.0,
    ):
        r = _as_numpy(response, float)
        g = _as_numpy(gain, float)
        b = _as_numpy(offset, float)
        valid = np.asarray(source_valid, bool)
        if (
            r.ndim != 2
            or g.shape != (r.shape[0],)
            or b.shape != (r.shape[0],)
            or not np.isfinite(r).all()
            or (g <= 0).any()
        ):
            raise ValueError("invalid MSI20 SRF/calibration")
        self.core = SpectralGridObservation(
            valid.shape,
            _as_numpy(input_geo, float),
            _as_numpy(output_geo, float),
            tuple(output_shape),
            response=g[:, None] * r,
            offset=b,
            theta=_as_numpy(theta20_m, float),
            aperture=float(aperture),
            source_valid=valid,
        )
        self.bands = r.shape[1]
        self.response = r.copy()
        self.gain = g.copy()
        self.offset = b.copy()
        self.spatial_shape = valid.shape
        self.source_valid = valid.copy()
        self.output_valid = self.core.mask.copy()
        wy, wx = self.core.spatial.matrices[1], self.core.spatial.matrices[0]
        self.wy = np.array(wy, copy=True)
        self.wx = np.array(wx, copy=True)

    def forward(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        _check_xq(x, q, self.bands, self.spatial_shape)
        response = torch.as_tensor(
            self.gain[:, None] * self.response, device=x.device, dtype=x.dtype
        )
        offset = torch.as_tensor(self.offset, device=x.device, dtype=x.dtype)
        wy = torch.as_tensor(self.wy, device=x.device, dtype=x.dtype)
        wx = torch.as_tensor(self.wx, device=x.device, dtype=x.dtype)
        valid = torch.as_tensor(self.source_valid, device=x.device)
        output_valid = torch.as_tensor(self.output_valid, device=x.device)
        mm = torch.einsum("ml,lhw->mhw", response, torch.where(valid[None], x, 0.0))
        pred = _factor_forward(mm, wy, wx) + offset[:, None, None]
        return torch.where(output_valid[None], pred, torch.zeros_like(pred))

    def adjoint_x(self, y: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if y.shape != (self.response.shape[0], *self.output_valid.shape):
            raise ValueError("MSI20 adjoint shape mismatch")
        if q.shape != (3,) or q.device != y.device or q.dtype != y.dtype:
            raise ValueError("q must be [3] with matching dtype/device")
        wy = torch.as_tensor(self.wy, device=y.device, dtype=y.dtype)
        wx = torch.as_tensor(self.wx, device=y.device, dtype=y.dtype)
        response = torch.as_tensor(
            self.gain[:, None] * self.response, device=y.device, dtype=y.dtype
        )
        out_valid = torch.as_tensor(self.output_valid, device=y.device)
        src_valid = torch.as_tensor(self.source_valid, device=y.device)
        back = _factor_adjoint(torch.where(out_valid[None], y, 0.0), wy, wx)
        res = torch.einsum("lm,mhw->lhw", response.T, back)
        return torch.where(src_valid[None], res, torch.zeros_like(res))

    def support_readout(self, q):
        def convert(v):
            return torch.as_tensor(v, device=q.device, dtype=q.dtype)

        return _support_geometry(
            self.core.readout,
            (convert(self.wy), convert(self.wx)),
            convert(self.gain[:, None] * self.response),
            self.source_valid,
            q,
        )
