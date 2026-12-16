"""Real product-domain observation operator. Only NumPy/SciPy dependencies.

All image arrays are HWC. Coordinates are pixel centres, (x right, y down).
There is no periodic continuation. Invalid samples are flagged, never fitted.
"""

from __future__ import annotations

import numpy as np


def pixel_map(h_geo: np.ndarray, m_geo: np.ndarray) -> np.ndarray:
    """Return 2x3 LR-centre to HR-centre mapping for two same-CRS pixel-to-map affines."""

    def homogeneous(a):
        a = np.asarray(a, float)
        if (
            a.shape != (2, 3)
            or not np.isfinite(a).all()
            or abs(np.linalg.det(a[:, :2])) < 1e-12
        ):
            raise ValueError("invalid pixel-centre transform")
        return np.vstack((a, [0, 0, 1]))

    return np.linalg.solve(homogeneous(m_geo), homogeneous(h_geo))[:2]


class TranslationReadout:
    @staticmethod
    def _apply(ay, ax, a):
        tmp = (ay @ a.reshape(a.shape[0], -1)).reshape(ay.shape[0], a.shape[1], -1)
        return (
            (ax @ tmp.transpose(1, 0, 2).reshape(a.shape[1], -1))
            .reshape(ax.shape[0], ay.shape[0], -1)
            .transpose(1, 0, 2)
        )


def integrated_gaussian_weights(
    distance: np.ndarray, sigma: np.ndarray | float, aperture: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic 1-D source-cell / detector-footprint Gaussian integral.

    Distance is detector centre minus unit source-cell centre; all units are
    input pixels. Source values are piecewise constant over width-one cells.
    Aperture>0 is a normalized rectangular detector footprint; aperture=0 is
    its point-readout limit. Returns weights, d/d(distance), d/d(sigma).
    No sampled Gaussian or interpolation kernel is used. Sigma must be positive.
    """
    from scipy.special import ndtr

    d = np.asarray(distance, float)
    s = np.asarray(sigma, float)
    if (
        not np.isfinite(d).all()
        or not np.isfinite(s).all()
        or np.any(s <= 0)
        or not np.isfinite(aperture)
        or aperture < 0
    ):
        raise ValueError("finite distance, positive sigma and nonnegative aperture required")

    def phi(z):
        return np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    if aperture == 0:
        a = (d + 0.5) / s
        b = (d - 0.5) / s
        # Symmetry avoids subtracting two CDFs very close to one.
        w = np.where(d >= 0, ndtr(-b) - ndtr(-a), ndtr(a) - ndtr(b))
        return w, (phi(a) - phi(b)) / s, (-a * phi(a) + b * phi(b)) / s

    def terms(u):
        z = u / s
        v = np.abs(z)
        F = np.maximum(u, 0) + s * (phi(v) - v * ndtr(-v))
        return F, ndtr(z), phi(z)

    arrays = [
        terms(d + aperture / 2 + 0.5),
        terms(d - aperture / 2 + 0.5),
        terms(d + aperture / 2 - 0.5),
        terms(d - aperture / 2 - 0.5),
    ]
    results = [
        (arrays[0][i] - arrays[1][i] - arrays[2][i] + arrays[3][i]) / aperture for i in range(3)
    ]
    # Cancellation of affine tails can produce O(machine epsilon) negative mass.
    if np.min(results[0]) < -1e-10:
        raise FloatingPointError("negative integrated Gaussian mass")
    results[0] = np.maximum(results[0], 0.0)
    return tuple(results)


class ContinuousMetricReadout:
    """Smooth metric readout integrating Gaussian over source and detector cells.

    HWC input cells have constant reflectance. Detector apertures and PSF
    widths are integrated in pixel-centre coordinates. Support covers all
    calibrated displacements and six Gaussian standard deviations. No
    boundary reflection or tail renormalization is applied.
    """

    def __init__(
        self,
        image: np.ndarray,
        valid: np.ndarray,
        input_geo: np.ndarray,
        output_geo: np.ndarray,
        output_shape: tuple[int, int],
        *,
        max_sigma_m: float,
        max_shift_m: float,
        aperture: float = 3,
        psf_axis_factors: tuple[float, float] = (1.0, 1.0),
        support_sigma_m: float | None = None,
        psf_axis_slopes: tuple[float, float] = (0.0, 0.0),
        local_scale: tuple[float, float] = (0.0, 0.0),
    ):
        a = np.asarray(input_geo, float)
        b = np.asarray(output_geo, float)
        im = np.asarray(image, float)
        v = np.asarray(valid, bool)
        if (
            a.shape != (2, 3)
            or b.shape != (2, 3)
            or a[0, 0] <= 0
            or not np.allclose(a[:, :2], np.diag([a[0, 0], -a[0, 0]]))
        ):
            raise ValueError("square north-up metric source required")
        grid = pixel_map(b, a)
        if not np.allclose(grid[[0, 1], [1, 0]], 0):
            raise ValueError("separable north-up output required")
        if im.ndim != 3 or v.shape != im.shape[:2] or min(output_shape) < 1:
            raise ValueError("invalid image/grid shape")
        self.pixel_m = float(a[0, 0])
        self.max_sigma_m = float(max_sigma_m)
        self.max_shift_m = float(max_shift_m)
        if min(max_sigma_m, max_shift_m) < 0 or max_sigma_m == 0:
            raise ValueError("invalid parameter bounds")
        self.aperture = float(aperture)
        self.shape = tuple(output_shape)
        self.valid = v & np.isfinite(im).all(2)
        self.image = np.where(self.valid[:, :, None], im, 0.0)
        self.grid = grid
        factors = np.asarray(psf_axis_factors, float)
        slopes = np.asarray(psf_axis_slopes, float)
        stretch = np.asarray(local_scale, float)
        if (
            factors.shape != (2,)
            or slopes.shape != (2,)
            or stretch.shape != (2,)
            or not np.isfinite(np.r_[factors, slopes, stretch]).all()
            or min(factors) <= 0
            or max(abs(slopes)) >= 1
            or max(abs(stretch)) >= 1
        ):
            raise ValueError("invalid calibrated spatial field")
        self.coords = []
        self.factors = []
        radii = []
        for axis, n in enumerate(output_shape[::-1]):
            q = grid[axis, axis] * np.arange(n) + grid[axis, 2]
            q = q + (q - q.mean()) * stretch[axis]
            f = factors[axis] * (1 + slopes[axis] * np.linspace(-1, 1, n))
            self.coords.append(q)
            self.factors.append(f)
            support = max_sigma_m * max(f)
            if support_sigma_m is not None:
                support = max(support, float(support_sigma_m))
            radii.append(
                6 * support / self.pixel_m
                + max_shift_m / self.pixel_m
                + self.aperture / 2
                + 0.5
            )
        # Conservative rectangular support, independent of theta, including QA.
        self.mask = np.ones(output_shape, bool)
        for iy, cy in enumerate(self.coords[1]):
            for ix, cx in enumerate(self.coords[0]):
                x0 = int(np.floor(cx - radii[0]))
                x1 = int(np.ceil(cx + radii[0])) + 1
                y0 = int(np.floor(cy - radii[1]))
                y1 = int(np.ceil(cy + radii[1])) + 1
                self.mask[iy, ix] = (
                    x0 >= 0
                    and y0 >= 0
                    and x1 <= v.shape[1]
                    and y1 <= v.shape[0]
                    and self.valid[y0:y1, x0:x1].all()
                )

    def _matrices(self, theta):
        t = np.asarray(theta, float)
        if (
            t.shape != (3,)
            or not np.isfinite(t).all()
            or t[2] <= 0
            or t[2] > self.max_sigma_m + 1e-9
            or max(abs(t[:2])) > self.max_shift_m + 1e-9
        ):
            raise ValueError("theta outside prepared bounds")
        mats = []
        der = []
        for axis, n in enumerate(self.image.shape[1::-1]):
            d = self.coords[axis][:, None] - t[axis] / self.pixel_m - np.arange(n)[None, :]
            f = self.factors[axis][:, None]
            w, dc, ds = integrated_gaussian_weights(d, t[2] * f / self.pixel_m, self.aperture)
            mats.append(w)
            der.append((-dc / self.pixel_m, ds * f / self.pixel_m))
        return mats, der

    def forward(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return HWC measured averages and fixed valid-row mask, theta in metres."""
        m, _ = self._matrices(theta)
        out = TranslationReadout._apply(m[1], m[0], self.image)
        out[~self.mask] = np.nan
        return out, self.mask

    def derivatives(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Analytic HWC derivatives per metre for dx, dy, sigma; invalid rows NaN."""
        m, d = self._matrices(theta)
        f = TranslationReadout._apply
        values = [
            f(m[1], d[0][0], self.image),
            f(d[1][0], m[0], self.image),
            f(d[1][1], m[0], self.image) + f(m[1], d[0][1], self.image),
        ]
        for v in values:
            v[~self.mask] = np.nan
        return tuple(values)

    def adjoint(self, residual: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Exact Euclidean transpose of the masked forward matrix, returned HWC."""
        y = np.asarray(residual, float)
        if y.ndim != 3 or y.shape[:2] != self.shape:
            raise ValueError("invalid residual shape")
        m, _ = self._matrices(theta)
        out = TranslationReadout._apply(m[1].T, m[0].T, np.where(self.mask[:, :, None], y, 0.0))
        return np.where(self.valid[:, :, None], out, 0.0)

    def bind(self, theta: np.ndarray):
        """Prepare reusable HWC forward/adjoint maps at fixed metric parameters.

        Only the two small separable axis matrices and analytic derivatives are
        cached. No full spatial or spatial-spectral design is constructed.
        This is the SAME continuous response as forward/adjoint above; input
        channels may differ from the constructor image (e.g. PCA coefficients).
        """
        matrices, derivatives = self._matrices(theta)
        return BoundContinuousReadout(matrices, derivatives, self.valid, self.mask)


class SpectralGridObservation:
    """A fixed response and detector footprint on the native coarse grid."""

    def __init__(
        self,
        shape: tuple[int, int],
        input_geo: np.ndarray,
        output_geo: np.ndarray,
        output_shape: tuple[int, int],
        response: np.ndarray,
        offset: np.ndarray,
        theta: np.ndarray,
        aperture: float = 2.0,
        source_valid: np.ndarray | None = None,
    ):
        t = np.asarray(theta, float)
        self.response = np.asarray(response, float)
        self.offset = np.asarray(offset, float)
        valid = np.ones(shape, bool) if source_valid is None else np.asarray(source_valid, bool)
        self.readout = ContinuousMetricReadout(
            np.zeros((*shape, 1)),
            valid,
            input_geo,
            output_geo,
            output_shape,
            max_sigma_m=float(t[2]),
            max_shift_m=float(max(abs(t[:2]))),
            aperture=aperture,
        )
        self.spatial = self.readout.bind(t)
        self.mask = self.readout.mask

    def forward(self, image: np.ndarray) -> np.ndarray:
        """Latent HWC -> measured HWC reflectance, including affine offset."""
        return self.spatial.forward(image @ self.response.T) + self.offset

    def adjoint(self, residual: np.ndarray) -> np.ndarray:
        """Measured HWC residual -> latent HWC linear adjoint."""
        return self.spatial.adjoint(residual) @ self.response


class BoundContinuousReadout:
    """Fixed-parameter continuous spatial map, retaining exact masked transpose.

    Construct through ContinuousMetricReadout.bind. Arrays are HWC; invalid
    output rows are NaN in forward and zero in the adjoint. The source QA and
    output footprint masks are frozen, independent of the new image channels.
    """

    def __init__(self, matrices, derivatives, valid: np.ndarray, mask: np.ndarray):
        self.matrices = matrices
        self.axis_derivatives = derivatives
        self.valid = np.asarray(valid, bool)
        self.mask = np.asarray(mask, bool)

    def forward(self, image: np.ndarray) -> np.ndarray:
        """Apply the prepared response to an arbitrary finite source HWC cube."""
        a = np.asarray(image, float)
        if a.ndim != 3 or a.shape[:2] != self.valid.shape:
            raise ValueError("source HWC shape differs")
        out = TranslationReadout._apply(
            self.matrices[1], self.matrices[0], np.where(self.valid[:, :, None], a, 0.0)
        )
        out[~self.mask] = np.nan
        return out

    def adjoint(self, residual: np.ndarray) -> np.ndarray:
        """Apply its exact Euclidean transpose to output-grid HWC residuals."""
        r = np.asarray(residual, float)
        if r.ndim != 3 or r.shape[:2] != self.mask.shape:
            raise ValueError("residual HWC shape differs")
        out = TranslationReadout._apply(
            self.matrices[1].T, self.matrices[0].T, np.where(self.mask[:, :, None], r, 0.0)
        )
        return np.where(self.valid[:, :, None], out, 0.0)

    def derivatives(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Three HWC response derivatives per metre, holding the source fixed."""
        a = np.where(self.valid[:, :, None], np.asarray(image, float), 0.0)
        m = self.matrices
        d = self.axis_derivatives
        f = TranslationReadout._apply
        result = [
            f(m[1], d[0][0], a),
            f(d[1][0], m[0], a),
            f(d[1][1], m[0], a) + f(m[1], d[0][1], a),
        ]
        for r in result:
            r[~self.mask] = np.nan
        return tuple(result)
