"""Controlled reference scores and shared native observation errors (HWC)."""

import numpy as np
from scipy.ndimage import minimum_filter, uniform_filter


def residual_metrics(pred, truth, mask, noise_sd):
    """Raw and whitened errors, counting scalar samples across all bands."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    mask = np.asarray(mask)
    if pred.ndim != 3 or pred.shape != truth.shape or mask.dtype != np.bool_:
        raise ValueError("Expected matched HWC arrays and a boolean mask")
    if mask.shape == pred.shape[:2]:
        mask = np.broadcast_to(mask[..., None], pred.shape)
    if mask.shape != pred.shape:
        raise ValueError("Mask geometry mismatch")
    if not np.isfinite(truth[mask]).all() or not np.isfinite(pred[mask]).all():
        raise ValueError("Nonfinite evaluation pixels")
    noise_sd = np.asarray(noise_sd, dtype=float)
    if not np.isfinite(noise_sd).all() or (noise_sd <= 0).any():
        raise ValueError("Invalid noise standard deviation")

    count = int(mask.sum())
    if count == 0:
        return dict(count=0, raw_rms=None, white_rms=None, mean_error=None)
    residual = np.where(mask, pred - truth, 0)
    error = residual[mask]
    white = (residual / noise_sd)[mask]
    return dict(
        count=count,
        raw_rms=float(np.sqrt(np.mean(error**2))),
        white_rms=float(np.sqrt(np.mean(white**2))),
        mean_error=float(error.mean()),
    )


def _ssim(x, y, valid, peak, window):
    """Average bandwise SSIM over fully observed neighbourhoods."""
    if window < 3 or window % 2 == 0:
        raise ValueError("SSIM needs an odd window size of at least three")
    full = minimum_filter(valid.astype(np.uint8), size=window, mode="constant") > 0
    if not full.any():
        return None, 0

    def smooth(values):
        return uniform_filter(values, size=window, mode="reflect")

    # Zero exterior values before rolling sums so missing data cannot propagate.
    x = np.where(valid[..., None], x, 0.0)
    y = np.where(valid[..., None], y, 0.0)
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    scores = []
    for band in range(x.shape[-1]):
        a, b = x[..., band], y[..., band]
        u, v = smooth(a), smooth(b)
        va, vb = smooth(a**2) - u * u, smooth(b**2) - v * v
        cov = smooth(a * b) - u * v
        score = (2 * u * v + c1) * (2 * cov + c2) / ((u * u + v * v + c1) * (va + vb + c2))
        scores.append(float(score[full].mean()))
    return float(np.mean(scores)), int(full.sum())


def hr_reference_metrics(
    x, y, valid, reflectance_range=1.0, dark_norm=1e-8, resolution_ratio=None, ssim_window=7
):
    """Track A spectral and image metrics on the supplied reference mask."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.asarray(valid, bool)
    if x.ndim != 3 or y.shape != x.shape or valid.shape != x.shape[:2]:
        raise ValueError("Expected HWC spectra with a matching reference mask")
    if reflectance_range <= 0 or (resolution_ratio is not None and resolution_ratio <= 0):
        raise ValueError("Reflectance range and resolution ratio must be positive")
    a, b = x[valid], y[valid]
    if not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite spectra on a nonempty mask")
    a_norm, b_norm = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    good = (a_norm > dark_norm) & (b_norm > dark_norm)
    if not good.any():
        raise ValueError("No non-dark spectra for SAM")
    cosine = np.sum(a[good] * b[good], axis=1) / (a_norm[good] * b_norm[good])
    angles = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    mse = np.mean((a - b) ** 2)
    band_rmse = np.sqrt(np.mean((a - b) ** 2, axis=0))
    base_ergas = 100 * np.sqrt(np.mean(band_rmse**2 / np.maximum(b.mean(axis=0) ** 2, 1e-12)))
    ssim, count = _ssim(x, y, valid, reflectance_range, ssim_window)
    return dict(
        pixels=int(valid.sum()),
        spectral_pixels=int(good.sum()),
        sam_deg=float(angles.mean()),
        rms_sam_deg=float(np.sqrt((angles**2).mean())),
        rmse=float(np.sqrt(mse)),
        psnr_db=float(10 * np.log10(reflectance_range**2 / max(mse, 1e-18))),
        ergas=float(base_ergas / resolution_ratio) if resolution_ratio is not None else None,
        ergas_without_resolution_factor=float(base_ergas),
        ssim=ssim,
        ssim_valid_pixels=count,
    )


def _angles(a, b):
    dot = (a * b).sum(-1)
    denominator = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(dot / np.maximum(denominator, 1e-30), -1, 1)))


def reference_detail(x, y, valid, calibration, msi10_fit):
    """Tail SAM, directional texture errors and gradients on the reference core."""
    coords = np.argwhere(valid)
    lo, hi = coords.min(axis=0), coords.max(axis=0) + 1
    crop = np.s_[lo[0] : hi[0], lo[1] : hi[1]]
    angles = _angles(x[valid], y[valid])
    threshold = np.percentile(angles, 95)
    missing = valid & ~msi10_fit
    errors = np.where(valid[..., None], x - y, 0.0)
    unit = y[valid] / np.linalg.norm(y[valid], axis=-1, keepdims=True)

    # The fixed SRF split is shared across both channel configurations.
    basis = calibration["basis"]
    coeff = errors[crop] @ basis
    h, w = coeff.shape[:2]
    high = np.maximum(abs(np.fft.fftfreq(h)[:, None]), abs(np.fft.fftfreq(w)[None, :])) >= 0.25

    def power(values):
        spectrum = np.fft.fft2(values, axes=(0, 1), norm="ortho")
        return float((abs(spectrum)[high] ** 2).sum() / valid.sum())

    def projector(response):
        _, s, v = np.linalg.svd(response @ basis, full_matrices=False)
        row_space = v[s > s.max() * 1e-9]
        return row_space.T @ row_space

    response = calibration["r10"]
    visible = projector(response)
    combined = projector(np.vstack((response, calibration["r20"])))
    rgb = errors[crop] @ response[:3].T
    direction = np.where(valid[..., None], y, 0.0)[crop] @ response[:3].T
    direction /= np.maximum(np.linalg.norm(direction, axis=-1, keepdims=True), 1e-30)

    def gradient(values):
        rows = np.diff(values, axis=0)[valid[:-1] & valid[1:]]
        cols = np.diff(values, axis=1)[valid[:, :-1] & valid[:, 1:]]
        return np.concatenate([rows.ravel(), cols.ravel()])

    dx, dy = gradient(x), gradient(y)
    return dict(
        p95=float(threshold),
        p99=float(np.percentile(angles, 99)),
        tail5=float(angles[angles >= threshold].mean()),
        max_sam=float(angles.max()),
        visible10_high=power(coeff @ visible),
        added20_high=power(coeff @ (combined - visible)),
        weak_high=power(coeff @ (np.eye(len(visible)) - combined)),
        color_high=power(rgb - direction * (rgb * direction).sum(-1, keepdims=True)),
        grad_mse=float(np.mean((dx - dy) ** 2)) if dx.size else None,
        grad_power_ratio=float((dx @ dx) / (dy @ dy)) if dy @ dy > 0 else None,
        valid_reference=int(valid.sum()),
        fft_fraction=float(valid[crop].mean()),
        amplitude_mse=float(np.mean(np.sum(errors[valid] * unit, axis=-1) ** 2) / y.shape[-1]),
        missing_msi10_sam_deg=float(_angles(x[missing], y[missing]).mean())
        if missing.any()
        else None,
    )
