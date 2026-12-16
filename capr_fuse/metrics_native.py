"""Native-grid mQNR for Track B. Affines locate pixel centres in metres."""

import numpy as np

from .physical_model import ContinuousMetricReadout


def _quality(x, y):
    """Pairwise population UIQI for all columns, including constant bands."""
    mx, my = x.mean(0), y.mean(0)
    ax, ay = x - mx, y - my
    variance = np.mean(ax * ax, 0)[:, None] + np.mean(ay * ay, 0)
    intensity = mx[:, None] ** 2 + my**2
    covariance = ax.T @ ay / len(x)
    correlation = np.divide(
        2 * covariance, variance, out=np.ones_like(variance), where=variance > 1e-28
    )
    luminance = np.divide(
        2 * mx[:, None] * my, intensity, out=np.ones_like(intensity), where=intensity > 1e-28
    )
    return correlation * luminance


def _centres(affine, shape, shift=(0, 0)):
    rows, cols = np.indices(shape)
    points = np.stack((cols, rows, np.ones_like(cols)))
    x, y = np.einsum("ab,bhw->ahw", affine, points)
    # Positive vertical displacement points down on a north-up grid.
    return x - shift[0], y + shift[1]


def _readout(image, valid, source, target, shape, theta, aperture):
    return ContinuousMetricReadout(
        image,
        valid,
        source,
        target,
        shape,
        max_sigma_m=theta[2],
        max_shift_m=max(abs(theta[:2])),
        aperture=aperture,
    )


def _degrade(msi, valid, source, target, shape, theta, aperture):
    """Integrate available MSI samples onto HSI footprints at 98% coverage."""
    geometry = _readout(
        np.ones((*valid.shape, 1)), np.ones_like(valid), source, target, shape, theta, aperture
    )
    (wx, wy), _ = geometry._matrices(theta)
    weight = wy @ valid.astype(float) @ wx.T
    values = np.where(valid[..., None], msi, 0.0)
    samples = np.einsum("ij,jkc,lk->ilc", wy, values, wx, optimize=True)
    return samples / np.maximum(weight[..., None], 1e-12), geometry.mask & (weight >= 0.98)


def _block_means(high, low, high_mask, low_mask, high_xy, low_xy, spacing):
    """Match 240 m squares at 120 m stride, retaining 75% support on both grids."""
    cube, msi = high
    hsi, degraded = low
    hx, hy = high_xy
    lx, ly = low_xy
    matrices = []
    for row in range(0, hsi.shape[0] - 7, 4):
        for col in range(0, hsi.shape[1] - 7, 4):
            tile = np.s_[row : row + 8, col : col + 8]
            left, top = lx[row, col] - 15, ly[row, col] + 15
            rect = (hx >= left) & (hx < left + 240) & (hy <= top) & (hy > top - 240)
            fine, coarse = rect & high_mask, low_mask[tile]
            if coarse.sum() < 0.75 * 64 or fine.sum() < 0.75 * (240 / spacing) ** 2:
                continue
            x, y = cube[fine], hsi[tile][coarse]
            matrices.append(
                (
                    _quality(x, x),
                    _quality(y, y),
                    _quality(x, msi[fine]),
                    _quality(y, degraded[tile][coarse]),
                )
            )
    if not matrices:
        return 0, None
    return len(matrices), [np.mean(group, axis=0) for group in zip(*matrices, strict=True)]


def native_quality(image, raw, observed, available, calibration):
    """Use FIT union HELD only after reconstruction. Average UIQI before differencing."""
    hsi = observed["hsi"]
    hsi_grid = raw["hsi_center_affine"]
    hsi_shape = hsi.shape[:2]
    anchor = calibration["theta_anchor_m"]
    low_xy = _centres(hsi_grid, hsi_shape, anchor)
    result = {"D_lambda": None}
    for spacing in (10, 20) if "msi20" in observed else (10,):
        name = f"msi{spacing}"
        grid = raw[name + "_center_affine"]
        valid = available[name]
        theta = anchor.copy()
        if spacing == 10:
            cube, support = image, raw["hr_valid"]
            high_xy = _centres(grid, valid.shape)
        else:
            # Match residual PSF variance after integrating over the 20 m detector.
            theta20 = calibration["theta20_m"]
            readout = _readout(
                image, raw["hr_valid"], raw["hr_center_affine"], grid, valid.shape, theta20, 2.0
            )
            cube, support = readout.forward(theta20)
            high_xy = _centres(grid, valid.shape, theta20)
            theta[:2] -= theta20[:2]
            variance = theta[2] ** 2 - theta20[2] ** 2 - 20**2 / 12
            if variance <= 0:
                raise ValueError("No physical 20 m to 30 m variance match")
            theta[2] = np.sqrt(variance)

        low, low_mask = _degrade(
            observed[name], valid, grid, hsi_grid, hsi_shape, theta, 30 / spacing
        )
        count, matrices = _block_means(
            (cube, observed[name]),
            (hsi, low),
            valid & support,
            available["hsi"] & low_mask,
            high_xy,
            low_xy,
            spacing,
        )
        result[f"{name}_blocks"] = count
        if not count:
            result[f"Ds{spacing}"] = None
            continue
        a, b, c, d = matrices
        if spacing == 10:
            pairs = np.triu_indices(hsi.shape[-1], 1)
            result["D_lambda"] = float(np.abs((a - b)[pairs]).mean())
        bands = calibration[f"r{spacing}"]
        subindices = [
            float(np.abs((c - d)[response >= 0.5 * response.max(), i]).mean())
            for i, response in enumerate(bands)
        ]
        result[f"Ds{spacing}"] = float(np.mean(subindices))

    # The reported mQNR always uses the 10 m branch, even for dual-grid input.
    spectral, fine = result["D_lambda"], result["Ds10"]
    result["mQNR"] = (1 - spectral) * (1 - fine) if fine is not None else None
    if "Ds20" in result:
        coarse = result["Ds20"]
        result["mQNR_native_equal"] = (
            (1 - spectral) * (1 - (fine + coarse) / 2)
            if fine is not None and coarse is not None
            else None
        )
    return result
