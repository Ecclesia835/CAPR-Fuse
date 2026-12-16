"""Auditable native-grid dataset.  Calibrations always come from independent files.

A sample contains native-grid observations and an independent calibration.
A case stores delivered product-domain observations on *their own* grids; no
resizing is performed.  Reference/HELD arrays are loaded separately only by
training/metrics entry points authorized for those roles.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .native_observations import NativeMeasurement, native_observation_set
from .native_physics import CoarseMSIReadout, FineMSIReadout, HSIReadout
from .observations import ObservationSet, SensorObservation
from .spectral import SpectralSubspace

# External manifest identifier used by the original observation files.
SCHEMA = "cape-native-v1"
_SPLITS = ("train", "val", "test")
_TRACKS = ("A", "B")
_SENSOR_KEYS = ("hsi", "msi10", "msi20")


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Expected frozen NPZ asset: {path}")
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def _get(d, key, *, required=True, default=None):
    if key in d:
        return d[key]
    if required:
        raise ValueError(f"Missing required frozen asset: {key}")
    return default


def _boolean_mask(arr, shape, name):
    m = np.asarray(arr)
    if m.dtype != np.bool_:
        raise TypeError(
            f"{name} must be a saved boolean mask, not inferred from pixel intensities"
        )
    if m.shape not in (shape[:2], shape):
        raise ValueError(
            f"{name} requires HW or HWC native shape, got {m.shape}, expected {shape}"
        )
    return m.copy()


def _native_geo(d, key):
    v = np.asarray(_get(d, key), dtype=np.float64)
    if v.shape != (2, 3) or not np.isfinite(v).all():
        raise ValueError(f"{key} must be a finite pixel-CENTRE metre affine [2,3]")
    if not (
        v[0, 0] > 0
        and v[1, 1] < 0
        and np.isclose(v[0, 1], 0, atol=1e-8)
        and np.isclose(v[1, 0], 0, atol=1e-8)
    ):
        raise ValueError(f"{key}: native physics requires axis-aligned north-up metre grids")
    return v


@dataclass(frozen=True)
class CaseRef:
    sample_id: str
    site: str
    track: str
    split: str
    scene_id: str
    case_path: Path
    calibration_path: Path
    evaluation_path: Path | None


class NativeManifest:
    """Manifest paths resolve relative to manifest data_root; zero path guessing."""

    def __init__(self, manifest_path: str | Path):
        self.path = Path(manifest_path).resolve()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("schema") != SCHEMA:
            raise ValueError(f"Manifest schema must be {SCHEMA}")
        self.data_root = (self.path.parent / data.get("data_root", ".")).resolve()
        self.samples = []
        for sample in data.get("samples", []):
            if sample.get("split") not in _SPLITS or sample.get("track") not in _TRACKS:
                raise ValueError("sample split must be train/val/test and track A/B")
            if any(
                not str(sample.get(k, "")).strip()
                for k in ("id", "site", "case", "calibration", "scene_id")
            ):
                raise ValueError("sample requires id/site/scene_id/case/calibration")

            def p(key, sample=sample):
                return (self.data_root / sample[key]).resolve() if sample.get(key) else None

            ref = CaseRef(
                str(sample["id"]),
                str(sample["site"]),
                str(sample["track"]),
                str(sample["split"]),
                str(sample["scene_id"]),
                p("case"),
                p("calibration"),
                p("evaluation"),
            )
            self.samples.append(ref)
        ids = [s.sample_id for s in self.samples]
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError("manifest requires unique nonempty sample ids")

    def select(self, split: str, track: str | None = None) -> list[CaseRef]:
        if split not in _SPLITS:
            raise ValueError(split)
        return [
            x for x in self.samples if x.split == split and (track is None or x.track == track)
        ]


@dataclass
class PreparedCase:
    ref: CaseRef
    spectral: SpectralSubspace
    observations: ObservationSet
    coefficient_start: torch.Tensor
    q_anchor: torch.Tensor
    anchor_cov_q: torch.Tensor | None
    bounds_q: torch.Tensor
    pixel_size_m: float
    calibration_sha256: str
    case_sha256: str
    reference_train: torch.Tensor | None
    truth_q_train: torch.Tensor | None
    raw: dict[str, np.ndarray]


def load_case(
    ref: CaseRef,
    *,
    channels: int = 4,
    device: str | torch.device = "cpu",
    training: bool = False,
    require_anchor_cov: bool = True,
) -> PreparedCase:
    """Load FIT observations and optionally the authorized training targets.

    Training reference and q-truth are accepted only for a `split=train` Track A
    case, never from the `evaluation` file.
    """
    if channels not in (4, 8):
        raise ValueError("channels must be 4 or 8")
    d = _load_npz(ref.case_path)
    c = _load_npz(ref.calibration_path)
    geo = _native_geo(d, "hr_center_affine")
    valid = np.asarray(_get(d, "hr_valid"))
    if valid.ndim != 2 or valid.dtype != np.bool_:
        raise ValueError("hr_valid must be HW bool")
    h, w = valid.shape
    p = float(geo[0, 0])
    if abs(float(geo[1, 1]) + p) > 1e-7:
        raise ValueError("HR pixel must be square")
    mean = np.asarray(_get(c, "mean"), dtype=np.float64)
    basis = np.asarray(_get(c, "basis"), dtype=np.float64)
    if mean.ndim != 1 or basis.shape[0] != mean.shape[0]:
        raise ValueError("calibration spectral shape mismatch")
    bands = mean.size
    spec = SpectralSubspace(
        torch.as_tensor(mean, device=device), torch.as_tensor(basis, device=device)
    )
    anchor_m = np.asarray(_get(c, "theta_anchor_m"), float)
    cov_value = _get(c, "theta_cov_m2", required=require_anchor_cov)
    cov_m = None if cov_value is None else np.asarray(cov_value, float)
    bounds_m = np.asarray(_get(c, "theta_bounds_m"), float)
    if (
        anchor_m.shape != (3,)
        or bounds_m.shape != (3, 2)
        or not np.isfinite(anchor_m).all()
        or not np.isfinite(bounds_m).all()
        or bounds_m[2, 0] <= 0
        or np.any(bounds_m[:, 0] >= bounds_m[:, 1])
        or np.any(anchor_m < bounds_m[:, 0])
        or np.any(anchor_m > bounds_m[:, 1])
    ):
        raise ValueError("invalid independent physical theta calibration")
    if cov_m is not None and (
        cov_m.shape != (3, 3)
        or not np.isfinite(cov_m).all()
        or not np.allclose(cov_m, cov_m.T, rtol=0, atol=1e-10)
        or np.linalg.eigvalsh(cov_m).min() <= 0
    ):
        raise ValueError("invalid independent physical theta covariance")
    maxsigma = float(bounds_m[2, 1])
    maxshift = float(np.abs(bounds_m[:2]).max())
    if maxsigma <= 0 or maxshift <= 0:
        raise ValueError("physical range must be nonempty")
    q = torch.as_tensor(anchor_m / p, dtype=torch.float64, device=device)
    qc = (
        None
        if cov_m is None
        else torch.as_tensor(cov_m / (p * p), dtype=torch.float64, device=device)
    )
    qb = torch.as_tensor(bounds_m / p, dtype=torch.float64, device=device)
    h_arr = np.asarray(_get(d, "hsi"), dtype=np.float64)
    m_arr = np.asarray(_get(d, "msi10"), dtype=np.float64)
    if (
        h_arr.ndim != 3
        or h_arr.shape[-1] != bands
        or m_arr.ndim != 3
        or m_arr.shape[:2] != (h, w)
        or m_arr.shape[-1] != 4
    ):
        raise ValueError("HSI and 10m MSI native dimensions/bands mismatch calibration")
    if not np.allclose(_native_geo(d, "msi10_center_affine"), geo, atol=1e-7, rtol=0):
        raise ValueError("MSI10 must be the explicit latent reference grid")
    s_h = HSIReadout(
        bands=bands,
        source_valid=valid,
        source_center_affine=geo,
        output_center_affine=_native_geo(d, "hsi_center_affine"),
        output_shape=h_arr.shape[:2],
        pixel_size_m=p,
        max_sigma_m=maxsigma,
        max_shift_m=maxshift,
        aperture_input_pixels=float(_get(d, "hsi_aperture_input_pixels")),
    )
    r10 = np.asarray(_get(c, "r10"), float)
    if (
        r10.shape != (4, bands)
        or not np.isfinite(r10).all()
        or np.any(r10 < 0)
        or not np.allclose(r10.sum(axis=1), 1.0, rtol=0, atol=1e-4)
    ):
        raise ValueError(
            "r10 must be finite, nonnegative, normalized [4,L] in B04/B03/B02/B08 order"
        )
    s_m = FineMSIReadout(
        r10,
        np.asarray(_get(c, "gain10"), float),
        np.asarray(_get(c, "offset10"), float),
        valid,
        pixel_size_m=p,
    )
    sources = []

    def add(name, sensor, data, noise_name, response):
        low = name.lower()
        fit = _boolean_mask(_get(d, f"{low}_fit"), data.shape, f"{low}_fit")
        guard = _boolean_mask(_get(d, f"{low}_guard"), data.shape, f"{low}_guard")
        if np.any(guard & ~fit):
            raise ValueError(f"{low} guard must be subset of fit")
        sources.append(
            NativeMeasurement(name, sensor, data, fit, guard, _get(c, noise_name), response)
        )

    add("HSI", s_h, h_arr, "noise_h", None)
    add("MSI10", s_m, m_arr, "noise10", r10)
    if channels == 8:
        m20 = np.asarray(_get(d, "msi20"), dtype=np.float64)
        if m20.ndim != 3 or m20.shape[-1] != 4:
            raise ValueError("MSI20 requires four bands")
        r20 = np.asarray(_get(c, "r20"), float)
        if (
            r20.shape != (4, bands)
            or not np.isfinite(r20).all()
            or np.any(r20 < 0)
            or not np.allclose(r20.sum(axis=1), 1.0, rtol=0, atol=1e-4)
        ):
            raise ValueError("r20 must be finite, nonnegative, normalized [4,L]")
        s20 = CoarseMSIReadout(
            source_valid=valid,
            input_geo=geo,
            output_geo=_native_geo(d, "msi20_center_affine"),
            output_shape=m20.shape[:2],
            response=r20,
            gain=np.asarray(_get(c, "gain20"), float),
            offset=np.asarray(_get(c, "offset20"), float),
            theta20_m=np.asarray(_get(c, "theta20_m"), float),
            aperture=float(_get(d, "msi20_aperture_input_pixels")),
        )
        add("MSI20", s20, m20, "noise20", r20)
    observations = native_observation_set(sources, device=device)
    start = torch.zeros((spec.modes, h, w), dtype=torch.float64, device=device)
    reference = None
    truth = None
    if training and ref.split == "train" and ref.track == "A":
        if "train_reference_x" in d:
            x = np.asarray(d["train_reference_x"], np.float64)
            if x.shape != (h, w, bands):
                raise ValueError("train_reference_x shape mismatch")
            reference = torch.as_tensor(
                np.ascontiguousarray(x.transpose(2, 0, 1)), device=device
            )
        if "train_truth_theta_m" in d:
            truth = torch.as_tensor(
                np.asarray(d["train_truth_theta_m"], float) / p, device=device
            )
            if truth.shape != (3,):
                raise ValueError("train truth theta shape mismatch")
    return PreparedCase(
        ref,
        spec,
        observations,
        start,
        q,
        qc,
        qb,
        p,
        sha256(ref.calibration_path),
        sha256(ref.case_path),
        reference,
        truth,
        d,
    )


def training_guard_observations(observations: ObservationSet) -> ObservationSet:
    """Re-index training GUARD as a prediction target after solving on UPDATE."""
    new = []
    for item in observations.items:
        m = item.guard_mask
        new.append(
            SensorObservation(
                item.name,
                item.sensor,
                item.measured,
                m,
                m,
                torch.zeros_like(m),
                item.noise_sd,
                item.spectral_response,
            )
        )
    return ObservationSet(tuple(new))


def load_observations(mode, input_path, calibration_path, device="cpu"):
    """Build one inference case from a sanitized native observation container."""
    if mode not in ("A4", "A8", "B4", "B8"):
        raise ValueError(f"Unknown mode {mode}")
    allowed = {
        "hr_center_affine",
        "hr_valid",
        "hsi_aperture_input_pixels",
        "msi20_aperture_input_pixels",
        "wavelength_nm",
        "band_order10",
        "band_order20",
    }
    allowed.update(
        name + suffix
        for name in _SENSOR_KEYS
        for suffix in ("", "_fit", "_guard", "_center_affine")
    )
    with np.load(input_path, allow_pickle=False) as data:
        unexpected = set(data.files) - allowed
        if unexpected:
            raise ValueError(
                f"Unexpected input fields {sorted(unexpected)}. Use an observation-only file."
            )
    ref = CaseRef(
        Path(input_path).stem,
        "",
        mode[0],
        "val",
        "",
        Path(input_path),
        Path(calibration_path),
        None,
    )
    case = load_case(ref, channels=int(mode[1]), device=device)
    native = case.raw
    grid = 30 if mode[0] == "A" else 10
    if case.pixel_size_m != grid or case.spectral.basis.shape != (86, 20):
        raise ValueError("Incorrect working grid or spectral subspace")
    with np.load(calibration_path, allow_pickle=False) as cal:
        if not np.array_equal(cal["wavelength_nm"], native["wavelength_nm"]) or not np.all(
            np.diff(native["wavelength_nm"]) > 0
        ):
            raise ValueError("Inconsistent wavelengths")
        for branch, bands in [
            ("10", ["B04", "B03", "B02", "B08"]),
            ("20", ["B05", "B06", "B07", "B8A"]),
        ]:
            if branch == "20" and mode[1] == "4":
                continue
            field = "band_order" + branch
            if not np.array_equal(native[field], bands) or (
                field in cal and not np.array_equal(cal[field], bands)
            ):
                raise ValueError(f"Expected {bands} for {branch} m")
    for obs in case.observations.items:
        key = obs.name.lower()
        spacing = grid * {"hsi": 3, "msi10": 1, "msi20": 2}[key]
        if not np.allclose(
            native[key + "_center_affine"][:, :2],
            np.diag([spacing, -spacing]),
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(f"Incorrect grid spacing for {key}")
        mask = native[key + "_fit"]
        if (
            mask.ndim != 2
            or np.any(native[key][~mask] != 0)
            or not np.isfinite(native[key][mask]).all()
        ):
            raise ValueError(f"Expected finite FIT values and zero elsewhere for {key}")
        if np.any(mask & ~obs.sensor.output_valid):
            raise ValueError(f"FIT extends beyond the calibrated {key} support")
    return case
