"""Score a finished CAPR-Fuse reconstruction without feeding targets to inference."""

import json
import math

import numpy as np
import torch
from scipy.ndimage import binary_erosion

from .data_io import load_observations
from .metrics import hr_reference_metrics, reference_detail, residual_metrics
from .metrics_native import native_quality


def _held_errors(case, image, q, evaluation, controlled, calibration):
    """Apply the original native projectors, without the reconstruction compensation."""
    frames = {"": q} if controlled else {"": case.q_anchor, "deploy_": q}
    cube = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
    result, observed, available = {}, {}, {}
    branches = {prefix: [] for prefix in frames}
    for obs in case.observations.items:
        name = obs.name.lower()
        fit = case.raw[name + "_fit"]
        held = evaluation[name + "_held_mask"]
        target = evaluation[name + "_held_data"]
        if held.dtype != np.bool_ or held.shape != fit.shape or not held.any():
            raise ValueError(f"Expected a nonempty {name} HELD mask on its native grid")
        if (held & fit).any() or (held & ~obs.sensor.output_valid).any():
            raise ValueError(f"Invalid or overlapping {name} HELD support")
        if not controlled:
            observed[name] = case.raw[name] + np.where(held[..., None], target, 0.0)
            available[name] = fit | held

        sd = obs.noise_sd.numpy().reshape(-1)
        for prefix, point in frames.items():
            pred = obs.sensor.forward(cube, point).permute(1, 2, 0).numpy()
            scores = residual_metrics(pred, target, held, sd)
            if controlled:
                result.update({f"{name}_{field}": value for field, value in scores.items()})
                if name == "msi10":
                    interior = held & binary_erosion(held, structure=np.ones((3, 3), bool))
                    for area, mask in (
                        ("all", held),
                        ("edge", held & ~interior),
                        ("interior", interior),
                    ):
                        errors = residual_metrics(
                            pred[..., 3:4], target[..., 3:4], mask, sd[-1:]
                        )
                        result.update(
                            {f"B08_{area}_{field}": val for field, val in errors.items()}
                        )
            else:
                result[f"{prefix}Native_{name.upper()}_RMS"] = scores["raw_rms"]
                result[f"{prefix}{name}_white_rms"] = scores["white_rms"]
                result[f"{prefix}{name}_bias"] = scores["mean_error"]
                result[f"{name}_count"] = scores["count"]
            if name.startswith("msi"):
                branches[prefix].append(scores)

    # Count scalar observations before taking a square root across the MSI grids.
    for prefix, parts in branches.items():
        total = sum(part["count"] for part in parts)

        raw_key = "msi_raw_rms" if controlled else "Native_MSI_RMS"
        for key, field in ((raw_key, "raw_rms"), ("msi_white_rms", "white_rms")):
            squared = sum(p["count"] * p[field] ** 2 for p in parts)
            result[prefix + key] = math.sqrt(squared / total)
        if not controlled:
            result["msi_count"] = total
    if not controlled:
        result.update(native_quality(image, case.raw, observed, available, calibration))
    return result


def evaluate(mode, input_path, calibration_path, prediction_path, evaluation_path, output=None):
    """Score one window. The calibration anchor defines the shared Track B comparison."""
    torch.set_num_threads(1)
    controlled = mode.startswith("A")
    case = load_observations(mode, input_path, calibration_path, device="cpu")
    with np.load(prediction_path, allow_pickle=False) as prediction:
        for key, expected in (
            ("mode", mode),
            ("case_sha256", case.case_sha256),
            ("calibration_sha256", case.calibration_sha256),
        ):
            if prediction[key].item() != expected:
                raise ValueError(f"Prediction mismatch for {key}")
        image = prediction["image"]
        theta_m = prediction["theta_m"]
        if image.shape != (*case.raw["hr_valid"].shape, 86) or image.dtype != np.float64:
            raise ValueError("Expected an HWC float64 prediction with 86 bands")
        if (
            theta_m.shape != (3,)
            or not np.isfinite(theta_m).all()
            or not np.isfinite(image).all()
        ):
            raise ValueError("Invalid physical parameters or nonfinite prediction")
        q = case.q_anchor.new_tensor(theta_m / case.pixel_size_m)
        if (q < case.bounds_q[:, 0] - 1e-12).any() or (q > case.bounds_q[:, 1] + 1e-12).any():
            raise ValueError("Prediction is outside the calibrated physical support")
        for field in ("wavelength_nm", "hr_center_affine"):
            if field in prediction and not np.array_equal(prediction[field], case.raw[field]):
                raise ValueError(f"Prediction and observation disagree on {field}")

    with np.load(calibration_path, allow_pickle=False) as calibration:
        with np.load(evaluation_path, allow_pickle=False) as evaluation:
            scores = _held_errors(case, image, q, evaluation, controlled, calibration)
            if controlled:
                target = evaluation["reference_x"]
                valid = evaluation["reference_valid"]
                if valid.dtype != np.bool_:
                    raise ValueError("Expected a boolean reference mask")
                values = hr_reference_metrics(
                    image,
                    target,
                    valid,
                    float(evaluation.get("reflectance_range", 1.0)),
                    resolution_ratio=evaluation.get("resolution_ratio"),
                )
                if values["spectral_pixels"] != values["pixels"]:
                    raise ValueError("The controlled mask includes dark spectra")
                scores.update(values)
                scores.update(
                    reference_detail(image, target, valid, calibration, case.raw["msi10_fit"])
                )
    report = json.dumps(scores, indent=2, allow_nan=False)
    if output is None:
        print(report)
    else:
        if output.resolve() in {
            p.resolve()
            for p in (input_path, calibration_path, prediction_path, evaluation_path)
        }:
            raise ValueError("Report path must differ from input paths")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report + "\n", encoding="utf-8")
    return scores
