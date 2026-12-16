"""Exercise training, reconstruction and scoring on temporary synthetic arrays."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def make_windows(folder):
    """Build two independent synthetic scenes with a shared spectral basis."""
    rng = np.random.default_rng(17)
    wave = np.linspace(420.0, 935.0, 86)
    mean = np.linspace(0.17, 0.27, 86)
    basis = np.linalg.qr(rng.standard_normal((86, 20)))[0]
    centres = np.array([665, 560, 490, 842])[:, None]
    response = np.exp(-0.5 * ((wave - centres) / 13.0) ** 2)
    response /= response.sum(axis=1, keepdims=True)
    theta = np.array([0.0, 0.0, 8.0])
    np.savez(
        folder / "calibration.npz",
        mean=mean,
        basis=basis,
        wavelength_nm=wave,
        theta_anchor_m=theta,
        theta_cov_m2=np.eye(3),
        theta_bounds_m=[[-7.0, 7.0], [-7.0, 7.0], [3.0, 11.0]],
        noise_h=0.03,
        r10=response,
        gain10=np.ones(4),
        offset10=np.zeros(4),
        noise10=np.full(4, 0.03),
    )

    for track, size, low, step in (("A", 32, 4, 30.0), ("B", 42, 8, 10.0)):
        scene = mean + rng.normal(0.0, 0.01, (size, size, 20)) @ basis.T
        fine = scene @ response.T
        # The central low-resolution field has a spatial margin on all four sides.
        edge = (size - 3 * low) // 2
        crop = scene[edge:-edge, edge:-edge]
        hsi = crop.reshape(low, 3, low, 3, 86).mean(axis=(1, 3))
        grid = np.array([[step, 0, 0], [0, -step, 0]])
        origin = step * (edge + 1)
        hsi_grid = np.array([[3 * step, 0, origin], [0, -3 * step, -origin]])
        data = dict(
            hr_valid=np.ones((size, size), bool),
            hr_center_affine=grid,
            wavelength_nm=wave,
            hsi_aperture_input_pixels=3.0,
            band_order10=["B04", "B03", "B02", "B08"],
        )
        targets = {}
        for key, image in (("hsi", hsi), ("msi10", fine)):
            y, x = np.indices(image.shape[:2])
            held = (2 * y + x) % 13 == 0
            fit = ~held
            data[key] = image * fit[..., None]
            data[key + "_fit"] = fit
            data[key + "_guard"] = fit & ((x + 3 * y + 4) % 5 == 0)
            data[key + "_center_affine"] = grid if key == "msi10" else hsi_grid
            targets[key + "_held_mask"] = held
            targets[key + "_held_data"] = image * held[..., None]

        if track == "A":
            data.update(train_reference_x=scene, train_truth_theta_m=theta)
            valid = np.zeros((size, size), bool)
            valid[edge:-edge, edge:-edge] = True
            targets = {"reference_valid": valid}
        np.savez(folder / f"{track}.npz", **data)
        np.savez(folder / f"{track}_targets.npz", **targets)

    sample = dict(
        id="synthetic",
        site="Groningen",
        scene_id="synthetic",
        track="A",
        split="train",
        case="A.npz",
        calibration="calibration.npz",
        evaluation="A_targets.npz",
    )
    manifest = {"schema": "cape-native-v1", "samples": [sample]}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def run(folder, command, *args):
    subprocess.run([sys.executable, "-B", str(ROOT / command), *args], cwd=folder, check=True)


def main():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        make_windows(folder)
        run(
            folder,
            "train.py",
            "--mode",
            "A4",
            "--manifest",
            "manifest.json",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--output",
            "A4.pt",
        )
        inputs = ["--mode", "B4", "--input", "B.npz", "--calibration", "calibration.npz"]
        run(
            folder,
            "infer.py",
            *inputs,
            "--site",
            "Groningen",
            "--device",
            "cpu",
            "--checkpoint",
            "A4.pt",
            "--output",
            "image.npz",
        )
        run(
            folder,
            "evaluate.py",
            *inputs,
            "--evaluation",
            "B_targets.npz",
            "--prediction",
            "image.npz",
            "--output",
            "scores.json",
        )
        with np.load(folder / "image.npz", allow_pickle=False) as prediction:
            image = prediction["image"]
            if image.shape != (42, 42, 86) or not np.isfinite(image).all():
                raise ValueError("Invalid synthetic reconstruction")
        report = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
        for field in ("Native_HSI_RMS", "Native_MSI_RMS", "mQNR"):
            if report[field] is None or not np.isfinite(report[field]):
                raise ValueError(f"Missing finite score for {field}")
        print("PASS: A4 training, B4 reconstruction and evaluation (synthetic data).")


if __name__ == "__main__":
    main()
