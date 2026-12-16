# CAPR-Fuse

**Coupling-Aware Profiled Response for Unregistered Hyperspectral and Multispectral Image Fusion**

CAPR-Fuse reconstructs an 86-band hyperspectral image from EnMAP and Sentinel-2 observations. It models the effect of image displacement and sensor blur on the reconstruction. The eight-band variant keeps the additional Sentinel-2 measurements on their own grid.

This repository contains the training, inference and evaluation code. The [CPU example](examples/smoke_test.py) runs with synthetic inputs. The paper experiments require separately prepared observation windows, site calibrations and trained weights. The archive contains no satellite products or pretrained checkpoints.

## Quick start

Run these commands from the repository root in a fresh Python environment.

```sh
python -m pip install -r requirements.txt
python examples/smoke_test.py
```

The example trains a four-band prior for one step, reconstructs a separate synthetic window and checks the output shape and metrics. It uses temporary files and prints `PASS` on success. The example checks the installation and data flow. Its scores have no scientific interpretation.

The paper experiments used Python 3.10 and PyTorch 2.11.0 with CUDA 12.8. The CPU example also runs on Python 3.12 with PyTorch 2.11.0+cpu. Training and inference default to CUDA and use double precision. For small windows, add `--device cpu`. Run Python with assertions enabled.

## Configurations

Track A uses controlled, reduced-resolution observations. Track B uses measured observations at native resolution. The number in each mode counts the MSI bands. Grid spacings are in metres.

| Mode | HSI | Fine MSI | Coarse MSI | Output | Prior |
| --- | ---: | ---: | ---: | ---: | --- |
| A4 | 90 | 30 | — | 30 | A4 |
| A8 | 90 | 30 | 60 | 30 | A8 |
| B4 | 30 | 10 | — | 10 | A4 |
| B8 | 30 | 10 | 20 | 10 | A8 |

## Reconstruct and evaluate a window

The paths below illustrate a prepared Groningen window. Each checkpoint must contain the matching `potential` and `conditioner` state dictionaries. Training and inference require a new output path for each run.

```sh
python infer.py --mode B4 --site Groningen --input data/B/input.npz --calibration data/B/calibration.npz --checkpoint weights/A4.pt --output runs/B4.npz
python infer.py --mode B8 --site Groningen --input data/B/input.npz --calibration data/B/calibration.npz --checkpoint weights/A8.pt --output runs/B8.npz
python evaluate.py --mode B8 --input data/B/input.npz --calibration data/B/calibration.npz --prediction runs/B8.npz --evaluation data/B/evaluation.npz --output runs/B8.json
```

Select the site that matches the observations and calibration. [Physical offsets](configs/offsets.json) are specific to Nevada, Groningen and Tyrol. An empty list invokes the leading eigenvector of the calibration covariance. For A4 or A8, use the matching controlled input and calibration.

The prediction stores `image` (H × W × 86, float64), `theta_m`, `hr_center_affine`, `wavelength_nm`, `mode` and the SHA-256 hashes of the input and calibration. Use the same files for evaluation. Track A reports reference metrics. Track B reports native RMS at the calibration anchor and separate errors at the selected physical state. Combined MSI RMS pools squared errors by scalar count. The primary mQNR uses the 10 m spatial term. The 20 m term is reported separately. A grid with no eligible evaluation blocks returns a null spatial score.

## Prepare the arrays

Use NPZ files with numeric, boolean or Unicode arrays. Store reflectance images in H × W × C order and boolean masks in H × W order. The branch names `msi10` and `msi20` identify the original Sentinel-2 bands in both tracks. The [input loader](capr_fuse/data_io.py) checks the grid geometry, wavelengths, spectral responses and masks.

| File | Fields |
| --- | --- |
| Observation | `hr_valid`, `hr_center_affine`, strictly increasing `wavelength_nm` (86), `hsi_aperture_input_pixels`, `band_order10` (B04, B03, B02, B08). For eight bands add `msi20_aperture_input_pixels` and `band_order20` (B05, B06, B07, B8A). |
| Each observed grid | For each prefix `s` in `hsi`, `msi10` and, when used, `msi20`, store `s`, `s_center_affine`, `s_fit` and `s_guard` in the observation file. For example, the HSI mask is `hsi_fit`. Zero the image outside FIT. |
| Calibration | `mean` (86), orthonormal `basis` (86 × 20), matching `wavelength_nm`, `theta_anchor_m` (3), positive-definite `theta_cov_m2` (3 × 3), `theta_bounds_m` (3 × 2) and positive scalar `noise_h`. |
| MSI calibration | `r10` (4 × 86, each row normalized), `gain10`, `offset10` and positive `noise10` (four values each). For eight bands add the corresponding `r20`, `gain20`, `offset20`, `noise20` and `theta20_m` (3). A4 evaluation also uses `r20` for the spectral detail metrics. |
| Evaluation | `s_held_mask` and `s_held_data` on each observed grid. Track A also uses `reference_x`, `reference_valid`, `reflectance_range` and `resolution_ratio`. |

Affines are north-up 2 × 3 pixel-centre maps in metres. The fine MSI and output grids coincide. Physical vectors give rightward displacement, downward displacement and Gaussian PSF width in metres. Each row of `theta_bounds_m` holds a lower and upper bound. Preserve the bounds used to prepare the masks. They determine which sensor footprints fit inside the window. For example, the Groningen Track B reconstruction uses `[[-40, 40], [-40, 40], [1, 40]]`.

GUARD is a subset of FIT. The loader derives UPDATE as FIT minus GUARD. Store only the listed observation fields in inference inputs. Keep training targets, derived UPDATE masks and HELD arrays out of these files. UPDATE conditions the prior, GUARD selects the physical state, and FIT supplies the final reconstruction. HELD must be disjoint from FIT.

## Train the priors

```sh
python train.py --mode A4 --manifest data/manifest_A.json --output weights/A4.pt
python train.py --mode A8 --manifest data/manifest_A.json --output weights/A8.pt
```

Paths resolve relative to the manifest's optional `data_root`, which defaults to the manifest directory. The schema string below matches the data loader. A minimal entry looks like this.

```json
{
  "schema": "cape-native-v1",
  "samples": [
    {
      "id": "nevada_train", "site": "Nevada", "scene_id": "nevada",
      "track": "A", "split": "train",
      "case": "A/nevada_train.npz",
      "calibration": "A/nevada_calibration.npz",
      "evaluation": "A/nevada_targets.npz"
    }
  ]
}
```

Use separate training cases with `train_reference_x` and `train_truth_theta_m`. A4 reads the training footprint `reference_valid` from the evaluation file. A8 uses the central 48 × 48 region of a 96 × 96 window.

Training visits each Track A training entry once per epoch, in manifest order. The paper used one entry each for Nevada, Groningen and Tyrol, in that order. A4 runs for 752 epochs (2,256 updates). A8 keeps the network and Adam state across 24 initial and 240 further epochs (72 + 720 updates). The `--epochs` option sets the total. Track B reuses the corresponding prior.

## Code guide

- [Spectral–spatial adaptive conditioning (SSAC)](capr_fuse/potential.py) learns a convex image potential from [sensor descriptors](capr_fuse/support.py).
- [Inference](capr_fuse/inference.py) solves the physical candidates and computes [implicit derivatives](capr_fuse/response.py) with respect to displacement and blur.
- [Reconstruction](capr_fuse/reconstruction.py) selects a physical state, combines [signed responses](capr_fuse/pacm.py) and applies [four-band or dual-grid refinement](capr_fuse/refinement.py).
- [Evaluation](capr_fuse/evaluation.py) scores saved predictions against separate targets.
