"""Reconstruct a single CAPR-Fuse window from calibrated native observations."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("A4", "A8", "B4", "B8"))
    parser.add_argument("--site", required=True, choices=("Nevada", "Groningen", "Tyrol"))
    parser.add_argument(
        "--input", dest="input_path", type=Path, required=True, help="Observation-only NPZ"
    )
    parser.add_argument("--calibration", dest="calibration_path", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Matching SSAC state dictionaries"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New reconstruction file (.npz)"
    )
    parser.add_argument("--device", default="cuda", help="PyTorch device for the SSAC solves")
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    from capr_fuse.inference import infer

    infer(**vars(args))


if __name__ == "__main__":
    main()
