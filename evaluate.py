"""Evaluate a CAPR-Fuse prediction against separate scoring targets."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("A4", "A8", "B4", "B8"), required=True)
    parser.add_argument(
        "--input", type=Path, required=True, help="Observation NPZ used for reconstruction"
    )
    parser.add_argument(
        "--calibration", type=Path, required=True, help="Independent calibration NPZ"
    )
    parser.add_argument(
        "--prediction", type=Path, required=True, help="Saved reconstruction NPZ"
    )
    parser.add_argument(
        "--evaluation", type=Path, required=True, help="HELD data and Track A reference NPZ"
    )
    parser.add_argument("--output", type=Path, help="JSON report path (default: stdout)")
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    from capr_fuse.evaluation import evaluate

    evaluate(
        args.mode, args.input, args.calibration, args.prediction, args.evaluation, args.output
    )


if __name__ == "__main__":
    main()
