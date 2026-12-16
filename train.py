"""Train the four- or eight-band SSAC prior on controlled observations."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("A4", "A8"), required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="Track A manifest")
    parser.add_argument("--output", type=Path, required=True, help="Checkpoint file (.pt)")
    parser.add_argument("--device", default="cuda", help="PyTorch device")
    parser.add_argument(
        "--epochs",
        type=int,
        help="Total epochs from initialization (default A4 752, A8 24 + 240)",
    )
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    from capr_fuse.training import train

    train(**vars(args))


if __name__ == "__main__":
    main()
