"""Run the BLISS algorithm on a LASeR application config."""

from __future__ import annotations

import argparse
import sys

from baselines.bliss_baseline import run_bliss
from baselines.common import add_common_arguments, run_cli


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = add_common_arguments(
        argparse.ArgumentParser(
            prog="python -m baselines.run_bliss",
            description="BLISS GP-pool baseline using LASeR live evaluation.",
        )
    )
    parser.add_argument(
        "--n-init", type=int, default=1, metavar="N",
        help="Initial random measurements before the 12-model bootstrap (default: 1).",
    )
    parser.add_argument(
        "--acquisition-fraction", type=float, default=0.5, metavar="FRACTION",
        help="Fraction of the full space sampled per acquisition (paper default: 0.5).",
    )
    parser.add_argument(
        "--candidates", type=int, default=None, metavar="N",
        help="Optional candidate cap for testing; omitted uses the paper's 50%% sample.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_cli(parse_args(argv), "bliss", run_bliss)


if __name__ == "__main__":
    sys.exit(main())
