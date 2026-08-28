"""Run the actual ytopt AMBS implementation on a LASeR application."""

from __future__ import annotations

import argparse
import sys

from baselines.common import add_common_arguments, run_cli
from baselines.ytopt_baseline import run_ytopt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = add_common_arguments(
        argparse.ArgumentParser(
            prog="python -m baselines.run_ytopt",
            description="ytopt AMBS baseline using LASeR live evaluation.",
        )
    )
    parser.add_argument(
        "--learner", default="RF", choices=["RF", "ET", "GBRT", "DUMMY", "GP"]
    )
    parser.add_argument("--n-initial", type=int, default=10, metavar="N")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_cli(parse_args(argv), "ytopt", run_ytopt)


if __name__ == "__main__":
    sys.exit(main())
