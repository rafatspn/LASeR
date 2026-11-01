"""Run the actual GPTune (single-task MLA, lite mode) on a LASeR application."""

from __future__ import annotations

import argparse
import sys

from baselines.common import add_common_arguments, run_cli
from baselines.gptune_baseline import run_gptune


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = add_common_arguments(
        argparse.ArgumentParser(
            prog="python -m baselines.run_gptune",
            description="GPTune single-task baseline using LASeR live evaluation.",
        )
    )
    parser.add_argument(
        "--n-initial", type=int, default=10, metavar="N",
        help="Initial LHS-MDU samples before GP-guided search (GPTune NS1).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_cli(parse_args(argv), "gptune", run_gptune)


if __name__ == "__main__":
    sys.exit(main())
