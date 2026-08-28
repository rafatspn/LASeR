"""Run the actual OpenTuner package against a LASeR application config."""

from __future__ import annotations

import argparse
import sys

from baselines.common import add_common_arguments, run_cli
from baselines.opentuner_baseline import run_opentuner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = add_common_arguments(
        argparse.ArgumentParser(
            prog="python -m baselines.run_opentuner",
            description="OpenTuner ensemble baseline using LASeR live evaluation.",
        )
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_cli(parse_args(argv), "opentuner", run_opentuner)


if __name__ == "__main__":
    sys.exit(main())
