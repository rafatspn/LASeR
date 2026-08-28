"""OpenTuner ensemble-search adapter using LASeR's evaluator."""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from typing import Any

from baselines.common import (
    LOGGER,
    Evaluator,
    SearchState,
    encoded_domains,
    parameter_domains,
)


def run_opentuner(
    args: argparse.Namespace,
    app_config: dict[str, Any],
    evaluator: Evaluator,
) -> SearchState:
    try:
        import opentuner
        from opentuner import Result
        from opentuner.measurement import MeasurementInterface
        from opentuner.search.manipulator import ConfigurationManipulator, EnumParameter
    except ImportError as error:
        raise ImportError(
            "OpenTuner is required; install the LASeR baseline requirements"
        ) from error

    domains, reverse = encoded_domains(parameter_domains(app_config))
    state = SearchState(evaluator, args.budget)

    class LaserMeasurementInterface(MeasurementInterface):
        def manipulator(self):
            manipulator = ConfigurationManipulator()
            for name, values in domains.items():
                manipulator.add_parameter(EnumParameter(name, values))
            return manipulator

        def run(self, desired_result, _input, _limit):
            if state.exhausted:
                return Result(time=1e30)
            encoded = desired_result.configuration.data
            parameters = {
                name: reverse[name].get(str(value), value)
                for name, value in encoded.items()
            }
            evaluation = state.evaluate(parameters)
            objective = evaluation.runtime_seconds
            if evaluation.status == "success" and not objective and evaluation.speedup > 0:
                objective = 1.0 / evaluation.speedup
            if evaluation.status != "success" or not objective:
                objective = 1e30
            return Result(time=float(objective))

        def save_final_config(self, _configuration):
            return None

    for logger_name in (
        "opentuner",
        "opentuner.search",
        "opentuner.measurement",
        "opentuner.search.bandittechniques",
        "opentuner.search.metatechniques",
    ):
        logging.getLogger(logger_name).setLevel(logging.ERROR)

    with tempfile.TemporaryDirectory(prefix="laser-opentuner-") as temporary_dir:
        parser = argparse.ArgumentParser(parents=opentuner.argparsers(), add_help=False)
        opentuner_args = parser.parse_args(
            [
                "--test-limit", str(args.budget),
                "--no-dups",
                "--database", f"sqlite:///{os.path.join(temporary_dir, 'opentuner.db')}",
            ]
        )
        try:
            LaserMeasurementInterface.main(opentuner_args)
        except SystemExit:
            pass
        except Exception as error:
            LOGGER.warning("OpenTuner stopped early; preserving partial results: %s", error)
    return state
