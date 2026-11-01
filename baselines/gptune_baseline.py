"""GPTune adapter using the search space and evaluator from LASeR.

GPTune is a multitask Bayesian optimizer (MLA).  Each LASeR application is
tuned independently, so it runs here as a single task: the task (input) space
has one fixed dummy dimension and ``MLA`` is called with ``NI=1``.

GPTune runs in lite mode (GPy LCM model, no MPI/ScaLAPACK) from its own
virtual environment, because its pinned dependencies (ConfigSpace<=0.6,
GPTune's scikit-optimize fork) conflict with ytopt in ``tuner_env``.
"""

from __future__ import annotations

import argparse
import logging
import os
import warnings
from typing import Any

from baselines.common import (
    LOGGER,
    Evaluator,
    SearchState,
    encoded_domains,
    parameter_domains,
)

# Fixed value of the single dummy task dimension.
_TASK_VALUE = 0.5


def _is_numeric_domain(values: list[Any]) -> bool:
    return bool(values) and all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in values
    )


def build_space(app_config: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    """Return GPTune parameter dimensions and a decoder back to LASeR values.

    Numeric domains become an ordered integer index so the GP keeps their
    ordering; other domains become one-hot categoricals.
    """
    from autotune.space import Integer
    from GPTune.data import Categoricalnorm

    domains = parameter_domains(app_config)
    encoded, reverse = encoded_domains(domains)
    dimensions: list[Any] = []
    decoders: dict[str, Any] = {}
    for name, values in domains.items():
        if _is_numeric_domain(values) and len(set(values)) > 1:
            ordered = sorted(set(values))
            dimensions.append(
                Integer(0, len(ordered) - 1, transform="normalize", name=name)
            )
            decoders[name] = lambda index, ordered=ordered: ordered[int(index)]
        else:
            choices = encoded[name]
            if len(choices) == 1:
                # GPTune cannot model a one-value categorical; pin it instead.
                decoders[name] = lambda _value, only=reverse[name][choices[0]]: only
                continue
            dimensions.append(Categoricalnorm(choices, transform="onehot", name=name))
            decoders[name] = lambda value, mapping=reverse[name]: mapping.get(
                str(value), value
            )
    return dimensions, decoders


def run_gptune(
    args: argparse.Namespace,
    app_config: dict[str, Any],
    evaluator: Evaluator,
) -> SearchState:
    os.environ.setdefault("GPTUNE_LITE_MODE", "1")
    try:
        from autotune.problem import TuningProblem
        from autotune.space import Real, Space
        from GPTune.computer import Computer
        from GPTune.data import Data
        from GPTune.gptune import GPTune
        from GPTune.options import Options
    except ImportError as error:
        raise ImportError(
            "GPTune is required; run this baseline from gptune_env "
            "(see scripts/setup_gptune_env.sh)"
        ) from error

    for logger_name in ("GP", "paramz", "matplotlib"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    state = SearchState(evaluator, args.budget)
    dimensions, decoders = build_space(app_config)
    names = list(decoders)

    def objectives(point: dict[str, Any]) -> list[float]:
        if state.exhausted:
            raise RuntimeError("evaluation budget exhausted")
        decoded = {
            name: decoders[name](point.get(name)) for name in names
        }
        evaluation = state.evaluate(decoded)
        # GPTune minimizes; failures score as zero speedup (worst finite value).
        speedup = evaluation.speedup if evaluation.status == "success" else 0.0
        return [-float(speedup)]

    problem = TuningProblem(
        Space([Real(0.0, 1.0, transform="normalize", name="task")]),
        Space(dimensions),
        Space([Real(float("-Inf"), float("Inf"), name="neg_speedup")]),
        objectives,
        {},
        None,
    )
    computer = Computer(nodes=1, cores=1, hosts=None)
    options = Options()
    options["lite_mode"] = True
    options["model_class"] = "Model_GPy_LCM"
    options["model_restarts"] = 1
    options["sample_class"] = "SampleLHSMDU"
    options["sample_random_seed"] = args.seed
    options["model_random_seed"] = args.seed
    options["search_random_seed"] = args.seed
    options["search_af"] = "EI"
    options["verbose"] = False
    options.validate(computer=computer)

    n_initial = min(max(args.n_initial, 1), args.budget)
    tuner = GPTune(
        problem,
        computer=computer,
        data=Data(problem),
        historydb=False,
        options=options,
        driverabspath=os.path.abspath(__file__),
    )
    state.algorithm_metadata = {
        "mode": "single_task_MLA_lite",
        "model_class": options["model_class"],
        "n_initial": n_initial,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tuner.MLA(NS=args.budget, NS1=n_initial, NI=1, Tgiven=[[_TASK_VALUE]])
        except Exception as error:
            if not state.history:
                raise RuntimeError(f"GPTune failed: {error}") from error
            LOGGER.warning(
                "GPTune stopped after %d evaluations: %s", len(state.history), error
            )
    return state
