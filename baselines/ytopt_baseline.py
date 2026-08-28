"""ytopt AMBS adapter using the search space and evaluator from LASeR."""

from __future__ import annotations

import argparse
import logging
import warnings
from sys import float_info
from typing import Any

from baselines.common import (
    LOGGER,
    NONE_SENTINEL,
    Evaluator,
    SearchState,
    encoded_domains,
    parameter_domains,
)


class YtoptSpace:
    """Compatibility wrapper for ytopt 0.7 with current scikit-optimize."""

    def __init__(self, dimensions: list[Any], order: list[str]) -> None:
        self.dimensions = dimensions
        self.order = order

    def to_dict(self, point: list[Any]) -> dict[str, Any]:
        return {name: point[index] for index, name in enumerate(self.order)}


def patch_ytopt_compatibility() -> None:
    from ytopt.search.optimizer.optimizer import Optimizer, SkOptimizer

    if not hasattr(SkOptimizer, "ask_default"):
        SkOptimizer.ask_default = lambda self: None

    if getattr(Optimizer.ask, "_laser_single_point_fix", False):
        return

    def ask(self, n_points=None, batch_size=20):
        if n_points is None:
            return self._ask()

        def batches():
            batch = []
            for _ in range(n_points):
                batch.append(self._ask())
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch

        return batches()

    ask._laser_single_point_fix = True
    Optimizer.ask = ask


def build_space(
    app_config: dict[str, Any], seed: int
) -> tuple[Any, list[str], dict[str, dict[str, Any]]]:
    try:
        import ConfigSpace as CS
        import ConfigSpace.hyperparameters as CSH
        from skopt.space import Categorical
    except ImportError as error:
        raise ImportError(
            "ytopt requires ConfigSpace and scikit-optimize; install the LASeR "
            "baseline requirements"
        ) from error

    encoded, reverse = encoded_domains(parameter_domains(app_config))
    order = list(encoded)
    dimensions = [Categorical(encoded[name], name=name) for name in order]

    # Construct ytopt's native ConfigSpace as a validation of the same domain.
    config_space = CS.ConfigurationSpace(seed=seed)
    hyperparameters = []
    for name in order:
        values = encoded[name]
        numeric_values = [value for value in values if value != NONE_SENTINEL]
        try:
            numeric = [float(value) for value in numeric_values]
            is_numeric = bool(numeric) and len(numeric) == len(numeric_values)
        except ValueError:
            is_numeric = False
        if is_numeric and NONE_SENTINEL not in values:
            sequence = [int(value) if float(value).is_integer() else float(value) for value in numeric]
            hyperparameters.append(CSH.OrdinalHyperparameter(name, sequence=sequence))
        else:
            hyperparameters.append(CSH.CategoricalHyperparameter(name, choices=values))
    if hyperparameters:
        config_space.add(hyperparameters)
    return YtoptSpace(dimensions, order), order, reverse


def run_ytopt(
    args: argparse.Namespace,
    app_config: dict[str, Any],
    evaluator: Evaluator,
) -> SearchState:
    try:
        from ytopt.search.ambs import Optimizer
    except ImportError as error:
        raise ImportError(
            "ytopt is required; install the LASeR baseline requirements"
        ) from error

    patch_ytopt_compatibility()
    for logger_name in ("ytopt", "ytopt.search", "ytopt.search.hps"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    space, order, reverse = build_space(app_config, args.seed)
    state = SearchState(evaluator, args.budget)
    n_initial = min(args.n_initial, args.budget)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optimizer = Optimizer(
            num_workers=1,
            space=space,
            learner=args.learner,
            acq_func="gp_hedge",
            liar_strategy="cl_max",
            set_KAPPA=1.96,
            set_SEED=args.seed,
            set_NI=n_initial,
        )

    def evaluate(point: dict[str, Any]) -> float:
        decoded = {
            name: reverse[name].get(str(point[name]), point[name])
            for name in order
        }
        evaluation = state.evaluate(decoded)
        return -evaluation.speedup if evaluation.status == "success" else float_info.max

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        initial_points = optimizer.ask_initial(n_points=n_initial)
    for point in initial_points:
        if state.exhausted:
            break
        objective = evaluate(point)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                optimizer.tell([(point, objective)])
        except Exception as error:
            LOGGER.debug("ytopt rejected an initial observation: %s", error)

    while not state.exhausted:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                point = optimizer.ask()
        except Exception as error:
            LOGGER.warning("ytopt stopped while proposing a configuration: %s", error)
            break
        if point is None:
            break
        if not isinstance(point, dict):
            points = list(point)
            if not points:
                break
            point = points[0]
        objective = evaluate(point)
        if state.exhausted:
            break
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                optimizer.tell([(point, objective)])
        except Exception as error:
            LOGGER.debug("ytopt rejected an observation: %s", error)
    return state
