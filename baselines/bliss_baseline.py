"""BLISS as published by Basu Roy et al. at PLDI 2021.

This adapts the authors' ``setup/main.py`` evaluation loop to LASeR while
preserving its model pool, acquisition functions, maturity delay, lookahead,
and post-maturity throttling. The separate portability-aid pruning in
``setup/main_portable.py`` is intentionally not enabled: it requires a set of
measurements collected on a previous architecture, which LASeR does not have.

Paper: https://doi.org/10.1145/3453483.3454109
Code:  https://github.com/rohanbasuroy/BLISS/blob/master/setup/main.py
"""

from __future__ import annotations

import argparse
import math
import random
import statistics
import warnings
from typing import Any

from baselines.common import (
    LOGGER,
    Evaluation,
    Evaluator,
    SearchState,
    parameter_domains,
    satisfies_constraints,
)


PERCENTAGE_SAMPLED_BY_ACQUISITION = 0.5
DELAY_MIN = 20
DELAY_MAX = 50
DELAY_WINDOW = 4
LOOKAHEAD_MAX = 10
LOOKAHEAD_WINDOW = 4
THROTTLING_TIMES = 2.5
NUMBER_OF_MODELS = 12


def _build_models() -> list[tuple[Any, str]]:
    try:
        from sklearn.gaussian_process import kernels
        from skopt.learning import GaussianProcessRegressor
    except ImportError as error:
        raise ImportError(
            "BLISS requires numpy, scipy, scikit-learn, and scikit-optimize; "
            "install the LASeR baseline requirements"
        ) from error

    kernel_pool = [
        kernels.DotProduct() + kernels.WhiteKernel(),
        kernels.Matern(length_scale=1.0, nu=1.5),
        kernels.RBF(length_scale=1.0),
        kernels.RationalQuadratic(length_scale=1.0),
    ]
    return [
        (GaussianProcessRegressor(kernel=kernel), acquisition)
        for acquisition in ("ei", "pi", "ucb")
        for kernel in kernel_pool
    ]


class BlissSearch:
    """Paper/repository BLISS loop over LASeR's discrete parameter space."""

    def __init__(
        self,
        app_config: dict[str, Any],
        evaluator: Evaluator,
        budget: int,
        seed: int,
        n_initial: int = 1,
        acquisition_fraction: float = PERCENTAGE_SAMPLED_BY_ACQUISITION,
        candidate_cap: int | None = None,
    ) -> None:
        if n_initial < 1:
            raise ValueError("BLISS requires at least one initial sample")
        if not 0 < acquisition_fraction <= 1:
            raise ValueError("acquisition fraction must be in (0, 1]")
        if candidate_cap is not None and candidate_cap < 1:
            raise ValueError("candidate cap must be at least one")

        self.app_config = app_config
        self.state = SearchState(evaluator, budget)
        self.rng = random.Random(seed)
        self.domains = parameter_domains(app_config)
        self.names = list(self.domains)
        self.domain_values = list(self.domains.values())
        self.radices = [len(values) for values in self.domain_values]
        self.total_space = math.prod(self.radices)
        self.n_initial = n_initial
        self.acquisition_fraction = acquisition_fraction
        self.candidate_cap = candidate_cap

        self.models = _build_models()
        self.model_samples: list[list[float]] = [
            [] for _ in range(NUMBER_OF_MODELS)
        ]
        self.model_selection: list[int] = []
        self.model_history: list[int] = []
        self.training_configs: list[dict[str, Any]] = []
        self.training_vectors: list[list[float]] = []
        self.training_objectives: list[float] = []
        self.training_indices: set[int] = set()
        self.predicted_points = 0
        self.lookahead_values: list[int] = []
        self.delay_values: list[int] = []
        self.delay_error_samples: list[int] = []
        self.delay = 9999
        self.lookahead_counter = 0

    def _decode_index(self, flat_index: int) -> tuple[dict[str, Any], list[float]]:
        coordinates = [0] * len(self.radices)
        remainder = flat_index
        for index in range(len(self.radices) - 1, -1, -1):
            remainder, coordinates[index] = divmod(remainder, self.radices[index])
        config = {
            name: self.domain_values[index][coordinates[index]]
            for index, name in enumerate(self.names)
        }
        return config, [float(value) for value in coordinates]

    def _candidate_indices(self) -> list[int]:
        if len(self.training_indices) >= self.total_space:
            return []
        draws = max(1, int(self.acquisition_fraction * self.total_space))
        if self.candidate_cap is not None:
            draws = min(draws, self.candidate_cap)

        # The published driver samples with replacement and only excludes
        # points already present in XX. Preserve that behavior, including
        # duplicate candidates within one acquisition batch.
        selected: list[int] = []
        for _ in range(draws):
            flat_index = self.rng.randrange(self.total_space)
            if flat_index in self.training_indices:
                continue
            config, _ = self._decode_index(flat_index)
            if satisfies_constraints(config, self.app_config):
                selected.append(flat_index)
        return selected

    def _random_feasible(self) -> int | None:
        attempts = 0
        max_attempts = max(1000, min(self.total_space * 2, 100_000))
        while attempts < max_attempts:
            attempts += 1
            flat_index = self.rng.randrange(self.total_space)
            if flat_index in self.training_indices:
                continue
            config, _ = self._decode_index(flat_index)
            if satisfies_constraints(config, self.app_config):
                return flat_index
        return None

    @staticmethod
    def _surrogate(model: Any, points: Any) -> tuple[Any, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.predict(points, return_std=True)

    def _acquisition_scores(
        self,
        model: Any,
        acquisition: str,
        candidates: Any,
    ) -> Any:
        import numpy as np
        from scipy.stats import norm

        observed_mean, _ = self._surrogate(model, self.training_vectors)
        mean, std = self._surrogate(model, candidates)
        best = max(observed_mean)
        if acquisition == "ei":
            z_score = (mean - best) / (std + 1e-9)
            return (mean - best) * norm.cdf(z_score) + std * norm.pdf(z_score)
        if acquisition == "pi":
            return norm.cdf((mean - best) / (std + 1e-9))

        dimensions = len(self.names)
        time_step = max(len(self.state.history), 1)
        kappa = np.sqrt(
            2.0
            * np.log(
                (time_step ** (dimensions / 2.0 + 2))
                * (np.pi**2)
                / 0.3
            )
        )
        return mean + kappa * (std + 1e-9)

    def _propose(
        self, model_index: int
    ) -> tuple[int, dict[str, Any], list[float]] | None:
        import numpy as np

        candidate_indices = self._candidate_indices()
        if not candidate_indices:
            return None
        candidates = [self._decode_index(index) for index in candidate_indices]
        vectors = np.asarray([item[1] for item in candidates], dtype=float)
        model, acquisition = self.models[model_index]
        scores = self._acquisition_scores(model, acquisition, vectors)
        chosen_position = int(np.argmax(scores))
        config, vector = candidates[chosen_position]
        return candidate_indices[chosen_position], config, vector

    def _fit(self, model_index: int) -> None:
        import numpy as np

        model, _ = self.models[model_index]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(
                np.asarray(self.training_vectors, dtype=float),
                np.asarray(self.training_objectives, dtype=float),
            )

    @staticmethod
    def _objective(evaluation: Evaluation) -> tuple[float, float]:
        if evaluation.runtime_seconds and evaluation.runtime_seconds > 0:
            runtime = float(evaluation.runtime_seconds)
        elif evaluation.speedup > 0:
            runtime = 1.0 / evaluation.speedup
        else:
            runtime = 1e30
        return -runtime, runtime

    def _evaluation_timeout(self) -> float | None:
        if len(self.state.history) <= self.delay:
            return None
        successful_runtimes = [
            item.runtime_seconds
            for item in self.state.history
            if item.runtime_seconds and item.runtime_seconds > 0
        ]
        if not successful_runtimes:
            return None
        return THROTTLING_TIMES * min(successful_runtimes)

    def _measure(
        self,
        flat_index: int,
        config: dict[str, Any],
        vector: list[float],
    ) -> tuple[float, float, Evaluation]:
        evaluation = self.state.evaluate(
            config,
            timeout_seconds=self._evaluation_timeout(),
        )
        objective, runtime = self._objective(evaluation)
        self.training_indices.add(flat_index)
        self.training_configs.append(config)
        self.training_vectors.append(vector)
        self.training_objectives.append(objective)
        return objective, runtime, evaluation

    def _predict(self, model_index: int) -> bool:
        proposal = self._propose(model_index)
        if proposal is None:
            return False
        flat_index, config, vector = proposal
        estimate, _ = self._surrogate(self.models[model_index][0], [vector])
        self.training_indices.add(flat_index)
        self.training_configs.append(config)
        self.training_vectors.append(vector)
        self.training_objectives.append(float(estimate[0]))
        self._fit(model_index)
        self.predicted_points += 1
        return True

    def _lookahead_calibration(self, model_index: int) -> int:
        if len(self.state.history) < self.delay:
            return 0
        values: list[int] = []
        for _ in range(LOOKAHEAD_WINDOW):
            if self.state.exhausted:
                break
            proposal = self._propose(model_index)
            if proposal is None:
                break
            flat_index, config, vector = proposal
            estimate, _ = self._surrogate(self.models[model_index][0], [vector])
            actual, _, _ = self._measure(flat_index, config, vector)
            self._fit(model_index)
            error = abs(abs(float(estimate[0])) - abs(actual))
            if abs(actual) > 0 and error < abs(actual):
                values.append(int((1.0 - error / abs(actual)) * LOOKAHEAD_MAX))
            else:
                values.append(0)
        lookahead = int(statistics.mean(values)) if values else 0
        self.lookahead_values.append(lookahead)
        return lookahead

    def _update_delay(self, estimate: float, actual: float) -> None:
        evaluations = len(self.state.history)
        if DELAY_MIN - DELAY_WINDOW <= evaluations < DELAY_MIN:
            error = abs(abs(estimate) - abs(actual))
            if abs(actual) > 0 and error < abs(actual):
                self.delay_error_samples.append(
                    int((error / abs(actual)) * (DELAY_MAX - DELAY_MIN))
                )
            else:
                self.delay_error_samples.append(DELAY_MAX)
        if evaluations == DELAY_MIN and self.delay_error_samples:
            self.delay = DELAY_MIN + int(statistics.mean(self.delay_error_samples))
            self.delay_values.append(self.delay)
            LOGGER.info("BLISS maturity delay selected: %d evaluations", self.delay)

    def run(self) -> SearchState:
        initial_count = min(self.n_initial, self.state.budget)
        for _ in range(initial_count):
            flat_index = self._random_feasible()
            if flat_index is None:
                break
            config, vector = self._decode_index(flat_index)
            self._measure(flat_index, config, vector)

        if not self.training_vectors:
            raise RuntimeError("BLISS could not find a feasible initial configuration")
        for model_index in range(NUMBER_OF_MODELS):
            self._fit(model_index)

        # Repository phase 1: every model gets one measured acquisition.
        for model_index in range(NUMBER_OF_MODELS):
            if self.state.exhausted:
                break
            proposal = self._propose(model_index)
            if proposal is None:
                break
            flat_index, config, vector = proposal
            estimate, _ = self._surrogate(self.models[model_index][0], [vector])
            actual, runtime, _ = self._measure(flat_index, config, vector)
            self.model_samples[model_index].append(runtime)
            self._fit(model_index)
            self.model_selection.append(model_index)
            self.model_history.append(model_index + 1)
            self._update_delay(float(estimate[0]), actual)

        while not self.state.exhausted and self.model_selection:
            model_index = self.rng.choice(self.model_selection)
            if self.lookahead_counter > 0:
                if not self._predict(model_index):
                    break
                self.lookahead_counter -= 1
                continue

            proposal = self._propose(model_index)
            if proposal is None:
                break
            flat_index, config, vector = proposal
            estimate, _ = self._surrogate(self.models[model_index][0], [vector])
            actual, runtime, _ = self._measure(flat_index, config, vector)
            self.model_samples[model_index].append(runtime)
            self._fit(model_index)

            best_model = min(
                range(NUMBER_OF_MODELS),
                key=lambda index: min(self.model_samples[index])
                if self.model_samples[index]
                else float("inf"),
            )
            self.model_selection.append(best_model)
            self.model_history.append(model_index + 1)
            self._update_delay(float(estimate[0]), actual)
            self.lookahead_counter = self._lookahead_calibration(model_index)

        self.state.algorithm_metadata = {
            "implementation": "BLISS PLDI 2021 setup/main.py",
            "objective": "negative_execution_time",
            "model_count": NUMBER_OF_MODELS,
            "initial_random_samples": self.n_initial,
            "acquisition_sample_fraction": self.acquisition_fraction,
            "candidate_cap": self.candidate_cap,
            "maturity_delay": self.delay_values[-1] if self.delay_values else None,
            "delay_history": self.delay_values,
            "lookahead_history": self.lookahead_values,
            "surrogate_only_points": self.predicted_points,
            "selected_model_history": self.model_history,
            "training_points": len(self.training_vectors),
            "physical_evaluations": len(self.state.history),
            "portability_pruning": False,
        }
        return self.state


def run_bliss(
    args: argparse.Namespace,
    app_config: dict[str, Any],
    evaluator: Evaluator,
) -> SearchState:
    return BlissSearch(
        app_config=app_config,
        evaluator=evaluator,
        budget=args.budget,
        seed=args.seed,
        n_initial=getattr(args, "n_init", 1),
        acquisition_fraction=getattr(args, "acquisition_fraction", 0.5),
        candidate_cap=getattr(args, "candidates", None),
    ).run()
