"""Configuration-generation agent for LASeR.

This module mirrors SAGA's cold-start configuration proposal procedure while
feeding the model LASeR's richer per-parameter analysis, cross-parameter
synthesis, and guardrail snapshot. The agent currently has one responsibility:
return a diverse, validated batch of initial configurations.  It now also
supports the paper's informed phase, where empirical trend analysis and the
complete evaluation history guide each subsequent batch.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import os
import re
import time
from typing import Any

from analysis import AnalysisLLMClient, OpenRouterClient
from logging_utils import LOGGER_NAME
from trend_analysis_agent import TrendAnalysisAgent


logger = logging.getLogger(LOGGER_NAME)

_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"
_PRIORITY_BASES = {
    "code_analysis_recommendation",
    "hardware_profile",
    "parameter_interaction",
    "boundary_test",
    "exploratory",
    "empirical_trend",
}


_SYSTEM_PROMPT = """\
You are the Tuning Agent for LASeR, an HPC autotuning system. This is cold
start: no configuration has been evaluated yet. Your current task is only to
generate the requested batch of initial configuration proposals.

Follow SAGA's cold-start procedure exactly:

1. HARD GUARDRAILS
   Hard guardrails are immutable legality/correctness boundaries. Never propose
   a configuration that violates one. Explicitly verify joint constraints such
   as products, divisibility, dependencies, hardware limits, and user rules.

2. SOFT GUARDRAILS
   Soft guardrails are mutable performance hints, not legality rules. Under the
   LASeR paper's cold-start policy they should normally be absent. If any are
   supplied, treat them only as an active search preference; never let one
   override a hard guardrail or declared parameter domain.

3. EXACT PARAMETER DOMAINS
   - For discrete/categorical/boolean parameters, use values exactly as listed.
     Never interpolate, change spelling/case, or substitute representations.
   - For ranges, remain within both bounds and honor step.
   - For divisibility parameters, use only in-range divisors of must_divide.
   - Every proposal must contain every declared parameter exactly once and no
     undeclared parameter.

4. STATIC RESPONSE PREDICTIONS
   - peaked: sample near the predicted peak and on both sides when possible.
   - monotonic_up/down: emphasize the beneficial legal boundary.
   - plateau_then_drop/step/complex: cover distinct plausible regimes.
   - flat/unknown: use a sensible default and vary less often.

5. PROMISING REGION AND COVERAGE
   Put most proposals near the synthesized promising region and follow its
   coverage priority. Include at least one legal proposal outside the predicted
   promising region to test the prediction whenever the domain permits.

6. PARAMETER RANKING AND INTERACTIONS
   Vary high-impact parameters across a wider portion of their domain. Hold
   low-impact parameters near a sensible default more often. Vary strongly
   interacting parameters jointly and respect their joint legality rules.

7. DIVERSITY AND BOUNDARY TEST
   All parameter combinations must be unique. Include at least one proposal
   with priority_basis="boundary_test" that pushes a highly ranked parameter to
   a legal extreme. A boundary test is still subject to every hard guardrail.

8. COLD-START LABELING
   Set exploitation_or_exploration="exploration" for every proposal. Ground
   reasoning and hypotheses in supplied evidence. Expected speedup ranges are
   predictions, not measured facts; keep them realistic and ensure min <= max.

Output ONLY a valid JSON array with exactly the requested number of objects:
[
  {
    "config_id": "<kernel>_LASeR_000_01",
    "parameters": {"every_parameter": "an exact legal value"},
    "reasoning": "evidence-grounded explanation",
    "hypothesis": "specific testable hypothesis",
    "exploitation_or_exploration": "exploration",
    "expected_speedup_range": {"min": 0.0, "max": 0.0},
    "search_region": "short descriptive label",
    "priority_basis": "code_analysis_recommendation | hardware_profile | parameter_interaction | boundary_test | exploratory"
  }
]
No markdown or preamble.
"""


_INFORMED_SYSTEM_PROMPT = """\
You are the Tuning Agent for LASeR, an HPC autotuning system. Successful
configurations have now been measured, and a dedicated Trend Analysis Agent
has returned an empirical verdict. Generate the next requested batch.

Priority order:
1. Obey every hard guardrail and exact declared parameter domain.
2. Never repeat a configuration in evaluation_history or within this batch.
3. Treat measured speedups and the trend-analysis verdict as empirical ground
   truth. Continue clear positive directions, focus around measured peaks or
   categorical winners, and vary confounded parameters jointly.
4. Soft guardrails are mutable search hints. Honor them during normal search,
   but do not mistake them for legality constraints.
5. Preserve diversity. Mix exploitation near the best measured region with
   targeted exploration that reduces uncertainty. Do not invent measurements.
6. Vary high-impact and interacting parameters jointly using the static
   analysis and synthesis only as secondary context. If static and empirical
   guidance conflict, prefer the empirical trend.

Output ONLY a valid JSON array with exactly the requested number of objects:
[
  {
    "config_id": "<kernel>_LASeR_001_01",
    "parameters": {"every_parameter": "an exact legal value"},
    "reasoning": "explanation grounded in measured evidence",
    "hypothesis": "specific testable hypothesis",
    "exploitation_or_exploration": "exploitation | exploration",
    "expected_speedup_range": {"min": 0.0, "max": 0.0},
    "search_region": "short descriptive label",
    "priority_basis": "code_analysis_recommendation | hardware_profile | parameter_interaction | boundary_test | exploratory | empirical_trend"
  }
]
No markdown or preamble.
"""


class TuningAgentError(RuntimeError):
    """Cold-start generation failure with accumulated usage information."""

    def __init__(self, message: str, total_tokens: int, attempts: int) -> None:
        super().__init__(message)
        self.total_tokens = total_tokens
        self.attempts = attempts


class TuningAgent:
    """Generate configurations and expose trend analysis as a feedback tool."""

    agent_name = "tuning_agent"

    def __init__(
        self,
        *,
        client: AnalysisLLMClient | None = None,
        model: str | None = None,
        api_base: str | None = None,
        batch_size: int = 10,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        timeout_seconds: float = 120,
        retries: int = 3,
        retry_base_seconds: float = 1.0,
        trend_agent: TrendAnalysisAgent | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.api_base = api_base
        self.batch_size = batch_size
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_base_seconds = retry_base_seconds
        self.trend_agent = trend_agent

    def run(
        self,
        *,
        app_config: dict[str, Any],
        hardware: dict[str, Any],
        analysis: dict[str, Any],
        synthesis: dict[str, Any],
        guardrails: dict[str, Any],
        compiler_report: str = "",
        perf_stat: str = "",
        baseline_runtime: float | None = None,
        code_sites: dict[str, Any] | None = None,
        source_code: dict[str, str] | None = None,
        search_space_size: int | None = None,
        iteration: int = 0,
        evaluation_history: list[dict[str, Any]] | None = None,
        trend_analysis: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a cold-start or empirically informed configuration batch."""
        history = evaluation_history or []
        if history:
            return generate_informed_configurations(
                app_config=app_config,
                hardware=hardware,
                analysis=analysis,
                synthesis=synthesis,
                guardrails=guardrails,
                evaluation_history=history,
                trend_analysis=trend_analysis or {},
                compiler_report=compiler_report,
                perf_stat=perf_stat,
                baseline_runtime=baseline_runtime,
                code_sites=code_sites,
                source_code=source_code,
                search_space_size=search_space_size,
                batch_size=self.batch_size,
                iteration=iteration,
                client=self.client,
                model=self.model,
                api_base=self.api_base,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout_seconds=self.timeout_seconds,
                retries=self.retries,
                retry_base_seconds=self.retry_base_seconds,
            )
        return generate_cold_start_configurations(
            app_config=app_config,
            hardware=hardware,
            analysis=analysis,
            synthesis=synthesis,
            guardrails=guardrails,
            compiler_report=compiler_report,
            perf_stat=perf_stat,
            baseline_runtime=baseline_runtime,
            code_sites=code_sites,
            source_code=source_code,
            search_space_size=search_space_size,
            batch_size=self.batch_size,
            iteration=iteration,
            client=self.client,
            model=self.model,
            api_base=self.api_base,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_seconds=self.timeout_seconds,
            retries=self.retries,
            retry_base_seconds=self.retry_base_seconds,
        )

    def analyze_trends(
        self,
        *,
        evaluation_history: list[dict[str, Any]],
        parameter_space: dict[str, Any],
        kernel_name: str,
        iteration: int,
    ) -> dict[str, Any]:
        """Invoke the trend-analysis tool used between tuning iterations."""
        agent = self.trend_agent or TrendAnalysisAgent(
            client=self.client,
            model=self.model,
            api_base=self.api_base,
            timeout_seconds=self.timeout_seconds,
            retries=self.retries,
            retry_base_seconds=self.retry_base_seconds,
        )
        return agent.run(
            evaluation_history=evaluation_history,
            parameter_space=parameter_space,
            kernel_name=kernel_name,
            iteration=iteration,
        )


def generate_cold_start_configurations(
    *,
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    analysis: dict[str, Any],
    synthesis: dict[str, Any],
    guardrails: dict[str, Any],
    compiler_report: str = "",
    perf_stat: str = "",
    baseline_runtime: float | None = None,
    code_sites: dict[str, Any] | None = None,
    source_code: dict[str, str] | None = None,
    search_space_size: int | None = None,
    batch_size: int = 10,
    iteration: int = 0,
    client: AnalysisLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    timeout_seconds: float = 120,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Generate and validate LASeR's initial configuration proposal batch."""
    kernel = _mapping(app_config.get("kernel"))
    parameter_space = _mapping(kernel.get("tuning_parameters"))
    kernel_name = str(kernel.get("name") or "unknown")
    requested_batch_size = max(int(batch_size), 1)
    total_space = (
        int(search_space_size)
        if isinstance(search_space_size, int) and search_space_size >= 0
        else _domain_product_size(parameter_space)
    )
    effective_batch_size = min(requested_batch_size, total_space)
    effective_model = (
        model
        or os.getenv("LASER_TUNING_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )

    if not parameter_space or effective_batch_size == 0:
        logger.warning("event=cold_start_generation_skipped reason=empty_search_space")
        return {
            "phase": "cold_start",
            "iteration": iteration,
            "configurations": [],
            "metadata": {
                "status": "skipped",
                "model": effective_model,
                "requested_batch_size": requested_batch_size,
                "effective_batch_size": 0,
                "total_tokens": 0,
                "attempts": 0,
                "elapsed_seconds": 0.0,
                "unverified_hard_guardrails": [],
            },
        }

    llm = client or OpenRouterClient(
        model_spec=effective_model,
        base_url=api_base,
        timeout_seconds=timeout_seconds,
    )
    prompt = _build_cold_start_prompt(
        app_config=app_config,
        hardware=hardware,
        analysis=analysis,
        synthesis=synthesis,
        guardrails=guardrails,
        compiler_report=compiler_report,
        perf_stat=perf_stat,
        baseline_runtime=baseline_runtime,
        code_sites=code_sites or {},
        source_code=source_code or {},
        search_space_size=total_space,
        batch_size=effective_batch_size,
        iteration=iteration,
    )
    current_prompt = prompt
    total_tokens = 0
    last_error: Exception | None = None
    attempt_limit = max(retries, 1)
    started = time.monotonic()

    logger.info(
        "event=cold_start_generation_started kernel=%s batch_size=%d model=%s",
        kernel_name,
        effective_batch_size,
        llm.model_spec,
    )

    for attempt in range(1, attempt_limit + 1):
        call_started = time.monotonic()
        try:
            response, tokens = llm.chat(
                prompt=current_prompt,
                system=_SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total_tokens += tokens
            raw_proposals = _extract_json_array(response)
            proposals, unverified = _normalize_and_validate_proposals(
                raw_proposals,
                kernel_name=kernel_name,
                parameter_space=parameter_space,
                hard_guardrails=_sequence(guardrails.get("hard_guardrails")),
                batch_size=effective_batch_size,
                iteration=iteration,
            )
            elapsed_seconds = time.monotonic() - started
            result = {
                "phase": "cold_start",
                "iteration": iteration,
                "configurations": proposals,
                "metadata": {
                    "status": "ok",
                    "model": llm.model_spec,
                    "requested_batch_size": requested_batch_size,
                    "effective_batch_size": effective_batch_size,
                    "total_tokens": total_tokens,
                    "attempts": attempt,
                    "elapsed_seconds": elapsed_seconds,
                    "unverified_hard_guardrails": unverified,
                },
            }
            logger.info(
                "event=cold_start_generation_completed kernel=%s "
                "configuration_count=%d attempts=%d total_tokens=%d "
                "elapsed_seconds=%.6f",
                kernel_name,
                len(proposals),
                attempt,
                total_tokens,
                elapsed_seconds,
            )
            return result
        except Exception as error:
            last_error = error
            logger.warning(
                "event=cold_start_generation_retry attempt=%d "
                "elapsed_seconds=%.6f error=%s",
                attempt,
                time.monotonic() - call_started,
                error,
            )
            current_prompt = (
                prompt
                + "\n\nYour previous response was invalid: "
                + str(error)
                + "\nReturn only a corrected JSON array with exactly "
                + str(effective_batch_size)
                + " unique, domain-valid, hard-guardrail-compliant proposals."
            )
            if attempt < attempt_limit:
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))

    raise TuningAgentError(
        f"cold-start generation failed after {attempt_limit} attempt(s): {last_error}",
        total_tokens=total_tokens,
        attempts=attempt_limit,
    ) from last_error


def generate_informed_configurations(
    *,
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    analysis: dict[str, Any],
    synthesis: dict[str, Any],
    guardrails: dict[str, Any],
    evaluation_history: list[dict[str, Any]],
    trend_analysis: dict[str, Any],
    compiler_report: str = "",
    perf_stat: str = "",
    baseline_runtime: float | None = None,
    code_sites: dict[str, Any] | None = None,
    source_code: dict[str, str] | None = None,
    search_space_size: int | None = None,
    batch_size: int = 10,
    iteration: int = 1,
    client: AnalysisLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    timeout_seconds: float = 120,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Generate a new batch using empirical trend feedback and full history."""
    kernel = _mapping(app_config.get("kernel"))
    parameter_space = _mapping(kernel.get("tuning_parameters"))
    kernel_name = str(kernel.get("name") or "unknown")
    requested_batch_size = max(int(batch_size), 1)
    total_space = (
        int(search_space_size)
        if isinstance(search_space_size, int) and search_space_size >= 0
        else _domain_product_size(parameter_space)
    )
    evaluated_signatures = {
        _configuration_signature(record.get("parameters"))
        for record in evaluation_history
        if isinstance(record, dict)
        and isinstance(record.get("parameters"), dict)
        and set(record["parameters"]) == set(parameter_space)
    }
    evaluated_signatures.discard("")
    remaining_space = max(total_space - len(evaluated_signatures), 0)
    effective_batch_size = min(requested_batch_size, remaining_space)
    effective_model = (
        model
        or os.getenv("LASER_TUNING_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )

    if not parameter_space or effective_batch_size == 0:
        logger.info(
            "event=informed_generation_skipped reason=search_space_exhausted "
            "evaluated=%d total=%d",
            len(evaluated_signatures),
            total_space,
        )
        return {
            "phase": "informed",
            "iteration": iteration,
            "configurations": [],
            "metadata": {
                "status": "exhausted" if parameter_space else "skipped",
                "model": effective_model,
                "requested_batch_size": requested_batch_size,
                "effective_batch_size": 0,
                "remaining_search_space": remaining_space,
                "total_tokens": 0,
                "attempts": 0,
                "elapsed_seconds": 0.0,
                "unverified_hard_guardrails": [],
            },
        }

    llm = client or OpenRouterClient(
        model_spec=effective_model,
        base_url=api_base,
        timeout_seconds=timeout_seconds,
    )
    prompt = _build_informed_prompt(
        app_config=app_config,
        hardware=hardware,
        analysis=analysis,
        synthesis=synthesis,
        guardrails=guardrails,
        evaluation_history=evaluation_history,
        trend_analysis=trend_analysis,
        compiler_report=compiler_report,
        perf_stat=perf_stat,
        baseline_runtime=baseline_runtime,
        code_sites=code_sites or {},
        source_code=source_code or {},
        search_space_size=total_space,
        remaining_search_space=remaining_space,
        batch_size=effective_batch_size,
        iteration=iteration,
    )
    current_prompt = prompt
    total_tokens = 0
    last_error: Exception | None = None
    attempt_limit = max(retries, 1)
    started = time.monotonic()

    logger.info(
        "event=informed_generation_started kernel=%s iteration=%d "
        "batch_size=%d history_size=%d model=%s",
        kernel_name,
        iteration,
        effective_batch_size,
        len(evaluation_history),
        llm.model_spec,
    )

    for attempt in range(1, attempt_limit + 1):
        try:
            response, tokens = llm.chat(
                prompt=current_prompt,
                system=_INFORMED_SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total_tokens += tokens
            raw_proposals = _extract_json_array(response)
            proposals, unverified = _normalize_and_validate_proposals(
                raw_proposals,
                kernel_name=kernel_name,
                parameter_space=parameter_space,
                hard_guardrails=_sequence(guardrails.get("hard_guardrails")),
                batch_size=effective_batch_size,
                iteration=iteration,
                phase="informed",
                evaluated_signatures=evaluated_signatures,
            )
            elapsed_seconds = time.monotonic() - started
            result = {
                "phase": "informed",
                "iteration": iteration,
                "configurations": proposals,
                "metadata": {
                    "status": "ok",
                    "model": llm.model_spec,
                    "requested_batch_size": requested_batch_size,
                    "effective_batch_size": effective_batch_size,
                    "remaining_search_space": remaining_space,
                    "total_tokens": total_tokens,
                    "attempts": attempt,
                    "elapsed_seconds": elapsed_seconds,
                    "unverified_hard_guardrails": unverified,
                },
            }
            logger.info(
                "event=informed_generation_completed kernel=%s iteration=%d "
                "configuration_count=%d attempts=%d total_tokens=%d",
                kernel_name,
                iteration,
                len(proposals),
                attempt,
                total_tokens,
            )
            return result
        except Exception as error:
            last_error = error
            logger.warning(
                "event=informed_generation_retry iteration=%d attempt=%d error=%s",
                iteration,
                attempt,
                error,
            )
            current_prompt = (
                prompt
                + "\n\nYour previous response was invalid: "
                + str(error)
                + "\nReturn only a corrected JSON array with exactly "
                + str(effective_batch_size)
                + " new, unique, legal proposals."
            )
            if attempt < attempt_limit:
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))

    raise TuningAgentError(
        f"informed generation failed after {attempt_limit} attempt(s): {last_error}",
        total_tokens=total_tokens,
        attempts=attempt_limit,
    ) from last_error


def _build_cold_start_prompt(
    *,
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    analysis: dict[str, Any],
    synthesis: dict[str, Any],
    guardrails: dict[str, Any],
    compiler_report: str,
    perf_stat: str,
    baseline_runtime: float | None,
    code_sites: dict[str, Any],
    source_code: dict[str, str],
    search_space_size: int,
    batch_size: int,
    iteration: int,
) -> str:
    kernel = _mapping(app_config.get("kernel"))
    code_site_summary = {
        name: {
            "extraction_method": value.get("extraction_method", "unknown"),
            "site_count": len(_sequence(value.get("sites"))),
            "total_lines": value.get("total_lines", 0),
        }
        for name, value in code_sites.items()
        if not name.startswith("_") and isinstance(value, dict)
    }
    context = {
        "kernel": {
            "name": kernel.get("name", "unknown"),
            "description": kernel.get("description", ""),
            "tuning": kernel.get("tuning", {}),
            "loop_info": kernel.get("loop_info", {}),
        },
        "iteration": iteration,
        "batch_size": batch_size,
        "search_space_size": search_space_size,
        "tuning_parameters": kernel.get("tuning_parameters", {}),
        "user_hard_constraints": kernel.get("user_hard_constraints") or [],
        "hard_guardrails": guardrails.get("hard_guardrails") or [],
        "soft_guardrails": guardrails.get("soft_guardrails") or [],
        "hardware": hardware,
        "compiler_report": compiler_report or "not available",
        "perf_stat": perf_stat or "not available",
        "baseline_runtime_seconds": baseline_runtime,
        "per_parameter_analysis": analysis,
        "cross_parameter_synthesis": synthesis,
        "code_site_summary": code_site_summary,
        "source_files": sorted(source_code),
    }
    return (
        "Generate the cold-start proposal batch using all of this LASeR context. "
        "The per-parameter analysis and synthesis are richer replacements for "
        "SAGA's code-analysis summary, response predictions, ranking, parameter "
        "interactions, and exploration-priority sections.\n\n"
        + json.dumps(context, indent=2, default=str)
    )


def _build_informed_prompt(
    *,
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    analysis: dict[str, Any],
    synthesis: dict[str, Any],
    guardrails: dict[str, Any],
    evaluation_history: list[dict[str, Any]],
    trend_analysis: dict[str, Any],
    compiler_report: str,
    perf_stat: str,
    baseline_runtime: float | None,
    code_sites: dict[str, Any],
    source_code: dict[str, str],
    search_space_size: int,
    remaining_search_space: int,
    batch_size: int,
    iteration: int,
) -> str:
    kernel = _mapping(app_config.get("kernel"))
    context = {
        "kernel": {
            "name": kernel.get("name", "unknown"),
            "description": kernel.get("description", ""),
            "tuning": kernel.get("tuning", {}),
        },
        "iteration": iteration,
        "batch_size": batch_size,
        "search_space_size": search_space_size,
        "remaining_search_space": remaining_search_space,
        "tuning_parameters": kernel.get("tuning_parameters", {}),
        "hard_guardrails": guardrails.get("hard_guardrails") or [],
        "soft_guardrails": guardrails.get("soft_guardrails") or [],
        "evaluation_history": evaluation_history,
        "trend_analysis_verdict": trend_analysis,
        "per_parameter_static_analysis": analysis,
        "cross_parameter_synthesis": synthesis,
        "hardware": hardware,
        "compiler_report": compiler_report or "not available",
        "perf_stat": perf_stat or "not available",
        "baseline_runtime_seconds": baseline_runtime,
        "code_site_parameters": sorted(
            name for name in code_sites if not name.startswith("_")
        ),
        "source_files": sorted(source_code),
    }
    return (
        "Generate the next informed proposal batch. The trend-analysis verdict "
        "is the direct message from the Trend Analysis Agent and must drive this "
        "iteration.\n\n"
        + json.dumps(context, indent=2, default=str)
    )


def _normalize_and_validate_proposals(
    raw_proposals: list[Any],
    *,
    kernel_name: str,
    parameter_space: dict[str, Any],
    hard_guardrails: list[Any],
    batch_size: int,
    iteration: int,
    phase: str = "cold_start",
    evaluated_signatures: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if len(raw_proposals) != batch_size:
        raise ValueError(
            f"expected exactly {batch_size} proposals, received {len(raw_proposals)}"
        )

    expected_parameters = set(parameter_space)
    seen: set[str] = set()
    normalized: list[dict[str, Any]] = []
    unverified_constraints: set[str] = set()
    prior_signatures = evaluated_signatures or set()

    for index, raw in enumerate(raw_proposals, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"proposal {index} must be a JSON object")
        parameters = _mapping(raw.get("parameters"))
        supplied_parameters = set(parameters)
        if supplied_parameters != expected_parameters:
            missing = sorted(expected_parameters - supplied_parameters)
            unknown = sorted(supplied_parameters - expected_parameters)
            raise ValueError(
                f"proposal {index} has incorrect parameter keys; "
                f"missing={missing}, unknown={unknown}"
            )

        ordered_parameters: dict[str, Any] = {}
        for name, specification in parameter_space.items():
            value = parameters[name]
            _validate_domain_value(name, value, _mapping(specification))
            ordered_parameters[name] = value

        signature = json.dumps(ordered_parameters, sort_keys=True, default=str)
        if signature in prior_signatures:
            raise ValueError(
                f"proposal {index} repeats a previously evaluated configuration"
            )
        if signature in seen:
            raise ValueError(f"proposal {index} duplicates another configuration")
        seen.add(signature)

        for raw_guardrail in hard_guardrails:
            guardrail = _mapping(raw_guardrail)
            constraint = str(guardrail.get("constraint") or "").strip()
            if not constraint:
                continue
            verdict = _evaluate_constraint(constraint, ordered_parameters)
            if verdict is False:
                guardrail_id = str(guardrail.get("id") or "unknown")
                raise ValueError(
                    f"proposal {index} violates hard guardrail "
                    f"{guardrail_id}: {constraint}"
                )
            if verdict is None:
                unverified_constraints.add(constraint)

        exploration = str(raw.get("exploitation_or_exploration") or "").lower()
        if phase == "cold_start" and exploration != "exploration":
            raise ValueError(
                f"proposal {index} must be labeled exploration at cold start"
            )
        if phase != "cold_start" and exploration not in {
            "exploitation",
            "exploration",
        }:
            raise ValueError(
                f"proposal {index} must be labeled exploitation or exploration"
            )
        priority_basis = str(raw.get("priority_basis") or "").strip()
        if priority_basis not in _PRIORITY_BASES:
            raise ValueError(
                f"proposal {index} has unsupported priority_basis {priority_basis!r}"
            )
        expected_speedup = _normalize_speedup_range(
            raw.get("expected_speedup_range"), index
        )
        normalized.append(
            {
                "config_id": f"{kernel_name}_LASeR_{iteration:03d}_{index:02d}",
                "parameters": ordered_parameters,
                "reasoning": _required_text(raw.get("reasoning"), "reasoning", index),
                "hypothesis": _required_text(
                    raw.get("hypothesis"), "hypothesis", index
                ),
                "exploitation_or_exploration": exploration,
                "expected_speedup_range": expected_speedup,
                "search_region": _required_text(
                    raw.get("search_region"), "search_region", index
                ),
                "priority_basis": priority_basis,
            }
        )

    if phase == "cold_start" and batch_size > 1 and not any(
        proposal["priority_basis"] == "boundary_test" for proposal in normalized
    ):
        raise ValueError("cold-start batch must include a boundary_test proposal")

    return normalized, sorted(unverified_constraints)


def _configuration_signature(parameters: Any) -> str:
    if not isinstance(parameters, dict):
        return ""
    return json.dumps(parameters, sort_keys=True, default=str)


def _validate_domain_value(
    parameter: str,
    value: Any,
    specification: dict[str, Any],
) -> None:
    values = specification.get("values")
    if isinstance(values, list):
        if not any(_same_value(value, allowed) for allowed in values):
            raise ValueError(
                f"parameter {parameter} value {value!r} is not in declared "
                f"values {values!r}"
            )
        return

    bounds = specification.get("range") or specification.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        raise ValueError(f"parameter {parameter} has no usable declared domain")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"parameter {parameter} requires a numeric range value")
    subtype = specification.get("subtype")
    if subtype in {"integer_range", "divisibility"} and not isinstance(value, int):
        raise ValueError(f"parameter {parameter} requires an integer value")
    lower, upper = bounds
    if value < lower or value > upper:
        raise ValueError(
            f"parameter {parameter} value {value!r} is outside [{lower}, {upper}]"
        )
    step = specification.get("step")
    if step not in (None, 0):
        quotient = (value - lower) / step
        if not math.isclose(quotient, round(quotient), abs_tol=1e-9):
            raise ValueError(
                f"parameter {parameter} value {value!r} does not honor step {step}"
            )
    if subtype == "divisibility":
        dividend = specification.get("must_divide")
        if not isinstance(value, int) or not isinstance(dividend, int):
            raise ValueError(
                f"parameter {parameter} divisibility domain requires integers"
            )
        if value == 0 or dividend % value != 0:
            raise ValueError(
                f"parameter {parameter} value {value!r} does not divide {dividend}"
            )


def _evaluate_constraint(
    constraint: str,
    parameters: dict[str, Any],
) -> bool | None:
    text = constraint.strip().rstrip(".")
    between = re.fullmatch(
        r"([A-Za-z_]\w*)\s+must be between\s+(-?[\d.]+)\s+and\s+(-?[\d.]+)",
        text,
        flags=re.IGNORECASE,
    )
    if between:
        name, lower, upper = between.groups()
        value = parameters.get(name)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        return float(lower) <= value <= float(upper)

    divides = re.fullmatch(
        r"([A-Za-z_]\w*)\s+must divide\s+(-?\d+)",
        text,
        flags=re.IGNORECASE,
    )
    if divides:
        name, dividend = divides.groups()
        value = parameters.get(name)
        return isinstance(value, int) and value != 0 and int(dividend) % value == 0

    dependency = re.fullmatch(
        r"([A-Za-z_]\w*)\s+valid only when\s+(.+)",
        text,
        flags=re.IGNORECASE,
    )
    if dependency:
        name, condition = dependency.groups()
        if name not in parameters:
            return False
        text = condition

    text = text.replace("×", "*")
    text = re.sub(r"\bAND\b|&&", "and", text, flags=re.IGNORECASE)
    text = re.sub(r"\bOR\b|\|\|", "or", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<![=!<>])!(?!=)", " not ", text)
    text = re.sub(r"\s+", " ", text).strip()
    try:
        parsed = ast.parse(text, mode="eval")
        return bool(_evaluate_ast(parsed.body, parameters))
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError):
        return None


def _evaluate_ast(node: ast.AST, parameters: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return parameters.get(node.id, node.id)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [_evaluate_ast(item, parameters) for item in node.elts]
    if isinstance(node, ast.BoolOp):
        values = [_evaluate_ast(value, parameters) for value in node.values]
        if isinstance(node.op, ast.And):
            return all(values)
        if isinstance(node.op, ast.Or):
            return any(values)
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate_ast(node.operand, parameters)
        if isinstance(node.op, ast.Not):
            return not operand
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
    if isinstance(node, ast.BinOp):
        left = _evaluate_ast(node.left, parameters)
        right = _evaluate_ast(node.right, parameters)
        operators = {
            ast.Add: lambda: left + right,
            ast.Sub: lambda: left - right,
            ast.Mult: lambda: left * right,
            ast.Div: lambda: left / right,
            ast.FloorDiv: lambda: left // right,
            ast.Mod: lambda: left % right,
            ast.Pow: lambda: left**right,
        }
        operation = operators.get(type(node.op))
        if operation is not None:
            return operation()
    if isinstance(node, ast.Compare):
        left = _evaluate_ast(node.left, parameters)
        for operator, comparator in zip(node.ops, node.comparators):
            right = _evaluate_ast(comparator, parameters)
            comparisons = {
                ast.Eq: lambda: left == right,
                ast.NotEq: lambda: left != right,
                ast.Lt: lambda: left < right,
                ast.LtE: lambda: left <= right,
                ast.Gt: lambda: left > right,
                ast.GtE: lambda: left >= right,
                ast.In: lambda: left in right,
                ast.NotIn: lambda: left not in right,
            }
            comparison = comparisons.get(type(operator))
            if comparison is None or not comparison():
                return False
            left = right
        return True
    raise ValueError(f"unsupported constraint expression: {ast.dump(node)}")


def _normalize_speedup_range(value: Any, proposal_index: int) -> dict[str, float]:
    speedup = _mapping(value)
    try:
        lower = float(speedup.get("min"))
        upper = float(speedup.get("max"))
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"proposal {proposal_index} expected_speedup_range requires numeric min/max"
        ) from error
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError(
            f"proposal {proposal_index} has invalid expected speedup range "
            f"[{lower}, {upper}]"
        )
    return {"min": lower, "max": upper}


def _extract_json_array(text: str) -> list[Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, list):
        raise ValueError("tuning agent response must be a JSON array")
    return parsed


def _required_text(value: Any, field: str, proposal_index: int) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"proposal {proposal_index} field {field} must be non-empty")
    return text


def _same_value(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


def _domain_product_size(parameter_space: dict[str, Any]) -> int:
    size = 1
    for specification in parameter_space.values():
        spec = _mapping(specification)
        values = spec.get("values")
        if isinstance(values, list):
            size *= len(values)
            continue
        bounds = spec.get("range") or spec.get("bounds")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            return 0
        lower, upper = bounds
        step = spec.get("step") or 1
        try:
            count = math.floor((upper - lower) / step) + 1
        except (TypeError, ValueError, ZeroDivisionError):
            return 0
        size *= max(count, 0)
    return size


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []
