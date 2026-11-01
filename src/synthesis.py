"""Standalone cross-parameter synthesis for LASeR.

This module implements the second pre-tuning reasoning stage used by SAGA:
one LLM call receives every structured per-parameter analysis and reasons about
interactions, ranking, joint search-space shape, missing constraints, and the
overall application bottleneck.  It has no LangGraph dependency so it remains
independently testable and reusable.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from analysis import AnalysisLLMClient, OpenRouterClient
from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)

_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"
_INTERACTION_STRENGTHS = {"strong", "moderate", "weak", "none"}
_EXPECTED_IMPACTS = {"high", "moderate", "low"}
_CONSTRAINT_SEVERITIES = {"hard", "soft"}


_SYSTEM_PROMPT = """\
You are a synthesis expert for HPC application autotuning.

You receive structured per-parameter analysis results for every tuning
parameter in an application, together with the configured parameter space,
user constraints, hardware details, compiler diagnostics, and baseline
performance counters. Each parameter has already been analyzed independently.

Your job is to reason about CROSS-PARAMETER concerns that independent analyses
cannot capture. Ground every conclusion in the supplied evidence. Do not
invent constraints, hardware limits, or source-code behavior.

Analyze:

1. PARAMETER INTERACTIONS
   For every parameter pair:
   - Interaction strength: strong | moderate | weak | none
   - Mechanism: why they interact
   - Joint constraint: any combined legality constraint, otherwise null
   - Tuning implication: whether they must vary jointly or can be decoupled
   Also produce a concise plain-English interaction summary for downstream
   configuration-generation and guardrail agents.

2. PARAMETER RANKING
   Rank every parameter by expected performance impact. Parameters affecting
   more dispatch sites, the observed bottleneck, or peaked response regions
   generally rank above parameters predicted to be flat.

3. CONFIGURATION-SPACE ANALYSIS
   Identify the most promising joint region and an ordered list of regions or
   parameter combinations to explore first.

4. MISSING CONSTRAINTS
   Infer only evidence-backed constraints absent from the user declarations:
   hardware limits, code-derived legality rules, and implicit dependencies.
   Mark each constraint as hard or soft.

5. APPLICATION SUMMARY
   Characterize the application type, primary bottleneck, and most important
   tuning parameter with a grounded explanation.

Output ONLY one valid JSON object matching this schema. No markdown or preamble.
{
  "parameter_interactions": {
    "description": "string",
    "pairs": [
      {
        "params": ["parameter_a", "parameter_b"],
        "strength": "strong | moderate | weak | none",
        "mechanism": "string",
        "joint_constraint": "string or null",
        "tuning_implication": "string"
      }
    ]
  },
  "parameter_ranking": [
    {
      "param": "string",
      "rank": 1,
      "reasoning": "string",
      "expected_impact": "high | moderate | low"
    }
  ],
  "configuration_space_analysis": {
    "promising_region": "string",
    "coverage_priority": ["string"]
  },
  "missing_constraints": [
    {"constraint": "string", "source": "string", "severity": "hard | soft"}
  ],
  "application_summary": {
    "type": "string",
    "primary_bottleneck": "string",
    "most_important_parameter": "string",
    "reasoning": "string"
  }
}
"""


class SynthesisError(RuntimeError):
    """Synthesis failure carrying usage accumulated across all attempts."""

    def __init__(self, message: str, total_tokens: int, attempts: int) -> None:
        super().__init__(message)
        self.total_tokens = total_tokens
        self.attempts = attempts


def synthesize_parameters(
    per_parameter_analysis: dict[str, Any],
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    compiler_report: str = "",
    perf_stat: str = "",
    *,
    client: AnalysisLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    timeout_seconds: float = 600,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Synthesize all per-parameter analyses with one structured LLM call.

    The returned dictionary follows SAGA's ``SynthesisResult`` shape and adds
    an LASeR ``_metadata`` section containing model, token, retry, and timing
    information.  If there are no parameter analyses, a skipped placeholder is
    returned without creating an API client.
    """
    kernel = _mapping(app_config.get("kernel"))
    configured_parameters = _mapping(kernel.get("tuning_parameters"))
    analyses = {
        name: value
        for name, value in per_parameter_analysis.items()
        if not name.startswith("_") and isinstance(value, dict)
    }
    parameter_names = list(configured_parameters) or list(analyses)
    effective_model = (
        model
        or os.getenv("LASER_SYNTHESIS_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )

    if not analyses:
        logger.warning("event=synthesis_skipped reason=no_parameter_analyses")
        return placeholder_synthesis(
            parameter_names,
            error="No per-parameter analyses were available.",
            model=effective_model,
            status="skipped",
        )

    llm = client or OpenRouterClient(
        model_spec=effective_model,
        base_url=api_base,
        timeout_seconds=timeout_seconds,
    )
    prompt = _build_synthesis_prompt(
        analyses=analyses,
        app_config=app_config,
        hardware=hardware,
        compiler_report=compiler_report,
        perf_stat=perf_stat,
    )
    current_prompt = prompt
    total_tokens = 0
    last_error: Exception | None = None
    attempt_limit = max(retries, 1)
    started = time.monotonic()

    logger.info(
        "event=synthesis_started parameter_count=%d model=%s",
        len(analyses),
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
            synthesis = _normalize_synthesis(
                _extract_json(response),
                parameter_names=parameter_names,
            )
            elapsed_seconds = time.monotonic() - started
            synthesis["_metadata"] = {
                "status": "ok",
                "error": None,
                "model": llm.model_spec,
                "total_tokens": total_tokens,
                "attempts": attempt,
                "elapsed_seconds": elapsed_seconds,
            }
            logger.info(
                "event=synthesis_completed parameter_count=%d attempts=%d "
                "total_tokens=%d elapsed_seconds=%.6f",
                len(analyses),
                attempt,
                total_tokens,
                elapsed_seconds,
            )
            return synthesis
        except Exception as error:
            last_error = error
            logger.warning(
                "event=synthesis_retry attempt=%d elapsed_seconds=%.6f error=%s",
                attempt,
                time.monotonic() - call_started,
                error,
            )
            current_prompt = (
                prompt
                + "\n\nYour previous response was invalid: "
                + str(error)
                + "\nReturn only valid JSON matching the exact synthesis schema."
            )
            if attempt < attempt_limit:
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))

    raise SynthesisError(
        f"synthesis failed after {attempt_limit} attempt(s): {last_error}",
        total_tokens=total_tokens,
        attempts=attempt_limit,
    ) from last_error


def placeholder_synthesis(
    parameter_names: list[str],
    *,
    error: str,
    model: str | None = None,
    total_tokens: int = 0,
    attempts: int = 0,
    status: str = "failed",
) -> dict[str, Any]:
    """Return a complete serializable synthesis result after a failed call."""
    effective_model = (
        model
        or os.getenv("LASER_SYNTHESIS_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )
    result = _normalize_synthesis({}, parameter_names=parameter_names)
    result["parameter_interactions"]["description"] = (
        "Synthesis unavailable; downstream stages should use the independent "
        "parameter analyses without inferred cross-parameter relationships."
    )
    result["configuration_space_analysis"]["promising_region"] = "unknown"
    result["application_summary"]["reasoning"] = error
    result["_metadata"] = {
        "status": status,
        "error": error,
        "model": effective_model,
        "total_tokens": total_tokens,
        "attempts": attempts,
        "elapsed_seconds": 0.0,
    }
    return result


def _build_synthesis_prompt(
    analyses: dict[str, dict[str, Any]],
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    compiler_report: str,
    perf_stat: str,
) -> str:
    kernel = _mapping(app_config.get("kernel"))
    tuning = _mapping(kernel.get("tuning"))
    parameter_space = _mapping(kernel.get("tuning_parameters"))
    user_constraints = kernel.get("user_hard_constraints") or []
    kernel_identity = {
        "name": kernel.get("name", "unknown"),
        "description": kernel.get("description", ""),
        "tuning": tuning,
    }
    return "\n\n".join(
        [
            "Kernel identity and tuning metadata:\n"
            + json.dumps(kernel_identity, indent=2, default=str),
            "Parameter configuration space:\n"
            + json.dumps(parameter_space, indent=2, default=str),
            "User-declared hard constraints:\n"
            + json.dumps(user_constraints, indent=2, default=str),
            "Target hardware:\n" + json.dumps(hardware, indent=2, default=str),
            "Compiler optimization report:\n"
            + (compiler_report or "not available"),
            "Baseline perf stat output:\n" + (perf_stat or "not available"),
            f"Per-parameter analysis results ({len(analyses)} parameter(s)):\n"
            + json.dumps(analyses, indent=2, default=str),
        ]
    )


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("synthesis response must be a JSON object")
    return parsed


def _normalize_synthesis(
    raw: dict[str, Any],
    *,
    parameter_names: list[str],
) -> dict[str, Any]:
    interactions_raw = _mapping(raw.get("parameter_interactions"))
    pairs = []
    for pair_raw in _sequence(interactions_raw.get("pairs")):
        if not isinstance(pair_raw, dict):
            continue
        params = [str(value) for value in _sequence(pair_raw.get("params"))[:2]]
        pairs.append(
            {
                "params": params,
                "strength": _enum(
                    pair_raw.get("strength"),
                    _INTERACTION_STRENGTHS,
                    "none",
                ),
                "mechanism": _string(pair_raw.get("mechanism")),
                "joint_constraint": (
                    None
                    if pair_raw.get("joint_constraint") is None
                    else _string(pair_raw.get("joint_constraint"))
                ),
                "tuning_implication": _string(
                    pair_raw.get("tuning_implication")
                ),
            }
        )

    ranking = []
    for index, ranking_raw in enumerate(_sequence(raw.get("parameter_ranking"))):
        if not isinstance(ranking_raw, dict):
            continue
        ranking.append(
            {
                "param": _string(ranking_raw.get("param")),
                "rank": _positive_int(ranking_raw.get("rank"), index + 1),
                "reasoning": _string(ranking_raw.get("reasoning")),
                "expected_impact": _enum(
                    ranking_raw.get("expected_impact"),
                    _EXPECTED_IMPACTS,
                    "low",
                ),
            }
        )
    if not ranking:
        ranking = [
            {
                "param": name,
                "rank": index + 1,
                "reasoning": "No synthesis ranking was available.",
                "expected_impact": "low",
            }
            for index, name in enumerate(parameter_names)
        ]

    space_raw = _mapping(raw.get("configuration_space_analysis"))
    constraints = []
    for constraint_raw in _sequence(raw.get("missing_constraints")):
        if not isinstance(constraint_raw, dict):
            continue
        constraints.append(
            {
                "constraint": _string(constraint_raw.get("constraint")),
                "source": _string(constraint_raw.get("source")),
                "severity": _enum(
                    constraint_raw.get("severity"),
                    _CONSTRAINT_SEVERITIES,
                    "soft",
                ),
            }
        )

    summary_raw = _mapping(raw.get("application_summary"))
    return {
        "parameter_interactions": {
            "description": _string(interactions_raw.get("description")),
            "pairs": pairs,
        },
        "parameter_ranking": ranking,
        "configuration_space_analysis": {
            "promising_region": _string(space_raw.get("promising_region")),
            "coverage_priority": [
                _string(value)
                for value in _sequence(space_raw.get("coverage_priority"))
            ],
        },
        "missing_constraints": constraints,
        "application_summary": {
            "type": _string(summary_raw.get("type")) or "unknown",
            "primary_bottleneck": (
                _string(summary_raw.get("primary_bottleneck")) or "unknown"
            ),
            "most_important_parameter": (
                _string(summary_raw.get("most_important_parameter"))
                or (parameter_names[0] if parameter_names else "unknown")
            ),
            "reasoning": _string(summary_raw.get("reasoning")),
        },
    }


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _string(value: Any) -> str:
    return "" if value is None else str(value)


def _enum(value: Any, allowed: set[str], default: str) -> str:
    normalized = _string(value).strip().lower()
    return normalized if normalized in allowed else default


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default
