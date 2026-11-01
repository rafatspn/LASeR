"""Configuration-generation agent for LASeR.

This module mirrors SAGA's cold-start configuration proposal procedure while
feeding the model LASeR's richer per-parameter analysis, cross-parameter
synthesis, and guardrail snapshot. The agent currently has one responsibility:
return a diverse, validated batch of initial configurations.  It now also
supports the paper's informed phase, where empirical trend analysis and a
bounded recent-history window guide each subsequent batch. Exact historical
membership is handled by the deterministic SQLite validation tool.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Any

from analysis import AnalysisLLMClient, OpenRouterClient
from guardrail_agent import OpenRouterToolClient
from logging_utils import LOGGER_NAME
from soft_guardrails import soft_guardrail_violations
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
    "controlled_escape",
}


VALIDATE_CANDIDATES_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "validate_candidates",
        "description": (
            "Check a complete proposed configuration batch against LASeR's "
            "persistent exact-membership index. Call this before submitting a "
            "batch. Replace candidates reported as already_evaluated, failed, "
            "reserved, or duplicate_in_batch."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "candidates": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "parameters": {"type": "object"},
                            "reasoning": {"type": "string"},
                            "hypothesis": {"type": "string"},
                            "exploitation_or_exploration": {"type": "string"},
                            "expected_speedup_range": {"type": "object"},
                            "search_region": {"type": "string"},
                            "priority_basis": {"type": "string"},
                        },
                        "required": [
                            "parameters",
                            "reasoning",
                            "hypothesis",
                            "exploitation_or_exploration",
                            "expected_speedup_range",
                            "search_region",
                            "priority_basis",
                        ],
                        "additionalProperties": True,
                    },
                }
            },
            "required": ["candidates"],
            "additionalProperties": False,
        },
    },
}


ANALYZE_TRENDS_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "analyze_trends",
        "description": (
            "Analyze the bounded successful evaluation history using LASeR's "
            "deterministic statistics and Trend Analysis Agent. Call this at "
            "the start of every informed-generation turn before proposing "
            "candidates. No evaluation history is supplied as an argument; the "
            "framework provides the current trusted history."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}


_TOOL_CALL_INSTRUCTION = """\

You have a validate_candidates function tool. You MUST invoke it with the
entire proposed batch; do not return the batch as plain assistant content. If
the tool reports unavailable candidates, use its previous-result feedback,
replace every unavailable candidate, and invoke validate_candidates again.
The framework accepts the batch only from a successful tool call in which
every candidate is marked unseen.
"""


_INFORMED_TOOL_CALL_INSTRUCTION = """\

You have analyze_trends and validate_candidates function tools. Follow this
mandatory order:
1. Call analyze_trends exactly once with an empty argument object before
   generating the batch. Do not infer or invent the empirical verdict yourself.
2. Use the returned parameter trends, joint trends, best-result summary, and
   recommended search focus to construct the entire requested batch.
3. Call validate_candidates with that entire batch. Do not return candidates as
   plain assistant content.
4. If validation reports already_evaluated, failed, reserved, or
   duplicate_in_batch, the framework retains candidates marked unseen. Generate
   only the requested number of replacements and call validate_candidates with
   those replacements. Do not resend retained candidates or call analyze_trends
   again.
The framework accepts only a validate_candidates call whose candidates are all
marked unseen.
"""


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
   that pushes a highly ranked parameter to a legal extreme. A boundary test is
   still subject to every hard guardrail. LASeR checks the returned batch with
   validate_candidates. If feedback marks a proposal already_evaluated,
   reserved, failed, or duplicate_in_batch, replace it with an unseen proposal.

8. OUTPUT SIZE
   Return configurations only. Do not include reasoning, hypotheses, labels, or
   any field other than "parameters"; the batch must stay compact.

Construct a valid JSON array with exactly the requested number of objects. When
tools are enabled, submit this array only as the `candidates` argument to
validate_candidates; otherwise output only the JSON array:
[
  {"parameters": {"every_parameter": "an exact legal value"}}
]
No markdown or preamble.
"""


_INFORMED_SYSTEM_PROMPT = """\
You are the Tuning Agent for LASeR, an HPC autotuning system. Successful
configurations have now been measured. The empirical verdict is either supplied
in the structured context or, in tool-enabled execution, must be obtained from
the analyze_trends tool. Generate the next requested batch from that verdict.

Priority order:
1. Obey every hard guardrail and exact declared parameter domain.
2. Never repeat a configuration in evaluation_history or within this batch.
   LASeR validates the returned batch with its deterministic
   validate_candidates tool. Treat already_evaluated, reserved, failed, and
   duplicate_in_batch tool results as unavailable and replace those candidates.
3. Treat measured speedups and the trend-analysis verdict as empirical ground
   truth. Continue clear positive directions, focus around measured peaks or
   categorical winners, and vary confounded parameters jointly.
4. Soft guardrails are mutable search hints. Honor them during normal search,
   but do not mistake them for legality constraints. Only the Controlled Escape
   Agent may deliberately cross their machine-readable active_region.
5. Preserve diversity. Mix exploitation near the best measured region with
   targeted exploration that reduces uncertainty. Do not invent measurements.
6. Vary high-impact and interacting parameters jointly using the static
   analysis and synthesis only as secondary context. If static and empirical
   guidance conflict, prefer the empirical trend.

Construct a valid JSON array with exactly the requested number of objects. When
tools are enabled, obtain the empirical verdict from analyze_trends and submit
the array only as the `candidates` argument to validate_candidates; otherwise
output only the JSON array:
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
        max_tokens: int | None = None,
        timeout_seconds: float = 600,
        retries: int = 3,
        retry_base_seconds: float = 1.0,
        trend_agent: TrendAnalysisAgent | None = None,
        candidate_validator: Callable[
            [Sequence[dict[str, Any]]], list[dict[str, Any]]
        ]
        | None = None,
        prior_evaluation_count: int | None = None,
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
        self.candidate_validator = candidate_validator
        self.prior_evaluation_count = prior_evaluation_count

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
        if history or (self.prior_evaluation_count or 0) > 0:
            cached_trend_analysis = deepcopy(trend_analysis or {})

            def analyze_trends_tool() -> dict[str, Any]:
                if cached_trend_analysis:
                    return deepcopy(cached_trend_analysis)
                kernel = _mapping(app_config.get("kernel"))
                return self.analyze_trends(
                    evaluation_history=history[-20:],
                    parameter_space=_mapping(kernel.get("tuning_parameters")),
                    kernel_name=str(kernel.get("name") or "unknown"),
                    iteration=iteration,
                )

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
                candidate_validator=self.candidate_validator,
                prior_evaluation_count=self.prior_evaluation_count,
                trend_analyzer=analyze_trends_tool,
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
            candidate_validator=self.candidate_validator,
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

    def validate_candidates(
        self, candidates: Sequence[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Invoke the exact-membership tool exposed to this tuning agent."""
        if self.candidate_validator is None:
            raise RuntimeError("no candidate validation tool is configured")
        return self.candidate_validator(candidates)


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
    max_tokens: int | None = None,
    timeout_seconds: float = 600,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
    candidate_validator: Callable[
        [Sequence[dict[str, Any]]], list[dict[str, Any]]
    ]
    | None = None,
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

    llm = client or (
        OpenRouterToolClient(
            model_spec=effective_model,
            base_url=api_base,
            timeout_seconds=timeout_seconds,
        )
        if candidate_validator is not None
        else OpenRouterClient(
            model_spec=effective_model,
            base_url=api_base,
            timeout_seconds=timeout_seconds,
        )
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
    # Only attempts that add no valid proposal count against ``retries``;
    # ``max_calls`` bounds the total when each call adds only a few.
    attempt_limit = max(retries, 1)
    max_calls = attempt_limit * 3
    started = time.monotonic()
    tool_messages = _initial_tool_messages(_SYSTEM_PROMPT, prompt)
    accepted_proposals: list[dict[str, Any]] = []
    accepted_validation: list[dict[str, Any]] = []
    accepted_signatures: set[str] = set()
    accumulated_unverified: set[str] = set()
    failed_attempts = 0
    calls = 0

    logger.info(
        "event=cold_start_generation_started kernel=%s batch_size=%d model=%s",
        kernel_name,
        effective_batch_size,
        llm.model_spec,
    )

    while failed_attempts < attempt_limit and calls < max_calls:
        calls += 1
        call_started = time.monotonic()
        tool_call_id: str | None = None
        tool_response_added = False
        accepted_before = len(accepted_proposals)
        remaining_needed = effective_batch_size - accepted_before
        validation_tool = _candidate_validation_tool(
            remaining_needed,
            parameters_only=True,
            parameter_space=parameter_space,
        )
        try:
            if candidate_validator is not None:
                assistant_message, tokens = llm.chat_with_tools(
                    messages=tool_messages,
                    tools=[validation_tool],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                total_tokens += tokens
                tool_call_id, raw_proposals = _parse_candidate_validation_call(
                    assistant_message
                )
                # Only retain a tool-call message after its complete shape has
                # been validated. Otherwise a retry would contain unanswered
                # calls and providers correctly reject that message history.
                tool_messages.append(_assistant_tool_message(assistant_message))
            else:
                response, tokens = llm.chat(
                    prompt=current_prompt,
                    system=_SYSTEM_PROMPT,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                total_tokens += tokens
                raw_proposals = _extract_json_array(response)
            if not isinstance(raw_proposals, list):
                raise ValueError("candidates must be a JSON array")
            proposals, unverified, rejected = _validate_proposals_individually(
                raw_proposals,
                max_count=remaining_needed,
                evaluated_signatures=accepted_signatures,
                kernel_name=kernel_name,
                parameter_space=parameter_space,
                hard_guardrails=_sequence(guardrails.get("hard_guardrails")),
                soft_guardrails=_sequence(guardrails.get("soft_guardrails")),
                iteration=iteration,
            )
            accumulated_unverified.update(unverified)
            if candidate_validator is not None:
                validation = candidate_validator(proposals) if proposals else []
                tool_messages.append(
                    _candidate_tool_message(tool_call_id, validation)
                )
                tool_response_added = True
                pairs = _unseen_candidate_pairs(proposals, validation)
                unavailable = len(proposals) - len(pairs)
                if unavailable:
                    rejected.append(
                        f"{unavailable} candidate(s) already evaluated, failed, "
                        "or reserved"
                    )
            else:
                pairs = [(proposal, {}) for proposal in proposals]
            for proposal, item in pairs:
                accepted_signatures.add(
                    _configuration_signature(proposal["parameters"])
                )
                accepted_proposals.append(proposal)
                accepted_validation.append(
                    {**item, "candidate_index": len(accepted_proposals) - 1}
                )
            if len(accepted_proposals) < effective_batch_size:
                raise _shortfall_error(
                    len(accepted_proposals), effective_batch_size, rejected
                )

            proposals = _renumber_configurations(
                accepted_proposals, kernel_name=kernel_name, iteration=iteration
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
                    "attempts": calls,
                    "elapsed_seconds": elapsed_seconds,
                    "unverified_hard_guardrails": sorted(accumulated_unverified),
                    "candidate_validation": _compact_candidate_validation(
                        accepted_validation
                    )
                    if candidate_validator is not None
                    else [],
                    "tool_calls": calls if candidate_validator is not None else 0,
                },
            }
            logger.info(
                "event=cold_start_generation_completed kernel=%s "
                "configuration_count=%d attempts=%d total_tokens=%d "
                "elapsed_seconds=%.6f",
                kernel_name,
                len(proposals),
                calls,
                total_tokens,
                elapsed_seconds,
            )
            return result
        except Exception as error:
            last_error = error
            made_progress = len(accepted_proposals) > accepted_before
            if not made_progress:
                failed_attempts += 1
            logger.warning(
                "event=cold_start_generation_retry attempt=%d accepted=%d "
                "requested=%d elapsed_seconds=%.6f error=%s",
                calls,
                len(accepted_proposals),
                effective_batch_size,
                time.monotonic() - call_started,
                error,
            )
            still_needed = effective_batch_size - len(accepted_proposals)
            if candidate_validator is not None:
                if tool_call_id is not None and not tool_response_added:
                    tool_messages.append(
                        _candidate_tool_error_message(tool_call_id, str(error))
                    )
                tool_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{len(accepted_proposals)} candidates are accepted "
                            "and retained. Call validate_candidates again with "
                            f"exactly {still_needed} NEW candidates that differ "
                            "from every candidate submitted so far. "
                            f"Error: {error}"
                        ),
                    }
                )
            else:
                current_prompt = (
                    prompt
                    + "\n\nYour previous response was incomplete or invalid: "
                    + str(error)
                    + "\nAlready accepted configurations (do not repeat):\n"
                    + json.dumps(
                        [item["parameters"] for item in accepted_proposals],
                        default=str,
                    )
                    + f"\nReturn only a JSON array with exactly {still_needed} "
                    "new, unique, domain-valid, hard-guardrail-compliant proposals."
                )
            if not made_progress and failed_attempts < attempt_limit:
                time.sleep(retry_base_seconds * (2 ** (failed_attempts - 1)))

    if accepted_proposals:
        proposals = _renumber_configurations(
            accepted_proposals, kernel_name=kernel_name, iteration=iteration
        )
        elapsed_seconds = time.monotonic() - started
        logger.warning(
            "event=cold_start_generation_partial kernel=%s accepted=%d "
            "requested=%d error=%s",
            kernel_name,
            len(proposals),
            effective_batch_size,
            last_error,
        )
        return {
            "phase": "cold_start",
            "iteration": iteration,
            "configurations": proposals,
            "metadata": {
                "status": "partial",
                "model": llm.model_spec,
                "requested_batch_size": requested_batch_size,
                "effective_batch_size": effective_batch_size,
                "generated_batch_size": len(proposals),
                "total_tokens": total_tokens,
                "attempts": calls,
                "elapsed_seconds": elapsed_seconds,
                "unverified_hard_guardrails": sorted(accumulated_unverified),
                "candidate_validation": _compact_candidate_validation(
                    accepted_validation
                )
                if candidate_validator is not None
                else [],
                "tool_calls": calls if candidate_validator is not None else 0,
                "last_error": str(last_error) if last_error is not None else "",
            },
        }

    raise TuningAgentError(
        f"cold-start generation failed after {calls} attempt(s): {last_error}",
        total_tokens=total_tokens,
        attempts=calls,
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
    max_tokens: int | None = None,
    timeout_seconds: float = 600,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
    candidate_validator: Callable[
        [Sequence[dict[str, Any]]], list[dict[str, Any]]
    ]
    | None = None,
    prior_evaluation_count: int | None = None,
    trend_analyzer: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a batch using bounded empirical feedback and exact DB checks."""
    kernel = _mapping(app_config.get("kernel"))
    parameter_space = _mapping(kernel.get("tuning_parameters"))
    kernel_name = str(kernel.get("name") or "unknown")
    requested_batch_size = max(int(batch_size), 1)
    total_space = (
        int(search_space_size)
        if isinstance(search_space_size, int) and search_space_size >= 0
        else _domain_product_size(parameter_space)
    )
    if candidate_validator is None:
        # Backward-compatible fallback for direct library callers that have not
        # configured LASeR's SQLite validation tool.
        evaluated_signatures = {
            _configuration_signature(record.get("parameters"))
            for record in evaluation_history
            if isinstance(record, dict)
            and isinstance(record.get("parameters"), dict)
            and set(record["parameters"]) == set(parameter_space)
        }
        evaluated_signatures.discard("")
    else:
        # SQLite is authoritative; do not scan an ever-growing history.
        evaluated_signatures = set()
    evaluated_count = (
        max(int(prior_evaluation_count), 0)
        if prior_evaluation_count is not None
        else len(evaluated_signatures)
    )
    remaining_space = max(total_space - evaluated_count, 0)
    effective_batch_size = min(requested_batch_size, remaining_space)
    effective_model = (
        model
        or os.getenv("LASER_TUNING_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )
    effective_trend_analyzer = trend_analyzer
    if effective_trend_analyzer is None and candidate_validator is not None:
        cached_trend_analysis = deepcopy(trend_analysis)

        def cached_trend_analyzer() -> dict[str, Any]:
            return deepcopy(cached_trend_analysis)

        effective_trend_analyzer = cached_trend_analyzer
    tool_protocol_enabled = (
        candidate_validator is not None and effective_trend_analyzer is not None
    )

    if not parameter_space or effective_batch_size == 0:
        logger.info(
            "event=informed_generation_skipped reason=search_space_exhausted "
            "evaluated=%d total=%d",
            evaluated_count,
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

    llm = client or (
        OpenRouterToolClient(
            model_spec=effective_model,
            base_url=api_base,
            timeout_seconds=timeout_seconds,
        )
        if candidate_validator is not None
        else OpenRouterClient(
            model_spec=effective_model,
            base_url=api_base,
            timeout_seconds=timeout_seconds,
        )
    )
    prompt = _build_informed_prompt(
        app_config=app_config,
        hardware=hardware,
        analysis=analysis,
        synthesis=synthesis,
        guardrails=guardrails,
        evaluation_history=evaluation_history[-20:],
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
        trend_via_tool=tool_protocol_enabled,
    )
    current_prompt = prompt
    total_tokens = 0
    last_error: Exception | None = None
    # An informed tool turn needs one model call for trend analysis before the
    # normal candidate-generation/validation attempts begin.
    attempt_limit = max(retries, 1) + (1 if tool_protocol_enabled else 0)
    started = time.monotonic()
    tool_messages = _initial_tool_messages(
        _INFORMED_SYSTEM_PROMPT,
        prompt,
        instruction=(
            _INFORMED_TOOL_CALL_INSTRUCTION
            if tool_protocol_enabled
            else _TOOL_CALL_INSTRUCTION
        ),
    )
    trend_tool_called = False
    tool_call_count = 0
    accepted_proposals: list[dict[str, Any]] = []
    accepted_validation: list[dict[str, Any]] = []
    accepted_signatures: set[str] = set()
    accumulated_unverified: set[str] = set()

    logger.info(
        "event=informed_generation_started kernel=%s iteration=%d "
        "batch_size=%d history_size=%d model=%s",
        kernel_name,
        iteration,
        effective_batch_size,
        len(evaluation_history),
        llm.model_spec,
    )

    # Only attempts that add no valid proposal count against the retry limit;
    # the total number of model calls is still bounded.
    failed_attempts = 0
    attempt = 0
    while failed_attempts < attempt_limit and attempt < attempt_limit * 3:
        attempt += 1
        tool_call_id: str | None = None
        tool_name = "validate_candidates"
        tool_response_added = False
        accepted_before = len(accepted_proposals)
        remaining_needed = effective_batch_size - accepted_before
        validation_tool = _candidate_validation_tool(
            remaining_needed, parameter_space=parameter_space
        )
        try:
            if candidate_validator is not None:
                assistant_message, tokens = llm.chat_with_tools(
                    messages=tool_messages,
                    tools=(
                        [ANALYZE_TRENDS_TOOL, validation_tool]
                        if tool_protocol_enabled
                        else [validation_tool]
                    ),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                total_tokens += tokens
                tool_call_id, tool_name, arguments = _parse_single_tool_call(
                    assistant_message
                )
                # See the cold-start path: malformed/multi-call responses must
                # not enter history without a ToolMessage for every call ID.
                tool_messages.append(_assistant_tool_message(assistant_message))
                tool_call_count += 1
                if tool_name == "analyze_trends":
                    if not tool_protocol_enabled:
                        raise ValueError("analyze_trends is unavailable in this turn")
                    if trend_tool_called:
                        raise ValueError("analyze_trends must be called exactly once")
                    if arguments:
                        raise ValueError("analyze_trends requires an empty argument object")
                    trend_result = effective_trend_analyzer()
                    if not isinstance(trend_result, dict):
                        raise ValueError("analyze_trends must return an object")
                    tool_messages.append(
                        _trend_tool_message(tool_call_id, trend_result)
                    )
                    tool_response_added = True
                    trend_tool_called = True
                    continue
                if tool_name != "validate_candidates":
                    raise ValueError(f"unsupported tuning-agent tool {tool_name!r}")
                if tool_protocol_enabled and not trend_tool_called:
                    raise ValueError("call analyze_trends before validate_candidates")
                raw_proposals = _candidate_arguments(arguments)
            else:
                response, tokens = llm.chat(
                    prompt=current_prompt,
                    system=_INFORMED_SYSTEM_PROMPT,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                total_tokens += tokens
                raw_proposals = _extract_json_array(response)
            if not isinstance(raw_proposals, list):
                raise ValueError("candidates must be a JSON array")
            proposals, unverified, rejected = _validate_proposals_individually(
                raw_proposals,
                max_count=remaining_needed,
                evaluated_signatures=evaluated_signatures | accepted_signatures,
                kernel_name=kernel_name,
                parameter_space=parameter_space,
                hard_guardrails=_sequence(guardrails.get("hard_guardrails")),
                soft_guardrails=_sequence(guardrails.get("soft_guardrails")),
                iteration=iteration,
                phase="informed",
            )
            if candidate_validator is not None:
                validation = candidate_validator(proposals)
                tool_messages.append(
                    _candidate_tool_message(tool_call_id, validation)
                )
                tool_response_added = True
                for proposal, item in _unseen_candidate_pairs(proposals, validation):
                    signature = _configuration_signature(proposal["parameters"])
                    if signature in accepted_signatures:
                        continue
                    accepted_signatures.add(signature)
                    accepted_proposals.append(proposal)
                    accepted_validation.append(
                        {
                            **item,
                            "candidate_index": len(accepted_proposals) - 1,
                        }
                    )
                accumulated_unverified.update(unverified)
                _raise_for_unavailable_candidates(validation)
                if len(accepted_proposals) < effective_batch_size:
                    raise _shortfall_error(
                        len(accepted_proposals), effective_batch_size, rejected
                    )
                proposals = _renumber_configurations(
                    accepted_proposals,
                    kernel_name=kernel_name,
                    iteration=iteration,
                )
                validation = _compact_candidate_validation(accepted_validation)
            else:
                if len(proposals) < remaining_needed:
                    raise _shortfall_error(len(proposals), remaining_needed, rejected)
                validation = []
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
                    "unverified_hard_guardrails": (
                        sorted(accumulated_unverified)
                        if candidate_validator is not None
                        else unverified
                    ),
                    "candidate_validation": validation,
                    "tool_calls": tool_call_count,
                    "trend_analysis_tool_called": trend_tool_called,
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
            made_progress = len(accepted_proposals) > accepted_before
            if not made_progress:
                failed_attempts += 1
            logger.warning(
                "event=informed_generation_retry iteration=%d attempt=%d "
                "accepted=%d requested=%d error=%s",
                iteration,
                attempt,
                len(accepted_proposals),
                effective_batch_size,
                error,
            )
            if candidate_validator is not None:
                if tool_call_id is not None and not tool_response_added:
                    tool_messages.append(
                        _tool_error_message(tool_call_id, tool_name, str(error))
                    )
                tool_messages.append(
                    {
                        "role": "user",
                        "content": (
                            (
                                "Call analyze_trends exactly once now, then use "
                                "its result to create the batch and call "
                                "validate_candidates. "
                                if tool_protocol_enabled and not trend_tool_called
                                else "Correct the rejected batch and call "
                                "validate_candidates again. "
                            )
                            + "Previously accepted unseen candidates are retained; "
                            + "submit only replacements for the rejected entries. "
                            + "Submit exactly "
                            + str(effective_batch_size - len(accepted_proposals))
                            + " candidates. "
                            + f"Error: {error}"
                        ),
                    }
                )
            else:
                current_prompt = (
                    prompt
                    + "\n\nYour previous response was invalid: "
                    + str(error)
                    + "\nReturn only a corrected JSON array with exactly "
                    + str(effective_batch_size)
                    + " new, unique, legal proposals."
                )
            if not made_progress and failed_attempts < attempt_limit:
                time.sleep(retry_base_seconds * (2 ** (failed_attempts - 1)))

    elapsed_seconds = time.monotonic() - started
    proposals = _renumber_configurations(
        accepted_proposals,
        kernel_name=kernel_name,
        iteration=iteration,
    )
    status = "partial" if proposals else "skipped_after_retries"
    logger.warning(
        "event=informed_generation_retry_exhausted kernel=%s iteration=%d "
        "accepted=%d requested=%d error=%s",
        kernel_name,
        iteration,
        len(proposals),
        effective_batch_size,
        last_error,
    )
    return {
        "phase": "informed",
        "iteration": iteration,
        "configurations": proposals,
        "metadata": {
            "status": status,
            "model": llm.model_spec,
            "requested_batch_size": requested_batch_size,
            "effective_batch_size": effective_batch_size,
            "generated_batch_size": len(proposals),
            "remaining_search_space": remaining_space,
            "total_tokens": total_tokens,
            "attempts": attempt,
            "elapsed_seconds": elapsed_seconds,
            "unverified_hard_guardrails": sorted(accumulated_unverified),
            "candidate_validation": _compact_candidate_validation(
                accepted_validation
            ),
            "tool_calls": tool_call_count,
            "trend_analysis_tool_called": trend_tool_called,
            "last_error": str(last_error) if last_error is not None else "",
        },
    }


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
    trend_via_tool: bool = False,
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
        **(
            {
                "evaluation_count_in_bounded_history": len(evaluation_history),
                "empirical_trend_source": (
                    "Call analyze_trends; its tool result is authoritative."
                ),
            }
            if trend_via_tool
            else {
                "evaluation_history": evaluation_history,
                "trend_analysis_verdict": trend_analysis,
            }
        ),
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
    instruction = (
        "Begin by calling analyze_trends with no arguments. Use its returned "
        "verdict to generate the next informed proposal batch."
        if trend_via_tool
        else "Generate the next informed proposal batch. The trend-analysis "
        "verdict below must drive this iteration."
    )
    return instruction + "\n\n" + json.dumps(context, indent=2, default=str)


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
    soft_guardrails: list[Any] | None = None,
    allow_soft_guardrail_violation: bool = False,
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

        soft_violations = soft_guardrail_violations(
            soft_guardrails or [], ordered_parameters
        )
        if soft_violations and not allow_soft_guardrail_violation:
            violated_ids = [
                violation.get("guardrail_id") or "unknown"
                for violation in soft_violations
            ]
            raise ValueError(
                f"proposal {index} violates active soft guardrail(s) "
                f"{violated_ids}; only controlled escape may cross them"
            )

        config_id = f"{kernel_name}_LASeR_{iteration:03d}_{index:02d}"
        if phase == "cold_start":
            # Cold start returns configurations only; metadata is fixed.
            normalized.append(
                {
                    "config_id": config_id,
                    "parameters": ordered_parameters,
                    "reasoning": "",
                    "hypothesis": "",
                    "exploitation_or_exploration": "exploration",
                    "expected_speedup_range": None,
                    "search_region": "cold_start",
                    "priority_basis": "exploratory",
                }
            )
            continue

        exploration = str(raw.get("exploitation_or_exploration") or "").lower()
        if exploration not in {"exploitation", "exploration"}:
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
                "config_id": config_id,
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

    return normalized, sorted(unverified_constraints)


def _validate_proposals_individually(
    raw_proposals: list[Any],
    *,
    max_count: int,
    evaluated_signatures: set[str] | None = None,
    **validation_kwargs: Any,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Validate each proposal on its own and keep the valid ones.

    LLMs rarely return an exact batch size and sometimes include a few invalid
    entries; rejecting a whole batch for that wastes every valid proposal.
    Returns (accepted, unverified_constraints, rejection_reasons).
    """
    seen = set(evaluated_signatures or set())
    accepted: list[dict[str, Any]] = []
    unverified: set[str] = set()
    rejected: list[str] = []
    for index, raw in enumerate(raw_proposals, 1):
        if len(accepted) >= max_count:
            break
        try:
            normalized, proposal_unverified = _normalize_and_validate_proposals(
                [raw],
                batch_size=1,
                evaluated_signatures=seen,
                **validation_kwargs,
            )
        except ValueError as error:
            rejected.append(
                f"candidate {index}: "
                + str(error).replace("proposal 1 ", "", 1)
            )
            continue
        proposal = normalized[0]
        seen.add(_configuration_signature(proposal["parameters"]))
        accepted.append(proposal)
        unverified.update(proposal_unverified)
    return accepted, sorted(unverified), rejected


def _shortfall_error(
    accepted: int, requested: int, rejected: Sequence[str]
) -> ValueError:
    detail = "; ".join(rejected[:5])
    if len(rejected) > 5:
        detail += f"; ... {len(rejected) - 5} more"
    return ValueError(
        f"accepted {accepted} of {requested} proposals; "
        f"{requested - accepted} still needed"
        + (f". Rejected: {detail}" if detail else "")
    )


def _configuration_signature(parameters: Any) -> str:
    if not isinstance(parameters, dict):
        return ""
    return json.dumps(parameters, sort_keys=True, default=str)


def _validate_with_candidate_tool(
    proposals: list[dict[str, Any]],
    candidate_validator: Callable[
        [Sequence[dict[str, Any]]], list[dict[str, Any]]
    ]
    | None,
) -> list[dict[str, Any]]:
    """Reject non-unseen proposals using concise deterministic tool output."""
    if candidate_validator is None:
        return []
    validation = candidate_validator(proposals)
    _raise_for_unavailable_candidates(validation)
    return _compact_candidate_validation(validation)


def _raise_for_unavailable_candidates(
    validation: Sequence[dict[str, Any]],
) -> None:
    unavailable = [
        {
            "candidate_index": item.get("candidate_index"),
            "config_hash": str(item.get("config_hash") or "")[:12],
            "status": item.get("status"),
        }
        for item in validation
        if item.get("status") != "unseen"
    ]
    if unavailable:
        raise ValueError(
            "validate_candidates rejected unavailable proposals: "
            + json.dumps(unavailable, sort_keys=True)
        )


def _compact_candidate_validation(
    validation: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "candidate_index": item.get("candidate_index"),
            "config_hash": item.get("config_hash"),
            "status": item.get("status"),
        }
        for item in validation
    ]


def _unseen_candidate_pairs(
    proposals: Sequence[dict[str, Any]],
    validation: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair unseen validation rows with their corresponding proposals."""
    by_index = {
        item.get("candidate_index"): item
        for item in validation
        if isinstance(item, dict) and item.get("status") == "unseen"
    }
    return [
        (proposal, by_index[index])
        for index, proposal in enumerate(proposals)
        if index in by_index
    ]


def _renumber_configurations(
    proposals: Sequence[dict[str, Any]],
    *,
    kernel_name: str,
    iteration: int,
) -> list[dict[str, Any]]:
    return [
        {
            **proposal,
            "config_id": f"{kernel_name}_LASeR_{iteration:03d}_{index:02d}",
        }
        for index, proposal in enumerate(proposals, 1)
    ]


def _initial_tool_messages(
    system: str,
    prompt: str,
    *,
    instruction: str = _TOOL_CALL_INSTRUCTION,
) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system + instruction},
        {"role": "user", "content": prompt},
    ]


def _assistant_tool_message(message: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "role": "assistant",
        "content": message.get("content") or "",
    }
    if message.get("tool_calls"):
        normalized["tool_calls"] = message["tool_calls"]
    return normalized


def _value_schema(specification: Any) -> dict[str, Any]:
    """JSON schema for one tuning parameter's declared domain."""
    spec = _mapping(specification)
    values = spec.get("values")
    if isinstance(values, list) and values:
        if all(isinstance(value, bool) for value in values):
            return {"type": "boolean"}
        allowed = "One of: " + json.dumps(values, default=str)
        if all(isinstance(value, str) for value in values):
            # Gemini rejects empty strings in enums ("" means "unset" here),
            # so such domains are described instead; validation still applies.
            if "" in values:
                return {"type": "string", "description": allowed}
            return {"type": "string", "enum": list(values)}
        if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            return {"type": "integer", "description": allowed}
        if all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        ):
            return {"type": "number", "description": allowed}
        return {"description": allowed}
    bounds = spec.get("range") or spec.get("bounds")
    if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
        integer = all(isinstance(bound, int) for bound in bounds)
        schema: dict[str, Any] = {
            "type": "integer" if integer else "number",
            "minimum": bounds[0],
            "maximum": bounds[1],
        }
        if spec.get("step") not in (None, 0, 1):
            schema["description"] = f"Step {spec['step']} from {bounds[0]}."
        return schema
    return {}


def _parameters_schema(parameter_space: dict[str, Any]) -> dict[str, Any]:
    """Explicit schema for a candidate's ``parameters`` mapping.

    Some providers (notably Gemini) drop undeclared keys from free-form
    objects in function calls, which yields empty ``parameters``; declaring
    every parameter keeps the configuration intact for all models.
    """
    return {
        "type": "object",
        "properties": {
            name: _value_schema(specification)
            for name, specification in parameter_space.items()
        },
        "required": list(parameter_space),
        "additionalProperties": False,
    }


def _candidate_validation_tool(
    batch_size: int,
    parameters_only: bool = False,
    parameter_space: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a per-turn schema for a batch of up to ``batch_size`` candidates.

    Short batches are accepted and the remainder is requested on the next
    call. The size is stated in the description, not as ``maxItems``: Gemini
    rejects a nested array schema with a large ``maxItems`` (e.g. 40) as an
    invalid argument. Proposals beyond ``batch_size`` are dropped locally.
    ``parameters_only`` limits each candidate to its parameter mapping so large
    cold-start batches fit within the model's output-token limit.
    ``parameter_space`` declares every tuning parameter in the schema.
    """
    tool = deepcopy(VALIDATE_CANDIDATES_TOOL)
    candidates = tool["function"]["parameters"]["properties"]["candidates"]
    if parameters_only:
        candidates["items"] = {
            "type": "object",
            "properties": {"parameters": {"type": "object"}},
            "required": ["parameters"],
            "additionalProperties": False,
        }
    item_properties = candidates["items"]["properties"]
    if parameter_space:
        item_properties["parameters"] = _parameters_schema(parameter_space)
    if "expected_speedup_range" in item_properties:
        item_properties["expected_speedup_range"] = {
            "type": "object",
            "properties": {"min": {"type": "number"}, "max": {"type": "number"}},
            "required": ["min", "max"],
            "additionalProperties": False,
        }
    candidates["minItems"] = 1
    candidates["description"] = (
        f"Exactly {max(int(batch_size), 1)} distinct candidate configurations."
    )
    return tool


def _parse_single_tool_call(
    message: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) != 1:
        raise ValueError("tuning agent must make exactly one function tool call")
    call = calls[0]
    if not isinstance(call, dict):
        raise ValueError("tuning-agent tool call must be an object")
    call_id = str(call.get("id") or "").strip()
    function = call.get("function")
    if not call_id or not isinstance(function, dict):
        raise ValueError("tuning-agent tool call is missing id/function")
    tool_name = str(function.get("name") or "").strip()
    if not tool_name:
        raise ValueError("tuning-agent tool call is missing a function name")
    raw_arguments = function.get("arguments") or "{}"
    arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    if not isinstance(arguments, dict):
        raise ValueError(f"{tool_name} arguments must be an object")
    return call_id, tool_name, arguments


def _candidate_arguments(arguments: dict[str, Any]) -> list[Any]:
    candidates = arguments.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("validate_candidates requires a candidates array")
    return candidates


def _parse_candidate_validation_call(
    message: dict[str, Any],
) -> tuple[str, list[Any]]:
    call_id, tool_name, arguments = _parse_single_tool_call(message)
    if tool_name != "validate_candidates":
        raise ValueError(f"unsupported tuning-agent tool {tool_name!r}")
    return call_id, _candidate_arguments(arguments)


def _candidate_tool_message(
    tool_call_id: str,
    validation: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    fields = (
        "candidate_index",
        "config_hash",
        "status",
        "duplicate_of",
        "previous_result",
        "error_message",
    )
    results = [
        {key: item[key] for key in fields if key in item}
        for item in validation
    ]
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": "validate_candidates",
        "content": json.dumps({"results": results}, sort_keys=True),
    }


def _candidate_tool_error_message(
    tool_call_id: str,
    error: str,
) -> dict[str, Any]:
    return _tool_error_message(tool_call_id, "validate_candidates", error)


def _trend_tool_message(
    tool_call_id: str,
    trend_analysis: dict[str, Any],
) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": "analyze_trends",
        "content": json.dumps(trend_analysis, sort_keys=True, default=str),
    }


def _tool_error_message(
    tool_call_id: str,
    tool_name: str,
    error: str,
) -> dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": tool_name,
        "content": json.dumps({"error": error}, sort_keys=True),
    }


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
