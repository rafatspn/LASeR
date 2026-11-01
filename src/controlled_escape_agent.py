"""Controlled-escape agent and stagnation detector for LASeR.

This is the only configuration generator allowed to cross an enforceable soft
guardrail.  It still uses the normal domain and hard-guardrail validator.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from analysis import AnalysisLLMClient, OpenRouterClient
from logging_utils import LOGGER_NAME
from soft_guardrails import finite_speedup, soft_guardrail_violations
from tuning_agent import (
    _configuration_signature,
    _normalize_and_validate_proposals,
    _validate_with_candidate_tool,
)


logger = logging.getLogger(LOGGER_NAME)
_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"

_SYSTEM_PROMPT = """\
You are the Controlled Escape Agent for LASeR, an HPC autotuning system.
The normal tuning agent is not allowed to cross active soft guardrails. You are
the only component authorized to do so, and you are called only after measured
performance has stagnated.

Rules:
1. Return exactly one configuration outside at least one machine-readable soft
   active_region. Identify that guardrail and boundary in boundary_crossed.
2. Never violate a hard guardrail or the exact declared parameter domain.
3. Choose a direction ONLY from available_directions and set its parameter to
   one of that direction's crossing_values. Directions in failed_directions are
   already exhausted. Never repeat an evaluated configuration.
   LASeR checks the proposal with validate_candidates; replace any proposal
   marked already_evaluated, reserved, failed, or duplicate_in_batch.
4. Rank candidate directions using synthesis and empirical trends. If static
   synthesis and empirical trends conflict, empirical trends take precedence.
5. During continuation, keep exactly the required parameter and direction and
   push farther in that direction while keeping other parameters near the best.

Output ONLY one JSON object:
{
  "parameters": {"every_parameter": "one exact legal value"},
  "boundary_crossed": {
    "guardrail_id": "SG_001",
    "parameter": "parameter name",
    "direction": "upper | lower | categorical value"
  },
  "reasoning": "evidence-grounded explanation",
  "hypothesis": "testable hypothesis",
  "direction_ranking": [
    {"guardrail_id": "SG_001", "parameter": "name", "direction": "upper", "score": 0.9, "reason": "why"}
  ],
  "expected_speedup_range": {"min": 0.0, "max": 0.0}
}
No markdown or preamble.
"""


class ControlledEscapeError(RuntimeError):
    """Raised when no valid single controlled-escape proposal can be produced."""


class EscapeDirectionsExhausted(ControlledEscapeError):
    """Raised when every soft-guardrail direction has already failed."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_direction(value: Any, allowed_values: list[Any]) -> str:
    """Return upper/lower for a numeric value outside ``allowed_values``."""
    if not allowed_values or not all(
        _is_number(item) for item in [*allowed_values, value]
    ):
        return ""
    if value > max(allowed_values):
        return "upper"
    if value < min(allowed_values):
        return "lower"
    return ""


def available_escape_directions(
    soft_guardrails: Sequence[Any],
    failed_directions: Sequence[str],
) -> list[dict[str, Any]]:
    """List soft-guardrail directions that can still be crossed.

    Each entry names the direction and the legal values that cross it, so the
    model does not have to infer direction labels or rediscover failures.
    """
    failed = set(failed_directions)
    directions: list[dict[str, Any]] = []
    for raw in soft_guardrails:
        if not isinstance(raw, dict):
            continue
        region = raw.get("active_region")
        rules = region.get("parameters") if isinstance(region, dict) else None
        if not isinstance(rules, dict):
            continue
        guardrail_id = str(raw.get("id") or "")
        for parameter, rule in rules.items():
            if not isinstance(rule, dict):
                continue
            allowed = list(rule.get("allowed_values") or [])
            outside = [
                value
                for value in rule.get("domain_values") or []
                if value not in allowed
            ]
            grouped: dict[str, list[Any]] = {}
            for value in outside:
                direction = _numeric_direction(value, allowed) or str(value).lower()
                grouped.setdefault(direction, []).append(value)
            for direction, values in grouped.items():
                key = f"{guardrail_id}:{parameter}:{direction}"
                if key in failed:
                    continue
                directions.append(
                    {
                        "guardrail_id": guardrail_id,
                        "parameter": parameter,
                        "direction": direction,
                        "direction_key": key,
                        "allowed_values": allowed,
                        "crossing_values": values,
                    }
                )
    return directions


def stagnation_assessment(
    evaluation_history: list[dict[str, Any]], window: int, epsilon: float
) -> dict[str, Any]:
    """Assess windowed best-speedup improvement for regular tuning evaluations."""
    successful = [
        record
        for record in evaluation_history
        if not record.get("is_controlled_escape") and finite_speedup(record) is not None
    ]
    effective_window = max(int(window), 2)
    threshold = max(float(epsilon), 0.0)
    if len(successful) < effective_window:
        return {
            "stagnant": False,
            "reason": "insufficient_history",
            "window": effective_window,
            "epsilon": threshold,
            "n_regular_successes": len(successful),
        }

    recent = successful[-effective_window:]
    earlier = successful[:-effective_window]
    recent_speedups = [finite_speedup(record) for record in recent]
    values = [value for value in recent_speedups if value is not None]
    if len(values) < effective_window:
        return {
            "stagnant": False,
            "reason": "insufficient_valid_speedups",
            "window": effective_window,
            "epsilon": threshold,
            "n_regular_successes": len(successful),
        }
    earlier_values = [finite_speedup(record) for record in earlier]
    valid_earlier = [value for value in earlier_values if value is not None]
    anchor = max(valid_earlier) if valid_earlier else values[0]
    best_in_window = max(values)
    improvement = best_in_window - anchor
    return {
        "stagnant": improvement <= threshold,
        "reason": "window_improvement",
        "window": effective_window,
        "epsilon": threshold,
        "n_regular_successes": len(successful),
        "anchor_best_speedup": anchor,
        "window_best_speedup": best_in_window,
        "window_improvement": improvement,
        "window_config_ids": [str(record.get("config_id") or "") for record in recent],
    }


def check_stagnation(
    evaluation_history: list[dict[str, Any]], window: int, epsilon: float
) -> bool:
    """Return only the stagnation verdict for graph routing and simple callers."""
    return bool(stagnation_assessment(evaluation_history, window, epsilon)["stagnant"])


class ControlledEscapeAgent:
    """Generate one validated boundary-crossing configuration per invocation."""

    agent_name = "controlled_escape_agent"

    def __init__(
        self,
        *,
        client: AnalysisLLMClient | None = None,
        model: str | None = None,
        api_base: str | None = None,
        temperature: float = 0.4,
        max_tokens: int | None = None,
        timeout_seconds: float = 600,
        retries: int = 3,
        retry_base_seconds: float = 1.0,
        candidate_validator: Callable[
            [Sequence[dict[str, Any]]], list[dict[str, Any]]
        ]
        | None = None,
    ) -> None:
        self.client = client
        self.model = model
        self.api_base = api_base
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_base_seconds = retry_base_seconds
        self.candidate_validator = candidate_validator

    def propose(
        self,
        *,
        app_config: dict[str, Any],
        hardware: dict[str, Any],
        synthesis: dict[str, Any],
        trend_analysis: dict[str, Any],
        guardrails: dict[str, Any],
        evaluation_history: list[dict[str, Any]],
        best_config: dict[str, Any],
        best_speedup: float,
        iteration: int,
        attempt_number: int,
        max_attempts: int,
        failed_directions: list[str],
        continuation_direction: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kernel = app_config.get("kernel") or {}
        parameter_space = kernel.get("tuning_parameters") or {}
        kernel_name = str(kernel.get("name") or "unknown")
        available = available_escape_directions(
            list(guardrails.get("soft_guardrails") or []), failed_directions
        )
        if continuation_direction:
            available = [
                item
                for item in available
                if (item["guardrail_id"], item["parameter"], item["direction"])
                == (
                    str(continuation_direction.get("guardrail_id") or ""),
                    str(continuation_direction.get("parameter") or ""),
                    str(continuation_direction.get("direction") or "").lower(),
                )
            ]
        if not available:
            raise EscapeDirectionsExhausted(
                f"controlled escape attempt {attempt_number}: no soft-guardrail "
                f"direction left to cross (failed: {list(failed_directions)})"
            )
        effective_model = (
            self.model
            or os.getenv("LASER_ESCAPE_MODEL")
            or os.getenv("LASER_TUNING_MODEL")
            or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
        )
        llm = self.client or OpenRouterClient(
            model_spec=effective_model,
            base_url=self.api_base,
            timeout_seconds=self.timeout_seconds,
        )
        prompt = self._build_prompt(
            kernel_name=kernel_name,
            iteration=iteration,
            attempt_number=attempt_number,
            max_attempts=max_attempts,
            parameter_space=parameter_space,
            hardware=hardware,
            synthesis=synthesis,
            trend_analysis=trend_analysis,
            guardrails=guardrails,
            evaluation_history=evaluation_history,
            best_config=best_config,
            best_speedup=best_speedup,
            failed_directions=failed_directions,
            available_directions=available,
            continuation_direction=continuation_direction,
        )
        current_prompt = prompt
        errors: list[str] = []
        total_tokens = 0
        last_error: Exception | None = None
        evaluated_signatures = {
            _configuration_signature(record.get("parameters"))
            for record in evaluation_history
            if isinstance(record, dict) and isinstance(record.get("parameters"), dict)
        }
        evaluated_signatures.discard("")

        for retry in range(1, max(int(self.retries), 1) + 1):
            try:
                response, tokens = llm.chat(
                    prompt=current_prompt,
                    system=_SYSTEM_PROMPT,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                total_tokens += tokens
                raw = _extract_json_object(response)
                proposal = self._validate_proposal(
                    raw=raw,
                    kernel_name=kernel_name,
                    parameter_space=parameter_space,
                    guardrails=guardrails,
                    iteration=iteration,
                    attempt_number=attempt_number,
                    max_attempts=max_attempts,
                    evaluated_signatures=evaluated_signatures,
                    failed_directions=failed_directions,
                    continuation_direction=continuation_direction,
                )
                _validate_with_candidate_tool(
                    [proposal], self.candidate_validator
                )
                proposal["metadata"] = {
                    "model": getattr(llm, "model_spec", effective_model),
                    "total_tokens": total_tokens,
                    "attempts": retry,
                }
                return proposal
            except Exception as error:
                last_error = error
                logger.warning(
                    "event=controlled_escape_generation_retry attempt=%d retry=%d error=%s",
                    attempt_number,
                    retry,
                    error,
                )
                errors.append(str(error))
                # Repeat every rejection so far, not just the latest one, so the
                # model cannot oscillate between two invalid answers.
                current_prompt = (
                    prompt
                    + "\n\nYour previous responses were rejected:\n"
                    + "\n".join(
                        f"{index}. {message}" for index, message in enumerate(errors, 1)
                    )
                    + "\nPick one entry from available_directions, set its parameter "
                    "to one of its crossing_values, and copy its guardrail_id, "
                    "parameter, and direction into boundary_crossed. Return one "
                    "JSON object that respects every hard guardrail."
                )
                if retry < max(int(self.retries), 1):
                    time.sleep(self.retry_base_seconds * (2 ** (retry - 1)))
        raise ControlledEscapeError(
            f"controlled escape attempt {attempt_number} failed: {last_error}"
        ) from last_error

    @staticmethod
    def _build_prompt(**context: Any) -> str:
        continuation = context.get("continuation_direction")
        instruction = (
            "Continue in exactly continuation_direction; do not switch boundaries."
            if continuation
            else "Choose the highest-ranked entry in available_directions."
        )
        return instruction + "\n\n" + json.dumps(context, indent=2, default=str)

    @staticmethod
    def _validate_proposal(
        *,
        raw: dict[str, Any],
        kernel_name: str,
        parameter_space: dict[str, Any],
        guardrails: dict[str, Any],
        iteration: int,
        attempt_number: int,
        max_attempts: int,
        evaluated_signatures: set[str],
        failed_directions: list[str],
        continuation_direction: dict[str, Any] | None,
    ) -> dict[str, Any]:
        expected = raw.get("expected_speedup_range")
        if not isinstance(expected, dict):
            expected = {"min": 0.0, "max": 0.0}
        wrapper = {
            "parameters": raw.get("parameters"),
            "reasoning": raw.get("reasoning"),
            "hypothesis": raw.get("hypothesis"),
            "exploitation_or_exploration": "exploration",
            "expected_speedup_range": expected,
            "search_region": "controlled soft-guardrail escape",
            "priority_basis": "controlled_escape",
        }
        normalized, unverified = _normalize_and_validate_proposals(
            [wrapper],
            kernel_name=kernel_name,
            parameter_space=parameter_space,
            hard_guardrails=list(guardrails.get("hard_guardrails") or []),
            soft_guardrails=list(guardrails.get("soft_guardrails") or []),
            allow_soft_guardrail_violation=True,
            batch_size=1,
            iteration=iteration,
            phase="informed",
            evaluated_signatures=evaluated_signatures,
        )
        proposal = normalized[0]
        violations = soft_guardrail_violations(
            list(guardrails.get("soft_guardrails") or []), proposal["parameters"]
        )
        if not violations:
            raise ValueError("proposal does not cross an enforceable soft guardrail")

        boundary = raw.get("boundary_crossed")
        if not isinstance(boundary, dict):
            raise ValueError("boundary_crossed must be an object")
        guardrail_id = str(boundary.get("guardrail_id") or "")
        parameter = str(boundary.get("parameter") or "")
        direction = str(boundary.get("direction") or "").lower()
        matching = [
            violation
            for violation in violations
            if violation["guardrail_id"] == guardrail_id
            and any(item["parameter"] == parameter for item in violation["crossed"])
        ]
        if not matching:
            raise ValueError(
                "boundary_crossed does not identify a soft boundary actually crossed"
            )
        crossed_item = next(
            item
            for item in matching[0]["crossed"]
            if item["parameter"] == parameter
        )
        allowed_values = crossed_item.get("allowed_values") or []
        new_value = crossed_item.get("value")
        # The direction follows from the value, so derive it rather than
        # rejecting a mislabeled but otherwise valid proposal.
        direction = (
            _numeric_direction(new_value, list(allowed_values))
            or (direction if direction else str(new_value).lower())
        )
        direction_key = f"{guardrail_id}:{parameter}:{direction}"
        if direction_key in failed_directions:
            raise ValueError(
                f"direction {direction_key} already failed: {parameter}={new_value!r} "
                f"is outside allowed_values {allowed_values} on the {direction} side, "
                "which was already tried without improvement; choose a different "
                "entry from available_directions"
            )
        if continuation_direction:
            required = (
                str(continuation_direction.get("guardrail_id") or ""),
                str(continuation_direction.get("parameter") or ""),
                str(continuation_direction.get("direction") or "").lower(),
            )
            if (guardrail_id, parameter, direction) != required:
                raise ValueError("continuation proposal switched escape direction")

        proposal["config_id"] = (
            f"{kernel_name}_LASeR_ESC_{iteration:03d}_{attempt_number:02d}"
        )
        proposal["is_controlled_escape"] = True
        proposal["boundary_crossed"] = {
            "guardrail_id": guardrail_id,
            "parameter": parameter,
            "direction": direction,
        }
        proposal["direction_key"] = direction_key
        proposal["direction_ranking"] = (
            raw.get("direction_ranking")
            if isinstance(raw.get("direction_ranking"), list)
            else []
        )
        proposal["attempt_number"] = attempt_number
        proposal["remaining_attempts"] = max(max_attempts - attempt_number, 0)
        proposal["soft_guardrail_violations"] = violations
        proposal["unverified_hard_guardrails"] = unverified
        return proposal


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("controlled escape response must be one JSON object")
    return parsed
