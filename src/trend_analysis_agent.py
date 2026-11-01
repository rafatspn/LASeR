"""Empirical trend-analysis agent for LASeR's tuning feedback loop.

The paper places trend analysis after every evaluated configuration batch.  It
must reason from measurements (rather than the static pre-tuning prediction)
and return guidance that the tuning agent can use on its next pass.  This
module keeps that boundary independent of LangGraph so it is also usable as a
plain tool in tests or by another orchestrator.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import defaultdict
from typing import Any

from analysis import AnalysisLLMClient, OpenRouterClient
from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)

_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"
_VALID_TRENDS = {
    "increasing",
    "decreasing",
    "peaked",
    "categorical_win",
    "complex",
    "insufficient",
}
_VALID_CONFIDENCE = {"high", "medium", "low"}


_SYSTEM_PROMPT = """\
You are the Trend Analysis Agent for LASeR, an HPC autotuning system.

Analyze only measured configuration-speedup pairs. Static predictions are not
evidence and must not determine your verdict. For every tuning parameter:

- increasing: larger numeric values consistently improve speedup.
- decreasing: larger numeric values consistently reduce speedup.
- peaked: an interior numeric region beats values on both sides.
- categorical_win: one or more discrete values consistently outperform peers.
- complex: the observations are contradictory or strongly confounded.
- insufficient: fewer than three successful evaluations, or only one value.

Use high confidence only with at least five measurements, multiple tested
values, and a clear pattern. Identify useful joint trends when two parameters
explain the data better together. Positive trends should recommend continuing
in the improving direction. Clear negative trends may recommend a future soft
guardrail, but never a hard guardrail. Hard legality rules cannot be inferred
from performance data.

Return ONLY a valid JSON object with this shape:
{
  "parameter_trends": {
    "<parameter>": {
      "observed_trend": "increasing | decreasing | peaked | categorical_win | complex | insufficient",
      "confidence": "high | medium | low",
      "peak_region": "string or null",
      "winning_values": ["values"] or null,
      "trend_summary": "measurement-grounded explanation",
      "recommended_action": "specific next-search instruction"
    }
  },
  "joint_trends": [
    {
      "parameters": ["parameter_a", "parameter_b"],
      "joint_observation": "string",
      "recommended_joint_focus": "string"
    }
  ],
  "overall_assessment": "string",
  "recommended_search_focus": "string"
}
No markdown or preamble.
"""


class TrendAnalysisError(RuntimeError):
    """Trend-analysis failure with accumulated LLM usage."""

    def __init__(self, message: str, total_tokens: int, attempts: int) -> None:
        super().__init__(message)
        self.total_tokens = total_tokens
        self.attempts = attempts


class TrendAnalysisAgent:
    """Stateless tool that turns evaluated configurations into trend guidance."""

    agent_name = "trend_analysis_agent"

    def __init__(
        self,
        *,
        client: AnalysisLLMClient | None = None,
        model: str | None = None,
        api_base: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout_seconds: float = 600,
        retries: int = 3,
        retry_base_seconds: float = 1.0,
    ) -> None:
        self.client = client
        self.model = model
        self.api_base = api_base
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.retry_base_seconds = retry_base_seconds

    def run(
        self,
        *,
        evaluation_history: list[dict[str, Any]],
        parameter_space: dict[str, Any],
        kernel_name: str = "unknown",
        iteration: int = 0,
    ) -> dict[str, Any]:
        """Analyze successful evaluations and always return a usable verdict."""
        return analyze_evaluation_trends(
            evaluation_history=evaluation_history,
            parameter_space=parameter_space,
            kernel_name=kernel_name,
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


def analyze_evaluation_trends(
    *,
    evaluation_history: list[dict[str, Any]],
    parameter_space: dict[str, Any],
    kernel_name: str = "unknown",
    iteration: int = 0,
    client: AnalysisLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    timeout_seconds: float = 600,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Return deterministic statistics enriched by one validated LLM verdict.

    Numeric counts, means, and maxima are calculated locally and never accepted
    from the model. If the LLM is unavailable or returns invalid output, the
    locally inferred trends remain useful to the tuning loop.
    """
    successful = _successful_evaluations(evaluation_history, parameter_space)
    deterministic = _deterministic_result(
        successful=successful,
        parameter_space=parameter_space,
        kernel_name=kernel_name,
        iteration=iteration,
    )
    effective_model = (
        model
        or os.getenv("LASER_TREND_MODEL")
        or os.getenv("LASER_TUNING_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )

    # The paper requires several observations before empirical guidance exists.
    # Avoid an unnecessary LLM call (and API-key requirement) until then.
    if len(successful) < 3:
        deterministic["metadata"].update(
            {
                "status": "insufficient_data",
                "model": effective_model,
                "total_tokens": 0,
                "attempts": 0,
                "elapsed_seconds": 0.0,
            }
        )
        return deterministic

    try:
        llm = client or OpenRouterClient(
            model_spec=effective_model,
            base_url=api_base,
            timeout_seconds=timeout_seconds,
        )
    except Exception as error:
        deterministic["metadata"].update(
            {
                "status": "fallback",
                "model": effective_model,
                "total_tokens": 0,
                "attempts": 0,
                "elapsed_seconds": 0.0,
                "error": str(error),
            }
        )
        logger.warning(
            "event=trend_analysis_client_unavailable kernel=%s error=%s",
            kernel_name,
            error,
        )
        return deterministic
    prompt = _build_prompt(successful, parameter_space, deterministic)
    current_prompt = prompt
    total_tokens = 0
    started = time.monotonic()
    last_error: Exception | None = None
    attempt_limit = max(retries, 1)

    logger.info(
        "event=trend_analysis_started kernel=%s iteration=%d evaluations=%d model=%s",
        kernel_name,
        iteration,
        len(successful),
        llm.model_spec,
    )

    for attempt in range(1, attempt_limit + 1):
        try:
            response, tokens = llm.chat(
                prompt=current_prompt,
                system=_SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total_tokens += tokens
            raw = _extract_json_object(response)
            result = _merge_llm_verdict(deterministic, raw, parameter_space)
            result["metadata"].update(
                {
                    "status": "ok",
                    "model": llm.model_spec,
                    "total_tokens": total_tokens,
                    "attempts": attempt,
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
            logger.info(
                "event=trend_analysis_completed kernel=%s iteration=%d "
                "attempts=%d total_tokens=%d",
                kernel_name,
                iteration,
                attempt,
                total_tokens,
            )
            return result
        except Exception as error:  # malformed model output is recoverable here
            last_error = error
            logger.warning(
                "event=trend_analysis_retry iteration=%d attempt=%d error=%s",
                iteration,
                attempt,
                error,
            )
            current_prompt = (
                prompt
                + "\n\nYour previous response was invalid: "
                + str(error)
                + "\nReturn only corrected JSON matching the requested schema."
            )
            if attempt < attempt_limit:
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))

    deterministic["metadata"].update(
        {
            "status": "fallback",
            "model": llm.model_spec,
            "total_tokens": total_tokens,
            "attempts": attempt_limit,
            "elapsed_seconds": time.monotonic() - started,
            "error": str(last_error),
        }
    )
    logger.warning(
        "event=trend_analysis_fallback kernel=%s iteration=%d error=%s",
        kernel_name,
        iteration,
        last_error,
    )
    return deterministic


def _successful_evaluations(
    history: list[dict[str, Any]],
    parameter_space: dict[str, Any],
) -> list[dict[str, Any]]:
    expected = set(parameter_space)
    successful: list[dict[str, Any]] = []
    for record in history:
        if not isinstance(record, dict):
            continue
        if record.get("status") not in (None, "success"):
            continue
        parameters = record.get("parameters")
        speedup = record.get("speedup")
        if not isinstance(parameters, dict) or not expected.issubset(parameters):
            continue
        if isinstance(speedup, bool) or not isinstance(speedup, (int, float)):
            continue
        if not math.isfinite(float(speedup)):
            continue
        successful.append(record)
    return successful


def _deterministic_result(
    *,
    successful: list[dict[str, Any]],
    parameter_space: dict[str, Any],
    kernel_name: str,
    iteration: int,
) -> dict[str, Any]:
    parameter_trends: dict[str, dict[str, Any]] = {}
    for name, specification in parameter_space.items():
        grouped: dict[str, list[float]] = defaultdict(list)
        originals: dict[str, Any] = {}
        for record in successful:
            value = record["parameters"][name]
            key = _value_key(value)
            originals[key] = value
            grouped[key].append(float(record["speedup"]))

        value_summary = {
            key: {
                "value": originals[key],
                "n_evaluations": len(values),
                "mean_speedup": sum(values) / len(values),
                "best_speedup": max(values),
            }
            for key, values in grouped.items()
        }
        trend, confidence, peak, winners, summary = _infer_trend(
            value_summary=value_summary,
            n_evaluations=len(successful),
            specification=specification if isinstance(specification, dict) else {},
        )
        parameter_trends[name] = {
            "parameter": name,
            "observed_trend": trend,
            "confidence": confidence,
            "n_evaluations": len(successful),
            "n_distinct_values": len(value_summary),
            "value_summary": value_summary,
            "peak_region": peak,
            "winning_values": winners,
            "trend_summary": summary,
            "recommended_action": _default_action(trend, confidence, peak, winners),
        }

    if successful:
        best = max(successful, key=lambda item: float(item["speedup"]))
        best_summary = (
            f"Best measured speedup is {float(best['speedup']):.4f} from "
            f"{best.get('config_id', 'an evaluated configuration')}."
        )
    else:
        best_summary = "No successful measured configuration is available."
    return {
        "phase": "trend_analysis",
        "kernel": kernel_name,
        "iteration": iteration,
        "n_evaluations_analyzed": len(successful),
        "parameter_trends": parameter_trends,
        "joint_trends": [],
        "overall_assessment": best_summary,
        "recommended_search_focus": _combined_focus(parameter_trends),
        "metadata": {},
    }


def _infer_trend(
    *,
    value_summary: dict[str, dict[str, Any]],
    n_evaluations: int,
    specification: dict[str, Any],
) -> tuple[str, str, str | None, list[Any] | None, str]:
    if n_evaluations < 3 or len(value_summary) < 2:
        return (
            "insufficient",
            "low",
            None,
            None,
            "Fewer than three measurements or fewer than two distinct values.",
        )

    entries = list(value_summary.values())
    numeric = all(
        isinstance(item["value"], (int, float))
        and not isinstance(item["value"], bool)
        for item in entries
    )
    confidence = "high" if n_evaluations >= 5 and len(entries) >= 3 else "medium"

    if numeric:
        ordered = sorted(entries, key=lambda item: float(item["value"]))
        means = [float(item["mean_speedup"]) for item in ordered]
        values = [item["value"] for item in ordered]
        best_index = max(range(len(means)), key=means.__getitem__)
        scale = max(max(abs(value) for value in means), 1e-12)
        margin = 0.02 * scale
        if (
            len(means) >= 3
            and 0 < best_index < len(means) - 1
            and means[best_index] > means[0] + margin
            and means[best_index] > means[-1] + margin
        ):
            peak = str(values[best_index])
            return (
                "peaked",
                confidence,
                peak,
                [values[best_index]],
                f"The best grouped mean occurs at interior value {peak} and "
                "degrades on both sampled sides.",
            )

        differences = [right - left for left, right in zip(means, means[1:])]
        tolerance = 0.005 * scale
        positive = sum(delta > tolerance for delta in differences)
        negative = sum(delta < -tolerance for delta in differences)
        required = max(1, math.ceil(len(differences) * 0.67))
        if positive >= required and positive > negative:
            return (
                "increasing",
                confidence,
                None,
                [values[-1]],
                "Grouped mean speedup generally rises with larger values.",
            )
        if negative >= required and negative > positive:
            return (
                "decreasing",
                confidence,
                None,
                [values[0]],
                "Grouped mean speedup generally falls with larger values.",
            )

    ranked = sorted(entries, key=lambda item: item["mean_speedup"], reverse=True)
    if len(ranked) >= 2:
        scale = max(abs(float(ranked[0]["mean_speedup"])), 1e-12)
        separation = (
            float(ranked[0]["mean_speedup"])
            - float(ranked[1]["mean_speedup"])
        ) / scale
        declared_values = specification.get("values")
        categorical = isinstance(declared_values, list) and not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in declared_values
        )
        if categorical and separation >= 0.02:
            winner = ranked[0]["value"]
            return (
                "categorical_win",
                confidence,
                None,
                [winner],
                f"Value {winner!r} has the strongest grouped mean speedup.",
            )

    return (
        "complex",
        "low" if n_evaluations < 5 else "medium",
        None,
        None,
        "Measured grouped means do not show a consistent one-dimensional pattern.",
    )


def _default_action(
    trend: str,
    confidence: str,
    peak_region: str | None,
    winning_values: list[Any] | None,
) -> str:
    if trend == "increasing":
        return "Continue testing larger legal values while varying interacting parameters."
    if trend == "decreasing":
        if confidence == "high":
            return "Prefer smaller legal values and consider a soft guardrail against the degrading upper direction."
        return "Test more values before constraining the degrading upper direction."
    if trend == "peaked":
        return f"Concentrate near the measured peak region {peak_region}."
    if trend == "categorical_win":
        return f"Prefer the empirically winning values {winning_values}."
    if trend == "complex":
        return "Explore jointly with other parameters to reduce confounding."
    return "Continue diverse exploration until enough empirical evidence exists."


def _combined_focus(parameter_trends: dict[str, dict[str, Any]]) -> str:
    useful = [
        f"{name}: {trend['recommended_action']}"
        for name, trend in parameter_trends.items()
        if trend["observed_trend"] != "insufficient"
    ]
    return " ".join(useful) or "Continue diverse exploration to collect trend evidence."


def _build_prompt(
    successful: list[dict[str, Any]],
    parameter_space: dict[str, Any],
    deterministic: dict[str, Any],
) -> str:
    measurements = [
        {
            "config_id": record.get("config_id"),
            "parameters": record["parameters"],
            "speedup": record["speedup"],
            "iteration": record.get("iteration"),
        }
        for record in successful
    ]
    payload = {
        "measurements": measurements,
        "parameter_space": parameter_space,
        "locally_computed_group_statistics": {
            name: trend["value_summary"]
            for name, trend in deterministic["parameter_trends"].items()
        },
    }
    return (
        "Analyze the empirical trends and provide next-search guidance. Treat the "
        "locally computed statistics as exact.\n\n"
        + json.dumps(payload, indent=2, default=str)
    )


def _merge_llm_verdict(
    deterministic: dict[str, Any],
    raw: dict[str, Any],
    parameter_space: dict[str, Any],
) -> dict[str, Any]:
    raw_trends = raw.get("parameter_trends")
    if not isinstance(raw_trends, dict):
        raise ValueError("parameter_trends must be a JSON object")

    for name in parameter_space:
        canonical = deterministic["parameter_trends"][name]
        model_trend = raw_trends.get(name)
        if not isinstance(model_trend, dict):
            continue
        observed = str(model_trend.get("observed_trend") or "")
        confidence = str(model_trend.get("confidence") or "")
        if observed not in _VALID_TRENDS:
            raise ValueError(f"unsupported trend {observed!r} for {name}")
        if confidence not in _VALID_CONFIDENCE:
            raise ValueError(f"unsupported confidence {confidence!r} for {name}")
        # Insufficient sampling cannot be upgraded by prose from the model.
        if canonical["observed_trend"] == "insufficient":
            continue
        if confidence == "high" and canonical["n_evaluations"] < 5:
            confidence = "medium"
        canonical.update(
            {
                "observed_trend": observed,
                "confidence": confidence,
                "peak_region": model_trend.get("peak_region"),
                "winning_values": model_trend.get("winning_values"),
                "trend_summary": _nonempty_text(
                    model_trend.get("trend_summary"), canonical["trend_summary"]
                ),
                "recommended_action": _nonempty_text(
                    model_trend.get("recommended_action"),
                    canonical["recommended_action"],
                ),
            }
        )

    joint_trends: list[dict[str, Any]] = []
    for raw_joint in raw.get("joint_trends") or []:
        if not isinstance(raw_joint, dict):
            continue
        parameters = raw_joint.get("parameters")
        if not isinstance(parameters, list) or len(parameters) < 2:
            continue
        if any(name not in parameter_space for name in parameters):
            continue
        joint_trends.append(
            {
                "parameters": parameters,
                "joint_observation": _nonempty_text(
                    raw_joint.get("joint_observation"), "Observed joint effect."
                ),
                "recommended_joint_focus": _nonempty_text(
                    raw_joint.get("recommended_joint_focus"),
                    "Continue joint exploration.",
                ),
            }
        )
    deterministic["joint_trends"] = joint_trends
    deterministic["overall_assessment"] = _nonempty_text(
        raw.get("overall_assessment"), deterministic["overall_assessment"]
    )
    deterministic["recommended_search_focus"] = _nonempty_text(
        raw.get("recommended_search_focus"),
        _combined_focus(deterministic["parameter_trends"]),
    )
    return deterministic


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("trend analysis response must be a JSON object")
    return parsed


def _value_key(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def _nonempty_text(value: Any, fallback: str) -> str:
    text = "" if value is None else str(value).strip()
    return text or fallback
