"""Tool-calling guardrail agent for LASeR.

The agent follows the two-tier policy described by the LASeR paper and used
by SAGA: hard guardrails encode immutable legality/correctness constraints,
while soft guardrails are mutable, empirically supported performance hints.
At cold start there is no performance evidence, so soft guardrail creation is
intentionally disabled even though the tool is available for later phases.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Protocol

from analysis import AnalysisLLMClient, OpenRouterClient
from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)

_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"
_HARD_ORIGINS = {
    "user_provided",
    "compilation_error",
    "execution_error",
    "guardrail_agent_reasoning",
    "preloaded_csv_failure",
    "dependency_analysis",
    "scanner_analysis",
    "already_evaluated",
}
_SOFT_ORIGINS = {
    "guardrail_agent_reasoning",
    "trend_based_degradation",
    "perturbation_feedback",
}


_SYSTEM_PROMPT = """\
You are the Guardrail Agent for LASeR, an HPC autotuning system. You decide
whether supplied evidence warrants an immutable hard guardrail, a mutable soft
guardrail, or no guardrail. Guardrails MUST be created by invoking one of your
two tools. Never emit a guardrail as plain text.

HARD GUARDRAIL POLICY (the forbidden region):
- Hard guardrails are absolute, immutable legality or correctness rules.
- A violating configuration must be capable of failing compilation, failing
  at launch/runtime, producing a wrong result, or violating a non-negotiable
  user, hardware, or dependency constraint.
- Every user_hard_constraint is hard and has highest authority. Never weaken,
  reinterpret, or skip it.
- Concrete illegal values/combinations from per-parameter analysis are hard.
- Evidence-backed synthesis constraints marked hard and concrete joint
  legality formulas are hard.
- Backend-specific limits are hard when SAGA treats them as legal bounds:
  GPU workgroup/thread-block limits, CPU thread parameters capped at physical
  cores, unsafe parallel regions, divisibility rules, and parameter
  dependencies required for valid execution.
- Be precise and do not exclude a larger region than the evidence supports.
- Performance preferences, likely-optimal regions, parameter rankings,
  bottleneck predictions, and legal-but-wasteful values are NEVER hard.

SOFT GUARDRAIL POLICY (the temporarily unpromising region):
- Soft guardrails are mutable performance hints; configurations outside them
  remain legal and correct.
- Do not create soft guardrails at cold start. Static analysis, synthesis,
  promising-region predictions, and severity=soft suggestions are hypotheses,
  not empirical evidence.
- Create a soft guardrail only after several successful evaluations establish
  a clear negative/degrading performance trend. SAGA requires at least five
  supporting evaluations, high confidence, an unambiguous trend, and a rule
  that does not exclude the current best configuration.
- Soft guardrails may later expand after good performance is observed outside
  the current boundary, and only controlled escape may deliberately violate
  them.

SOURCE/ORIGIN MAPPING:
- User constraint -> user_provided.
- Analyzer/synthesizer illegal value, hard missing constraint, hardware limit,
  or other grounded cold-start inference -> scanner_analysis,
  dependency_analysis, or guardrail_agent_reasoning as appropriate.
- Empirical degradation -> trend_based_degradation.
- Successful/failed controlled escape feedback -> perturbation_feedback.

Inspect all supplied evidence. For every warranted guardrail, call exactly the
matching creation tool once. Do not duplicate equivalent constraints. If a
candidate is merely uncertain, advisory, legal-but-wasteful, or unsupported,
create nothing for it. When all evidence has been handled, respond with a
short completion statement and make no further tool calls.
"""


_TREND_UPDATE_SYSTEM_PROMPT = """\
You are the Guardrail Agent for LASeR, an HPC autotuning system. You receive
the empirical verdict produced by the Trend Analysis Agent and decide how the
mutable soft guardrails should change.

A soft guardrail is a performance-based search hint, never a legality rule.
Configurations outside it remain legal. Hard guardrails are reference-only and
must never be changed here.

Use action="update" only when all are true:
- trend confidence is high;
- at least five successful evaluations support the trend;
- the trend is unambiguous (not complex or insufficient);
- the proposed hint retains the current best configuration.

Use action="no_change" for medium/low confidence, fewer than five evaluations,
complex/insufficient evidence, or a hint that would discard the current best.
Use action="expand" only when measurements show promise outside an existing
soft boundary; set perturbation_candidate=true. Expansions are recorded for a
future controlled-escape phase and are not applied by this update step.

For a new or updated constraint, cite the empirical direction, concrete tested
values or peak/winners, and evidence count. Output ONLY valid JSON:
{
  "soft_guardrail_updates": [
    {
      "guardrail_id": "existing SG id or empty string for a new guardrail",
      "parameter": "parameter name or list of parameter names",
      "action": "update | expand | no_change",
      "previous_constraint": "existing constraint or empty string",
      "new_constraint": "new constraint or null",
      "reasoning": "evidence-grounded explanation",
      "confidence": 0.0,
      "perturbation_candidate": false,
      "best_configuration_preserved": true
    }
  ],
  "overall_reasoning": "brief summary"
}
No markdown or preamble.
"""


_FAILURE_UPDATE_SYSTEM_PROMPT = """\
You are the Guardrail Agent for LASeR, an HPC autotuning system. One or more
concrete configurations failed while LASeR tried to compile or run them after
configuration generation.

Your only task in this mode is to decide whether the failures establish a new
immutable hard guardrail. Invoke create_hard_guardrail for every warranted,
non-duplicate rule. Do not create or modify soft guardrails.

Rules:
- A hard guardrail must describe a configuration that can fail compilation,
  launch, or runtime, or produce an invalid result.
- Prefer the narrowest rule supported by the evidence. A single failure usually
  supports excluding only that exact parameter combination unless its diagnostic
  proves a broader parameter rule.
- Do not turn transient infrastructure errors, missing baseline data, or mere
  performance degradation into hard guardrails.
- Use origin="execution_error" for a runtime/launch failure and
  origin="compilation_error" when the diagnostic specifically identifies a
  compilation failure.
- Existing hard guardrails are immutable and must be preserved. Do not duplicate
  an equivalent existing rule.

When every failure has been considered, respond with a short completion
statement and make no further tool calls.
"""


GUARDRAIL_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "create_hard_guardrail",
            "description": (
                "Create one immutable legality/correctness constraint. Use only "
                "when violating it can fail, be invalid, or produce wrong results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parameters": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "All tuning parameters constrained by the rule.",
                    },
                    "constraint": {
                        "type": "string",
                        "description": "Precise symbolic or plain-English legality rule.",
                    },
                    "origin": {
                        "type": "string",
                        "enum": sorted(_HARD_ORIGINS),
                    },
                    "reason": {
                        "type": "string",
                        "description": "Concrete evidence showing why the rule is hard.",
                    },
                },
                "required": ["parameters", "constraint", "origin", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_soft_guardrail",
            "description": (
                "Create one mutable performance hint from an empirically observed "
                "negative trend. Never use at cold start or for legality rules."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "parameters": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Tuning parameters covered by the hint.",
                    },
                    "constraint": {
                        "type": "string",
                        "description": (
                            "Specific search hint naming the empirically unpromising "
                            "values or direction and its evidence."
                        ),
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                    },
                    "origin": {
                        "type": "string",
                        "enum": sorted(_SOFT_ORIGINS),
                    },
                    "iteration_added": {"type": "integer", "minimum": 1},
                },
                "required": [
                    "parameters",
                    "constraint",
                    "confidence",
                    "origin",
                    "iteration_added",
                ],
                "additionalProperties": False,
            },
        },
    },
]


class GuardrailLLMClient(Protocol):
    """Minimal tool-calling client interface used by the guardrail agent."""

    model_spec: str

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> tuple[dict[str, Any], int]:
        """Return an assistant message and total token usage."""


class OpenRouterToolClient(OpenRouterClient):
    """OpenRouter client variant that exposes chat-completion tool calls."""

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> tuple[dict[str, Any], int]:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(  # noqa: S310 - configured HTTPS API
                request,
                timeout=self.timeout_seconds,
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"Guardrail LLM API returned HTTP {error.code}: {details}"
            ) from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(f"Guardrail LLM API request failed: {error}") from error

        try:
            message = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError(
                "Guardrail LLM API response did not contain an assistant message"
            ) from error
        if not isinstance(message, dict):
            raise RuntimeError("Guardrail LLM assistant message was not an object")

        usage = body.get("usage") or {}
        content = message.get("content") or ""
        tokens = int(usage.get("total_tokens") or len(str(content).split()) * 2)
        return message, tokens


class GuardrailAgentError(RuntimeError):
    """Raised when the guardrail agent cannot complete its tool-calling loop."""


def create_hard_guardrail(
    *,
    guardrail_id: str,
    parameters: list[str],
    constraint: str,
    origin: str,
    reason: str,
) -> dict[str, Any]:
    """Construct one SAGA-compatible immutable hard guardrail."""
    normalized_parameters = _normalize_parameters(parameters)
    normalized_constraint = _required_text(constraint, "constraint")
    normalized_reason = _required_text(reason, "reason")
    if origin not in _HARD_ORIGINS:
        raise ValueError(f"unsupported hard-guardrail origin: {origin!r}")
    return {
        "id": _required_text(guardrail_id, "guardrail_id"),
        "guardrail_type": "hard",
        "parameters": normalized_parameters,
        "constraint": normalized_constraint,
        "origin": origin,
        "reason": normalized_reason,
        "immutable": True,
    }


def create_soft_guardrail(
    *,
    guardrail_id: str,
    parameters: list[str],
    constraint: str,
    confidence: float,
    origin: str,
    iteration_added: int,
) -> dict[str, Any]:
    """Construct one SAGA-compatible mutable soft guardrail."""
    normalized_parameters = _normalize_parameters(parameters)
    normalized_constraint = _required_text(constraint, "constraint")
    try:
        normalized_confidence = float(confidence)
    except (TypeError, ValueError) as error:
        raise ValueError("confidence must be a number") from error
    if not 0.0 <= normalized_confidence <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")
    if origin not in _SOFT_ORIGINS:
        raise ValueError(f"unsupported soft-guardrail origin: {origin!r}")
    if not isinstance(iteration_added, int) or iteration_added < 1:
        raise ValueError("iteration_added must be a positive integer")
    return {
        "id": _required_text(guardrail_id, "guardrail_id"),
        "parameters": normalized_parameters,
        "guardrail_type": "soft",
        "constraint": normalized_constraint,
        "confidence": normalized_confidence,
        "origin": origin,
        "iteration_added": iteration_added,
        "history": [],
    }


def update_hard_guardrails_from_failures(
    *,
    current_guardrails: dict[str, Any],
    failed_evaluations: list[dict[str, Any]],
    parameter_space: dict[str, Any],
    iteration: int,
    client: GuardrailLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_steps: int = 16,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Add hard guardrails supported by post-generation execution failures.

    Existing hard and soft guardrails are preserved. The guardrail LLM is only
    called when at least one configuration from the current batch has an
    ``execution_failed`` status, and it is exposed only the hard-guardrail tool.
    """
    snapshot = deepcopy(current_guardrails)
    snapshot.setdefault("hard_guardrails", [])
    snapshot.setdefault("soft_guardrails", [])
    snapshot.setdefault("metadata", {})
    failures = [
        deepcopy(record)
        for record in failed_evaluations
        if isinstance(record, dict)
        and str(record.get("status") or "").lower() == "execution_failed"
    ]
    effective_model = (
        model
        or os.getenv("LASER_GUARDRAIL_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )

    if not failures:
        snapshot["metadata"]["failure_update"] = {
            "status": "no_failures",
            "iteration": iteration,
            "model": effective_model,
            "failed_evaluations": 0,
            "added_guardrail_ids": [],
            "total_tokens": 0,
            "llm_calls": 0,
            "tool_calls": 0,
            "elapsed_seconds": 0.0,
        }
        return snapshot

    llm = client or OpenRouterToolClient(
        model_spec=effective_model,
        base_url=api_base,
    )
    prompt = _build_failure_update_prompt(
        current_guardrails=snapshot,
        failed_evaluations=failures,
        parameter_space=parameter_space,
        iteration=iteration,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _FAILURE_UPDATE_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    hard_guardrails = snapshot["hard_guardrails"]
    parameter_names = set(parameter_space)
    added_ids: list[str] = []
    total_tokens = 0
    llm_calls = 0
    tool_calls = 0
    completion_message = ""
    started = time.monotonic()
    status = "ok"
    error_text = ""

    logger.info(
        "event=hard_guardrail_failure_update_started iteration=%d failures=%d "
        "model=%s",
        iteration,
        len(failures),
        llm.model_spec,
    )

    try:
        for _step in range(1, max(max_steps, 1) + 1):
            message, tokens, attempts = _call_with_retry(
                client=llm,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                retries=retries,
                retry_base_seconds=retry_base_seconds,
                tools=[GUARDRAIL_TOOLS[0]],
            )
            llm_calls += attempts
            total_tokens += tokens
            assistant_message = _assistant_message(message)
            messages.append(assistant_message)
            pending_calls = assistant_message.get("tool_calls") or []

            if not pending_calls:
                completion_message = str(assistant_message.get("content") or "")
                break

            for raw_call in pending_calls:
                tool_calls += 1
                call_id, tool_name, arguments = _parse_tool_call(raw_call)
                before_count = len(hard_guardrails)
                try:
                    if tool_name != "create_hard_guardrail":
                        raise ValueError(
                            "failure feedback can only create hard guardrails"
                        )
                    result = _execute_tool(
                        tool_name=tool_name,
                        arguments=arguments,
                        parameter_names=parameter_names,
                        phase="evaluation_feedback",
                        successful_evaluations=0,
                        hard_guardrails=hard_guardrails,
                        soft_guardrails=snapshot["soft_guardrails"],
                    )
                    if len(hard_guardrails) > before_count:
                        added_ids.append(result["id"])
                    response = {"ok": True, "guardrail": result}
                    logger.info(
                        "event=hard_guardrail_failure_tool_completed "
                        "guardrail_id=%s",
                        result["id"],
                    )
                except Exception as error:
                    response = {"ok": False, "error": str(error)}
                    logger.warning(
                        "event=hard_guardrail_failure_tool_rejected error=%s",
                        error,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tool_name,
                        "content": json.dumps(response, default=str),
                    }
                )
        else:
            raise GuardrailAgentError(
                "hard-guardrail failure update exceeded its tool-call step limit"
            )
    except Exception as error:
        status = "error"
        error_text = str(error)
        logger.warning(
            "event=hard_guardrail_failure_update_failed iteration=%d error=%s",
            iteration,
            error,
        )

    snapshot["timestamp"] = datetime.now(timezone.utc).isoformat()
    snapshot["metadata"]["failure_update"] = {
        "status": status,
        "iteration": iteration,
        "model": llm.model_spec,
        "failed_evaluations": len(failures),
        "added_guardrail_ids": added_ids,
        "total_tokens": total_tokens,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "elapsed_seconds": time.monotonic() - started,
        "agent_completion": completion_message,
    }
    if error_text:
        snapshot["metadata"]["failure_update"]["error"] = error_text
    logger.info(
        "event=hard_guardrail_failure_update_completed iteration=%d status=%s "
        "added=%s",
        iteration,
        status,
        added_ids,
    )
    return snapshot


def update_soft_guardrails_from_trends(
    *,
    current_guardrails: dict[str, Any],
    trend_analysis: dict[str, Any],
    evaluation_history: list[dict[str, Any]],
    parameter_space: dict[str, Any],
    iteration: int,
    client: AnalysisLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout_seconds: float = 120,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Apply SAGA-style trend decisions to LASeR's soft guardrail snapshot.

    The trend agent detects empirical patterns. This guardrail step is a
    separate decision boundary: it receives those patterns, the existing
    guardrails, and the best measured configuration, then produces
    update/expand/no-change decisions. Only validated ``update`` decisions are
    applied. Existing hard guardrails are copied unchanged.
    """
    snapshot = deepcopy(current_guardrails)
    snapshot.setdefault("hard_guardrails", [])
    snapshot.setdefault("soft_guardrails", [])
    snapshot.setdefault("metadata", {})
    parameter_trends = _mapping(trend_analysis.get("parameter_trends"))
    eligible = {
        name: trend
        for name, trend in parameter_trends.items()
        if name in parameter_space and _trend_supports_soft_update(trend)
    }
    best_config, best_speedup = _best_successful_configuration(evaluation_history)
    effective_model = (
        model
        or os.getenv("LASER_GUARDRAIL_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )
    started = time.monotonic()

    if not eligible:
        snapshot["metadata"]["trend_update"] = {
            "status": "no_change",
            "iteration": iteration,
            "model": effective_model,
            "total_tokens": 0,
            "attempts": 0,
            "elapsed_seconds": 0.0,
            "updated_guardrail_ids": [],
            "perturbation_candidates": [],
            "soft_guardrail_updates": _no_change_decisions(
                parameter_trends, parameter_space
            ),
            "overall_reasoning": (
                "No parameter had high-confidence, unambiguous trend evidence "
                "from at least five successful evaluations."
            ),
        }
        return snapshot

    prompt = _build_trend_update_prompt(
        current_guardrails=snapshot,
        trend_analysis=trend_analysis,
        best_config=best_config,
        best_speedup=best_speedup,
    )
    total_tokens = 0
    attempts = 0
    raw_decision: dict[str, Any] | None = None
    error_text = ""

    try:
        llm = client or OpenRouterClient(
            model_spec=effective_model,
            base_url=api_base,
            timeout_seconds=timeout_seconds,
        )
        current_prompt = prompt
        for attempt in range(1, max(retries, 1) + 1):
            attempts = attempt
            try:
                response, tokens = llm.chat(
                    prompt=current_prompt,
                    system=_TREND_UPDATE_SYSTEM_PROMPT,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                total_tokens += tokens
                raw_decision = _extract_json_object(response)
                break
            except Exception as error:
                error_text = str(error)
                logger.warning(
                    "event=soft_guardrail_trend_retry iteration=%d attempt=%d "
                    "error=%s",
                    iteration,
                    attempt,
                    error,
                )
                current_prompt = (
                    prompt
                    + "\n\nYour previous response was invalid: "
                    + str(error)
                    + "\nReturn only corrected JSON matching the exact schema."
                )
                if attempt < max(retries, 1):
                    time.sleep(retry_base_seconds * (2 ** (attempt - 1)))
    except Exception as error:
        error_text = str(error)
        logger.warning(
            "event=soft_guardrail_trend_client_unavailable iteration=%d error=%s",
            iteration,
            error,
        )

    fallback = raw_decision is None
    if fallback:
        raw_decision = _fallback_trend_decision(
            eligible=eligible,
            best_config=best_config,
            current_soft_guardrails=snapshot["soft_guardrails"],
        )

    decisions, overall_reasoning = _normalize_trend_decision(
        raw_decision,
        parameter_trends=parameter_trends,
        parameter_space=parameter_space,
        current_soft_guardrails=snapshot["soft_guardrails"],
        best_config=best_config,
    )
    updated_ids, perturbation_candidates = _apply_soft_guardrail_decisions(
        snapshot["soft_guardrails"],
        decisions=decisions,
        iteration=iteration,
    )
    snapshot["timestamp"] = datetime.now(timezone.utc).isoformat()
    snapshot["metadata"]["trend_update"] = {
        "status": "fallback" if fallback else "ok",
        "iteration": iteration,
        "model": getattr(client, "model_spec", effective_model),
        "total_tokens": total_tokens,
        "attempts": attempts,
        "elapsed_seconds": time.monotonic() - started,
        "updated_guardrail_ids": updated_ids,
        "perturbation_candidates": perturbation_candidates,
        "soft_guardrail_updates": decisions,
        "overall_reasoning": overall_reasoning,
    }
    if error_text:
        snapshot["metadata"]["trend_update"]["error"] = error_text
    logger.info(
        "event=soft_guardrail_trend_update_completed iteration=%d status=%s "
        "updated=%s",
        iteration,
        snapshot["metadata"]["trend_update"]["status"],
        updated_ids,
    )
    return snapshot


def generate_guardrails(
    *,
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    analysis: dict[str, Any],
    synthesis: dict[str, Any],
    compiler_report: str = "",
    perf_stat: str = "",
    evaluation_history: list[dict[str, Any]] | None = None,
    iteration: int = 0,
    client: GuardrailLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    max_steps: int = 32,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Run the tool-calling agent and return a complete guardrail snapshot."""
    kernel = _mapping(app_config.get("kernel"))
    parameter_space = _mapping(kernel.get("tuning_parameters"))
    parameter_names = set(parameter_space)
    history = evaluation_history or []
    phase = "cold_start" if not history else "evaluation_feedback"
    effective_model = (
        model
        or os.getenv("LASER_GUARDRAIL_MODEL")
        or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    )
    llm = client or OpenRouterToolClient(
        model_spec=effective_model,
        base_url=api_base,
    )
    prompt = _build_agent_prompt(
        app_config=app_config,
        hardware=hardware,
        analysis=analysis,
        synthesis=synthesis,
        compiler_report=compiler_report,
        perf_stat=perf_stat,
        evaluation_history=history,
        iteration=iteration,
        phase=phase,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    hard_guardrails: list[dict[str, Any]] = []
    soft_guardrails: list[dict[str, Any]] = []
    user_constraints = kernel.get("user_hard_constraints") or []
    user_constraint_count = (
        len(user_constraints) if isinstance(user_constraints, list) else 0
    )
    successful_evaluations = _successful_evaluation_count(history)
    total_tokens = 0
    llm_calls = 0
    tool_calls = 0
    started = time.monotonic()
    completion_message = ""

    logger.info(
        "event=guardrail_agent_started phase=%s model=%s parameter_count=%d",
        phase,
        llm.model_spec,
        len(parameter_names),
    )

    for _step in range(1, max(max_steps, 1) + 1):
        message, tokens, attempts = _call_with_retry(
            client=llm,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            retry_base_seconds=retry_base_seconds,
        )
        llm_calls += attempts
        total_tokens += tokens
        assistant_message = _assistant_message(message)
        messages.append(assistant_message)
        pending_calls = assistant_message.get("tool_calls") or []

        if not pending_calls:
            created_user_constraints = sum(
                guardrail["origin"] == "user_provided"
                for guardrail in hard_guardrails
            )
            if created_user_constraints < user_constraint_count:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You have not converted every user_hard_constraint. "
                            "Each user constraint must be created separately with "
                            "create_hard_guardrail and origin=user_provided before "
                            "you finish."
                        ),
                    }
                )
                continue
            completion_message = str(assistant_message.get("content") or "")
            break

        for raw_call in pending_calls:
            tool_calls += 1
            call_id, tool_name, arguments = _parse_tool_call(raw_call)
            try:
                result = _execute_tool(
                    tool_name=tool_name,
                    arguments=arguments,
                    parameter_names=parameter_names,
                    phase=phase,
                    successful_evaluations=successful_evaluations,
                    hard_guardrails=hard_guardrails,
                    soft_guardrails=soft_guardrails,
                )
                response = {"ok": True, "guardrail": result}
                logger.info(
                    "event=guardrail_tool_completed tool=%s guardrail_id=%s",
                    tool_name,
                    result["id"],
                )
            except Exception as error:
                response = {"ok": False, "error": str(error)}
                logger.warning(
                    "event=guardrail_tool_rejected tool=%s error=%s",
                    tool_name,
                    error,
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": json.dumps(response, default=str),
                }
            )
    else:
        raise GuardrailAgentError(
            f"guardrail agent exceeded its {max_steps}-step tool-call limit"
        )

    elapsed_seconds = time.monotonic() - started
    result = {
        "kernel": str(kernel.get("name") or "unknown"),
        "hardware": json.dumps(hardware, sort_keys=True, default=str),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "hard_guardrails": hard_guardrails,
        "soft_guardrails": soft_guardrails,
        "metadata": {
            "status": "ok",
            "phase": phase,
            "model": llm.model_spec,
            "total_tokens": total_tokens,
            "llm_calls": llm_calls,
            "tool_calls": tool_calls,
            "elapsed_seconds": elapsed_seconds,
            "agent_completion": completion_message,
        },
    }
    logger.info(
        "event=guardrail_agent_completed phase=%s hard_count=%d soft_count=%d "
        "tool_calls=%d total_tokens=%d elapsed_seconds=%.6f",
        phase,
        len(hard_guardrails),
        len(soft_guardrails),
        tool_calls,
        total_tokens,
        elapsed_seconds,
    )
    return result


def _build_agent_prompt(
    *,
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    analysis: dict[str, Any],
    synthesis: dict[str, Any],
    compiler_report: str,
    perf_stat: str,
    evaluation_history: list[dict[str, Any]],
    iteration: int,
    phase: str,
) -> str:
    kernel = _mapping(app_config.get("kernel"))
    payload = {
        "phase": phase,
        "iteration": iteration,
        "kernel_metadata": {
            "name": kernel.get("name", "unknown"),
            "description": kernel.get("description", ""),
            "tuning": kernel.get("tuning", {}),
        },
        "tuning_parameters": kernel.get("tuning_parameters", {}),
        "user_hard_constraints": kernel.get("user_hard_constraints") or [],
        "hardware": hardware,
        "per_parameter_analysis": analysis,
        "synthesis": synthesis,
        "compiler_report": compiler_report or "not available",
        "perf_stat": perf_stat or "not available",
        "evaluation_history": evaluation_history,
    }
    phase_instruction = (
        "This is cold start. The paper forbids soft guardrails before empirical "
        "evaluation evidence; do not call create_soft_guardrail."
        if phase == "cold_start"
        else (
            "Empirical history is available. A soft guardrail still requires at "
            "least five supporting successful evaluations, a high-confidence "
            "unambiguous negative trend, and preservation of the best configuration."
        )
    )
    return (
        f"{phase_instruction}\n\n"
        "Review this structured evidence and invoke the appropriate creation tool "
        "for each warranted, non-duplicate guardrail:\n"
        + json.dumps(payload, indent=2, default=str)
    )


def _build_failure_update_prompt(
    *,
    current_guardrails: dict[str, Any],
    failed_evaluations: list[dict[str, Any]],
    parameter_space: dict[str, Any],
    iteration: int,
) -> str:
    payload = {
        "phase": "post_execution_failure",
        "iteration": iteration,
        "parameter_space": parameter_space,
        "existing_hard_guardrails": (
            current_guardrails.get("hard_guardrails") or []
        ),
        "soft_guardrails_reference_only": (
            current_guardrails.get("soft_guardrails") or []
        ),
        "failed_evaluations": failed_evaluations,
    }
    return (
        "Inspect these concrete configuration failures. Create only the narrowest "
        "new hard guardrails justified by their diagnostics. If a failure is "
        "transient or does not establish a legality rule, create nothing.\n\n"
        + json.dumps(payload, indent=2, default=str)
    )


def _call_with_retry(
    *,
    client: GuardrailLLMClient,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    retries: int,
    retry_base_seconds: float,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    last_error: Exception | None = None
    for attempt in range(1, max(retries, 1) + 1):
        try:
            message, tokens = client.chat_with_tools(
                messages=messages,
                tools=tools or GUARDRAIL_TOOLS,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return message, tokens, attempt
        except Exception as error:
            last_error = error
            logger.warning(
                "event=guardrail_agent_retry attempt=%d error=%s",
                attempt,
                error,
            )
            if attempt < max(retries, 1):
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))
    raise GuardrailAgentError(
        f"guardrail agent LLM call failed after {max(retries, 1)} attempt(s): "
        f"{last_error}"
    ) from last_error


def _assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    normalized = {
        "role": "assistant",
        "content": message.get("content") or "",
    }
    if message.get("tool_calls"):
        normalized["tool_calls"] = message["tool_calls"]
    return normalized


def _parse_tool_call(raw_call: Any) -> tuple[str, str, dict[str, Any]]:
    if not isinstance(raw_call, dict):
        raise ValueError("tool call must be an object")
    call_id = _required_text(raw_call.get("id"), "tool call id")
    function = _mapping(raw_call.get("function"))
    name = _required_text(function.get("name"), "tool name")
    raw_arguments = function.get("arguments") or "{}"
    if isinstance(raw_arguments, str):
        arguments = json.loads(raw_arguments)
    else:
        arguments = raw_arguments
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be a JSON object")
    return call_id, name, arguments


def _execute_tool(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    parameter_names: set[str],
    phase: str,
    successful_evaluations: int,
    hard_guardrails: list[dict[str, Any]],
    soft_guardrails: list[dict[str, Any]],
) -> dict[str, Any]:
    supplied_parameters = _normalize_parameters(arguments.get("parameters"))
    unknown_parameters = sorted(set(supplied_parameters) - parameter_names)
    if unknown_parameters:
        raise ValueError(
            f"guardrail references unknown parameter(s): {unknown_parameters}"
        )
    arguments = {**arguments, "parameters": supplied_parameters}
    if tool_name == "create_hard_guardrail":
        candidate = create_hard_guardrail(
            guardrail_id=f"HG_{len(hard_guardrails) + 1:03d}",
            **arguments,
        )
        target = hard_guardrails
    elif tool_name == "create_soft_guardrail":
        if phase == "cold_start":
            raise ValueError(
                "soft guardrails cannot be created at cold start without "
                "empirical evaluation evidence"
            )
        if successful_evaluations < 5:
            raise ValueError(
                "soft guardrails require at least five successful evaluations; "
                f"received {successful_evaluations}"
            )
        try:
            soft_confidence = float(arguments.get("confidence"))
        except (TypeError, ValueError) as error:
            raise ValueError("soft guardrail confidence must be numeric") from error
        if soft_confidence < 0.6:
            raise ValueError(
                "soft guardrails require high-confidence empirical evidence "
                "(confidence >= 0.6)"
            )
        candidate = create_soft_guardrail(
            guardrail_id=f"SG_{len(soft_guardrails) + 1:03d}",
            **arguments,
        )
        target = soft_guardrails
    else:
        raise ValueError(f"unknown guardrail tool: {tool_name!r}")

    candidate_key = (
        tuple(sorted(candidate["parameters"])),
        " ".join(candidate["constraint"].lower().split()),
    )
    for existing in target:
        existing_key = (
            tuple(sorted(existing["parameters"])),
            " ".join(existing["constraint"].lower().split()),
        )
        if candidate_key == existing_key:
            return existing
    target.append(candidate)
    return candidate


def _normalize_parameters(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("parameters must be a non-empty array")
    result: list[str] = []
    for parameter in value:
        name = str(parameter).strip()
        if name and name not in result:
            result.append(name)
    if not result:
        raise ValueError("parameters must contain at least one name")
    return result


def _required_text(value: Any, field: str) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"{field} must be non-empty")
    return text


def _successful_evaluation_count(history: list[dict[str, Any]]) -> int:
    count = 0
    for evaluation in history:
        if not isinstance(evaluation, dict):
            continue
        status = str(evaluation.get("status") or "ok").strip().lower()
        if status in {"failed", "error", "compile_error", "runtime_error"}:
            continue
        speedup = evaluation.get("speedup")
        if isinstance(speedup, (int, float)) and not isinstance(speedup, bool):
            count += 1
    return count


def _trend_supports_soft_update(value: Any) -> bool:
    trend = _mapping(value)
    return (
        str(trend.get("confidence") or "").lower() == "high"
        and _trend_evaluation_count(trend) >= 5
        and trend.get("observed_trend")
        in {"increasing", "decreasing", "peaked", "categorical_win"}
    )


def _best_successful_configuration(
    history: list[dict[str, Any]],
) -> tuple[dict[str, Any], float | None]:
    candidates: list[dict[str, Any]] = []
    for record in history:
        if not isinstance(record, dict):
            continue
        if record.get("status") not in (None, "success"):
            continue
        speedup = record.get("speedup")
        parameters = record.get("parameters") or record.get("configuration")
        if (
            isinstance(speedup, (int, float))
            and not isinstance(speedup, bool)
            and isinstance(parameters, dict)
        ):
            candidates.append({"speedup": float(speedup), "parameters": parameters})
    if not candidates:
        return {}, None
    best = max(candidates, key=lambda item: item["speedup"])
    return deepcopy(best["parameters"]), best["speedup"]


def _build_trend_update_prompt(
    *,
    current_guardrails: dict[str, Any],
    trend_analysis: dict[str, Any],
    best_config: dict[str, Any],
    best_speedup: float | None,
) -> str:
    payload = {
        "current_soft_guardrails": current_guardrails.get("soft_guardrails") or [],
        "hard_guardrails_reference_only": (
            current_guardrails.get("hard_guardrails") or []
        ),
        "best_configuration": best_config,
        "best_speedup": best_speedup,
        "trend_analysis": trend_analysis,
    }
    return (
        "For each parameter trend, decide update, expand, or no_change. If no "
        "soft guardrail exists for a parameter, use an empty guardrail_id and "
        "previous_constraint; a validated update will create it.\n\n"
        + json.dumps(payload, indent=2, default=str)
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("trend guardrail decision must be a JSON object")
    return parsed


def _no_change_decisions(
    parameter_trends: dict[str, Any],
    parameter_space: dict[str, Any],
) -> list[dict[str, Any]]:
    decisions: list[dict[str, Any]] = []
    for name, trend_value in parameter_trends.items():
        if name not in parameter_space:
            continue
        trend = _mapping(trend_value)
        decisions.append(
            {
                "guardrail_id": "",
                "parameter": name,
                "action": "no_change",
                "previous_constraint": "",
                "new_constraint": None,
                "reasoning": (
                    f"Trend is {trend.get('observed_trend', 'insufficient')} with "
                    f"{trend.get('confidence', 'low')} confidence from "
                    f"{_trend_evaluation_count(trend)} evaluations."
                ),
                "confidence": _confidence_number(trend.get("confidence")),
                "perturbation_candidate": False,
                "best_configuration_preserved": True,
            }
        )
    return decisions


def _fallback_trend_decision(
    *,
    eligible: dict[str, dict[str, Any]],
    best_config: dict[str, Any],
    current_soft_guardrails: list[dict[str, Any]],
) -> dict[str, Any]:
    updates: list[dict[str, Any]] = []
    for name, trend in eligible.items():
        existing = _soft_guardrail_for_parameters(current_soft_guardrails, [name])
        updates.append(
            {
                "guardrail_id": str(existing.get("id") or "") if existing else "",
                "parameter": name,
                "action": "update",
                "previous_constraint": (
                    str(existing.get("constraint") or "") if existing else ""
                ),
                "new_constraint": _fallback_constraint(name, trend, best_config),
                "reasoning": (
                    "Deterministic fallback applied the high-confidence empirical "
                    f"{trend.get('observed_trend')} trend."
                ),
                "confidence": 0.85,
                "perturbation_candidate": False,
                "best_configuration_preserved": True,
            }
        )
    return {
        "soft_guardrail_updates": updates,
        "overall_reasoning": (
            "The guardrail LLM was unavailable; validated high-confidence trend "
            "directions were converted to conservative soft hints."
        ),
    }


def _fallback_constraint(
    name: str,
    trend: dict[str, Any],
    best_config: dict[str, Any],
) -> str:
    observed = trend.get("observed_trend")
    evidence = _trend_evaluation_count(trend)
    if observed == "increasing":
        focus = "Prefer higher tested legal values; lower values degraded speedup"
    elif observed == "decreasing":
        focus = "Prefer lower tested legal values; higher values degraded speedup"
    elif observed == "peaked":
        focus = f"Prefer the measured peak region {trend.get('peak_region')!r}"
    else:
        focus = f"Prefer empirically winning values {trend.get('winning_values')!r}"
    best_clause = (
        f" Retain the current best observed {name}={best_config[name]!r}."
        if name in best_config
        else ""
    )
    return f"{focus}, based on {evidence} successful evaluations.{best_clause}"


def _normalize_trend_decision(
    raw: dict[str, Any],
    *,
    parameter_trends: dict[str, Any],
    parameter_space: dict[str, Any],
    current_soft_guardrails: list[dict[str, Any]],
    best_config: dict[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    normalized: list[dict[str, Any]] = []
    seen_parameters: set[str] = set()
    raw_updates = raw.get("soft_guardrail_updates") or []
    if not isinstance(raw_updates, list):
        raw_updates = []

    for raw_update in raw_updates:
        if not isinstance(raw_update, dict):
            continue
        parameter_value = raw_update.get("parameter")
        parameters = (
            [parameter_value]
            if isinstance(parameter_value, str)
            else parameter_value
        )
        if not isinstance(parameters, list):
            continue
        parameters = [
            str(name)
            for name in parameters
            if str(name) in parameter_space and str(name) in parameter_trends
        ]
        if not parameters:
            continue
        seen_parameters.update(parameters)
        existing = _soft_guardrail_for_parameters(
            current_soft_guardrails, parameters
        )
        action = str(raw_update.get("action") or "no_change")
        if action not in {"update", "expand", "no_change"}:
            action = "no_change"
        best_preserved = raw_update.get("best_configuration_preserved") is True
        eligible = all(
            _trend_supports_soft_update(parameter_trends[name])
            for name in parameters
        )
        new_constraint = raw_update.get("new_constraint")
        if action == "update" and (
            not eligible
            or not best_preserved
            or not isinstance(new_constraint, str)
            or not new_constraint.strip()
        ):
            action = "no_change"
            new_constraint = None
        confidence = _bounded_confidence(raw_update.get("confidence"))
        normalized.append(
            {
                "guardrail_id": (
                    str(existing.get("id") or "")
                    if existing
                    else str(raw_update.get("guardrail_id") or "")
                ),
                "parameter": parameters[0] if len(parameters) == 1 else parameters,
                "action": action,
                "previous_constraint": (
                    str(existing.get("constraint") or "") if existing else ""
                ),
                "new_constraint": (
                    new_constraint.strip()
                    if isinstance(new_constraint, str) and new_constraint.strip()
                    else None
                ),
                "reasoning": _required_or_default(
                    raw_update.get("reasoning"),
                    "No validated trend-based soft guardrail change.",
                ),
                "confidence": confidence,
                "perturbation_candidate": (
                    action == "expand"
                    and raw_update.get("perturbation_candidate") is True
                ),
                "best_configuration_preserved": best_preserved,
            }
        )

    for name, trend in parameter_trends.items():
        if name not in parameter_space or name in seen_parameters:
            continue
        normalized.extend(_no_change_decisions({name: trend}, parameter_space))

    return normalized, _required_or_default(
        raw.get("overall_reasoning"),
        "Trend-based soft guardrail decisions completed.",
    )


def _apply_soft_guardrail_decisions(
    soft_guardrails: list[dict[str, Any]],
    *,
    decisions: list[dict[str, Any]],
    iteration: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    updated_ids: list[str] = []
    perturbation_candidates: list[dict[str, Any]] = []
    next_id = _next_soft_guardrail_number(soft_guardrails)

    for decision in decisions:
        if decision["action"] == "expand" and decision["perturbation_candidate"]:
            perturbation_candidates.append(deepcopy(decision))
            continue
        if decision["action"] != "update":
            continue
        parameter = decision["parameter"]
        parameters = [parameter] if isinstance(parameter, str) else parameter
        existing = _soft_guardrail_for_parameters(soft_guardrails, parameters)
        if existing is None:
            guardrail_id = f"SG_{next_id:03d}"
            next_id += 1
            new_guardrail = create_soft_guardrail(
                guardrail_id=guardrail_id,
                parameters=parameters,
                constraint=decision["new_constraint"],
                confidence=decision["confidence"],
                origin="trend_based_degradation",
                iteration_added=iteration,
            )
            soft_guardrails.append(new_guardrail)
            decision["guardrail_id"] = guardrail_id
            updated_ids.append(guardrail_id)
            continue
        if existing.get("constraint") == decision["new_constraint"]:
            continue
        existing.setdefault("history", []).append(
            {
                "iteration": iteration,
                "previous_constraint": str(existing.get("constraint") or ""),
                "new_constraint": decision["new_constraint"],
                "change_reason": decision["reasoning"],
                "confidence_before": float(existing.get("confidence") or 0.0),
                "confidence_after": decision["confidence"],
                "trigger": "trend_update",
            }
        )
        existing["constraint"] = decision["new_constraint"]
        existing["confidence"] = decision["confidence"]
        existing["origin"] = "trend_based_degradation"
        decision["guardrail_id"] = str(existing.get("id") or "")
        updated_ids.append(decision["guardrail_id"])
    return updated_ids, perturbation_candidates


def _soft_guardrail_for_parameters(
    soft_guardrails: list[dict[str, Any]],
    parameters: list[str],
) -> dict[str, Any] | None:
    wanted = set(parameters)
    for guardrail in soft_guardrails:
        if set(guardrail.get("parameters") or []) == wanted:
            return guardrail
    return None


def _next_soft_guardrail_number(soft_guardrails: list[dict[str, Any]]) -> int:
    numbers: list[int] = []
    for guardrail in soft_guardrails:
        match = re.fullmatch(r"SG_(\d+)", str(guardrail.get("id") or ""))
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def _confidence_number(value: Any) -> float:
    return {"high": 0.9, "medium": 0.6, "low": 0.3}.get(
        str(value or "").lower(), 0.0
    )


def _trend_evaluation_count(trend: dict[str, Any]) -> int:
    try:
        return max(int(trend.get("n_evaluations") or 0), 0)
    except (TypeError, ValueError):
        return 0


def _bounded_confidence(value: Any) -> float:
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def _required_or_default(value: Any, default: str) -> str:
    text = "" if value is None else str(value).strip()
    return text or default


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
