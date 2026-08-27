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
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Protocol

from analysis import OpenRouterClient
from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)

_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"
_HARD_ORIGINS = {
    "user_provided",
    "compilation_error",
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


def _call_with_retry(
    *,
    client: GuardrailLLMClient,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int,
    retries: int,
    retry_base_seconds: float,
) -> tuple[dict[str, Any], int, int]:
    last_error: Exception | None = None
    for attempt in range(1, max(retries, 1) + 1):
        try:
            message, tokens = client.chat_with_tools(
                messages=messages,
                tools=GUARDRAIL_TOOLS,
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


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}
