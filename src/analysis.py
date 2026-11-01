"""Standalone LLM-based per-parameter analysis for LASeR.

The paper and SAGA split pre-tuning reasoning into two stages: focused analysis
of each tuning parameter followed by cross-parameter synthesis. This module
implements the first stage; :mod:`synthesis` implements the second. Both remain
independent of LangGraph so they can be tested and reused outside the graph.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Protocol

from logging_utils import LOGGER_NAME


logger = logging.getLogger(LOGGER_NAME)

_DEFAULT_MODEL = "openrouter:openai/gpt-4o-mini"
_RESPONSE_SHAPES = {
    "peaked",
    "monotonic_up",
    "monotonic_down",
    "plateau_then_drop",
    "step",
    "flat_with_noise",
    "complex",
    "unknown",
}
_MECHANISM_TYPES = {
    "work_volume",
    "work_mapping",
    "algorithm_selection",
    "hybrid",
    "unknown",
}
_BOTTLENECK_TYPES = {
    "compute_bound",
    "memory_bandwidth_bound",
    "memory_latency_bound",
    "launch_overhead_bound",
    "load_imbalance_bound",
    "unknown",
}


_SYSTEM_PROMPT = """\
You are a parameter-analysis expert for HPC application autotuning.

You receive one tuning parameter, the source-code sites where it takes effect,
its configured domain, application metadata, target hardware, compiler
optimization diagnostics, and baseline hardware performance counters. Perform
zero-shot, application-agnostic reasoning grounded only in this evidence.

Analyze:

1. MECHANISM
   Classify how the parameter changes execution behavior:
   work_volume, work_mapping, algorithm_selection, or hybrid. Explain the
   concrete mechanism. Quantify work-volume changes when evidence permits.

2. CONDITIONAL CODE PATHS
   Identify other tuning parameters that gate the affected code, including the
   gated region and how the dependency changes this parameter's relevance.

3. PERFORMANCE RESPONSE SHAPE
   Choose: peaked, monotonic_up, monotonic_down, plateau_then_drop, step,
   flat_with_noise, complex, or unknown. Ground the prediction in code,
   hardware, compiler diagnostics, and counters. Distinguish whether this
   parameter targets the observed bottleneck or is orthogonal to it.

4. BOTTLENECK CHARACTERIZATION
   Choose the dominant site bottleneck: compute_bound,
   memory_bandwidth_bound, memory_latency_bound, launch_overhead_bound,
   load_imbalance_bound, or unknown. Cite specific evidence.

5. CODE CHARACTERISTICS
   Extract loop trip counts, memory-access pattern, compute density,
   synchronization/atomics, divergence risk, and register-pressure indicators.
   Do not invent facts absent from the supplied code.

6. HARDWARE AND COMPILER INTERACTION
   Explain quantitative hardware limits, parallelism hierarchy, cache/NUMA
   implications, and relevant compiler or perf-counter evidence.

7. LEGAL AND USEFUL BOUNDS
   Separate guaranteed-illegal values/combinations from legal-but-wasteful
   ones. State a likely optimal region and what still needs empirical testing.
   Never classify a value as illegal without concrete correctness, compiler,
   runtime, or hardware evidence.

Reason through the evidence carefully, then output ONLY one valid JSON object
matching this schema (no markdown or preamble):
{
  "parameter": "string",
  "mechanism": {
    "type": "work_volume | work_mapping | algorithm_selection | hybrid | unknown",
    "description": "string",
    "work_volume_range": "string or null"
  },
  "conditional_dependencies": [
    {
      "other_parameter": "string",
      "gated_code_region": "string",
      "effect_on_this_parameter": "string"
    }
  ],
  "response_shape": {
    "shape": "peaked | monotonic_up | monotonic_down | plateau_then_drop | step | flat_with_noise | complex | unknown",
    "reasoning": "string",
    "bottleneck_alignment": "string",
    "likely_optimal_region": "string",
    "confidence": 0.0
  },
  "bottleneck": {
    "dominant": "compute_bound | memory_bandwidth_bound | memory_latency_bound | launch_overhead_bound | load_imbalance_bound | unknown",
    "evidence": "string",
    "parameter_targets_bottleneck": false,
    "explanation": "string"
  },
  "code_characteristics": {
    "affected_sites": [
      {
        "function": "string",
        "file": "string",
        "trip_count": "string",
        "memory_pattern": "string",
        "compute_density": "string",
        "sync_points": "string",
        "notes": "string"
      }
    ],
    "dominant_site": "string",
    "overall_compute_character": "string"
  },
  "hardware_interaction": {
    "constraints": ["string"],
    "quantitative_analysis": "string",
    "parallelism_level": "string",
    "compiler_and_counter_evidence": "string"
  },
  "legal_bounds": {
    "illegal_values": [{"value_or_range": "string", "reason": "string"}],
    "illegal_combinations": [{"combination": "string", "reason": "string"}],
    "wasteful_values": [{"value_or_range": "string", "reason": "string"}],
    "likely_optimal": "string",
    "needs_empirical": "string"
  }
}
"""


class AnalysisLLMClient(Protocol):
    """Minimal interface accepted by :func:`analyze_parameters`."""

    model_spec: str

    def chat(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int | None,
    ) -> tuple[str, int]:
        """Return response text and total tokens used."""


class ParameterAnalysisError(RuntimeError):
    """Analysis failure carrying usage accumulated across all attempts."""

    def __init__(self, message: str, total_tokens: int, attempts: int) -> None:
        super().__init__(message)
        self.total_tokens = total_tokens
        self.attempts = attempts


def openrouter_provider_preferences() -> dict[str, Any] | None:
    """Return OpenRouter provider routing from ``OPENROUTER_PROVIDER`` (JSON).

    Some providers serving a model mishandle features LASeR relies on (e.g.
    forced tool calls), so the launcher can steer routing per model, e.g.
    ``{"ignore": ["CoreWeave"]}``.
    """
    raw = os.getenv("OPENROUTER_PROVIDER", "").strip()
    if not raw:
        return None
    preferences = json.loads(raw)
    if not isinstance(preferences, dict):
        raise ValueError("OPENROUTER_PROVIDER must be a JSON object")
    return preferences


class OpenRouterClient:
    """Small OpenRouter chat-completions client with no SDK dependency."""

    def __init__(
        self,
        model_spec: str = _DEFAULT_MODEL,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 600,
    ) -> None:
        self.model_spec = model_spec
        self.provider, self.model = _parse_model_spec(model_spec)

        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")

        if not self.api_key:
            raise ValueError(
                "LLM analysis requires OPENROUTER_API_KEY "
                f"for model {model_spec!r}"
            )

        self.base_url = (
            base_url
            or os.getenv("OPENROUTER_BASE_URL")
            or "https://openrouter.ai/api/v1"
        ).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        prompt: str,
        system: str,
        temperature: float,
        max_tokens: int | None,
    ) -> tuple[str, int]:
        request_body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
        }
        # None means no output cap: the model's own maximum applies.
        if max_tokens is not None:
            request_body["max_tokens"] = max_tokens
        provider = openrouter_provider_preferences()
        if provider:
            request_body["provider"] = provider
        payload = json.dumps(request_body).encode("utf-8")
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
                f"LLM API returned HTTP {error.code}: {details}"
            ) from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise RuntimeError(f"LLM API request failed: {error}") from error

        try:
            text = body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("LLM API response did not contain message content") from error

        usage = body.get("usage") or {}
        total_tokens = int(usage.get("total_tokens") or len(text.split()) * 2)
        return text, total_tokens


def analyze_parameters(
    code_sites: dict[str, Any],
    app_config: dict[str, Any],
    hardware: dict[str, Any],
    compiler_report: str = "",
    perf_stat: str = "",
    *,
    client: AnalysisLLMClient | None = None,
    model: str | None = None,
    api_base: str | None = None,
    max_workers: int = 8,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    timeout_seconds: float = 600,
    retries: int = 3,
    retry_base_seconds: float = 1.0,
) -> dict[str, Any]:
    """Analyze all tuning parameters concurrently and return serializable data."""
    kernel = app_config.get("kernel", {})
    parameters = kernel.get("tuning_parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("kernel.tuning_parameters must be a mapping")
    effective_model = model or os.getenv("LASER_ANALYSIS_MODEL", _DEFAULT_MODEL)
    if not parameters:
        logger.warning("event=parameter_analysis_skipped reason=no_parameters")
        return {
            "_metadata": {
                "model": effective_model,
                "total_tokens": 0,
                "tokens_by_parameter": {},
                "attempts_by_parameter": {},
                "elapsed_seconds": 0.0,
                "failed_parameters": [],
            }
        }

    llm = client or OpenRouterClient(
        model_spec=effective_model,
        base_url=api_base,
        timeout_seconds=timeout_seconds,
    )
    worker_count = max(1, min(max_workers, len(parameters)))
    started = time.monotonic()
    result: dict[str, Any] = {}
    token_counts: dict[str, int] = {}
    attempt_counts: dict[str, int] = {}
    failed_parameters: list[str] = []
    state_lock = threading.Lock()
    compute_summary = _build_compute_summary(code_sites, kernel.get("name", ""))

    logger.info(
        "event=parameter_analysis_started parameter_count=%d model=%s workers=%d",
        len(parameters),
        llm.model_spec,
        worker_count,
    )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                _analyze_single_parameter,
                parameter_name,
                parameter_config,
                code_sites,
                compute_summary,
                hardware,
                kernel.get("tuning", {}),
                compiler_report,
                perf_stat,
                llm,
                temperature,
                max_tokens,
                retries,
                retry_base_seconds,
            ): parameter_name
            for parameter_name, parameter_config in parameters.items()
        }

        for future in as_completed(futures):
            parameter_name = futures[future]
            try:
                analysis, tokens, attempts = future.result()
            except ParameterAnalysisError as error:
                logger.error(
                    "event=parameter_analysis_failed parameter=%s error=%s",
                    parameter_name,
                    error,
                )
                analysis = _placeholder_analysis(parameter_name, str(error))
                tokens = error.total_tokens
                attempts = error.attempts
                failed_parameters.append(parameter_name)
            except Exception as error:  # keep a complete per-parameter result
                logger.error(
                    "event=parameter_analysis_failed parameter=%s error=%s",
                    parameter_name,
                    error,
                )
                analysis = _placeholder_analysis(parameter_name, str(error))
                tokens = 0
                attempts = 0
                failed_parameters.append(parameter_name)

            with state_lock:
                result[parameter_name] = analysis
                token_counts[parameter_name] = tokens
                attempt_counts[parameter_name] = attempts

    ordered_result = {
        parameter_name: result[parameter_name] for parameter_name in parameters
    }
    ordered_result["_metadata"] = {
        "model": llm.model_spec,
        "total_tokens": sum(token_counts.values()),
        "tokens_by_parameter": {
            parameter_name: token_counts[parameter_name]
            for parameter_name in parameters
        },
        "attempts_by_parameter": {
            parameter_name: attempt_counts[parameter_name]
            for parameter_name in parameters
        },
        "elapsed_seconds": time.monotonic() - started,
        "failed_parameters": sorted(failed_parameters),
    }
    logger.info(
        "event=parameter_analysis_completed parameter_count=%d failed_count=%d "
        "total_tokens=%d elapsed_seconds=%.6f",
        len(parameters),
        len(failed_parameters),
        ordered_result["_metadata"]["total_tokens"],
        ordered_result["_metadata"]["elapsed_seconds"],
    )
    return ordered_result


def _analyze_single_parameter(
    parameter_name: str,
    parameter_config: dict[str, Any],
    code_sites: dict[str, Any],
    compute_summary: str,
    hardware: dict[str, Any],
    metadata: dict[str, Any],
    compiler_report: str,
    perf_stat: str,
    client: AnalysisLLMClient,
    temperature: float,
    max_tokens: int | None,
    retries: int,
    retry_base_seconds: float,
) -> tuple[dict[str, Any], int, int]:
    parameter_sites = code_sites.get(parameter_name, {})
    prompt = _build_parameter_prompt(
        parameter_name=parameter_name,
        parameter_config=parameter_config,
        parameter_sites=parameter_sites,
        code_sites=code_sites,
        compute_summary=compute_summary,
        hardware=hardware,
        metadata=metadata,
        compiler_report=compiler_report,
        perf_stat=perf_stat,
    )
    current_prompt = prompt
    total_tokens = 0
    last_error: Exception | None = None

    for attempt in range(1, max(retries, 1) + 1):
        call_started = time.monotonic()
        try:
            response, tokens = client.chat(
                prompt=current_prompt,
                system=_SYSTEM_PROMPT,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total_tokens += tokens
            logger.info(
                "event=parameter_analysis_llm_response parameter=%s attempt=%d "
                "tokens=%d elapsed_seconds=%.6f",
                parameter_name,
                attempt,
                tokens,
                time.monotonic() - call_started,
            )
            analysis = _normalize_analysis(_extract_json(response), parameter_name)
            logger.info(
                "event=parameter_analyzed parameter=%s attempt=%d tokens=%d "
                "elapsed_seconds=%.6f",
                parameter_name,
                attempt,
                tokens,
                time.monotonic() - call_started,
            )
            return analysis, total_tokens, attempt
        except Exception as error:
            last_error = error
            logger.warning(
                "event=parameter_analysis_retry parameter=%s attempt=%d error=%s",
                parameter_name,
                attempt,
                error,
            )
            current_prompt = (
                prompt
                + "\n\nYour previous response was invalid: "
                + str(error)
                + "\nReturn only valid JSON matching the exact schema."
            )
            if attempt < max(retries, 1):
                time.sleep(retry_base_seconds * (2 ** (attempt - 1)))

    attempt_count = max(retries, 1)
    raise ParameterAnalysisError(
        f"analysis failed after {attempt_count} attempt(s): {last_error}",
        total_tokens=total_tokens,
        attempts=attempt_count,
    ) from last_error


def _build_parameter_prompt(
    parameter_name: str,
    parameter_config: dict[str, Any],
    parameter_sites: dict[str, Any],
    code_sites: dict[str, Any],
    compute_summary: str,
    hardware: dict[str, Any],
    metadata: dict[str, Any],
    compiler_report: str,
    perf_stat: str,
) -> str:
    method = parameter_sites.get("extraction_method", "unknown")
    sites = parameter_sites.get("sites", [])
    if sites:
        code_context = _format_sites(parameter_name, sites, code_sites)
    else:
        code_context = (
            f"No direct code site was found (extraction method: {method}). "
            "Reason from the parameter semantics and the available application, "
            "hardware, compiler, and counter evidence.\n\n"
            f"Application compute summary:\n{compute_summary}"
        )

    shared_types = _format_shared_types(code_sites.get("_shared_types", []))
    return "\n\n".join(
        [
            f"Parameter to analyze: {parameter_name}",
            f"Extraction method: {method}",
            "Parameter configuration:\n"
            + json.dumps(parameter_config, indent=2, default=str),
            "Application metadata:\n" + json.dumps(metadata, indent=2, default=str),
            "Target hardware:\n" + json.dumps(hardware, indent=2, default=str),
            "Compiler optimization report:\n"
            + (compiler_report or "not available"),
            "Baseline perf stat output:\n" + (perf_stat or "not available"),
            code_context,
            shared_types,
        ]
    ).strip()


def _format_sites(
    parameter_name: str,
    sites: list[Any],
    all_code_sites: dict[str, Any],
) -> str:
    site_parameter_map = all_code_sites.get("_site_param_map", {})
    sections = [f"Code sites ({len(sites)} parameter-relevant region(s)):"]
    for index, site in enumerate(sites, 1):
        key = (site.file, site.start_line, site.end_line)
        co_parameters = [
            name
            for name in site_parameter_map.get(key, [])
            if name != parameter_name
        ]
        sections.append(
            "\n".join(
                [
                    f"--- Site {index} of {len(sites)} ---",
                    f"File: {site.file}",
                    f"Lines: {site.start_line}-{site.end_line}",
                    f"Matched pattern: {site.matched_pattern!r}",
                    f"Enclosing function: {site.enclosing_function or '<top-level>'}",
                    f"Calls: {site.calls or []}",
                    f"Types: {site.types_used or []}",
                    f"Other parameters sharing this site: {co_parameters}",
                    f"```c\n{site.source_code}\n```",
                ]
            )
        )
    return "\n\n".join(sections)


def _format_shared_types(shared_types: list[Any]) -> str:
    if not shared_types:
        return "Shared type definitions: none extracted"
    sections = ["Shared type definitions:"]
    for definition in shared_types:
        sections.append(
            f"{definition.name} ({definition.file}:"
            f"{definition.start_line}-{definition.end_line})\n"
            f"```c\n{definition.source_code}\n```"
        )
    return "\n\n".join(sections)


def _build_compute_summary(code_sites: dict[str, Any], kernel_name: str) -> str:
    unique_sites: dict[tuple[str, int, int], Any] = {}
    for parameter_name, parameter_data in code_sites.items():
        if parameter_name.startswith("_") or not isinstance(parameter_data, dict):
            continue
        for site in parameter_data.get("sites", []):
            unique_sites[(site.file, site.start_line, site.end_line)] = site

    if not unique_sites:
        return f"Kernel: {kernel_name}\nNo code sites are available."

    sites = list(unique_sites.values())
    functions = sorted(
        {site.enclosing_function for site in sites if site.enclosing_function}
    )
    calls = sorted({call for site in sites for call in site.calls})
    types = sorted({name for site in sites for name in site.types_used})
    representative = max(sites, key=lambda site: site.line_count)
    return "\n".join(
        [
            f"Kernel: {kernel_name}",
            f"Extracted regions: {len(sites)}",
            f"Extracted lines: {sum(site.line_count for site in sites)}",
            f"Compute functions: {functions or ['<top-level>']}",
            f"Observed calls: {calls[:20]}",
            f"Observed types: {types[:20]}",
            "Representative compute region:\n"
            f"```c\n{representative.source_code[:1500]}\n```",
        ]
    )


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("analysis response must be a JSON object")
    return parsed


def _normalize_analysis(
    raw: dict[str, Any],
    parameter_name: str,
) -> dict[str, Any]:
    mechanism = raw.get("mechanism")
    if isinstance(mechanism, str):
        mechanism = {"type": "unknown", "description": mechanism}
    mechanism = _mapping(mechanism)
    mechanism_type = _enum(
        mechanism.get("type"),
        _MECHANISM_TYPES,
        "unknown",
    )

    response_shape = _mapping(raw.get("response_shape"))
    confidence = _float(response_shape.get("confidence"), 0.0)
    bottleneck = _mapping(raw.get("bottleneck"))
    code_characteristics = _mapping(raw.get("code_characteristics"))
    hardware_interaction = _mapping(raw.get("hardware_interaction"))
    legal_bounds = _mapping(raw.get("legal_bounds"))

    return {
        "status": "ok",
        "error": None,
        "parameter": parameter_name,
        "mechanism": {
            "type": mechanism_type,
            "description": _string(mechanism.get("description")),
            "work_volume_range": mechanism.get("work_volume_range"),
        },
        "conditional_dependencies": _records(
            raw.get("conditional_dependencies"),
            ("other_parameter", "gated_code_region", "effect_on_this_parameter"),
        ),
        "response_shape": {
            "shape": _enum(
                response_shape.get("shape"),
                _RESPONSE_SHAPES,
                "unknown",
            ),
            "reasoning": _string(response_shape.get("reasoning")),
            "bottleneck_alignment": _string(
                response_shape.get("bottleneck_alignment")
            ),
            "likely_optimal_region": _string(
                response_shape.get("likely_optimal_region")
            ),
            "confidence": min(max(confidence, 0.0), 1.0),
        },
        "bottleneck": {
            "dominant": _enum(
                bottleneck.get("dominant"),
                _BOTTLENECK_TYPES,
                "unknown",
            ),
            "evidence": _string(bottleneck.get("evidence")),
            "parameter_targets_bottleneck": bool(
                bottleneck.get("parameter_targets_bottleneck", False)
            ),
            "explanation": _string(bottleneck.get("explanation")),
        },
        "code_characteristics": {
            "affected_sites": _records(
                code_characteristics.get("affected_sites"),
                (
                    "function",
                    "file",
                    "trip_count",
                    "memory_pattern",
                    "compute_density",
                    "sync_points",
                    "notes",
                ),
            ),
            "dominant_site": _string(code_characteristics.get("dominant_site")),
            "overall_compute_character": _string(
                code_characteristics.get("overall_compute_character")
            ),
        },
        "hardware_interaction": {
            "constraints": [
                _string(item) for item in _sequence(hardware_interaction.get("constraints"))
            ],
            "quantitative_analysis": _string(
                hardware_interaction.get("quantitative_analysis")
            ),
            "parallelism_level": _string(
                hardware_interaction.get("parallelism_level")
            ),
            "compiler_and_counter_evidence": _string(
                hardware_interaction.get("compiler_and_counter_evidence")
            ),
        },
        "legal_bounds": {
            "illegal_values": _records(
                legal_bounds.get("illegal_values"),
                ("value_or_range", "reason"),
            ),
            "illegal_combinations": _records(
                legal_bounds.get("illegal_combinations"),
                ("combination", "reason"),
            ),
            "wasteful_values": _records(
                legal_bounds.get("wasteful_values"),
                ("value_or_range", "reason"),
            ),
            "likely_optimal": _string(legal_bounds.get("likely_optimal")),
            "needs_empirical": _string(legal_bounds.get("needs_empirical")),
        },
    }


def _placeholder_analysis(parameter_name: str, error: str) -> dict[str, Any]:
    analysis = _normalize_analysis({}, parameter_name)
    analysis["status"] = "failed"
    analysis["error"] = error
    analysis["mechanism"]["description"] = f"Analysis failed: {error}"
    analysis["legal_bounds"]["likely_optimal"] = "unknown"
    analysis["legal_bounds"]["needs_empirical"] = "full configured range"
    return analysis


def _parse_model_spec(model_spec: str) -> tuple[str, str]:
    if ":" not in model_spec:
        raise ValueError(
            "Analysis model must use the openrouter:<model-id> format"
        )
    provider, model = model_spec.split(":", 1)
    provider = provider.strip().lower()
    if provider != "openrouter":
        raise ValueError(
            f"Unsupported analysis model provider {provider!r}; "
            "use openrouter:<model-id>"
        )
    if not model.strip():
        raise ValueError("Analysis model ID cannot be empty")
    return provider, model.strip()


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _sequence(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _records(value: Any, fields: tuple[str, ...]) -> list[dict[str, str]]:
    return [
        {field: _string(item.get(field)) for field in fields}
        for item in _sequence(value)
        if isinstance(item, dict)
    ]


def _string(value: Any) -> str:
    return "" if value is None else str(value)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _enum(value: Any, allowed: set[str], default: str) -> str:
    normalized = _string(value).strip().lower()
    return normalized if normalized in allowed else default
