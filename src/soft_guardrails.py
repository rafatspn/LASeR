"""Machine-readable soft-guardrail regions used by normal and escape search.

The guardrail agent keeps its human-readable ``constraint`` for auditability,
but controlled escape also needs an enforceable boundary.  ``active_region``
stores that boundary without changing the declared parameter domain or any hard
guardrail.
"""

from __future__ import annotations

import math
import re
from typing import Any


def parameter_domain(specification: Any) -> list[Any]:
    """Return the finite legal values described by one parameter specification."""
    spec = specification if isinstance(specification, dict) else {}
    values = spec.get("values")
    if isinstance(values, list):
        return list(values)

    bounds = spec.get("range")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
        return []
    lower, upper = bounds
    step = spec.get("step", 1)
    if any(isinstance(value, bool) for value in (lower, upper, step)):
        return []
    if not all(isinstance(value, (int, float)) for value in (lower, upper, step)):
        return []
    if step <= 0 or upper < lower:
        return []

    result: list[Any] = []
    value = lower
    integer_domain = all(isinstance(item, int) for item in (lower, upper, step))
    while value <= upper + (abs(float(step)) * 1e-9):
        result.append(int(value) if integer_domain else float(value))
        value += step
    return result


def build_active_region(
    parameters: list[str],
    parameter_trends: dict[str, Any],
    parameter_space: dict[str, Any],
    best_config: dict[str, Any],
    constraint: str = "",
) -> dict[str, Any]:
    """Build an enforceable promising region from validated empirical trends."""
    rules: dict[str, Any] = {}
    for name in parameters:
        trend = parameter_trends.get(name)
        if not isinstance(trend, dict):
            continue
        domain = parameter_domain(parameter_space.get(name))
        if not domain:
            continue
        observed = str(trend.get("observed_trend") or "")
        best_value = best_config.get(name)
        winning = trend.get("winning_values")
        winning_values = list(winning) if isinstance(winning, list) else []

        numeric = all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in domain
        )
        comparison = _comparison_allowed_values(name, constraint, domain)
        if comparison:
            allowed = comparison
            if best_value in domain and best_value not in allowed:
                allowed.append(best_value)
                allowed = [value for value in domain if value in allowed]
        elif numeric and isinstance(best_value, (int, float)) and not isinstance(
            best_value, bool
        ):
            if observed == "decreasing":
                allowed = [value for value in domain if value <= best_value]
            elif observed == "increasing":
                allowed = [value for value in domain if value >= best_value]
            elif observed == "peaked":
                anchors = [value for value in winning_values if value in domain]
                if best_value in domain and best_value not in anchors:
                    anchors.append(best_value)
                if not anchors:
                    anchors = [best_value]
                low, high = min(anchors), max(anchors)
                allowed = [value for value in domain if low <= value <= high]
            else:
                allowed = list(domain)
        elif observed == "categorical_win":
            allowed = [value for value in domain if value in winning_values]
            if best_value in domain and best_value not in allowed:
                allowed.append(best_value)
        else:
            allowed = list(domain)

        if allowed and len(allowed) < len(domain):
            rules[name] = {
                "allowed_values": allowed,
                "domain_values": domain,
                "source_trend": observed,
            }

    return {"parameters": rules} if rules else {}


def _comparison_allowed_values(
    parameter: str, constraint: str, domain: list[Any]
) -> list[Any]:
    """Extract a simple comparison embedded in an auditable prose constraint."""
    if not constraint:
        return []
    pattern = re.compile(
        rf"\b{re.escape(parameter)}\s*(<=|>=|==|=|<|>)\s*"
        r"([^;,\.]+)",
        re.IGNORECASE,
    )
    match = pattern.search(constraint)
    if not match:
        return []
    operator, raw_value = match.groups()
    prefix = constraint[max(0, match.start() - 24) : match.start()].lower()
    inverted = any(
        marker in prefix
        for marker in ("avoid", "exclude", "do not use", "don't use", "reject")
    )
    token = raw_value.strip().strip("'\"")
    sample = domain[0] if domain else None
    try:
        target: Any
        if isinstance(sample, bool):
            target = token.lower() in {"true", "on", "1"}
        elif isinstance(sample, int):
            target = int(token)
        elif isinstance(sample, float):
            target = float(token)
        else:
            target = token
    except (TypeError, ValueError):
        return []

    comparisons = {
        "<=": lambda value: value <= target,
        ">=": lambda value: value >= target,
        "<": lambda value: value < target,
        ">": lambda value: value > target,
        "=": lambda value: value == target,
        "==": lambda value: value == target,
    }
    try:
        return [
            value
            for value in domain
            if bool(comparisons[operator](value)) is not inverted
        ]
    except TypeError:
        return []


def soft_guardrail_violations(
    soft_guardrails: list[Any], parameters: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return enforceable soft guardrails violated by ``parameters``."""
    violations: list[dict[str, Any]] = []
    for raw in soft_guardrails:
        if not isinstance(raw, dict):
            continue
        active_region = raw.get("active_region")
        if not isinstance(active_region, dict):
            continue
        rules = active_region.get("parameters")
        if not isinstance(rules, dict) or not rules:
            continue
        crossed: list[dict[str, Any]] = []
        for name, raw_rule in rules.items():
            if name not in parameters or not isinstance(raw_rule, dict):
                continue
            allowed = raw_rule.get("allowed_values")
            if isinstance(allowed, list) and parameters[name] not in allowed:
                crossed.append(
                    {
                        "parameter": name,
                        "value": parameters[name],
                        "allowed_values": allowed,
                    }
                )
        if crossed:
            violations.append(
                {
                    "guardrail_id": str(raw.get("id") or ""),
                    "constraint": str(raw.get("constraint") or ""),
                    "crossed": crossed,
                }
            )
    return violations


def has_enforceable_soft_guardrail(guardrails: dict[str, Any]) -> bool:
    """Return whether at least one soft guardrail has a non-empty active region."""
    for raw in guardrails.get("soft_guardrails") or []:
        if not isinstance(raw, dict):
            continue
        region = raw.get("active_region")
        if isinstance(region, dict) and region.get("parameters"):
            return True
    return False


def expand_allowed_values(
    rule: dict[str, Any], new_value: Any, direction: str
) -> list[Any]:
    """Widen a structured rule through ``new_value`` in one direction."""
    allowed = list(rule.get("allowed_values") or [])
    domain = list(rule.get("domain_values") or [])
    if new_value not in domain:
        return allowed
    if not allowed:
        return [new_value]

    numeric = all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in domain
    )
    if numeric and direction in {"upper", "increase", "higher"}:
        boundary = max(allowed)
        additions = [value for value in domain if boundary < value <= new_value]
    elif numeric and direction in {"lower", "decrease", "lower_values"}:
        boundary = min(allowed)
        additions = [value for value in domain if new_value <= value < boundary]
    else:
        additions = [new_value]
    wanted = set(allowed + additions)
    return [value for value in domain if value in wanted]


def finite_speedup(record: Any) -> float | None:
    """Return a valid successful speedup from an evaluation record."""
    if not isinstance(record, dict) or record.get("status") not in (None, "success"):
        return None
    value = record.get("speedup")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None
