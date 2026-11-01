"""Ablation entry point for LASeR; ``main.py`` and the agents stay unchanged.

Usage (same arguments as ``src/main.py`` plus ``--ablation``):

    python src/ablation.py --ablation no_analysis  --app_config ... [main.py args]
    python src/ablation.py --ablation no_guardrails --app_config ... [main.py args]

no_analysis   (guardrails only)
    No code-site extraction, analysis, synthesis or initial guardrail
    generation. Every LLM agent sees only the tuning parameters' names and
    value domains under a neutral application name: no hardware, kernel name
    or description, compiler report, perf counters, baseline runtime, source
    files or parameter descriptions. Guardrails start empty and are learned
    only from observations (hard guardrails from failed runs, soft guardrails
    from trends, controlled escape). The application itself is still built
    and run from the real configuration.

no_guardrails (analysis and synthesis only)
    The initial analysis and synthesis run as usual, but there are no
    guardrails at all: no initial guardrail generation, no hard guardrails
    from failures, no soft guardrails and no controlled escape. Generation
    follows the normal loop (cold start, then informed batches using the
    evaluation history and trend analysis).

The ablation graph is assembled from main.py's own node functions; only the
graph wiring and the context handed to the agents differ.
"""

from __future__ import annotations

import argparse
import sys
from copy import deepcopy
from time import perf_counter
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

import main
from controlled_escape_agent import ControlledEscapeAgent
from tuning_agent import TuningAgent

ABLATIONS = ("no_analysis", "no_guardrails")

# Neutral application name shown to agents in the no_analysis ablation.
_ANONYMOUS_NAME = "application"


def _empty_guardrails(reason: str) -> dict[str, Any]:
    """Guardrail snapshot with no guardrails, shaped like generate_guardrails()."""
    return {
        "kernel": _ANONYMOUS_NAME,
        "hardware": "{}",
        "timestamp": "",
        "hard_guardrails": [],
        "soft_guardrails": [],
        "metadata": {"status": "ablation", "phase": "cold_start", "reason": reason},
    }


def _bare_parameters(tuning_parameters: dict[str, Any]) -> dict[str, Any]:
    """Parameter domains only: drop human-written descriptions."""
    return {
        name: {key: value for key, value in (spec or {}).items() if key != "description"}
        for name, spec in tuning_parameters.items()
    }


def _bare_app_config(app_config: dict[str, Any]) -> dict[str, Any]:
    """The only application context agents see in the no_analysis ablation."""
    kernel = app_config.get("kernel") or {}
    return {
        "kernel": {
            "name": _ANONYMOUS_NAME,
            "tuning_parameters": _bare_parameters(
                deepcopy(kernel.get("tuning_parameters") or {})
            ),
        }
    }


class _BlindTuningAgent(TuningAgent):
    """Tuning agent that never receives analysis or application context."""

    def run(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.update(
            app_config=_bare_app_config(kwargs["app_config"]),
            hardware={},
            analysis={},
            synthesis={},
            compiler_report="",
            perf_stat="",
            baseline_runtime=None,
            code_sites={},
            source_code={},
        )
        return super().run(**kwargs)

    def analyze_trends(self, **kwargs: Any) -> dict[str, Any]:
        kwargs["kernel_name"] = _ANONYMOUS_NAME
        kwargs["parameter_space"] = _bare_parameters(kwargs["parameter_space"])
        return super().analyze_trends(**kwargs)


class _BlindControlledEscapeAgent(ControlledEscapeAgent):
    """Controlled-escape agent without hardware or synthesis context."""

    def propose(self, **kwargs: Any) -> dict[str, Any]:
        kwargs.update(
            app_config=_bare_app_config(kwargs["app_config"]),
            hardware={},
            synthesis={},
        )
        return super().propose(**kwargs)


def no_analysis_context(state: main.GraphState) -> main.GraphState:
    """Replace analysis/synthesis/initial guardrails with empty context."""
    logger = main.logger
    logger.info(
        "event=ablation_context ablation=no_analysis removed=[code_sites, "
        "analysis, synthesis, initial_guardrails, hardware, compiler_report, "
        "perf_stat, baseline_runtime_in_prompts, source_code, kernel_metadata, "
        "parameter_descriptions]"
    )
    return {
        "message": "Ablation no_analysis: starting without any analysis context",
        "code_sites": {},
        "analysis": {},
        "synthesis": {},
        "guardrails": _empty_guardrails("no_analysis ablation"),
        # Guardrail-update agents receive the search space directly.
        "search_space": _bare_parameters(state["search_space"]),
    }


def no_guardrails_context(state: main.GraphState) -> main.GraphState:
    """Start tuning with no guardrails after analysis and synthesis."""
    main.logger.info("event=ablation_context ablation=no_guardrails guardrails=none")
    return {
        "message": "Ablation no_guardrails: no guardrails will be generated",
        "guardrails": _empty_guardrails("no_guardrails ablation"),
    }


def complete_iteration(state: main.GraphState) -> main.GraphState:
    """End an iteration without soft-guardrail updates (no_guardrails)."""
    completed_iteration = state["iteration"] + 1
    main.logger.info(
        "event=tuning_iteration_completed iteration=%d soft_guardrails=0 "
        "updated=[] status=ablation_no_guardrails",
        completed_iteration,
    )
    return {
        "message": f"Tuning iteration {completed_iteration} completed (no guardrails)",
        "iteration": completed_iteration,
    }


def route_without_guardrails(state: main.GraphState) -> str:
    """main.route_after_soft_guardrail_update without the escape branch."""
    if getattr(main.args, "tuning_type", "offline") != "online":
        return "stop"
    if state["iteration"] >= state["max_iterations"]:
        return "stop"
    if len(state["evaluation_history"]) >= state["evaluation_budget"]:
        return "stop"
    if not state.get("tuning", {}).get("configurations"):
        status = state.get("tuning", {}).get("metadata", {}).get("status")
        if status != "skipped_after_retries":
            return "stop"
    return "continue"


def build_ablation_graph(ablation: str) -> Callable[..., Any]:
    """Return a build_graph(timing_recorder) replacement for ``ablation``."""

    def build_graph(timing_recorder: main.TimingRecorder | None = None):
        builder = StateGraph(main.GraphState)

        def add(name: str, node: Callable) -> None:
            builder.add_node(name, main.logged_node(name, node, timing_recorder))

        add("start", main.start_node)
        add("initialization", main.initialization_node)
        add("tuning", main.tuning)
        add("trend_analysis", main.trend_analysis)
        add("orchestrator", main.orchestrator)
        add("end", main.end_node)
        builder.add_edge(START, "start")
        builder.add_edge("start", "initialization")

        if ablation == "no_analysis":
            add("ablation_context", no_analysis_context)
            add("hard_guardrail_update", main.hard_guardrail_update)
            add("soft_guardrail_update", main.soft_guardrail_update)
            add("controlled_escape", main.controlled_escape)
            builder.add_edge("initialization", "ablation_context")
            builder.add_edge("ablation_context", "tuning")
            # From here on, identical to main.build_graph().
            builder.add_conditional_edges(
                "tuning",
                main.route_after_tuning,
                {
                    "execution_failure": "hard_guardrail_update",
                    "evaluated": "trend_analysis",
                },
            )
            builder.add_conditional_edges(
                "hard_guardrail_update",
                main.route_after_hard_guardrail_update,
                {"retry": "tuning", "budget_exhausted": "trend_analysis"},
            )
            builder.add_edge("trend_analysis", "soft_guardrail_update")
            builder.add_conditional_edges(
                "soft_guardrail_update",
                main.route_after_soft_guardrail_update,
                {
                    "continue": "tuning",
                    "escape": "controlled_escape",
                    "stop": "orchestrator",
                },
            )
            builder.add_conditional_edges(
                "controlled_escape",
                main.route_after_controlled_escape,
                {"continue": "tuning", "stop": "orchestrator"},
            )
        else:  # no_guardrails
            add("code_site_extraction", main.code_site_extraction_node)
            add("analysis_and_synthesis", main.analysis_and_synthesis_node)
            add("ablation_context", no_guardrails_context)
            add("iteration_complete", complete_iteration)
            builder.add_edge("initialization", "code_site_extraction")
            builder.add_edge("code_site_extraction", "analysis_and_synthesis")
            builder.add_edge("analysis_and_synthesis", "ablation_context")
            builder.add_edge("ablation_context", "tuning")
            # Failed runs are simply recorded; no hard-guardrail review.
            builder.add_edge("tuning", "trend_analysis")
            builder.add_edge("trend_analysis", "iteration_complete")
            builder.add_conditional_edges(
                "iteration_complete",
                route_without_guardrails,
                {"continue": "tuning", "stop": "orchestrator"},
            )

        builder.add_edge("orchestrator", "end")
        builder.add_edge("end", END)
        return builder.compile()

    return build_graph


def run(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ablation", choices=ABLATIONS, required=True)
    known, remaining = parser.parse_known_args(argv)

    main.build_graph = build_ablation_graph(known.ablation)
    if known.ablation == "no_analysis":
        main.TuningAgent = _BlindTuningAgent
        main.ControlledEscapeAgent = _BlindControlledEscapeAgent

    # main.main() parses the remaining arguments exactly as src/main.py does.
    sys.argv = [sys.argv[0], *remaining]
    started = perf_counter()
    main.main()
    main.logger.info(
        "event=ablation_completed ablation=%s elapsed_seconds=%.6f",
        known.ablation,
        perf_counter() - started,
    )


if __name__ == "__main__":
    run()
