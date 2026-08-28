# Trend-analysis feedback loop

LASeR implements the paper's post-batch feedback cycle as explicit LangGraph
nodes:

```text
tuning -> trend_analysis -> soft_guardrail_update -> tuning
                                      |
                                      +-> orchestrator -> end
```

The `tuning` node generates and evaluates a batch, appends its records to
`evaluation_history`, and the `trend_analysis` node examines the most recent
successful measurements. Its verdict is stored in `trend_analysis`. The
guardrail agent then makes SAGA-style `update`, `expand`, or `no_change`
decisions. Valid updates create or mutate soft guardrails while retaining all
hard guardrails. The resulting trend verdict and guardrail snapshot become
direct inputs to the next informed generation call. Cold start is used only
when history is empty.

An iteration is complete only after all three stages finish: configuration
generation/evaluation, trend analysis, and soft-guardrail update. Therefore,
cold start plus its first trend and guardrail update is iteration 1. Soft
guardrails require a high-confidence, unambiguous trend supported by at least
five successful evaluations and must retain the current best configuration.
Changes to existing soft guardrails are recorded in their `history`.

`TrendAnalysisAgent` is also exposed through `TuningAgent.analyze_trends()`, so
it can be invoked as a standalone tuning-agent tool without LangGraph. Numeric
group counts, means, and best speedups are computed locally. The LLM supplies
qualitative per-parameter and joint-trend reasoning; invalid or unavailable LLM
output falls back to deterministic guidance.

The loop terminates when any of these conditions is met:

- offline mode is active;
- `--max-tuning-iterations` complete iterations have finished;
- `--evaluation-budget` configurations have been attempted;
- no new legal, unevaluated configurations are generated.

`--trend-window` controls how many recent evaluation records are supplied to
each trend-analysis pass. The batch size for both cold-start and informed
generation is controlled by `--cold-start-batch-size`. The iteration count can
be set with either `--max-tuning-iterations N` or `--tuning-iterations N`.
It may also be stored in the application YAML as `kernel.tuning.iterations`; a
CLI value takes precedence. If neither is supplied, LASeR runs five complete
iterations.
