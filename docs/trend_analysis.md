# Trend-analysis feedback loop

LASeR implements the paper's post-batch feedback cycle as explicit LangGraph
nodes:

```text
tuning -> trend_analysis -> soft_guardrail_update -> tuning
                                      |
                                      +-> controlled_escape -> tuning
                                      |                    |
                                      |                    +-> end (no contraction)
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
Each applied soft guardrail also receives a machine-readable `active_region`.
Normal cold-start and informed generation validate this region and cannot cross
it; hard guardrails and declared parameter domains remain independently enforced.

## Controlled escape

After every normal batch, LASeR compares the best speedup in a sliding window
with the best available when that window began. If the improvement does not
exceed the configured threshold and at least one enforceable soft boundary
exists, the graph enters `controlled_escape`.

The Controlled Escape Agent proposes exactly one unevaluated configuration per
attempt. It must cross an identified soft guardrail, must pass the normal domain
and hard-guardrail validator, and receives synthesis plus empirical trend data;
the prompt explicitly gives empirical trends precedence when they conflict.
Failed `(guardrail, parameter, direction)` tuples are remembered for the rest of
the escape session.

When a probe improves the best speedup beyond the threshold, the guardrail agent
widens that soft boundary to absorb the successful value. LASeR then probes
farther in exactly the same direction until improvement falls below the threshold,
the evaluation budget is exhausted, or the expansion safety cap is reached. The
trend analyzer runs again before normal tuning resumes.

When every escape attempt fails, parameter-wise contraction checks whether a
value in the singular best configuration is generally degrading in the remaining
history. Such a value is removed from the active soft region and tuning resumes.
If no evidence-backed contraction is possible, controlled escape terminates the
tuning run as described in section 3.5 of the paper.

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
- controlled escape exhausts all attempts and finds no supported contraction.

`--trend-window` controls how many recent evaluation records are supplied to
each trend-analysis pass. The batch size for both cold-start and informed
generation is controlled by `--cold-start-batch-size`. The iteration count can
be set with either `--max-tuning-iterations N` or `--tuning-iterations N`.
It may also be stored in the application YAML as `kernel.tuning.iterations`; a
CLI value takes precedence. If neither is supplied, LASeR runs five complete
iterations.

Controlled escape is enabled by default. Its controls are:

- `--stagnation-window` / `kernel.tuning.stagnation_window` (default `10`);
- `--escape-improvement-threshold` /
  `kernel.tuning.escape_improvement_threshold` (default `0.01` speedup);
- `--max-escape-attempts` / `kernel.tuning.max_escape_attempts` (default `10`);
- `--max-expansion-steps` / `kernel.tuning.max_expansion_steps` (default `10`);
- `--disable-controlled-escape` or `kernel.tuning.controlled_escape: false`.

## Timing output

LASeR writes a JSON timing report for every graph run, including failed runs.
`overall_elapsed_seconds` covers the complete LangGraph invocation.
`node_invocations` preserves every node call in execution order with its
iteration, status, and elapsed time, while `node_summary` aggregates call counts
and elapsed time for nodes that run repeatedly. Set the destination with
`--timing-json PATH`; otherwise a run-specific file is created beside the log.
The Slurm launcher writes these reports under `results/<benchmark>/timings/`.
