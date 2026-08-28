# Trend-analysis feedback loop

LASeR implements the paper's post-batch feedback cycle as explicit LangGraph
nodes:

```text
tuning -> trend_analysis -> tuning
                  |
                  +-> orchestrator -> end
```

The `tuning` node generates and evaluates a batch, appends its records to
`evaluation_history`, and the `trend_analysis` node examines the most recent
successful measurements. Its verdict is stored in `trend_analysis` and becomes
direct input to the next informed generation call. Cold start is used only
when history is empty.

`TrendAnalysisAgent` is also exposed through `TuningAgent.analyze_trends()`, so
it can be invoked as a standalone tuning-agent tool without LangGraph. Numeric
group counts, means, and best speedups are computed locally. The LLM supplies
qualitative per-parameter and joint-trend reasoning; invalid or unavailable LLM
output falls back to deterministic guidance.

The loop terminates when any of these conditions is met:

- offline mode is active;
- `--max-tuning-iterations` batches have completed;
- `--evaluation-budget` configurations have been attempted;
- no new legal, unevaluated configurations are generated.

`--trend-window` controls how many recent evaluation records are supplied to
each trend-analysis pass. The batch size for both cold-start and informed
generation is controlled by `--cold-start-batch-size`.
