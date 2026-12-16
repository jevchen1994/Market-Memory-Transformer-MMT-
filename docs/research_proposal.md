# Research proposal

## Motivation and hypotheses

Overlapping forecasting windows repeat work. We hypothesize that (H1) exact
incremental inference reduces latency, (H2) bounded reuse with refresh can
maintain acceptable accuracy, (H3) macro and micro inputs improve forecasting,
and (H4) instability-aware refresh improves the accuracy–latency frontier.
Each claim requires measurement; acceptable error thresholds must be specified
before inspecting test results.

## Scope and roadmap

M0 documents the problem, assumptions, interfaces and experiment plans.
M1 adds point-in-time data and an uncached baseline; M2 adds exact per-layer
incremental caching and equivalence tests; M3 adds bounded eviction and refresh;
M4 evaluates modalities and policies. Episodic retrieval is reserved for a
possible v2 and does not participate in v1.

The primary tasks are return regression and direction classification across
configurable horizons; volatility and regime heads are later options. Metrics
and a fair evaluation protocol are described in [experiments](experiments.md).
This is research software, not investment advice or an execution strategy.
