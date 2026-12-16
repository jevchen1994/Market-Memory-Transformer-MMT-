# Market Memory Transformer (MMT)

MMT is a research project investigating multi-timescale financial forecasting
and reuse of Transformer key/value representations during streaming inference.
It is a foundation for experiments, not a trained model or trading system.
Episodic memory and historical state retrieval are explicitly outside v1.

## Research questions

1. Can incremental KV caching reduce latency versus full recomputation?
2. How much forecasting accuracy is retained by a bounded rolling cache?
3. Do macro and micro inputs improve forecasts over either stream alone?
4. Can market-aware refresh improve the accuracy–latency trade-off?

These are hypotheses, not established results. See the
[research proposal](docs/research_proposal.md).

## Proposed architecture

```text
point-in-time macro observations ──> macro projection ──┐
                                                        ├─> causal fusion/Transformer
point-in-time micro observations ──> micro projection ──┘          │
                                                        per-layer KV cache
                                                                  │
                                             multi-horizon forecasting heads
```

In causal attention, `softmax(QKᵀ / √dₖ + mask)V` combines only available
past information. Exact append-only caching reuses K and V without discarding
context; rolling eviction is generally approximate because surviving hidden
states may depend on evicted tokens. A refresh recomputes the retained window.
See [mathematical foundations](docs/mathematical_foundations.md),
[architecture](docs/architecture.md), and [cache design](docs/kv_cache_design.md).

## Status and layout

**M0: foundation only.** Documentation, illustrative configuration and package
and test scaffolding are present. Data loaders, models, caching, training and
experiments are not implemented; no results have been obtained.

```text
configs/       Proposed experiment settings (not yet consumed by code)
docs/          Research, mathematics, data and experiment designs
src/mmt/       Package namespaces for data, models, cache, training, evaluation
tests/         Foundation smoke tests
```

The planned stack is Python 3.11+, PyTorch, NumPy, pandas, scikit-learn,
Matplotlib, PyYAML, pytest and Jupyter. Only dependencies needed by the
current scaffold are installed; research libraries will be added when used.

## Installation and quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -c "import mmt; print(mmt.__version__)"
python -m pytest
```

This verifies the foundation only; there is no training or inference command yet.
The YAML files describe proposed settings, not executable experiment recipes.

## Experimental methodology and limitations

Future comparisons will use identical weights, context, hardware, warm-up and
repeated measurements for full, exact-cache and rolling-cache inference.
Report latency, memory, prediction metrics and deviation from recomputation;
vary refresh frequency and modalities. Use point-in-time data, chronological
splits with target-window purging and training-only normalization. Publication
delays, revisions, missing data and dataset licenses require explicit handling.
Forecast accuracy is not evidence of profitable trading. Details are in
[data design](docs/data_design.md) and [experiments](docs/experiments.md).

## References

- [TLOB](https://arxiv.org/pdf/2502.15757), a motivation for temporal and
  feature attention in limit order books.
- [Financial Episodic Memory](https://aclanthology.org/2026.findings-aacl.57.pdf),
  context for a possible future direction, not a v1 component.
- [Rolling KV Cache](https://arxiv.org/pdf/2612.14237), a motivation for
  studying rolling representation reuse.

These references are inspirations, not claims of reproduction. See
[research references](docs/research_references.md) for verification status.
