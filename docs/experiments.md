# Experiment plan

Compare (A) full recomputation, (B) exact append-only caching, (C) rolling
caching at several fixed refresh intervals and (D) alternative refresh
policies, plus (E) macro-only, micro-only and combined modalities. Fix seeds,
data splits, weights and preprocessing; record hardware, software versions,
precision, batch size, sequence lengths, horizons and masks. Reserve the test
set until policy and hyperparameter selection is complete.

Use the same model parameters, input context and positions for each direct
comparison. Exact cache versus full recomputation uses identical full history.
Rolling versus fresh recomputation uses the same bounded window; also report
the full-history baseline separately. Run warm-ups and repeated timed runs,
synchronize accelerators around timings, and report distributions, throughput,
peak memory, cache bytes and speedup. Include eviction and refresh costs, and
separate preprocessing from model timing. Measure output approximation error
and forecasting MSE, MAE, direction accuracy, F1 and AUC when defined, including
market-regime breakdowns and refresh frequency.

No experiment has been run and no performance results are claimed. Accuracy
alone does not imply profitable trading. Any future backtest needs transaction
costs, execution assumptions and risk metrics; no backtester is implemented.
