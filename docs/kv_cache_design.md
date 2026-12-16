# KV cache design

This is a proposed interface, not an implementation. Each layer owns K and V
with matching `[batch, heads, length, head_dim]` shapes. Append validates layer,
shape, device and dtype; inspection reports lengths and byte usage; reset clears
all layers and policy state. Batch members must have compatible histories, or
use separate caches/masks. Cache state belongs to one model version and stream.

## Exact append-only

For each new token, compute Q, K, V at every layer, append K/V, and attend to
all past and current entries. In evaluation mode, with identical positions,
masks, weights and full history, this matches full causal inference up to
floating-point tolerance. Multi-token appends require an offset causal mask;
otherwise a token could see later tokens in the same chunk. Exact storage grows
without bound. It is the correctness benchmark, not a bounded cache.

## Rolling and refresh

For window `W`, evict oldest entries before/while appending so no query attends
to tokens outside its intended window. Retaining K/V alone does **not** make
the result equivalent to recomputing the last `W` tokens: higher-layer states
can encode evicted history. For example, if token 2 attended token 1, its
second-layer key can still encode token 1 after token 1 is evicted. Quantify
this approximation against recomputation of the same retained input window.

A full refresh discards all layer caches and replays the retained raw token
inputs in chronological order with their original timestamps/positions, not
their stale hidden states. It restores agreement with recomputation for that
window at the refresh boundary, subject to numerical precision and identical
masking. Eviction afterwards can introduce staleness again. Document when the
refresh occurs relative to prediction and whether a whole chunk crosses a
refresh boundary; a reference implementation can process such chunks token
by token. Keep raw tokens separately and bound their storage.

Policies may be disabled, fixed-interval or market-aware. The latter must use
only signals available by the refresh decision; a volatility threshold is an
experiment, not a proven policy. Define interval units, reset behavior and
whether refresh counts incoming tokens, including on the first token. Test
empty caches, windows of one, oversized chunks and stream/model resets.

The rolling comparison uses the same last `W` inputs, positional convention,
weights and prediction time. Exact full-history inference answers a different
question and should be reported separately. Refresh costs must be included in
amortized latency and peak memory.
