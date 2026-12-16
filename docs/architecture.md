# Proposed architecture and interfaces

These are design contracts, not implemented APIs. The simplest initial approach
is a single time-ordered causal token stream with a shared Transformer; separate
temporal and cross-modal attention can be compared later. Ties in availability
times need a deterministic ordering and an explicit simultaneous-event policy.

| Component | Purpose, input and output | Example and edge cases |
|---|---|---|
| Alignment | At decision time `t`, select only observations whose event **and** availability times are ≤ `t`; retain both times and revision vintage. | A daily value observed Monday but published Tuesday is unavailable Monday. Handle missing values, time zones, revisions and equal timestamps explicitly. |
| Tokenization | For modality `m`, `[B,L,F_m]` values and timestamps become `[B,L,D]` tokens via separate linear projections plus modality and time embeddings. Patching and lengths are configuration choices. | A two-feature token `[1,2]` projected by the identity stays `[1,2]`; missing observations require a mask, not a fabricated future value. |
| Fusion | Merge available macro and micro tokens into `[B,L,D]`, with masks, times and modality identifiers. | A slow macro token can precede multiple micro tokens; missing modalities must be supported. |
| Causal encoder | `[B,L,D]` and a causal/padding mask yield `[B,L,D]`; each of `N` layers uses `H` heads with `D % H = 0`. | Token 2 may attend tokens 1–2, not token 3; fully masked rows must be handled without NaNs. |
| Cache | Per layer, K and V have shape `[B,H,S,D/H]`; new tokens append `T` entries. Exact mode retains all; rolling mode retains at most `W`. | With `W=3`, appending to length 3 evicts the oldest entry. Refresh requires the original retained tokens and their original time information. See [cache design](kv_cache_design.md). |
| Heads | Shared states `[B,L,D]` map to per-horizon regression `[B,L,K]` and classification logits `[B,L,K,C]`. | Two horizons give two outputs per task. Exclude unavailable labels from loss; volatility and regime are optional later heads. |

Timestamp embeddings should represent actual time and elapsed gaps, not just
sequence position. Preserve original absolute positions or timestamps through
eviction and refresh; resetting positional indices changes the comparison.
Training uses full causal sequences. Cached inference is evaluated with dropout
disabled and gradients off; caches must be reset between independent streams.
See [mathematics](mathematical_foundations.md) for formulas and limitations.
