# Mathematical foundations

The following defines candidate components, not implemented algorithms. Let
batch size be `B`, sequence length `L`, hidden width `D`, heads `H`, and
per-head width `d_k = D/H`. Feature and timestamp availability must precede
the decision being predicted; causal attention alone cannot repair leaked data.

## Projections and time

For modality `m`, project features `x_i^m` using
\(z_i^m=W_m x_i^m+b_m+e_m+\phi(t_i,\Delta t_i)\).
Here `e_m` is a learned modality embedding and `φ` can encode absolute time
and elapsed gaps; retain the raw event and availability timestamps separately.
Example: with identity `W`, zero bias/embeddings, `[1,2]` remains `[1,2]`.
Normalization uses training-only statistics, e.g. `(x-μ_train)/σ_train`;
a constant feature needs a safe zero-variance convention. Patches must contain
only observations available by their prediction time. Time encodings and
missingness conventions are experiment choices, not settled assumptions.

## Causal multi-head attention

For token matrix \(X\in\mathbb R^{L\times D}\), each head computes
\(Q=XW_Q, K=XW_K, V=XW_V\) and
\[
 A=\operatorname{softmax}\left(QK^\top/\sqrt{d_k}+M\right),\quad O=AV,
\]
where \(M_{ij}=0\) for allowed keys `j ≤ i` and `-∞` for future or padded
keys. Each row is normalized over allowed keys. For example, with equal
unmasked scores and values 2 and 4, token 2 outputs 3; token 1 outputs 2
because token 2 is masked. Never softmax an entirely masked row.

Heads have independent projections and are concatenated:
\(\operatorname{MultiHead}(X)=\operatorname{Concat}(O_1,\ldots,O_H)W_O\).
For two one-dimensional heads yielding 2 and 4, concatenation yields `[2,4]`
before the output projection. Heads can learn distinct relationships; they
do not themselves guarantee useful temporal or cross-modal structure.

## Residuals and normalization

A pre-normalized layer can use
\(Y=X+\operatorname{MHA}(\operatorname{LN}(X))\) and
\(Z=Y+\operatorname{FFN}(\operatorname{LN}(Y))\), where FFN is a
position-wise nonlinear two-layer network. For residual input `[1,2]` and
branch output `[0.5,-0.5]`, the sum is `[1.5,1.5]`. Layer normalization
stabilizes feature scales; its epsilon matters for constant vectors.
Pre- versus post-normalization is an architectural choice to record.

## Exact and rolling KV

At layer `ℓ` and step `t`, append \(k_t^\ell,v_t^\ell\) to
\(K_{1:t-1}^\ell,V_{1:t-1}^\ell\), then compute
\(o_t^\ell=\operatorname{softmax}(q_t^\ell(K_{1:t}^\ell)^\top/
\sqrt{d_k})V_{1:t}^\ell\). Each layer has separate projected keys and
values. With one layer, one head, scalar keys `[0,0]`, values `[2,4]`, and
query 1, equal scores give output 3. Exact reuse assumes the same causal
context, positions and evaluation behavior as full inference.

For rolling capacity `W`, retaining the last `W` entries bounds storage but
not their historical dependence. If a surviving layer-2 key depends on a
layer-1 state that attended an evicted token, it differs from a fresh window
computation. Refresh rebuilds **every** layer from retained raw inputs. For
example, after `[a,b,c]` becomes `[b,c,d]` with `W=3`, replay `[b,c,d]`;
dropping `a` from K/V alone is an approximation. Compare outputs using e.g.
\(\|y_{\rm rolling}-y_{\rm fresh}\|_2\), not an assumed equality.

## Losses and evaluation

For regression, \(\mathrm{MSE}=n^{-1}\sum_i(\hat y_i-y_i)^2\) and
\(\mathrm{MAE}=n^{-1}\sum_i|\hat y_i-y_i|\). Example: errors `[1,-2]`
give MSE `2.5` and MAE `1.5`. For class probabilities `p`, cross-entropy is
\(-n^{-1}\sum_i\log p_{i,y_i}\); probability `0.5` for the true class gives
loss `0.693`. A proposed multi-task loss is
\(\sum_j\lambda_j L_j\), computed only over valid labels for each horizon.
Direction accuracy is correct directions / valid examples; binary
\(F_1=2TP/(2TP+FP+FN)\). For `TP=2, FP=1, FN=1`, F1 is `2/3`.
AUC measures ranking over positive–negative pairs and is undefined when only
one class is present; report that case rather than inventing a value.
Volatility/regime targets and weights must be defined before use. Aggregate
metrics can hide regime variation and do not establish trading profitability.
