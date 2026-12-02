# Paper Explained: *Fast Inference from Transformers via Speculative Decoding*

**Paper:** Yaniv Leviathan, Matan Kalman, Yossi Matias (Google Research).
arXiv:2211.17192v2, ICML 2023 Oral. Full text including appendices is in `../paper.pdf`.

## 1. The problem

An autoregressive Transformer generates one token at a time: producing `K` tokens
requires `K` serial runs of the model. This is slow. The paper observes that
inference is often bottlenecked by memory bandwidth and communication rather
than by arithmetic, so extra compute capacity may be available if it can be
used concurrently. Many tokens, however, are "easy" and could be predicted by
a much smaller model.

Previous "adaptive computation" methods exploit this, but they change the
architecture, the training procedure, or the output distribution. The paper's
goal is different: **speed up exact inference from an existing model without
changing its outputs at all**.

## 2. Objective and core idea

Let `M_p` be the target model with next-token distribution `p(x | prefix)` and
`M_q` a cheaper approximation model with distribution `q(x | prefix)`. The
objective is to sample from `p` — with exactly the same distribution as plain
autoregressive decoding — while making fewer *serial* calls to `M_p`.

The idea has three parts:

1. `M_q` autoregressively samples `γ` guessed tokens `x_1 ... x_γ`.
2. `M_p` evaluates all guesses in parallel with **one** pass over
   `prefix, prefix+[x_1], ..., prefix+[x_1..x_γ]`, producing `γ+1`
   distributions `p_1 ... p_{γ+1}`.
3. A novel accept/reject rule keeps the guesses that "could have come from
   `p`" and, on the first rejection, fixes the sample from an adjusted
   distribution. If all `γ` guesses are accepted, one extra token is taken
   from `p_{γ+1}`.

Each round therefore produces between 1 and `γ+1` tokens, with **at least one**
token per target call — so the method is never worse than baseline in the
number of target calls.

## 3. Mathematics

### 3.1 Standardized sampling (§2.2)

Sampling schemes (argmax, temperature, top-k, nucleus) are all cast into a
single probability distribution:

- Temperature `T > 0`: `p(x) = softmax(logits / T)`.
- Greedy / argmax (`T = 0`): zero out all non-maximal logits, then normalize —
  equivalently a point mass on the argmax.
- Top-k: keep the `k` largest logits, set the rest to `-∞`, then softmax.

Only standard sampling from such a distribution is analysed afterwards. Our
`standardize()` in `specdec/sampling.py` implements exactly this.

### 3.2 Speculative sampling (§2.3, Appendix A.1)

Given a guess `x ~ q`:

- accept with probability `min(1, p(x)/q(x))`;
- if rejected, sample again from the residual distribution

  `p'(x) = norm(max(0, p(x) - q(x)))`.

The acceptance probability is

```
β = E_{x~q}[min(1, p(x)/q(x))] = Σ_x min(p(x), q(x)).
```

Correctness (Appendix A.1) is a one-line decomposition:

```
P(output = x) = P(guess accepted, x) + P(guess rejected, x)
              = min(q(x), p(x)) + (1-β) * p'(x)
              = min(p,q) + [p(x) - min(p,q)] = p(x).
```

The normalization constant of `p'` is `1-β`, because `Σ_x [p(x)-min(p,q)] = 1-β`.
**The output distribution is identical to `p` for any choice of `q`.**

Compared with ordinary rejection sampling, which accepts with probability at
most `Σ_x p(x)·min_{x'} q(x')/p(x') <= Σ_x min(p,q) = β`, speculative sampling
achieves the *largest* possible acceptance probability with a single
verification pass.

### 3.3 Algorithm 1 (one speculative step)

```
Sample γ guesses:  q_i ← M_q(prefix + [x_1..x_{i-1}]),  x_i ~ q_i
Target pass:       p_1..p_{γ+1} ← M_p(prefix + [x_1..x_γ])
Draw r_1..r_γ ~ U(0,1)
n ← min({i-1 : r_i > p_i(x_i)/q_i(x_i)} ∪ {γ})
p' ← p_{n+1};  if n < γ:  p' ← norm(max(0, p_{n+1} - q_{n+1}))
t ~ p'
return prefix + [x_1..x_n, t]
```

### 3.4 Analysis (§3)

Define the divergence `D_LK(p,q) = Σ_x |p(x) - (p(x)+q(x))/2|`. Lemma 3.3 gives
`D_LK(p,q) = 1 - Σ_x min(p,q)`, so it lies in `[0,1]`, is zero iff `p=q`, and
one for disjoint support. Theorem 3.5 gives `β = 1 - D_LK(p,q)`, hence

```
alpha = E[β] = E[Σ_x min(p(x), q(x))]          (Corollary 3.6).
```

Assuming independent, identically distributed acceptance events, the number of
tokens produced per step is a capped geometric variable:

```
E[# generated tokens] = (1 - alpha^(γ+1)) / (1 - alpha)                 (Eq. 1)
```

With `c` = (time of one `M_q` run)/(time of one `M_p` run), and assuming the
`γ+1` target evaluations run concurrently at no extra walltime:

```
walltime improvement = (1 - alpha^(γ+1)) / ((1-alpha)(γ c + 1))           (Thm 3.8)
```

If `alpha > c`, some γ gives an improvement, and at γ=1 the factor is at least
`(1+alpha)/(1+c)` (Corollary 3.9).

Total arithmetic operations grow because rejected guesses waste work. With
`ĉ` = (operations per token of `M_q`)/(operations per token of `M_p`):

```
operations factor = (1-alpha)(γ ĉ + γ + 1) / (1-alpha^(γ+1))              (Thm 3.11)
```

Memory accesses, in contrast, go *down* by the Eq. 1 factor because target
weights and KV cache are read once per step.

§3.5 chooses γ by numerically maximizing Theorem 3.8. With an oracle that
picks γ per step, `E[#tokens] = 1/(1-alpha)`; the paper says this can be about
60% better than the best fixed γ when compute is unbounded. §3.6 notes that
*any* approximation model is valid: off-the-shelf smaller Transformers (about
100× smaller worked best), n-gram models, prompt-copying heuristics,
non-autoregressive models, or even a random model.

### 3.5 Empirical results in the paper

T5-XXL (11B) on a TPU-v4, WMT En-De translation and CNN/DailyMail
summarization, batch size 1, temperature 0 and 1, γ up to 7:

| Task | Draft | T | γ | alpha | speed |
|---|---|---|---|---|---|
| EnDe | T5-small | 0 | 7 | 0.75 | 3.4× |
| EnDe | T5-base | 0 | 7 | 0.80 | 2.8× |
| EnDe | T5-small | 1 | 7 | 0.62 | 2.6× |
| CNNDM | T5-small | 0 | 5 | 0.65 | 3.1× |
| CNNDM | T5-small | 1 | 5 | 0.53 | 2.3× |

Table 3 reports alpha values: neural drafts 0.5–0.9, trivial unigram/bigram
models around 0.03–0.23. Table 4 compares predicted (Theorem 3.8) with
measured walltime; they mostly agree, with differences attributed to
implementation quality and the i.i.d. beta approximation. Table 1 (c=ĉ=0)
illustrates the speed/operations trade-off, e.g. alpha=0.9, γ=10 gives 6.86×
speed at 1.60× operations.

Appendix A.4 (beam search) and A.5 (lenience) were explicitly **out of scope**
for our implementation.

## 4. What was novel

- **Exact stochastic speculation.** Prior adaptive-computation methods change
  the model or the output distribution. Speculative sampling is a rejection
  correction with a *maximal* acceptance probability and a proof of exactness
  for arbitrary `q`.
- **Off-the-shelf acceleration.** No retraining, no architecture change, and
  no change to tokenization or sampling configuration.
- **Parallel verification.** The target model checks γ guesses in one batched
  pass, exchanging spare compute for fewer serial memory-bound passes.
- **General approximation models.** Smaller Transformers, n-grams, prompt
  copying, non-autoregressive models, or random guesses are all valid.
- **Quantified trade-offs.** The paper gives closed-form walltime and
  operations factors, linking alpha, γ, and the cost ratio c.

Prior work differs sharply: Blockwise Parallel Decoding only supports greedy
decoding and requires a custom trained model; Shallow Aggressive Decoding only
copies input tokens and is limited to tasks where input and output are nearly
identical. Speculative decoding handles general stochastic sampling with any
draft and preserves the target distribution exactly.

## 5. Limitations stated by the paper

- Latency improves by using more concurrent computation; total arithmetic
  operations can increase (Theorem 3.11).
- The walltime model assumes enough compute resources to run γ+1 target
  evaluations concurrently and long enough generations to amortize the first
  target call.
- The i.i.d. beta assumption is an approximation.
- Beam search and lenient acceptance need additional machinery (appendices).
