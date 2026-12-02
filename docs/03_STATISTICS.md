# Simplified Statistics Summary

Plain-language summary of everything measured. All numbers are from real
Google Colab runs saved in `results/`; nothing is estimated or invented.

## 1. In one paragraph

We implemented speculative decoding and tested it on a free Colab T4 GPU.
The algorithm is exact: 39 automated tests pass. On translation, the small
draft model made decoding up to **1.54× faster** than our own baseline and
**1.34× faster** than Hugging Face's `generate`; on summarization the best was
**1.42× / 1.26×**. The larger draft was often slower, because it costs too much
to run. Lower precision (fp16/bf16) produced identical greedy outputs to fp32.
Choosing γ adaptively was about **1.19× faster** than fixed γ=5. A decoder-only
GPT-2 experiment was mostly at or below 1×, which is a real negative result.
The paper's own T5-XXL/TPU results (2–3×) were not reproducible at this scale.

## 2. Tests

| Check | Result |
|---|---|
| Full test suite on Colab CPU | **39 passed, 4 skipped** |
| GPU precision script | fp16 and bf16 greedy output matched fp32 **100%** |
| Earlier core suite (before additions) | 32/32 passed |

The 4 skips are GPU-only precision tests; the same behaviour was verified by
the GPU precision script (`results/precision.json`). No tolerance was relaxed.

## 3. T5 benchmark (target: t5-large, 50 examples per configuration)

**Coverage: 24 of 32 configurations completed = 1,200 examples.**
Missing: all 8 CNN/DailyMail × t5-base configurations (free T4 quota/session
loss). Everything else has 50 examples.

| Task | Draft | Configs | Examples | alpha range | c range | Best speed vs our baseline | Best speed vs HF `generate` |
|---|---|---|---|---|---|---|---|
| En-De | t5-small | 8 | 400 | 0.843–0.876 | 0.276–0.287 | **1.54×** (T=1, γ=5) | 1.34× |
| En-De | t5-base | 8 | 400 | 0.876–0.899 | 0.478–0.559 | 1.09× (T=1, γ=5) | 0.93× |
| CNN-DM | t5-small | 8 | 400 | 0.792–0.801 | 0.266–0.311 | **1.42×** (T=1, γ=3) | 1.26× |
| CNN-DM | t5-base | 0 | 0 | — | — | no data | no data |

`alpha` ("acceptance rate") is how often the small model's guess agrees with
the big model. `c` is how expensive the small model is relative to the big one
(0.28 means the draft costs about 28% of a target step). Speedups are best when
alpha is high *and* c is low — exactly what the paper's formula predicts.

### Predicted vs measured (Table-4-style)

For the best En-De configuration (t5-small, T=1, γ=5): measured alpha 0.866,
measured c 0.280, Theorem 3.8 predicts **1.80×**, observed **1.54×**.
For CNN-DM (t5-small, T=1, γ=3): predicted **1.57×**, observed **1.42×**.
The predictions are optimistic because the theory assumes parallel target
evaluations are free and ignores Python cache-rollback overhead.

Operations grow with γ: up to about **2.14×** at γ=7 for T5-small on CNN-DM
(Table 3.11), reproducing the paper's speed-versus-operations trade-off.

## 4. Overall raw counts

| Item | Value |
|---|---|
| Raw JSONL files | 32 (24 T5 + 8 decoder-only) |
| Example records | **1,360** (1,200 T5 + 160 LM) |
| Speculative tokens generated | **57,760** |
| Accepted draft guesses | **38,841** |
| Speculative steps | **20,889** |
| Mean accepted guesses per step | **1.86** |

## 5. Decoder-only suite (gpt2-medium / distilgpt2, 20 examples each)

| Metric | Value |
|---|---|
| Configurations | 8 (T=0/1 × γ=1/3/5/7) |
| alpha range | 0.581–0.638 |
| Speed vs our baseline | **0.79× – 1.01×** |
| Best configuration | T=1, γ=3: 1.01× |

This is a genuine negative result. The smaller draft raises alpha and the
theory predicts ~1.2×, but HF `generate` is already highly optimized for small
causal LMs while our Python draft loop and cache rollbacks add overhead.
See `results/table2_lm.csv`.

## 6. Extra experiments

| Experiment | Measurement | File |
|---|---|---|
| fp16 vs fp32 greedy output | 100% agreement (3 prompts) | `results/precision.json` |
| bf16 vs fp32 greedy output | 100% agreement (3 prompts) | `results/precision.json` |
| Adaptive γ (10 En-De prompts) | 34.81 → **29.21 ms/token** (~1.19×) | `results/adaptive_gamma.json` |
| Unigram n-gram draft alpha | **0.00839** | `results/alpha_ngram.json` |
| Bigram n-gram draft alpha | **0.00004** | `results/alpha_ngram.json` |

The n-gram alphas are tiny because counts come from one prompt rather than a
trained task corpus (the paper reports ~0.2 for a bigram trained on En-De).
They are reported as measured, not as a speedup claim.

## 7. Hardware / software

- GPU: Tesla T4, 15,360 MiB, driver 580.82.07.
- torch 2.14.1+cu130, CUDA 13.0, Python 3.13, transformers 5.22.1,
  datasets 4.8.5, numpy 2.4.6, scipy 1.16.3, matplotlib 3.10.0.
- Batch size 1, fp32 for all main speed numbers, 64 new tokens (T5) / 48 (LM).

## 8. Where to look

- Per-configuration numbers: `results/summary.md` and `results/table2.csv`.
- Predicted vs measured: `results/table4.csv`.
- Decoder-only: `results/table2_lm.csv`.
- Raw one-line-per-example data: `results/raw/*.jsonl`.
- Plots: `results/plots/alpha_vs_gamma.png`, `results/plots/speedup_vs_gamma.png`.
- Session logs and environment: `results/logs/`, `results/env_probe.json`.
