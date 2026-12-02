# Engineering Decisions, Limitations and Achievements

This document records *what we built and why*, including every deviation from
the paper and every failure that changed the implementation.

## 1. Environment and workflow

- **Local machine:** WSL Ubuntu 22.04, CPU only. Used only to edit files, drive
  the `colab` CLI, and run git. No project code, tests, models, or benchmarks
  were ever run on the local CPU; no PyTorch was installed locally.
- **Remote compute:** Google Colab free tier through `google-colab-cli` v0.8.0
  (`colab`). GPU: Tesla T4 (15 GB), torch 2.14.1+cu130, Python 3.13, CUDA 13.0.
  Preinstalled packages: transformers 5.22.1, datasets 4.8.5, numpy 2.4.6,
  scipy 1.16.3, matplotlib 3.10.0, pytest 8.4.2, accelerate 1.15.0,
  sentencepiece 0.2.2. Recorded in `results/env_probe.json`.
- **Authentication:** OAuth2 login completed by the user in a browser. Because
  WSL had no working OS keyring, `keyrings.alt` was installed into the CLI's
  own venv and configured with a local plaintext backend. No token was ever
  printed, committed, or stored in the repository.
- **Source of truth:** this git repo. The Colab VM was treated as disposable:
  every result file was downloaded to `results/` immediately after creation;
  session history was exported with `colab log` before every `colab stop`;
  `colab sessions` was checked at the end. All runs were resumable from JSONL.

## 2. Repository layout

```
specdec/          algorithm: sampling, decode, analysis, drafts
tests/            correctness tests
bench/            data loading, benchmark, table/plot generation, drivers
scripts/          one-command WSL entry points and Colab helpers
results/          raw JSONL, tables, plots, logs, environment record
docs/             these three documents
paper.pdf         reference copy of the paper (git-ignored)
_scratch/         helper scripts consolidated from the old Windows temp folder (git-ignored)
```

## 3. Core engineering decisions

### 3.1 Sampling (`specdec/sampling.py`)
- `standardize(logits, temperature, top_k)` implements §2.2. Temperature 0 is
  argmax (one-hot); top-k masks the non-top-k logits before softmax.
- `accept_guess` implements `min(1, p/q)` with a guard for `q(x)=0`.
- `residual_distribution` implements `norm(max(0, p-q))` and returns a safe
  fallback when `p == q` (residual has no mass; that branch is unreachable).
- `sample` uses inverse-CDF with a CPU generator so results are reproducible on
  either device.

### 3.2 Decoding and KV caches (`specdec/decode.py`)
- A single wrapper interface (`CausalWrapper`, `Seq2SeqWrapper`) is shared by
  the baseline and speculative decoding. For T5 the encoder runs **once** via
  `encode()`, and `model.decoder` plus `lm_head` are called for decoding.
- **Cache invariant:** a model's KV cache always contains every decoder token
  *except the last one*. Each step feeds that last token (plus guesses for the
  target) and crops the returned cache to `new_length - 1`.
- **Rollback:** `truncate_cache` handles HF `DynamicCache` (new versions take a
  negative count of tokens to remove), legacy tuple-of-tuples caches, and
  dict-style state used by prompt/n-gram drafts.
- **All-accepted case:** after γ accepted guesses the draft cache has seen only
  `x_1..x_{γ-1}`; it must additionally consume `x_γ` before the next step.
  This was a specific requirement in the task and is handled explicitly.
- EOS inside an accepted run truncates at the first EOS; `max_new_tokens` and
  `γ=0` are handled; `γ=0` reduces to one target step with no draft calls.
- `DecodeStats` records acceptance counts, measured `alpha`, and steps.

### 3.3 Drafts (`specdec/drafts.py`)
- Neural drafts are ordinary wrappers over smaller models.
- `PromptCopyDraft` (§3.6) copies the token following the longest suffix of the
  generated history found in the prompt, with a uniform fallback; returns
  log-probabilities so `standardize` is reused unchanged.
- `NgramDraft` (§4.2) uses **sparse** unigram/bigram counts with tiny smoothing,
  and supports online `observe()` adaptation. A dense V×V bigram matrix would
  use ~4 GB for T5's 32k vocabulary and crashed the kernel; sparse counts fixed
  it.

### 3.4 Analysis (`specdec/analysis.py`)
- `alpha_from_probs`, `expected_tokens` (Eq. 1), `walltime_factor` (Thm 3.8),
  `operations_factor` (Thm 3.11), `optimal_gamma`, `table1_rows`,
  `oracle_walltime_factor`, and `adaptive_gamma` (§3.5).

### 3.5 Benchmark methodology (`bench/`)
- Tasks: WMT En-De (`translate English to German: `) and CNN/DailyMail
  (`summarize: `); decoder-only suite: fixed unconditional prompts.
- Target `google-t5/t5-large`; drafts `t5-small`, `t5-base`. Decoder-only:
  `gpt2-medium` / `distilgpt2` (strictly smaller).
- Batch size 1, fp32 first, temperature 0 and 1, γ ∈ {1,3,5,7}; T5 suite
  `max_new_tokens=64`, decoder-only 48.
- **Timing:** two untimed warm-up examples; `torch.cuda.synchronize()` before
  and after each timed region; identical prompts and generation limits.
- **Baselines:** both our own autoregressive loop (same wrappers/sampling) and
  Hugging Face `generate`, so the baseline is not artificially slow.
- `c` is measured as median(single draft step)/median(single target step).
- `alpha` is measured as the mean `sum(min(p,q))` over draft guesses.
- One JSON line per example; completed `example_id`s are skipped on re-run.
  Long runs are split into short `--example-offset`/`--example-count` batches
  because free-tier websockets drop after a few minutes.

## 4. Deviations from the paper (all deliberate or forced)

1. T5-large (800M) instead of T5-XXL (11B); T4 GPU instead of TPU-v4; Hugging
   Face instead of T5X. This is a **scaled-down replication**, not a reproduction
   of the paper's absolute numbers.
2. `t5-3b` was not used: fp32 on a 15 GB T4 was judged too risky and was not
   requested after the free-tier quota problems.
3. Temperature 1 uses **no top-k** (user decision), matching the paper's T5
   setup. Top-k remains implemented and unit-tested.
4. Full T5 runs use `max_new_tokens=64` (a 3-example pilot used 128) to fit
   free-tier sessions.
5. Batch size 1 throughout.
6. Appendix A.4 (beam search) and A.5 (lenience) are out of scope by request.
7. The n-gram draft is built from a single prompt plus online observations,
   not from a task corpus; its measured alpha is ~0.008, far below the paper's
   ~0.2 for a trained bigram. It is reported, not used as a speedup claim.
8. Decoder-only benchmark uses GPT-2 rather than the paper's GPT-like lm1b
   model, with fixed short prompts and N=20.
9. Low precision was checked after fp32 stability, not used for the main
   benchmark numbers.
10. The Colab kernel caches imported modules across `colab exec` calls; drivers
    purge `bench`/`specdec` modules and the VM bytecode cache before new code
    is used.
11. **Incomplete coverage:** 24 of 32 T5 configurations are complete (1,200
    examples). The eight CNN/DailyMail × t5-base configurations are missing
    because the free T4 VM was released mid-run and reallocation repeatedly
    failed with `Service Unavailable` / zero compute units. No local CPU or paid
    compute was used. The runner is resumable.

## 5. Failures found and fixed

| Failure | Cause | Fix |
|---|---|---|
| T5 decoder had no `.logits` | transformers 5 bare decoder returns hidden states | apply `model.lm_head` |
| `DynamicCache.crop` rejected positive argument | new API takes a negative count to remove | crop by `length-current` |
| HF `generate` token count negative/wrong | transformers 5 returns generated tokens only | detect prefix and exclude decoder-start token |
| `PromptCopyDraft` cache rollback crashed | dict-style state unsupported | handle dict caches in `truncate_cache` |
| n-gram kernel OOM | dense 32128² bigram matrix | sparse `Counter` counts |
| device mismatch in α measurement | tensors on CUDA vs CPU | move distributions to CPU for scalar math |
| `NameError: target_name` | not passed into `run_example` | pass as argument |
| LM suite prompt exhaustion | fixed pool of 12, requested 22 | sample with replacement |
| false test failures after code edits | stale kernel modules / pytest bytecode | fresh session + purge + `clear_cache.py` |
| T4 unavailable | free-tier compute-unit quota exhausted | retried later; no paid upgrade |

No test tolerance was weakened to make a test pass.

## 6. Achievements

- Full Algorithm 1 implemented with correct cache rollback, including the
  all-accepted case, EOS, max length, γ=0, and encoder-decoder support.
- **39 tests pass, 4 skipped** (the 4 GPU-only precision tests are covered by
  the separate GPU precision run, which reports 100% agreement).
- Complete real GPU measurements: 1,200 T5 examples across 24 configurations,
  160 decoder-only examples across 8 configurations; 57,760 generated tokens
  and 38,841 accepted guesses over 20,889 speculative steps.
- Best measured T5 speedups 1.54× (En-De) and 1.42× (CNN-DM) vs our baseline;
  1.34× / 1.26× vs HF `generate`.
- Precision stability confirmed for fp16/bf16; adaptive γ improved 34.81 →
  29.21 ms/token; negative and low results reported honestly.
- All results, logs, tables, plots, and environment details downloaded to git;
  no sessions left running; no credentials or weights committed.
