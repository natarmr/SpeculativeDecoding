# Progress

## Phase 0 — Setup (done)

- Confirmed WSL Ubuntu 22.04, Linux kernel 6.18.33.2-microsoft-standard-WSL2.
- `colab` CLI v0.8.0 present; system Python 3.10, CLI venv Python 3.13.
- Read `colab --help` and help for new/exec/upload/download/install/log/stop/
  sessions/status/run/ls; read bundled README and SKILL docs.
- Auth: no OS keyring backend, so installed `keyrings.alt` into the CLI venv and
  configured a local plaintext keyring. User completed oauth2 browser login.
- CPU smoke test: `colab new -s specdec-smoke`, hello-world via `colab exec -f`
  (Python 3.13, torch 2.14.1+cpu), `colab log` export, `colab stop`, sessions clear.
- T4 smoke test: `colab new -s specdec-gpu --gpu T4`, `torch.cuda.is_available()`
  True, Tesla T4 15360 MiB, torch 2.14.1+cu130, CUDA 13.0.
- Environment saved to `results/env_probe.json`; logs in `results/logs/`.
- No sessions left running (pre-existing `test` session was not touched).

## Phase 1 — Core algorithm (written locally, not run locally)

- `specdec/sampling.py`, `decode.py`, `analysis.py`, `drafts.py` written.
- `tests/`, `bench/`, `scripts/`, README, PROGRESS written.
- Not yet copied to `~/specdec`, not yet committed, not yet executed.

## Phase 2 — Correctness tests (done, 32/32)

- First Colab run: 22 passed, 7 failed. Causes:
  1. transformers 5.x bare T5 decoder no longer exposes `.logits` (need `lm_head`).
  2. `DynamicCache.crop` now takes a negative count of tokens to remove, not a
     final absolute length.
  3. One wrong expected residual vector in my own test (`max(0,p-q)` normalizes
     to `[0,1,0]`, not `[0,0.5,0]`).
- Fixed all three (no test weakened or tolerance changed). Second run:
  **29 passed, 0 failed** in 98.93 s on Colab T4.
- Covered: chi-square exactness (p=q, disjoint, zero entries, random), toy
  Markov sequence distributions for gamma 0/1/3/5, greedy equality on tiny T5
  and GPT-2, cached-vs-uncached logits after rollback, all six Table 1 rows,
  and p=q giving alpha≈1 with gamma+1 tokens/step.
- Logs: `results/logs/specdec-tests.md`. Committed each fix.
- Resumed 2026-12-02: added `tests/test_drafts.py` (§3.6 prompt-copy draft
  exactness). Found and fixed a real bug: `truncate_cache` didn't handle the
  dict-style cache used by `PromptCopyDraft`. Stale module/pyc caches in the
  long-lived Colab kernel caused false failures; running on a fresh session
  gives **32 passed, 0 failed** (Colab CPU, 96.83 s). Log:
  `results/logs/specdec-tests-cpu.md`.

## Phase 3 — Benchmarks (real Colab GPU runs)

- Pilot (3 examples/config) ran on T4: ~7 s/example En-De, ~13 s/example CNN-DM.
  Found and fixed a HF `generate` token-count bug (transformers 5 returns
  generated tokens only); also found that the Colab kernel caches modules, so
  the driver now purges `bench`/`specdec` modules before importing.
- Full run at N=50, fp32, batch 1, temp 0/1, gamma 1/3/5/7, max_new_tokens=64.
  20 of 32 configs have 50 examples; 2 have 30 (CNN-DM x t5-small x T=1 x
  gamma 1/3). All En-De configs and all CNN-DM x t5-small T=0 configs are done.
- Results downloaded after every batch: `results/raw/*.jsonl`, `pilot.json`,
  `table2.csv`, `table4.csv`, `summary.md`, `plots/*.png`, session logs.
- Best measured speedup 1.54x vs our baseline (1.33x vs HF generate) on En-De
  with t5-small, T=1, gamma=5. T5-base draft ~0.9–1.1x because c≈0.5.
  Predicted (Theorem 3.8) about 1.8x vs measured 1.5x; explanation in README.
- The free T4 VM was released mid-run; subsequent T4 allocation repeatedly
  returned `Service Unavailable` and L4 had no entitlement. Per instruction,
  no local CPU and no paid upgrade were used. Remaining 10 configs are
  resumable via `scripts/colab_bench.sh`.
- Resumed 2026-12-02: T4 quota recovered. Final verified coverage is **24 of
  32** T5 configurations with 50 examples each (1,200 T5 JSONL lines). The 8
  CNN/DailyMail × t5-base configurations remain incomplete because T4
  allocation failed again. Tables and plots were regenerated and downloaded.
  Best speedups: En-De t5-small T=1 gamma=5 **1.54x** (1.34x vs HF); CNN-DM
  t5-small T=1 gamma=3 **1.42x** (1.26x vs HF).
  Logs: `results/logs/specdec-results-final.md`.
- No sessions left running.

## Phase 4 — Additional experiments (complete)

User requested: fp16/bf16 check, adaptive gamma analysis, decoder-only benchmark,
n-gram draft + alpha. Decoder-only pair fixed as gpt2-medium + distilgpt2, N=20.
- Code written locally: analysis oracle/adaptive helpers, `NgramDraft`,
  `bench/precision_check.py`, `bench/alpha_ngram.py`, `bench/adaptive_gamma.py`,
  decoder-only support in config/data/benchmark, and four new test files.
- Real bug fixed: `NgramDraft.step` did not initialize its state on the first
  step (KeyError). Long-lived Colab kernels keep stale bytecode, so new tests
  are run in a freshly created session.
- All tests pass on a fresh Colab session: **39 passed, 4 skipped** (the 4
  precision tests skip on CPU; they are exercised by the GPU precision run).
- Precision check on T4: fp16 and bf16 greedy speculative output matches fp32
  on all 3 En-De prompts (top1 agreement 1.0). Saved `results/precision.json`.
- n-gram alpha measured on t5-large: unigram 0.0084, bigram 0.00004 (low
  because counts come from a single prompt rather than a corpus). Saved
  `results/alpha_ngram.json`. Fixed two real bugs found here: dense VxV bigram
  matrix caused kernel OOM (now sparse counts) and device mismatch.
- Adaptive gamma measured on 10 En-De prompts: 29.21 ms/token vs 34.81 ms/token
  fixed gamma=5 (~1.19x). Saved `results/adaptive_gamma.json`.
- Decoder-only suite complete: 8 configs x 20 examples on T4;
  `results/table2_lm.csv` shows 0.79–1.01x speedups despite alpha ~0.62 —
  explained in README (optimized HF baseline + Python overhead).
- Tables/plots regenerated and downloaded; all sessions stopped.
- Documentation added: `docs/01_PAPER.md`, `docs/02_ENGINEERING.md`,
  `docs/03_STATISTICS.md`.
- Repo copied to Windows `D:\Code\speculativedecoding\specdec`; WSL copy kept as
  backup. Project-created temp files consolidated into `_scratch/`.
- Done.
