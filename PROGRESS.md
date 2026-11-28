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

## Phase 2 — Correctness tests (done)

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

## Phase 3 — Benchmarks

In progress. Next: run the 3-example pilot on Colab T4, record time per
configuration, then choose N and chunk size for the full run.
