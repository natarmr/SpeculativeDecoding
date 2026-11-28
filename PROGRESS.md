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

## Phase 2 — Correctness tests

Not started. Next: copy repo into WSL, git init + commit, run
`./scripts/colab_tests.sh`, fix any failures, commit.

## Phase 3 — Benchmarks

Not started.
