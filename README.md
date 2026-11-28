# Speculative decoding (scaled-down replication)

Implementation of **Fast Inference from Transformers via Speculative Decoding**
(Leviathan, Kalman, Matias; arXiv 2211.17192v2), with benchmarks run on Google
Colab through the official `colab` CLI.

> **This is a scaled-down replication, not the paper's setup.** The paper used
> T5-XXL (11B) on a TPU-v4 with T5X. Here the target is `google-t5/t5-large`,
> drafts are `t5-small` / `t5-base`, hardware is a free-tier Colab Tesla T4 (or
> Colab CPU for toy tests), and the implementation is Hugging Face transformers
> rather than T5X. Python/KV-cache overhead is therefore much more visible, so
> speedups near or below 1x are legitimate results and are reported as measured.

## Layout

- `specdec/sampling.py` — temperature / top-k standardized sampling (§2.2) and
  speculative accept/reject (§2.3, Appendix A.1).
- `specdec/decode.py` — autoregressive baseline and Algorithm 1 with KV-cache
  rollback; encoder-decoder support (encoders run once); EOS/max-length/gamma=0.
- `specdec/drafts.py` — neural draft wrapper and the prompt-copying draft (§3.6).
- `specdec/analysis.py` — alpha, Eq. (1), Theorems 3.8 and 3.11, optimal gamma,
  Table 1.
- `tests/` — Phase 2 correctness tests.
- `bench/` — dataset loading, resumable benchmark, table/plot generation.
- `results/` — raw JSONL, tables, plots, logs, environment record.
- `scripts/` — one-command WSL entry points for Colab tests and benchmarks.

## Setup from a fresh WSL install

1. Start WSL and confirm Linux: `wsl -e bash -lc 'uname -a'`.
2. Install `uv` and the CLI: `uv tool install google-colab-cli`.
3. Authenticate once in your own WSL terminal:
   `colab --auth=oauth2 sessions` (approve the Google URL and paste the code).
   If the OS keyring is unavailable, install a local file backend:
   `uv pip install --python ~/.local/share/uv/tools/google-colab-cli/bin/python keyrings.alt`
   and put `default-backend=keyrings.alt.file.PlaintextKeyring` under `[backend]`
   in `~/.config/python_keyring/keyringrc.cfg`. Do not commit credentials.
4. Clone/copy this repo to `~/specdec` and `git init` there. The local git repo is
   the source of truth; the Colab VM is disposable.
5. Dependencies are installed on the VM with `colab install -r bench/requirements.txt`.
   Do not install PyTorch locally.

Everything below runs **from WSL**. No project code is run on the local CPU.

## One-command usage

Phase 2 correctness tests (Colab T4 by default; `GPU=` empty is not supported by
the script — edit `GPU=cpu` and use CPU only for toy tests if no GPU is granted):

```bash
cd ~/specdec
./scripts/colab_tests.sh
```

Phase 3 benchmark (pilot with 3 examples/config, then full runs):

```bash
cd ~/specdec
N=50 CHUNK=8 ./scripts/colab_bench.sh
```

Both scripts create a named session, install dependencies, package and upload the
repo, unpack it on the VM, run the work, download every result file, export the
session history with `colab log` before `colab stop`, and confirm with
`colab sessions`. Results are resumable: re-running skips already-written
example IDs. To resume a disconnected session, re-create it with
`colab new -s <name> --gpu T4`, re-upload the repo (see `scripts/_common.sh`),
and re-run the chunk command from `scripts/colab_bench.sh`.

## Method notes

- Temperature 0 is argmax; temperature 1 uses pure sampling with **no top-k**
  (matching the paper's T5 setup). `top_k` is implemented in `sampling.py` and
  covered by tests, but is not used in the benchmark.
- The benchmark measures both our autoregressive baseline and Hugging Face
  `generate`, so the baseline is not artificially slow.
- Timing excludes warm-up, uses `torch.cuda.synchronize()` around timed regions,
  and uses identical prompts and generation limits for both methods.
- `c` is measured as (one draft step) / (one target step). `alpha` is measured as
  the average `sum(min(p, q))` over draft guesses. The predicted speedup uses
  Theorem 3.8 with measured `alpha` and `c`; the operations factor uses
  Theorem 3.11 with `c_hat` approximated by the parameter-count ratio.

## Results

See `results/summary.md`, `results/table2.csv`, `results/table4.csv`,
`results/raw/*.jsonl`, and `results/plots/`. (Filled in after the real runs.)

## Deviations from the paper

1. T5-large (800M) instead of T5-XXL (11B); T4 GPU instead of TPU-v4; Hugging
   Face instead of T5X. This is a scaled-down replication.
2. `t5-3b` is not used unless memory allows (free-tier T4 has 15 GB).
3. Batch size 1, fp32 first, no lower precision unless stability is confirmed.
4. Temperature 1 has no top-k filter.
5. Beam search (Appendix A.4) and lenience (Appendix A.5) are out of scope.
6. The paper's baselines are optimized T5X; ours are HF `generate` plus a shared
   autoregressive loop.
