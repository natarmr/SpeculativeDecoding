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

## Results (real measurements, Colab Tesla T4, fp32, batch 1)

All numbers below are from actual Colab GPU runs; see `results/raw/*.jsonl` for
one JSON line per example, `results/table2.csv` / `results/table4.csv`, and
`results/summary.md` for the full table. Plots: `results/plots/`.

- **En-De, T5-small draft, temperature 0:** alpha 0.84–0.87; best measured
  speedup **1.51x** vs our autoregressive baseline at gamma=5 (**1.34x** vs HF
  `generate`). Temperature 1: best **1.54x** / **1.33x** at gamma=5.
- **CNN/DailyMail, T5-small draft:** alpha ~0.80; best **1.42x** vs our baseline
  (**1.25x** vs HF `generate`) at gamma=3, T=1; T=0 peaks at **1.40x / 1.26x**
  at gamma=3.
- **T5-base draft:** alpha is higher (~0.88–0.90) but the measured cost
  coefficient c is ~0.5 (vs ~0.28 for T5-small). Most configurations are at or
  below 1x — e.g. En-De T=0 gamma=1 gives 0.91x vs our baseline and 0.79x vs
  HF `generate`. This is a real result: the draft is simply too expensive on
  this hardware. Theorem 3.8 predicts 1.25x because it assumes c is small;
  with c≈0.5 the margin disappears once Python/KV-cache overhead is included.
- **Prompt-copy draft (§3.6):** implemented and covered by correctness tests;
  it is not part of the benchmark (the paper only reports it as a negligible-
  cost α study, and the benchmark focuses on neural drafts).
- **Predicted vs measured:** Theorem 3.8 with measured alpha and c predicts
  1.79x for the best configuration where 1.54x was measured. The gap comes
  from (a) Python-level cache rollback and sampling overhead not in the model,
  (b) the assumption that gamma+1 target passes run at no extra walltime (we
  run them as one batched pass, but the T4 is not compute-idle), and (c) the
  i.i.d. beta approximation.
- **Operations** grow up to ~2.1x at gamma=7 (Theorem 3.11, c_hat from parameter
  ratio), reproducing the paper's speed/operations trade-off qualitatively.

### Coverage

**24 of 32 T5 configurations** are complete with 50 examples each (1,200
examples) on a Colab T4. The eight missing configurations are all
CNN/DailyMail × t5-base: the free VM was released mid-run and T4 allocation
then repeatedly failed with `Service Unavailable` / zero compute units. No
local CPU or paid compute was used. Re-running `scripts/colab_bench.sh` on the
existing raw JSONL files is resumable. The decoder-only suite is separate and
complete (8 configurations × 20 examples). See `docs/03_STATISTICS.md`.

## Phase 4 additions

Beyond the original scope, this repo also includes:

1. **Precision check** (`bench/precision_check.py`, `tests/test_precision.py`):
   compares fp32 with fp16/bf16 greedy speculative output and cached logits;
   results in `results/precision.json`.
2. **Adaptive gamma** (`specdec/analysis.py`, `bench/adaptive_gamma.py`):
   oracle upper bound `1/(1-alpha)` from §3.5 and a running-beta plug-in
   selector, compared with fixed gamma=5 on real prompts;
   results in `results/adaptive_gamma.json`.
3. **Decoder-only suite** (`--suite lm`): `gpt2-medium` target, `distilgpt2`
   draft, unconditional prompts, T∈{0,1}, gamma∈{1,3,5,7}, N=20;
   results in `results/raw/lm_*.jsonl` and `results/table2_lm.csv`.
4. **n-gram drafts** (`specdec/drafts.py`): smoothed unigram and bigram drafts
   with exactness tests; measured alpha in `results/alpha_ngram.json`. The
   measured alpha is very low (~0.008 unigram) because counts come from one
   prompt, not a task corpus as in the paper (which reports ~0.2 for bigram);
   this is documented as a deviation, not a speedup claim.
5. **Results:** fp16/bf16 greedy output matches fp32 100% on the tested
   prompts; adaptive gamma measured 29.21 ms/token vs 34.81 ms/token for the
   fixed gamma=5 baseline (~1.19x) on 10 En-De prompts with c=0.28.
6. **Decoder-only suite (gpt2-medium / distilgpt2, N=20):** alpha ~0.62–0.64
   and measured c ~0.30, but speedups are 0.79–1.01x (see
   `results/table2_lm.csv`). This is a real result, not a missing measurement:
   for small decoder-only models HF `generate` is already highly optimized,
   while our Python draft loop plus two cache rollbacks per step adds overhead
   that exceeds the theoretical gain (Theorem 3.8 predicts ~1.2x at gamma=3
   with these alpha/c values). The hardware is not compute-starved here, so
   the paper's concurrency assumption does not pay off.

## Deviations from the paper

1. T5-large (800M) instead of T5-XXL (11B); T4 GPU instead of TPU-v4; Hugging
   Face instead of T5X. This is a scaled-down replication.
2. `t5-3b` is not used unless memory allows (free-tier T4 has 15 GB).
3. Batch size 1, fp32 first, no lower precision unless stability is confirmed.
4. Temperature 1 has no top-k filter.
5. Beam search (Appendix A.4) and lenience (Appendix A.5) are out of scope.
6. The paper's baselines are optimized T5X; ours are HF `generate` plus a shared
   autoregressive loop.
7. Full run uses `max_new_tokens=64` (the 3-example pilot used 128) to fit a
   free-tier session.
8. Two CNN/DailyMail x T5-small configurations have 30 examples instead of 50;
   10 CNN/DailyMail x T5-base configurations are missing because T4 allocation
   failed after the VM was released. All missing runs are resumable.
9. The Colab kernel caches imported modules between `colab exec` calls; the
   benchmark driver purges `bench`/`specdec` modules before importing so updated
   uploads take effect.
