"""Benchmark configuration.  Everything is recorded in results/ at run time."""

TASKS = ("ende", "cnn_dm")
TARGET_MODEL = "google-t5/t5-large"
DRAFT_MODELS = ("google-t5/t5-small", "google-t5/t5-base")
# Decoder-only suite (Phase 4)
LM_TARGET = "gpt2-medium"
LM_DRAFT = "distilgpt2"
TEMPERATURES = (0.0, 1.0)
GAMMAS = (1, 3, 5, 7)
SEED = 42
# 64 keeps 50 examples/config × 32 configs inside a free-tier session.
# The 3-example pilot used 128; the full run uses 64 (documented deviation).
MAX_NEW_TOKENS = {"ende": 64, "cnn_dm": 64, "lm": 48}
MAX_INPUT_TOKENS = 512
WARMUP_EXAMPLES = 2
DTYPE = "float32"
PREFIXES = {
    "ende": "translate English to German: ",
    "cnn_dm": "summarize: ",
}


def configs():
    """All (task, draft, temperature, gamma) combinations."""
    return [
        (task, draft, temp, gamma)
        for task in TASKS
        for draft in DRAFT_MODELS
        for temp in TEMPERATURES
        for gamma in GAMMAS
    ]


def lm_configs():
    """Decoder-only suite: (lm, draft, temperature, gamma)."""
    return [("lm", LM_DRAFT, t, g) for t in TEMPERATURES for g in GAMMAS]
