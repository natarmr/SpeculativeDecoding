"""Benchmark configuration.  Everything is recorded in results/ at run time."""

TASKS = ("ende", "cnn_dm")
TARGET_MODEL = "google-t5/t5-large"
DRAFT_MODELS = ("google-t5/t5-small", "google-t5/t5-base")
TEMPERATURES = (0.0, 1.0)
GAMMAS = (1, 3, 5, 7)
SEED = 42
MAX_NEW_TOKENS = {"ende": 128, "cnn_dm": 128}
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
