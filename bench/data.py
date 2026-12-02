"""Deterministic example selection for WMT En-De and CNN/DailyMail."""

from __future__ import annotations

import random

from datasets import load_dataset

from .config import MAX_INPUT_TOKENS, PREFIXES, SEED


def load_prompts(task: str, n: int, seed: int = SEED) -> list[str]:
    if task == "ende":
        ds = load_dataset("wmt/wmt16", "de-en", split="test")
        field = "en"
        key = "translation"
    elif task == "cnn_dm":
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
        field = "article"
        key = None
    elif task == "lm":
        # Deterministic unconditional-language-modeling prompts, in the spirit
        # of the paper's lm1b experiment.
        base = [
            "The meaning of life is", "In the beginning there was", "Scientists discovered that",
            "The quick brown fox", "It was the best of times", "The capital of France is",
            "Artificial intelligence is", "The weather today", "A journey of a thousand miles",
            "The secret to happiness", "In a distant galaxy", "History teaches us that",
        ]
        rng = random.Random(seed)
        # Prompts are a fixed small pool; sample with replacement so any N
        # can be requested (warm-up + measured examples).
        return [base[i] for i in rng.choices(range(len(base)), k=n)]
    else:
        raise ValueError(task)
    idx = random.Random(seed).sample(range(len(ds)), n)
    out = []
    for i in idx:
        row = ds[i]
        text = row[field] if key is None else row[key][field]
        out.append(PREFIXES[task] + " " + text.strip())
    return out


def tokenize(tokenizer, prompt: str, device):
    return tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    ).to(device)
