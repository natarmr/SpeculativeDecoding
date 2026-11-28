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
