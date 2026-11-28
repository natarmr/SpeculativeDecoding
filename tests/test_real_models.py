"""Tiny real HF models: greedy equality and cached-logit correctness after rollback."""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from specdec.decode import (
    build_wrapper,
    truncate_cache,
    autoregressive_generate,
    speculative_decode,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T5_MODEL = "hf-internal-testing/tiny-random-t5"
GPT_MODEL = "hf-internal-testing/tiny-random-gpt2"


def _load(name):
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(name)
    if "t5" in name:
        model = AutoModelForSeq2SeqLM.from_pretrained(name).to(DEVICE).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(name).to(DEVICE).eval()
    return model, tok


def _uncached_logits(wrapper, ids, enc):
    ids_t = torch.tensor([ids], dtype=torch.long, device=wrapper.device)
    if wrapper.is_encoder_decoder:
        out = wrapper.model.decoder(
            input_ids=ids_t,
            encoder_hidden_states=enc["hidden"],
            encoder_attention_mask=enc["mask"],
            return_dict=True,
        )
        logits = wrapper.model.lm_head(out.last_hidden_state)
    else:
        out = wrapper.model(input_ids=ids_t, return_dict=True)
        logits = out.logits
    return logits[0].float()


@pytest.mark.parametrize("name", [T5_MODEL, GPT_MODEL])
@pytest.mark.parametrize("gamma", [1, 3])
def test_greedy_speculative_matches_baseline(name, gamma):
    model, tok = _load(name)
    wrapper = build_wrapper(model, tok, temperature=0.0, device=DEVICE)
    draft = build_wrapper(model, tok, temperature=0.0, device=DEVICE)
    enc = None
    if wrapper.is_encoder_decoder:
        src = tok("translate English to German: hello world", return_tensors="pt")
        enc = wrapper.encode(src.input_ids.to(DEVICE), src.attention_mask.to(DEVICE))
        start = model.config.decoder_start_token_id
    else:
        start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    eos = getattr(model.config, "eos_token_id", None)
    rng = torch.Generator().manual_seed(123)
    base, _ = autoregressive_generate(wrapper, enc, [start], 8, rng, eos)
    spec, stats = speculative_decode(wrapper, draft, enc, enc, [start], gamma, 8, rng, eos)
    if base != spec:
        first = next(i for i, (a, b) in enumerate(zip(base, spec)) if a != b)
        gap = abs(base[first] - spec[first])
        pytest.fail(
            f"{name} gamma={gamma}: first divergence at position {first}: "
            f"baseline={base[first]} speculative={spec[first]} token-gap={gap} "
            f"(near-tie if logit gap < 1e-4, otherwise a bug)"
        )
    assert base == spec


@pytest.mark.parametrize("name", [T5_MODEL, GPT_MODEL])
def test_cached_logits_match_uncached_after_rollback(name):
    model, tok = _load(name)
    wrapper = build_wrapper(model, tok, temperature=1.0, device=DEVICE)
    enc = None
    if wrapper.is_encoder_decoder:
        src = tok("summarize: the quick brown fox jumps over the lazy dog", return_tensors="pt")
        enc = wrapper.encode(src.input_ids.to(DEVICE), src.attention_mask.to(DEVICE))
        start = model.config.decoder_start_token_id
    else:
        start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    dec_ids = [start, start + 1, start + 2] if start + 2 < model.config.vocab_size else [start, start, start]
    logits_seq, cache = wrapper.step_sequence(dec_ids, None, enc)
    assert len(logits_seq) == len(dec_ids)

    # Verification pass: gamma=2 guesses, then roll back to n=1 accepted.
    guesses = [dec_ids[-1], dec_ids[-2]]
    L = len(dec_ids)
    cache_prefix = truncate_cache(cache, L - 1)
    verified, vcache = wrapper.step_sequence([dec_ids[-1]] + guesses, cache_prefix, enc)
    assert len(verified) == 3
    full = _uncached_logits(wrapper, dec_ids + guesses, enc)
    for j in range(3):
        assert torch.allclose(verified[j].float(), full[-3 + j], atol=1e-4, rtol=1e-4), (
            f"{name}: cached/uncached mismatch at verified position {j}: "
            f"{(verified[j].float() - full[-3+j]).abs().max().item()}"
        )

    # Roll back the target cache to the accepted prefix, then take one more step.
    n = 1
    vcache = truncate_cache(vcache, L + n)
    correction = guesses[0]
    next_logits, _ = wrapper.step(correction, vcache, enc)
    full2 = _uncached_logits(wrapper, dec_ids + guesses[:n] + [correction], enc)
    assert torch.allclose(next_logits.float(), full2[-1], atol=1e-4, rtol=1e-4)
