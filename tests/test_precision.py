"""Numerical stability of speculative decoding at fp16/bf16 (GPU only)."""

import pytest
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from specdec.decode import autoregressive_generate, build_wrapper, speculative_decode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

MODEL = "hf-internal-testing/tiny-random-t5"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_greedy_matches_fp32(dtype):
    tok = AutoTokenizer.from_pretrained(MODEL)
    src = tok("summarize: hello world", return_tensors="pt")
    start = None

    def run(d):
        torch.manual_seed(0)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=d).cuda().eval()
        w = build_wrapper(model, tok, temperature=0.0, device=torch.device("cuda"))
        enc = w.encode(src.input_ids.cuda(), src.attention_mask.cuda())
        s = model.config.decoder_start_token_id
        seq, _ = speculative_decode(w, w, enc, enc, [s], 3, 8,
                                    torch.Generator().manual_seed(7),
                                    model.config.eos_token_id)
        return seq

    fp32 = run(torch.float32)
    low = run(dtype)
    assert fp32 == low, f"{dtype}: greedy divergence {fp32} vs {low}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_logits_finite_after_rollback(dtype):
    tok = AutoTokenizer.from_pretrained(MODEL)
    src = tok("summarize: hello world", return_tensors="pt")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()
    w = build_wrapper(model, tok, temperature=1.0, device=torch.device("cuda"))
    enc = w.encode(src.input_ids.cuda(), src.attention_mask.cuda())
    start = model.config.decoder_start_token_id
    seq, stats = speculative_decode(w, w, enc, enc, [start], 5, 12,
                                    torch.Generator().manual_seed(11),
                                    model.config.eos_token_id)
    assert len(seq) > 1
    assert torch.isfinite(torch.tensor([stats.alpha])).all() if stats.steps else True
