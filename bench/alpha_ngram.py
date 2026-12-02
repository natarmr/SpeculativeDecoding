"""Measure alpha for unigram/bigram drafts (§4.2) on the T5 benchmark."""
import json
import os
import sys
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, "/content/specdec")
from bench.config import MAX_NEW_TOKENS, TARGET_MODEL  # noqa: E402
from bench.data import tokenize  # noqa: E402
from specdec.analysis import alpha_from_probs, oracle_walltime_factor  # noqa: E402
from specdec.drafts import NgramDraft  # noqa: E402
from specdec.sampling import sample, standardize  # noqa: E402

OUT = "/content/specdec/results/alpha_ngram.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(TARGET_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TARGET_MODEL).to(device).eval()
    # Fixed prompts avoid materializing the full WMT dataset in a free VM.
    prompts = [
        "translate English to German: The weather is nice today",
        "translate English to German: I love machine learning",
    ]
    report = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
              "model": TARGET_MODEL, "drafts": {}}
    for order in (1, 2):
        draft = NgramDraft(vocab_size=model.config.vocab_size, order=order)
        total, count, generated = 0.0, 0, 0
        rng = torch.Generator().manual_seed(1234)
        for p in prompts:
            inp = tokenize(tok, p, device)
            enc = draft.encode(inp.input_ids)
            src_ids = model.encoder(input_ids=inp.input_ids, attention_mask=inp.attention_mask,
                                    return_dict=True).last_hidden_state
            dec = torch.tensor([[model.config.decoder_start_token_id]], device=device)
            past = None
            dstate = None
            for _ in range(MAX_NEW_TOKENS["ende"]):
                out = model.decoder(input_ids=dec[:, -1:], past_key_values=past,
                                    encoder_hidden_states=src_ids,
                                    encoder_attention_mask=inp.attention_mask,
                                    use_cache=True, return_dict=True)
                p_dist = standardize(model.lm_head(out.last_hidden_state[0, -1])).float().cpu()
                q_logits, dstate = draft.step(int(dec[0, -1]), dstate, enc)
                q_dist = standardize(q_logits).float().cpu()
                total += alpha_from_probs(p_dist, q_dist)
                count += 1
                tok_id = sample(p_dist, rng)
                if tok_id == model.config.eos_token_id:
                    break
                dec = torch.cat([dec, torch.tensor([[tok_id]], device=device)], dim=-1)
                past = out.past_key_values
                generated += 1
        a = total / count
        report["drafts"][f"order{order}"] = {
            "alpha": a, "tokens": generated, "positions": count,
            # Theorem 3.8 with c=0, gamma=3.
            "predicted_speed_c0_g3": (1 - a ** 4) / (1 - a) / 4.0,
            "oracle_upper_bound_c0": oracle_walltime_factor(a, 0.0),
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
