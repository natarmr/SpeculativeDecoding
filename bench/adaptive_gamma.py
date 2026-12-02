"""Compare adaptive gamma (§3.5) with fixed gamma on real prompts."""
import json
import os
import sys
import time
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, "/content/specdec")
from bench.config import MAX_NEW_TOKENS, TARGET_MODEL  # noqa: E402
from bench.data import load_prompts, tokenize  # noqa: E402
from specdec.analysis import adaptive_gamma, alpha_from_probs  # noqa: E402
from specdec.decode import build_wrapper, speculative_decode  # noqa: E402

OUT = "/content/specdec/results/adaptive_gamma.json"


def run(target_w, draft_w, enc_t, enc_d, prompt, tok, model, gamma_mode, beta_hat, c, rng):
    inp = tokenize(tok, prompt, target_w.device)
    enc_t = target_w.encode(inp.input_ids, inp.attention_mask)
    dt = tokenize(draft_w.tokenizer, prompt, target_w.device)
    enc_d = draft_w.encode(dt.input_ids, dt.attention_mask)
    start = model.config.decoder_start_token_id
    eos = model.config.eos_token_id
    max_new = MAX_NEW_TOKENS["ende"]
    dec = [start]
    tc = dc = None
    alpha_sum = 0.0
    alpha_count = 0
    steps = 0
    accepted = 0
    while len(dec) - 1 < max_new:
        g = adaptive_gamma(beta_hat, c) if gamma_mode == "adaptive" else 5
        # Reuse the core decoder's single-step logic by calling it with one
        # step at a time is not possible; implement the same verification here.
        guesses, qs = [], []
        dcache = dc
        for i in range(g):
            t = dec[-1] if i == 0 else guesses[-1]
            logits, dcache = draft_w.step(t, dcache, enc_d)
            from specdec.sampling import sample, standardize
            q = standardize(logits, draft_w.temperature, draft_w.top_k)
            x = sample(q, rng)
            guesses.append(x)
            qs.append(q)
        logits_seq, tcache = target_w.step_sequence([dec[-1]] + guesses, tc, enc_t)
        from specdec.sampling import accept_guess, residual_distribution, standardize
        ps = [standardize(z, target_w.temperature, target_w.top_k) for z in logits_seq]
        n = 0
        for i in range(g):
            a = alpha_from_probs(ps[i], qs[i])
            alpha_sum += a
            alpha_count += 1
            beta_hat = 0.9 * beta_hat + 0.1 * a
            if accept_guess(ps[i], qs[i], guesses[i], rng):
                n += 1
            else:
                break
        if n < g:
            corr = sample(residual_distribution(ps[n], qs[n]), rng)
        else:
            corr = sample(ps[g], rng)
        from specdec.decode import truncate_cache
        tcache = truncate_cache(tcache, len(dec) + n)
        if n < g:
            dcache = truncate_cache(dcache, len(dec) + n)
        elif g > 0:
            _, dcache = draft_w.step(guesses[-1], dcache, enc_d)
        new = guesses[:n] + [corr]
        if eos in new:
            new = new[: new.index(eos) + 1]
            dec.extend(new)
            break
        dec.extend(new)
        tc, dc = tcache, dcache
        steps += 1
        accepted += n
    return {"tokens": len(dec) - 1, "steps": steps, "accepted": accepted,
            "alpha": alpha_sum / alpha_count if alpha_count else None}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(TARGET_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(TARGET_MODEL).to(device).eval()
    dname = "google-t5/t5-small"
    dto, dtok = AutoTokenizer.from_pretrained(dname), None
    dmodel = AutoModelForSeq2SeqLM.from_pretrained(dname).to(device).eval()
    tw = build_wrapper(model, tok, temperature=1.0, device=device)
    dw = build_wrapper(dmodel, dto, temperature=1.0, device=device)
    prompts = load_prompts("ende", 10)
    c = 0.28
    out = {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "c": c, "modes": {}}
    for mode in ("fixed", "adaptive"):
        rows = []
        for i, p in enumerate(prompts):
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.synchronize()
            r = run(tw, dw, None, None, p, tok, model, mode, 0.8, c,
                    torch.Generator().manual_seed(42 + i))
            if device.type == "cuda":
                torch.cuda.synchronize()
            r["sec"] = time.perf_counter() - t0
            rows.append(r)
        out["modes"][mode] = rows
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    for mode, rows in out["modes"].items():
        ntok = sum(r["tokens"] for r in rows)
        secs = sum(r["sec"] for r in rows)
        print(mode, "tokens", ntok, "sec", round(secs, 2), "ms/tok", round(1000 * secs / ntok, 2))


if __name__ == "__main__":
    main()
