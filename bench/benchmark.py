"""Resumable Colab benchmark: baseline vs Algorithm 1 on T5 tasks."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

from bench.config import (
    DTYPE,
    LM_DRAFT,
    LM_TARGET,
    MAX_NEW_TOKENS,
    SEED,
    TARGET_MODEL,
    WARMUP_EXAMPLES,
    configs,
    lm_configs,
)
from bench.data import load_prompts, tokenize
from specdec.decode import (
    autoregressive_generate,
    build_wrapper,
    speculative_decode,
)

ROOT = os.environ.get("SPECDEC_ROOT", "/content/specdec")
RAW_DIR = os.path.join(ROOT, "results", "raw")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE_TORCH = torch.float32 if DTYPE == "float32" else torch.float16

_MODEL_CACHE: dict[tuple[str, str], tuple] = {}


def get_model(name: str, dtype=DTYPE_TORCH):
    key = (name, str(dtype))
    if key not in _MODEL_CACHE:
        tok = AutoTokenizer.from_pretrained(name)
        cls = AutoModelForCausalLM if name in (LM_TARGET, LM_DRAFT) else AutoModelForSeq2SeqLM
        try:
            model = cls.from_pretrained(name, dtype=dtype)
        except TypeError:
            model = cls.from_pretrained(name, torch_dtype=dtype)
        model = model.to(DEVICE).eval()
        _MODEL_CACHE[key] = (model, tok)
    return _MODEL_CACHE[key]


def time_call(fn):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def measure_c(target_w, draft_w, enc_t, enc_d, dec_ids, repeats=20):
    """c = (time for one draft run) / (time for one target run), §Definition 3.7."""
    def one(w, enc):
        with torch.inference_mode():
            w.step(dec_ids[-1], None, enc)
    for _ in range(3):  # warm-up
        one(target_w, enc_t)
        one(draft_w, enc_d)
    ts = [time_call(lambda: one(target_w, enc_t))[1] for _ in range(repeats)]
    ds = [time_call(lambda: one(draft_w, enc_d))[1] for _ in range(repeats)]
    return statistics.median(ds) / statistics.median(ts), statistics.median(ds), statistics.median(ts)


def run_example(prompt, cfg, target_w, draft_w, model, tok, example_id, c_info, target_name):
    task, draft_name, temp, gamma = cfg
    max_new = MAX_NEW_TOKENS[task]
    enc_t = enc_d = None
    if target_w.is_encoder_decoder:
        inputs = tokenize(tok, prompt, DEVICE)
        enc_t = target_w.encode(inputs.input_ids, inputs.attention_mask)
        dtok = get_model(draft_name)[1]
        dinputs = tokenize(dtok, prompt, DEVICE)
        enc_d = draft_w.encode(dinputs.input_ids, dinputs.attention_mask)
    else:
        inputs = tokenize(tok, prompt, DEVICE)
        dinputs = inputs
    start = model.config.decoder_start_token_id if target_w.is_encoder_decoder else (
        tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    )
    eos = getattr(model.config, "eos_token_id", None)

    # 1. Our autoregressive baseline (same wrappers + sampling code).
    (base_seq, _), base_sec = time_call(lambda: autoregressive_generate(
        target_w, enc_t, [start], max_new, torch.Generator().manual_seed(SEED + example_id), eos
    ))

    # 2. Hugging Face generate (so the baseline is not artificially slow).
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gen_kwargs = dict(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=max_new,
        num_beams=1,
        do_sample=(temp > 0),
        pad_token_id=pad_id,
    )
    if target_w.is_encoder_decoder:
        gen_kwargs["decoder_start_token_id"] = start
    if temp > 0:
        gen_kwargs["temperature"] = temp
    torch.manual_seed(SEED + example_id)
    gen_out, hf_sec = time_call(lambda: model.generate(**gen_kwargs))

    # 3. Speculative decoding.
    (spec_seq, stats), spec_sec = time_call(lambda: speculative_decode(
        target_w, draft_w, enc_t, enc_d, [start], gamma, max_new,
        torch.Generator().manual_seed(SEED + example_id), eos,
    ))

    def ntok(seq):
        return len(seq) - 1 if isinstance(seq, (list, tuple)) else int(seq.shape[-1])

    # transformers 5 `generate` returns generated tokens only (including the
    # decoder start token); older versions returned input+generated.  Detect
    # the old form by checking the prefix.
    in_len = int(inputs.input_ids.shape[-1])
    hf_tokens = int(gen_out.shape[-1])
    if hf_tokens >= in_len and torch.equal(gen_out[0, :in_len], inputs.input_ids[0]):
        hf_tokens -= in_len
    hf_tokens = max(hf_tokens - 1, 0)  # exclude decoder start token

    c, cd, ct = c_info
    return {
        "task": task,
        "draft": draft_name,
        "temp": temp,
        "gamma": gamma,
        "seed": SEED,
        "example_id": example_id,
        "target_model": target_name,
        "dtype": DTYPE,
        "device": DEVICE.type,
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
        "max_new_tokens": max_new,
        "baseline_tokens": ntok(base_seq),
        "baseline_sec": base_sec,
        "hf_generate_tokens": hf_tokens,
        "input_len": in_len,
        "hf_out_len": int(gen_out.shape[-1]),
        "hf_generate_sec": hf_sec,
        "spec_tokens": ntok(spec_seq),
        "spec_sec": spec_sec,
        "spec_steps": stats.steps,
        "spec_accepted": stats.accepted,
        "accepted_per_step": stats.accepted_per_step,
        "alpha": stats.alpha,
        "c": c,
        "draft_step_sec": cd,
        "target_step_sec": ct,
    }


def config_path(cfg):
    task, draft, temp, gamma = cfg
    name = draft.split("/")[-1]
    return os.path.join(RAW_DIR, f"{task}_{name}_t{temp:g}_g{gamma}.jsonl")


def run_config(cfg, n, pilot=False, example_offset=WARMUP_EXAMPLES):
    os.makedirs(RAW_DIR, exist_ok=True)
    path = config_path(cfg)
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["example_id"])
                except json.JSONDecodeError:
                    continue
    target_name = LM_TARGET if cfg[0] == "lm" else TARGET_MODEL
    model, tok = get_model(target_name)
    draft_name = cfg[1]
    dmodel, _ = get_model(draft_name)
    tw = build_wrapper(model, tok, temperature=cfg[2], device=DEVICE)
    dw = build_wrapper(dmodel, get_model(draft_name)[1], temperature=cfg[2], device=DEVICE)
    prompts = load_prompts(cfg[0], min(n + example_offset, 2000))
    c_info = None
    started = time.perf_counter()
    with open(path, "a") as f:
        for eid in range(WARMUP_EXAMPLES):
            run_example(prompts[eid], cfg, tw, dw, model, tok, eid, (0.0, 0.0, 0.0), target_name)
        # Measure c once per config on a warm prompt.
        enc_t = enc_d = None
        if tw.is_encoder_decoder:
            inp = tokenize(tok, prompts[0], DEVICE)
            enc_t = tw.encode(inp.input_ids, inp.attention_mask)
            dt = tokenize(get_model(draft_name)[1], prompts[0], DEVICE)
            enc_d = dw.encode(dt.input_ids, dt.attention_mask)
        start = model.config.decoder_start_token_id if tw.is_encoder_decoder else (
            tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
        )
        c_info = measure_c(tw, dw, enc_t, enc_d, [start])
        for eid in range(example_offset, example_offset + n):
            if eid in done:
                continue
            rec = run_example(prompts[eid], cfg, tw, dw, model, tok, eid, c_info, target_name)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if (eid - WARMUP_EXAMPLES + 1) % 10 == 0:
                print(f"[progress] {cfg} {eid - WARMUP_EXAMPLES + 1}/{n} elapsed={time.perf_counter()-started:.0f}s", flush=True)
    elapsed = time.perf_counter() - started
    return {"config": cfg, "n": n, "example_offset": example_offset,
            "elapsed_sec": elapsed, "sec_per_example": elapsed / max(n, 1), "c": c_info[0]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="full")
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--config-offset", type=int, default=0)
    ap.add_argument("--config-count", type=int, default=0)
    ap.add_argument("--task")
    ap.add_argument("--draft")
    ap.add_argument("--temp", type=float)
    ap.add_argument("--gamma", type=int)
    ap.add_argument("--suite", choices=["t5", "lm"], default="t5")
    ap.add_argument("--example-offset", type=int, default=WARMUP_EXAMPLES)
    ap.add_argument("--example-count", type=int, default=0)
    args = ap.parse_args(argv)

    all_cfg = configs() if args.suite == "t5" else lm_configs()
    if args.task:
        all_cfg = [c for c in all_cfg if c[0] == args.task]
    if args.draft:
        all_cfg = [c for c in all_cfg if args.draft in c[1]]
    if args.temp is not None:
        all_cfg = [c for c in all_cfg if c[2] == args.temp]
    if args.gamma is not None:
        all_cfg = [c for c in all_cfg if c[3] == args.gamma]
    all_cfg = all_cfg[args.config_offset:]
    if args.config_count:
        all_cfg = all_cfg[:args.config_count]
    n = 3 if args.mode == "pilot" else (args.example_count or args.N)
    offset = WARMUP_EXAMPLES if args.mode == "pilot" else args.example_offset
    summaries = [run_config(cfg, n, pilot=(args.mode == "pilot"), example_offset=offset) for cfg in all_cfg]
    base = "pilot.json" if args.mode == "pilot" else "run_summary.json"
    if args.suite == "lm":
        base = base.replace(".json", "_lm.json")
    out = os.path.join(ROOT, "results", base)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    existing = []
    if os.path.exists(out):
        with open(out) as f:
            try:
                existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
    with open(out, "w") as f:
        json.dump(existing + summaries, f, indent=2)
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
