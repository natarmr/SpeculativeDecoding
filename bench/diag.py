"""Diagnostic: inspect HF generate output shape and special-token config."""
import sys
sys.path.insert(0, "/content/specdec")
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from bench.data import load_prompts, tokenize

name = "google-t5/t5-small"
model = AutoModelForSeq2SeqLM.from_pretrained(name).cuda().eval()
tok = AutoTokenizer.from_pretrained(name)
for task in ("ende", "cnn_dm"):
    prompt = load_prompts(task, 1)[0]
    inp = tokenize(tok, prompt, torch.device("cuda"))
    print("TASK", task, "input_len", inp.input_ids.shape[-1])
    print("config: eos", model.config.eos_token_id, "pad", model.config.pad_token_id,
          "decoder_start", model.config.decoder_start_token_id)
    print("gen_config: eos", model.generation_config.eos_token_id,
          "pad", model.generation_config.pad_token_id,
          "decoder_start", model.generation_config.decoder_start_token_id)
    out = model.generate(input_ids=inp.input_ids, attention_mask=inp.attention_mask,
                         max_new_tokens=16, num_beams=1, do_sample=False,
                         pad_token_id=tok.pad_token_id,
                         decoder_start_token_id=model.config.decoder_start_token_id)
    print("generate out shape", tuple(out.shape), "decoded:", repr(tok.decode(out[0], skip_special_tokens=False)[:200]))
