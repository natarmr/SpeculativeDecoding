"""fp32 vs fp16/bf16 stability check on a real Colab GPU."""
import json
import os
import sys
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, "/content/specdec")
from specdec.decode import build_wrapper, speculative_decode  # noqa: E402
from bench.data import load_prompts, tokenize  # noqa: E402

OUT = "/content/specdec/results/precision.json"
MODEL = "google-t5/t5-small"


def run(dtype, prompts):
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=dtype).cuda().eval()
    w = build_wrapper(model, tok, temperature=0.0, device=torch.device("cuda"))
    out = []
    for p in prompts:
        inp = tokenize(tok, p, torch.device("cuda"))
        enc = w.encode(inp.input_ids, inp.attention_mask)
        seq, _ = speculative_decode(w, w, enc, enc,
                                    [model.config.decoder_start_token_id], 3, 32,
                                    torch.Generator().manual_seed(42),
                                    model.config.eos_token_id)
        out.append([int(x) for x in seq])
    return out


def main():
    assert torch.cuda.is_available(), "precision check requires CUDA"
    prompts = load_prompts("ende", 3)
    fp32 = run(torch.float32, prompts)
    report = {}
    for name, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
        try:
            low = run(dtype, prompts)
            report[name] = {
                "top1_agreement": sum(a == b for a, b in zip(fp32, low)) / len(fp32),
                "examples": low,
            }
        except Exception as e:
            report[name] = {"error": repr(e)}
    report["fp32"] = fp32
    report["gpu"] = torch.cuda.get_device_name(0)
    report["torch"] = torch.__version__
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v if k not in ("fp32", "examples") else "..." for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
