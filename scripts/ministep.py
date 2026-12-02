import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
name = "google-t5/t5-large"
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForSeq2SeqLM.from_pretrained(name).cuda().eval()
src = tok("translate English to German: hello", return_tensors="pt").to("cuda")
enc = m.encoder(input_ids=src.input_ids, attention_mask=src.attention_mask).last_hidden_state
out = m.decoder(input_ids=torch.tensor([[0]], device="cuda"), past_key_values=None,
                encoder_hidden_states=enc, encoder_attention_mask=src.attention_mask,
                use_cache=True, return_dict=True)
print("OK", torch.isfinite(out.last_hidden_state).all().item(), out.last_hidden_state.shape)
