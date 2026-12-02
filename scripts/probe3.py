import sys, torch
sys.path.insert(0, "/content/specdec")
from specdec.drafts import NgramDraft
d = NgramDraft(vocab_size=12, order=1)
enc = d.encode(list(range(3, 11)))
print("enc type", type(enc), "keys", list(enc.keys()) if isinstance(enc, dict) else None)
try:
    logits, state = d.step(4, None, enc)
    print("OK", logits.shape, state)
except Exception as e:
    print("ERR", repr(e))
