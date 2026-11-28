# Colab Session: specdec-tests

## Session Created: 2026-11-28 23:11:06
- Endpoint: `gpu-t4-s-use1c0-1h20d1sc5khgd`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

### Execution (2026-11-28 23:11:18)
```python
%bash
mkdir -p /content/specdec
tar -xzf /content/specdec_repo.tar.gz -C /content
echo UNPACK_OK

```

### Execution (2026-11-28 23:11:22)
```python
import os
os.environ['PYTEST_ARGS'] = '-q tests'
"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raise SystemExit(pytest.main(os.environ.get("PYTEST_ARGS", "-q tests").split()))

```

## Session Created: 2026-11-28 23:12:10
- Endpoint: `gpu-t4-s-usw4a0-15u7ii26waf6n`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-11-28 23:12:22)
```python
"""Unpack the uploaded repo on the Colab VM (executed with `colab exec -f`)."""
import os
import tarfile

archive = "/content/specdec_repo.tar.gz"
target = "/content"
os.makedirs("/content/specdec", exist_ok=True)
with tarfile.open(archive, "r:gz") as tf:
    tf.extractall(target, filter="data")
print("UNPACK_OK", sorted(os.listdir("/content/specdec"))[:8])

```

**Output**:
```
UNPACK_OK ['.gitignore', 'PROGRESS.md', 'README.md', 'bench', 'paper.pdf', 'results', 'scripts', 'specdec']
```

### Execution (2026-11-28 23:14:15)
```python
import os
os.environ['PYTEST_ARGS'] = '-q tests'
"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raise SystemExit(pytest.main(os.environ.get("PYTEST_ARGS", "-q tests").split()))

```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
F```

**Output**:
```
F```

**Output**:
```
F```

**Output**:
```
F```

**Output**:
```
F```

**Output**:
```
F```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
F```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                            [100%]```

**Output**:
```

=================================== FAILURES ===================================
_ test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-t5] _

name = 'hf-internal-testing/tiny-random-t5', gamma = 1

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
>       base, _ = autoregressive_generate(wrapper, enc, [start], 8, rng, eos)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_real_models.py:58: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:195: in autoregressive_generate
    logits, cache = wrapper.step(dec_ids[-1], cache, enc)
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
specdec/decode.py:135: in step
    logits, new_cache = self._forward([token_id], cache, enc)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <specdec.decode.Seq2SeqWrapper object at 0x7fe3175aef90>, token_ids = [0]
cache = None
enc = {'hidden': tensor([[[ 1.8284e-04,  3.9431e-04, -2.3306e-03,  ...,  7.1512e-04,
          -8.5507e-04, -1.7377e-03],
  ... 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], device='cuda:0')}

    def _forward(self, token_ids, cache, enc):
        if enc is None:
            raise ValueError("Seq2SeqWrapper needs encoder outputs")
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        kwargs = dict(
            input_ids=ids,
            past_key_values=cache,
            encoder_hidden_states=enc["hidden"],
            encoder_attention_mask=enc["mask"],
            use_cache=True,
            return_dict=True,
        )
        out = self.model.decoder(**kwargs)
>       return out.logits[0], out.past_key_values
               ^^^^^^^^^^
E       AttributeError: 'BaseModelOutputWithPastAndCrossAttentions' object has no attribute 'logits'

specdec/decode.py:132: AttributeError
----------------------------- Captured stderr call -----------------------------
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
------------------------------ Captured log call -------------------------------
WARNING  huggingface_hub.utils._http:_http.py:993 Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
_ test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-gpt2] _

name = 'hf-internal-testing/tiny-random-gpt2', gamma = 1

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
>       spec, stats = speculative_decode(wrapper, draft, enc, enc, [start], gamma, 8, rng, eos)
                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_real_models.py:59: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:259: in speculative_decode
    tcache = truncate_cache(tcache, L + n)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
specdec/decode.py:39: in truncate_cache
    cache.crop(length)
/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py:1797: in crop
    self.layers[layer_idx].crop(tokens_to_remove)
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = DynamicLayer, tokens_to_remove = 2

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        # Legacy path: `tokens_to_remove` represents the final absolute size that the cache should have
        if tokens_to_remove > 0:
>           raise ValueError(
                f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                "Please use a negative integer to remove that number of tokens from the cache instead."
            )
E           ValueError: Calling `crop` with a positive value (`2`) is not supported. Please use a negative integer to remove that number of tokens from the cache instead.

/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py:169: ValueError
_ test_greedy_speculative_matches_baseline[3-hf-internal-testing/tiny-random-t5] _

name = 'hf-internal-testing/tiny-random-t5', gamma = 3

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
>       base, _ = autoregressive_generate(wrapper, enc, [start], 8, rng, eos)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_real_models.py:58: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:195: in autoregressive_generate
    logits, cache = wrapper.step(dec_ids[-1], cache, enc)
                    ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
specdec/decode.py:135: in step
    logits, new_cache = self._forward([token_id], cache, enc)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <specdec.decode.Seq2SeqWrapper object at 0x7fe344f2cb90>, token_ids = [0]
cache = None
enc = {'hidden': tensor([[[ 1.8284e-04,  3.9431e-04, -2.3306e-03,  ...,  7.1512e-04,
          -8.5507e-04, -1.7377e-03],
  ... 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], device='cuda:0')}

    def _forward(self, token_ids, cache, enc):
        if enc is None:
            raise ValueError("Seq2SeqWrapper needs encoder outputs")
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        kwargs = dict(
            input_ids=ids,
            past_key_values=cache,
            encoder_hidden_states=enc["hidden"],
            encoder_attention_mask=enc["mask"],
            use_cache=True,
            return_dict=True,
        )
        out = self.model.decoder(**kwargs)
>       return out.logits[0], out.past_key_values
               ^^^^^^^^^^
E       AttributeError: 'BaseModelOutputWithPastAndCrossAttentions' object has no attribute 'logits'

specdec/decode.py:132: AttributeError
_ test_greedy_speculative_matches_baseline[3-hf-internal-testing/tiny-random-gpt2] _

name = 'hf-internal-testing/tiny-random-gpt2', gamma = 3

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
>       spec, stats = speculative_decode(wrapper, draft, enc, enc, [start], gamma, 8, rng, eos)
                      ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_real_models.py:59: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:259: in speculative_decode
    tcache = truncate_cache(tcache, L + n)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
specdec/decode.py:39: in truncate_cache
    cache.crop(length)
/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py:1797: in crop
    self.layers[layer_idx].crop(tokens_to_remove)
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = DynamicLayer, tokens_to_remove = 4

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        # Legacy path: `tokens_to_remove` represents the final absolute size that the cache should have
        if tokens_to_remove > 0:
>           raise ValueError(
                f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                "Please use a negative integer to remove that number of tokens from the cache instead."
            )
E           ValueError: Calling `crop` with a positive value (`4`) is not supported. Please use a negative integer to remove that number of tokens from the cache instead.

/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py:169: ValueError
_ test_cached_logits_match_uncached_after_rollback[hf-internal-testing/tiny-random-t5] _

name = 'hf-internal-testing/tiny-random-t5'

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
>       logits_seq, cache = wrapper.step_sequence(dec_ids, None, enc)
                            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_real_models.py:84: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:139: in step_sequence
    logits, new_cache = self._forward(token_ids, cache, enc)
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <specdec.decode.Seq2SeqWrapper object at 0x7fe317dbeea0>
token_ids = [0, 1, 2], cache = None
enc = {'hidden': tensor([[[ 0.0002,  0.0004, -0.0023,  ...,  0.0007, -0.0009, -0.0017],
         [ 0.0032,  0.0010, -0.0016,...1, 1, 1, 1,
         1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]],
       device='cuda:0')}

    def _forward(self, token_ids, cache, enc):
        if enc is None:
            raise ValueError("Seq2SeqWrapper needs encoder outputs")
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        kwargs = dict(
            input_ids=ids,
            past_key_values=cache,
            encoder_hidden_states=enc["hidden"],
            encoder_attention_mask=enc["mask"],
            use_cache=True,
            return_dict=True,
        )
        out = self.model.decoder(**kwargs)
>       return out.logits[0], out.past_key_values
               ^^^^^^^^^^
E       AttributeError: 'BaseModelOutputWithPastAndCrossAttentions' object has no attribute 'logits'

specdec/decode.py:132: AttributeError
_ test_cached_logits_match_uncached_after_rollback[hf-internal-testing/tiny-random-gpt2] _

name = 'hf-internal-testing/tiny-random-gpt2'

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
>       cache_prefix = truncate_cache(cache, L - 1)
                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^

tests/test_real_models.py:90: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
specdec/decode.py:39: in truncate_cache
    cache.crop(length)
/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py:1797: in crop
    self.layers[layer_idx].crop(tokens_to_remove)
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = DynamicLayer, tokens_to_remove = 2

    def crop(self, tokens_to_remove: int) -> None:
        """
        Remove `tokens_to_remove` tokens from the current cache layer.
        """
        # Legacy path: `tokens_to_remove` represents the final absolute size that the cache should have
        if tokens_to_remove > 0:
>           raise ValueError(
                f"Calling `crop` with a positive value (`{tokens_to_remove}`) is not supported. "
                "Please use a negative integer to remove that number of tokens from the cache instead."
            )
E           ValueError: Calling `crop` with a positive value (`2`) is not supported. Please use a negative integer to remove that number of tokens from the cache instead.

/usr/local/lib/python3.13/dist-packages/transformers/cache_utils.py:169: ValueError
____________________ test_residual_distribution_normalizes _____________________

    def test_residual_distribution_normalizes():
        p = torch.tensor([0.1, 0.6, 0.3])
        q = torch.tensor([0.4, 0.2, 0.4])
        r = residual_distribution(p, q)
        assert torch.allclose(r.sum(), torch.tensor(1.0), atol=1e-6)
>       assert torch.allclose(r, torch.tensor([0.0, 0.5, 0.0]), atol=1e-6)
E       assert False
E        +  where False = <built-in method allclose of type object at 0x7fe3791f14e0>(tensor([0., 1., 0.]), tensor([0.0000, 0.5000, 0.0000]), atol=1e-06)
E        +    where <built-in method allclose of type object at 0x7fe3791f14e0> = torch.allclose
E        +    and   tensor([0.0000, 0.5000, 0.0000]) = <built-in method tensor of type object at 0x7fe3791f14e0>([0.0, 0.5, 0.0])
E        +      where <built-in method tensor of type object at 0x7fe3791f14e0> = torch.tensor

tests/test_sampling.py:88: AssertionError
=============================== warnings summary ===============================
tests/test_real_models.py::test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-t5]
  /usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
  Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
    warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
FAILED tests/test_real_models.py::test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-t5]
FAILED tests/test_real_models.py::test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-gpt2]
FAILED tests/test_real_models.py::test_greedy_speculative_matches_baseline[3-hf-internal-testing/tiny-random-t5]
FAILED tests/test_real_models.py::test_greedy_speculative_matches_baseline[3-hf-internal-testing/tiny-random-gpt2]
FAILED tests/test_real_models.py::test_cached_logits_match_uncached_after_rollback[hf-internal-testing/tiny-random-t5]
FAILED tests/test_real_models.py::test_cached_logits_match_uncached_after_rollback[hf-internal-testing/tiny-random-gpt2]
FAILED tests/test_sampling.py::test_residual_distribution_normalizes - assert...
7 failed, 22 passed, 1 warning in 106.16s (0:01:46)
```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/IPython/core/interactiveshell.py:3561: UserWarning: To exit: use 'exit', 'quit', or Ctrl-D.
  warn("To exit: use 'exit', 'quit', or Ctrl-D.", stacklevel=1)
```

## Session Created: 2026-11-28 23:15:15
- Endpoint: `gpu-t4-s-usw4a3-3ezml0salyyt6`

*File Operation*: `upload` on `/content/specdec_repo.tar.gz`

*File Operation*: `upload` on `/content/unpack_driver.py`

### Execution (2026-11-28 23:15:27)
```python
"""Unpack the uploaded repo on the Colab VM (executed with `colab exec -f`)."""
import os
import tarfile

archive = "/content/specdec_repo.tar.gz"
target = "/content"
os.makedirs("/content/specdec", exist_ok=True)
with tarfile.open(archive, "r:gz") as tf:
    tf.extractall(target, filter="data")
print("UNPACK_OK", sorted(os.listdir("/content/specdec"))[:8])

```

**Output**:
```
UNPACK_OK ['.gitignore', 'PROGRESS.md', 'README.md', 'bench', 'paper.pdf', 'results', 'scripts', 'specdec']
```

### Execution (2026-11-28 23:17:21)
```python
import os
os.environ['PYTEST_ARGS'] = '-q tests'
"""Entry point executed by `colab exec -f` on the VM."""
import os
import sys

sys.path.insert(0, "/content/specdec")
os.chdir("/content/specdec")

import pytest  # noqa: E402

raise SystemExit(pytest.main(os.environ.get("PYTEST_ARGS", "-q tests").split()))

```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
WARNING:huggingface_hub.utils._http:Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
.```

**Output**:
```
                                            [100%]```

**Output**:
```

=============================== warnings summary ===============================
tests/test_real_models.py::test_greedy_speculative_matches_baseline[1-hf-internal-testing/tiny-random-t5]
  /usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:138: UserWarning: 
  Error while fetching `HF_TOKEN` secret value from your vault: 'Requesting secret HF_TOKEN timed out. Secrets can only be fetched when running from the Colab UI.'.
    warnings.warn(f"\nError while fetching `HF_TOKEN` secret value from your vault: '{str(e)}'.")

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
29 passed, 1 warning in 98.93s (0:01:38)
```

**Output**:
```
/usr/local/lib/python3.13/dist-packages/IPython/core/interactiveshell.py:3561: UserWarning: To exit: use 'exit', 'quit', or Ctrl-D.
  warn("To exit: use 'exit', 'quit', or Ctrl-D.", stacklevel=1)
```

