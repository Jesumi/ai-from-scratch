# 02 · mini-GPT

A nanoGPT-style decoder-only Transformer in plain PyTorch (~200 lines), trained at the character level on tiny-shakespeare.

## Files

| File | Contents |
| --- | --- |
| `model.py` | `GPTConfig`, causal self-attention (masked softmax written out by hand), MLP, Pre-LN block, GPT (weight tying, GPT-2 init), `generate` (temperature + top-k) |
| `train.py` | char-level tokenizer, random batches, AdamW with grouped weight decay, warmup + cosine LR, gradient clipping, checkpoint on best val loss |
| `sample.py` | load a checkpoint and generate text |
| `test_model.py` | shapes / initial loss ≈ ln(V) / causality / overfit one batch / generation length |
| `data/prepare.py` | download tiny-shakespeare |

## Run

```bash
python 02_mini_gpt/test_model.py
python 02_mini_gpt/data/prepare.py
python 02_mini_gpt/train.py
python 02_mini_gpt/sample.py --prompt "ROMEO:" --max_new_tokens 500
```

## Results

Default config (4 layers, 4 heads, 128 dim, context 128, 0.82M params), 2000 iters, batch 32:

| Device | Time | train loss | val loss |
| --- | --- | --- | --- |
| 4-core CPU | ~7 min | 1.64 | 1.82 |

Sample output (`--prompt "ROMEO:"`):

```
ROMEO:
Ay, I'll timen near own.

MARCIUS:
Thou, I should the hims, but the lord!
Is I paid them it the so the were pirces eyes
```

With a GPU, try a bigger config (close to nanoGPT's shakespeare-char, val loss around 1.47):

```bash
python 02_mini_gpt/train.py --n_layer 6 --n_head 6 --n_embd 384 --block_size 256 --batch_size 64 --max_iters 5000 --dropout 0.2 --lr 1e-3
```

## Questions to explore next

- Replace the explicit `att` lines with `F.scaled_dot_product_attention`. How much faster is it? Are the outputs identical?
- Remove weight tying, remove positional embeddings, or switch Pre-LN to Post-LN. How do the loss curves change?
- Why does `generate` get slower as the sequence grows? (→ `03_kv_cache`)
