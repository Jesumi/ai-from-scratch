"""Sanity checks. Run: python 02_mini_gpt/test_model.py"""

import torch

from model import GPT, GPTConfig


def tiny_model() -> GPT:
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=11, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)).eval()


def test_shapes_and_initial_loss():
    model = tiny_model()
    x = torch.randint(0, 11, (3, 16))
    y = torch.randint(0, 11, (3, 16))
    logits, loss = model(x, y)
    assert logits.shape == (3, 16, 11)
    # at init the model should be close to uniform: loss ~ ln(vocab_size)
    assert abs(loss.item() - torch.log(torch.tensor(11.0)).item()) < 0.3


def test_causality():
    """Changing a future token must not change the logits of earlier positions."""
    model = tiny_model()
    x = torch.randint(0, 11, (1, 16))
    y = x.clone()
    y[0, 10] = (y[0, 10] + 1) % 11
    lx, _ = model(x)
    ly, _ = model(y)
    assert torch.allclose(lx[0, :10], ly[0, :10], atol=1e-6)
    assert not torch.allclose(lx[0, 10:], ly[0, 10:])


def test_can_overfit_one_batch():
    model = tiny_model().train()
    x = torch.randint(0, 11, (4, 16))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(200):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()


def test_generate_length():
    model = tiny_model()
    out = model.generate(torch.zeros(1, 1, dtype=torch.long), max_new_tokens=40, top_k=5)
    assert out.shape == (1, 41)  # longer than block_size works via cropping


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
