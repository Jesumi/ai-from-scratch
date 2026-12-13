"""Tests for mlp_numpy.py. Gradients are checked against torch.autograd.

Run: pytest 01_mlp_backprop/test_mlp_numpy.py -v
"""

import numpy as np
import torch

from data import spiral
from mlp_numpy import MLP, Linear, ReLU, softmax_cross_entropy

RNG = np.random.default_rng(0)


def test_linear_forward_backward():
    layer = Linear(4, 3, np.random.default_rng(1))
    layer.b = RNG.normal(size=3)
    x = RNG.normal(size=(5, 4))
    dout = RNG.normal(size=(5, 3))
    out = layer.forward(x)
    dx = layer.backward(dout)

    tx = torch.tensor(x, requires_grad=True)
    tW = torch.tensor(layer.W, requires_grad=True)
    tb = torch.tensor(layer.b, requires_grad=True)
    tout = tx @ tW + tb
    tout.backward(torch.tensor(dout))

    np.testing.assert_allclose(out, tout.detach().numpy(), atol=1e-10)
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(layer.dW, tW.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(layer.db, tb.grad.numpy(), atol=1e-10)


def test_relu_forward_backward():
    relu = ReLU()
    x = RNG.normal(size=(6, 5))
    dout = RNG.normal(size=(6, 5))
    out = relu.forward(x)
    dx = relu.backward(dout)
    np.testing.assert_allclose(out, np.maximum(x, 0))
    np.testing.assert_allclose(dx, dout * (x > 0))


def test_softmax_cross_entropy():
    logits = RNG.normal(size=(8, 4)) * 3
    y = RNG.integers(0, 4, size=8)
    loss, dlogits = softmax_cross_entropy(logits, y)

    t = torch.tensor(logits, requires_grad=True)
    tloss = torch.nn.functional.cross_entropy(t, torch.tensor(y))
    tloss.backward()
    assert abs(loss - tloss.item()) < 1e-10
    np.testing.assert_allclose(dlogits, t.grad.numpy(), atol=1e-10)


def test_softmax_cross_entropy_is_stable():
    logits = np.array([[1000.0, 0.0, -1000.0]])
    loss, dlogits = softmax_cross_entropy(logits, np.array([0]))
    assert np.isfinite(loss) and np.all(np.isfinite(dlogits))


def test_full_model_gradients_match_torch():
    model = MLP([2, 16, 16, 3], seed=0)
    X, y = spiral(n_per_class=10)
    loss, dlogits = softmax_cross_entropy(model.forward(X), y)
    model.backward(dlogits)

    linears = [l for l in model.layers if isinstance(l, Linear)]
    params = []
    for l in linears:
        params += [torch.tensor(l.W, requires_grad=True), torch.tensor(l.b, requires_grad=True)]
    h = torch.tensor(X)
    for i in range(len(linears)):
        h = h @ params[2 * i] + params[2 * i + 1]
        if i < len(linears) - 1:
            h = torch.relu(h)
    tloss = torch.nn.functional.cross_entropy(h, torch.tensor(y))
    tloss.backward()

    assert abs(loss - tloss.item()) < 1e-10
    for (_, g), tp in zip(model.params_and_grads(), params):
        np.testing.assert_allclose(g, tp.grad.numpy(), atol=1e-10)


def test_sgd_step_reduces_loss():
    model = MLP([2, 32, 3], seed=0)
    X, y = spiral(n_per_class=50)
    first, dlogits = softmax_cross_entropy(model.forward(X), y)
    model.backward(dlogits)
    model.sgd_step(0.1)
    second, _ = softmax_cross_entropy(model.forward(X), y)
    assert second < first
