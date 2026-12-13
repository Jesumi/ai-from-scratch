"""Tests for nn.py. Run: pytest 01_mlp_backprop/test_nn.py -v"""

import random

from nn import MLP, Neuron
from value import Value


def test_neuron_forward():
    n = Neuron(3, nonlin=False)
    for w, v in zip(n.w, [0.1, -0.2, 0.3]):
        w.data = v
    n.b.data = 0.5
    out = n([1.0, 2.0, 3.0])
    assert abs(out.data - (0.1 - 0.4 + 0.9 + 0.5)) < 1e-9


def test_neuron_relu():
    n = Neuron(1, nonlin=True)
    n.w[0].data, n.b.data = 1.0, 0.0
    assert n([-2.0]).data == 0.0
    assert n([2.0]).data == 2.0


def test_parameter_count():
    model = MLP(2, [16, 16, 1])
    assert len(model.parameters()) == (2 * 16 + 16) + (16 * 16 + 16) + (16 * 1 + 1)


def test_output_shape():
    model = MLP(3, [4, 2])
    out = model([1.0, 2.0, 3.0])
    assert isinstance(out, list) and len(out) == 2 and all(isinstance(o, Value) for o in out)


def test_learns_xor():
    random.seed(0)
    xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
    ys = [-1.0, 1.0, 1.0, -1.0]
    model = MLP(2, [8, 8, 1])
    for _ in range(300):
        preds = [model(x)[0] for x in xs]
        loss = sum((p - y) ** 2 for p, y in zip(preds, ys))
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.02 * p.grad
    assert loss.data < 0.05, loss.data
