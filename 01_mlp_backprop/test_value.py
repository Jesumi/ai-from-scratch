"""Tests for value.py. Each one checks your gradients against torch.autograd.

Run: pytest 01_mlp_backprop/test_value.py -v
"""

import math

import pytest
import torch

from value import Value


def check(expr, inputs: list[float]):
    """Evaluate `expr` with Values and with torch tensors; compare result and gradients."""
    vs = [Value(x) for x in inputs]
    out = expr(*vs)
    out.backward()

    ts = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in inputs]
    tout = expr(*ts)
    tout.backward()

    assert out.data == pytest.approx(tout.item(), rel=1e-6, abs=1e-9)
    for v, t in zip(vs, ts):
        assert v.grad == pytest.approx(t.grad.item(), rel=1e-6, abs=1e-9)


def test_add():
    check(lambda a, b: a + b, [2.0, -3.0])


def test_mul():
    check(lambda a, b: a * b, [2.0, -3.0])


def test_pow():
    check(lambda a: a**3, [1.5])
    check(lambda a: a**-1, [4.0])


def test_exp():
    check(lambda a: a.exp(), [0.7])


def test_tanh():
    check(lambda a: a.tanh(), [0.3])


def test_relu():
    check(lambda a: a.relu(), [1.5])
    check(lambda a: a.relu(), [-1.5])


def test_constants_on_either_side():
    check(lambda a: 2 * a + 1 - a / 4, [3.0])
    check(lambda a: 1 / a - 3, [2.0])


def test_reused_node_accumulates_grad():
    # `a` is used twice, so its gradient must be accumulated, not overwritten
    check(lambda a: a * a + a, [3.0])


def test_bigger_expression():
    def f(a, b):
        c = a * b + b**3
        d = (c * 2 + 1).tanh() + (a - b).relu() * a
        e = d.exp() / (c + 10)
        return e * e
    check(f, [0.5, -0.8])


def test_backward_is_topological():
    # a deep chain: wrong ordering makes earlier nodes see a partial gradient
    x = Value(0.5)
    y = x
    for _ in range(50):
        y = y * 1.01 + y * 0.0
    y.backward()
    assert x.grad == pytest.approx(1.01**50)


def test_uses_math_values():
    assert Value(1.0).exp().data == pytest.approx(math.e)
