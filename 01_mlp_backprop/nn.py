"""Part 2: a neural network built from scalar Values."""

from __future__ import annotations

import random

from value import Value


class Module:
    def parameters(self) -> list[Value]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = 0.0


class Neuron(Module):
    def __init__(self, n_in: int, nonlin: bool = True):
        # weights drawn uniformly from [-1, 1], bias starts at 0
        self.w = [Value(random.uniform(-1, 1)) for _ in range(n_in)]
        self.b = Value(0.0)
        self.nonlin = nonlin

    def __call__(self, x: list[Value | float]) -> Value:
        """Return relu(w · x + b), or just w · x + b when nonlin is False.

        TODO
        """
        raise NotImplementedError

    def parameters(self) -> list[Value]:
        """TODO: all weights followed by the bias."""
        raise NotImplementedError


class Layer(Module):
    def __init__(self, n_in: int, n_out: int, nonlin: bool = True):
        self.neurons = [Neuron(n_in, nonlin) for _ in range(n_out)]

    def __call__(self, x: list[Value | float]) -> list[Value]:
        """TODO: the output of every neuron, as a list."""
        raise NotImplementedError

    def parameters(self) -> list[Value]:
        """TODO: parameters of every neuron, in order."""
        raise NotImplementedError


class MLP(Module):
    def __init__(self, n_in: int, n_outs: list[int]):
        """MLP(2, [16, 16, 1]) is 2 -> 16 -> 16 -> 1, with ReLU on every layer except the last."""
        sizes = [n_in] + n_outs
        self.layers = [Layer(sizes[i], sizes[i + 1], nonlin=i != len(n_outs) - 1) for i in range(len(n_outs))]

    def __call__(self, x: list[Value | float]) -> list[Value]:
        """TODO: feed x through every layer in turn."""
        raise NotImplementedError

    def parameters(self) -> list[Value]:
        """TODO: parameters of every layer, in order."""
        raise NotImplementedError
