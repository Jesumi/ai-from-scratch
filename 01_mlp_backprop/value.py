"""Part 1: a tiny scalar autograd engine.

Each Value wraps one float and remembers how it was produced, so that calling
`.backward()` on the final result fills in `.grad` for every Value that fed into it.

Implement every function marked TODO. The operators at the bottom of the class
are already written in terms of the core ops, so you do not need to touch them.
"""

from __future__ import annotations

import math
from typing import Callable


class Value:
    def __init__(self, data: float, _children: tuple[Value, ...] = (), _op: str = ""):
        self.data = float(data)
        self.grad = 0.0
        # function that pushes self.grad into the children's .grad (set by each op)
        self._backward: Callable[[], None] = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self) -> str:
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # ------------------------------------------------------------------ core ops

    def __add__(self, other: Value | float) -> Value:
        """self + other.

        TODO:
          1. wrap `other` in a Value if it is a plain number
          2. create `out` with the sum, children (self, other) and op "+"
          3. define `_backward` that accumulates (+=) the right gradient into
             self.grad and other.grad, using out.grad (chain rule)
          4. attach it as out._backward and return out
        """
        raise NotImplementedError

    def __mul__(self, other: Value | float) -> Value:
        """self * other. d(out)/d(self) = other, d(out)/d(other) = self.

        TODO
        """
        raise NotImplementedError

    def __pow__(self, k: float) -> Value:
        """self ** k, where k is a plain int/float constant (not a Value).

        TODO
        """
        assert isinstance(k, (int, float)), "only constant exponents are supported"
        raise NotImplementedError

    def exp(self) -> Value:
        """e ** self.

        TODO
        """
        raise NotImplementedError

    def tanh(self) -> Value:
        """tanh(self). Hint: d tanh(x)/dx = 1 - tanh(x)**2.

        TODO
        """
        raise NotImplementedError

    def relu(self) -> Value:
        """max(0, self). Use a gradient of 0 at exactly 0.

        TODO
        """
        raise NotImplementedError

    def backward(self) -> None:
        """Backpropagate from this Value through the whole graph.

        TODO:
          1. build a topological order of all Values reachable through _prev
             (every node must come after all of its children)
          2. set self.grad = 1.0
          3. call _backward() on each node in reverse topological order
        """
        raise NotImplementedError

    # ------------------------------------------- derived ops (already complete)

    def __neg__(self) -> Value:
        return self * -1

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __truediv__(self, other: Value | float) -> Value:
        return self * other**-1

    def __radd__(self, other: float) -> Value:
        return self + other

    def __rsub__(self, other: float) -> Value:
        return other + (-self)

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __rtruediv__(self, other: float) -> Value:
        return other * self**-1


# keep math imported for your implementations of exp / tanh
_ = math
