"""Part 3: a vectorized MLP in numpy, with the backward pass written by hand.

Shapes: N = batch size, D = input features, H = hidden units, K = classes.
Every layer caches what its backward pass needs during forward.
"""

from __future__ import annotations

import numpy as np


class Linear:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        # He initialization, suited to ReLU
        self.W = rng.normal(0.0, np.sqrt(2.0 / n_in), size=(n_in, n_out))
        self.b = np.zeros(n_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (N, n_in) -> (N, n_out). Cache x for backward.

        TODO
        """
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """dout: (N, n_out) = dLoss/d(output).

        Store dLoss/dW in self.dW and dLoss/db in self.db, and return dLoss/dx with shape (N, n_in).

        TODO
        """
        raise NotImplementedError

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def __init__(self):
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """TODO"""
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """TODO"""
        raise NotImplementedError

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []


def softmax_cross_entropy(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy loss over the batch, and its gradient w.r.t. logits.

    logits: (N, K) raw scores. y: (N,) integer class labels.
    Returns (loss, dlogits) where dlogits has shape (N, K).

    Hint: subtract the row max before exponentiating for numerical stability.

    TODO
    """
    raise NotImplementedError


class MLP:
    def __init__(self, sizes: list[int], seed: int = 0):
        """MLP([2, 64, 64, 3]) is Linear-ReLU-Linear-ReLU-Linear (no ReLU after the last Linear)."""
        rng = np.random.default_rng(seed)
        self.layers: list[Linear | ReLU] = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], rng))
            if i < len(sizes) - 2:
                self.layers.append(ReLU())

    def forward(self, x: np.ndarray) -> np.ndarray:
        """TODO: run x through every layer, return logits."""
        raise NotImplementedError

    def backward(self, dlogits: np.ndarray) -> None:
        """TODO: run the gradient through every layer in reverse order."""
        raise NotImplementedError

    def params_and_grads(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [pg for layer in self.layers for pg in layer.params_and_grads()]

    def sgd_step(self, lr: float) -> None:
        """TODO: update every parameter in place: p -= lr * grad."""
        raise NotImplementedError
