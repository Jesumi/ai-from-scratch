"""Part 4: train your numpy MLP on spiral data.

Run: python 01_mlp_backprop/train.py
Goal: training accuracy above 95%.
"""

import numpy as np

from data import spiral
from mlp_numpy import MLP, softmax_cross_entropy


def main() -> None:
    X, y = spiral(n_per_class=100, n_classes=3)
    model = MLP([2, 64, 64, 3], seed=0)
    lr, steps = 0.5, 2000

    for step in range(steps + 1):
        # TODO: forward -> softmax_cross_entropy -> backward -> sgd_step
        # assign `logits` and `loss` so the logging below works
        raise NotImplementedError("fill in the training step")

        if step % 200 == 0:
            acc = (logits.argmax(axis=1) == y).mean()
            print(f"step {step:4d} | loss {loss:.4f} | acc {acc:.3f}")


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    main()
