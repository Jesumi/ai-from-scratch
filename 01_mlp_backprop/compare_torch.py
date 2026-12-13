"""Part 5: compare your numpy MLP with the same model written in PyTorch.

Run: python 01_mlp_backprop/compare_torch.py

TODO:
  1. build a torch nn.Sequential with the same layer sizes as MLP([2, 64, 64, 3])
  2. copy the numpy weights into it (careful: nn.Linear stores W transposed)
  3. run both on the same batch and print the max absolute difference of
     the loss, the logits, and every parameter gradient
  4. time 1,000 training steps of each and print the speed ratio

Write down what you observe in the README of this folder.
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
