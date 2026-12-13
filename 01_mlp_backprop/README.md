# 01 · MLP & Backprop

Backpropagation built up from scratch in three steps: a scalar autograd engine, a neural network on top of it, and a vectorized numpy MLP with hand-derived gradients. Every step is checked against `torch.autograd`.

## Exercises

Work through the files in order. Each `TODO` raises `NotImplementedError` until you fill it in; the tests tell you when you are done.

| Step | File | What to implement | Tests |
| --- | --- | --- | --- |
| 1 | `value.py` | `Value`: `+`, `*`, `**`, `exp`, `tanh`, `relu`, and `backward()` (topological sort) | `test_value.py` |
| 2 | `nn.py` | `Neuron`, `Layer`, `MLP` built from `Value` | `test_nn.py` |
| 3 | `mlp_numpy.py` | `Linear` and `ReLU` forward/backward, `softmax_cross_entropy`, `MLP.forward/backward/sgd_step` | `test_mlp_numpy.py` |
| 4 | `train.py` | the training step; reach > 95% accuracy on the spiral data | run the script |
| 5 | `compare_torch.py` | the same model in PyTorch: check outputs and gradients match, compare speed | run the script |

```bash
pip install -r requirements.txt
pytest 01_mlp_backprop -v                       # everything
pytest 01_mlp_backprop/test_value.py -v         # one step at a time
python 01_mlp_backprop/train.py
python 01_mlp_backprop/compare_torch.py
```

`data.py` (spiral dataset) is provided.

## Tips

- Derive each gradient on paper before writing code. For the numpy layers, write out the shapes of every term: the shape of a gradient always matches the shape of the thing it is the gradient of.
- Gradients must be accumulated (`+=`), not assigned, in `value.py`: a node used twice gets gradient from both uses.
- If a numpy test fails, compare against the scalar engine on a tiny input (1 sample, 2 features) to find which term is off.

## Results

_Fill in once done: final loss and accuracy, numpy vs PyTorch gradient difference, speed ratio, and anything that surprised you._
