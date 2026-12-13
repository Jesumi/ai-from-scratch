# ai-from-scratch

Learning the core of modern AI systems by building them in plain PyTorch: from MLP backprop, to a mini-GPT, to KV caching, quantization and inference benchmarks.
Every module is meant to be small enough to read in one sitting, runnable in minutes, and measured with real numbers.

## Modules

| Module | Description |
| --- | --- |
| [`01_mlp_backprop`](01_mlp_backprop/) | MLP with hand-written backprop, checked against autograd |
| [`02_mini_gpt`](02_mini_gpt/) | nanoGPT-style decoder-only Transformer, char-level training + sampling |
| [`03_kv_cache`](03_kv_cache/) | KV cache for autoregressive generation |
| [`04_quantization`](04_quantization/) | INT8 / INT4 weight quantization |
| [`05_inference_bench`](05_inference_bench/) | Latency, throughput and memory benchmarks |

## Layout

```
ai-from-scratch/
├── 01_mlp_backprop/      # hand-written backprop
├── 02_mini_gpt/          # mini-GPT: model / train / sample
├── 03_kv_cache/          # inference optimization: KV cache
├── 04_quantization/      # inference optimization: weight quantization
├── 05_inference_bench/   # inference benchmarks
└── notes/                # notes
```

## Getting started

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Each module has its own README with how to run it and what results to expect.

## Principles

- **Plain PyTorch**: no high-level training frameworks; every key piece of logic fits in one readable file.
- **Runs quickly**: each module produces results within minutes on a laptop CPU or a single GPU.
- **Numbers, not vibes**: every optimization comes with a controlled comparison and benchmark data.
- **Small PRs**: one feature per PR, with a description and experiment results.

## License

MIT
