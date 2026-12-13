"""Generate text from a trained checkpoint.

Usage:
    python 02_mini_gpt/sample.py --prompt "ROMEO:" --max_new_tokens 500
"""

import argparse
import json
import pathlib

import torch

from model import GPT, GPTConfig

HERE = pathlib.Path(__file__).parent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default=str(HERE / "out"))
    p.add_argument("--prompt", type=str, default="\n")
    p.add_argument("--max_new_tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    out_dir = pathlib.Path(args.out_dir)
    ckpt = torch.load(out_dir / "ckpt.pt", map_location=args.device)
    chars = json.loads((out_dir / "vocab.json").read_text())
    stoi = {c: i for i, c in enumerate(chars)}

    model = GPT(GPTConfig(**ckpt["config"])).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    unknown = set(args.prompt) - set(stoi)
    if unknown:
        raise SystemExit(f"prompt contains characters not in the vocabulary: {unknown}")
    idx = torch.tensor([[stoi[c] for c in args.prompt]], device=args.device)
    out = model.generate(idx, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    print("".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
