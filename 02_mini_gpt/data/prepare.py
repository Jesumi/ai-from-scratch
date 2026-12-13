"""Download the tiny-shakespeare corpus (~1.1 MB) into this folder.

Usage:
    python 02_mini_gpt/data/prepare.py

Any plain-text file works too: pass it to train.py with --data path/to/file.txt
"""

import pathlib
import urllib.request

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
OUT = pathlib.Path(__file__).parent / "tinyshakespeare.txt"


def main() -> None:
    if OUT.exists():
        print(f"already exists: {OUT}")
        return
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    text = OUT.read_text(encoding="utf-8")
    print(f"saved {OUT} ({len(text):,} chars, {len(set(text))} unique)")


if __name__ == "__main__":
    main()
