#!/usr/bin/env python3
"""Download the Dubias reference bank (Ikaleio/dubias, MIT) into data/dubias/."""
import pathlib, urllib.request

BASE = "https://raw.githubusercontent.com/Ikaleio/dubias/main/data/"
FILES = ["unified_reference.jsonl", "unified_bank.json", "shared_detector.bin",
         "tokenizer_bank.json", "enrollment-suite.json"]
out = pathlib.Path(__file__).resolve().parent.parent / "data" / "dubias"
out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    print("fetch", name)
    urllib.request.urlretrieve(BASE + name, out / name)
print("done ->", out)
