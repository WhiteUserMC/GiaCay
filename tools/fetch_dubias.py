#!/usr/bin/env python3
"""Download/update the Dubias reference bank (Ikaleio/dubias, MIT) into data/dubias/.

Skips files whose SHA-256 already matches upstream; safe to run on a schedule.
"""
import hashlib, pathlib, sys, urllib.request

BASE = "https://raw.githubusercontent.com/Ikaleio/dubias/main/data/"
FILES = ["unified_reference.jsonl", "unified_bank.json", "shared_detector.bin",
         "tokenizer_bank.json", "enrollment-suite.json"]
out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    pathlib.Path(__file__).resolve().parent.parent / "data" / "dubias"
out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    data = urllib.request.urlopen(BASE + name, timeout=120).read()
    dest = out / name
    if dest.exists() and hashlib.sha256(dest.read_bytes()).digest() == \
            hashlib.sha256(data).digest():
        print("unchanged", name)
        continue
    dest.write_bytes(data)
    print("updated", name, len(data))
print("done ->", out)
